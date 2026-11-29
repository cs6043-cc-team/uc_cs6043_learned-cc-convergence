"""E0: check the hand-designed senders against textbook behaviour.

Writes figures/validate_*.png and results/validate.json, and returns a dict of
pass/fail checks (also used by the test suite).
"""

from __future__ import annotations

import json
import os
import random
from typing import Any

import numpy as np

from .metrics import summarize
from .network import Link, Network
from .senders.bbr3 import BBRv3
from .senders.classic import Cubic, Reno, Vegas

BW, DELAY = 400, 0.02  # 400 pkt/s (4.8 Mbit/s), 40 ms base RTT
BDP = BW * 2 * DELAY  # 16 packets


def mathis_check(
    ps: tuple[float, ...] = (0.002, 0.005, 0.01, 0.02, 0.05), seeds: int = 5, duration: float = 200.0
) -> dict[str, list[float]]:
    """Reno throughput under random loss vs. Mathis et al.: rate = sqrt(3 / 2p) / RTT."""
    meas = []
    for p in ps:
        r = []
        for seed in range(seeds):
            net = Network(Link(5000, DELAY, queue=1000, loss=p, rng=random.Random(seed)), [Reno()], log_dt=0.5)
            net.run_until(duration)
            r.append(summarize(net, 20.0)["flows"][0]["thr"])
        meas.append(float(np.mean(r)))
    theory = [float(np.sqrt(1.5 / p) / (2 * DELAY)) for p in ps]
    return {"p": list(ps), "measured": meas, "theory": theory, "ratio": [m / t for m, t in zip(meas, theory)]}


def two_flow_jain(cls: type, duration: float = 200.0) -> float:
    net = Network(Link(BW, DELAY, queue=2 * BDP, rng=random.Random(1)), [cls(), cls(start_time=20.0)], log_dt=0.5)
    net.run_until(duration)
    return summarize(net, duration / 2)["jain"]


def vegas_queue() -> float:
    """Mean packets queued by one Vegas flow (should lie between alpha=2 and beta=4)."""
    net = Network(Link(BW, DELAY, queue=64, rng=random.Random(1)), [Vegas()], log_dt=0.1)
    net.run_until(60.0)
    return float(np.mean(net.log["queue"][100:]))


def run_validation(fig_dir: str = "figures", results_dir: str = "results", plots: bool = True) -> dict[str, Any]:
    os.makedirs(results_dir, exist_ok=True)
    out: dict[str, Any] = {"mathis": mathis_check(), "vegas_queue": vegas_queue()}
    for cls in (Reno, Cubic, Vegas, BBRv3):
        out[cls.name + "_2flow_jain"] = two_flow_jain(cls)
    out["checks"] = {
        "mathis_within_20pct": all(0.8 < r < 1.2 for r in out["mathis"]["ratio"]),
        "vegas_queue_in_alpha_beta": 1.5 <= out["vegas_queue"] <= 4.5,
        **{f"{c}_2flow_jain_ge_0.95": out[f"{c}_2flow_jain"] >= 0.95 for c in ("reno", "cubic", "vegas", "bbr3")},
    }
    with open(os.path.join(results_dir, "validate.json"), "w") as f:
        json.dump(out, f, indent=1)
    if plots:
        _plots(fig_dir, out)
    return out


def _plots(fig_dir: str, out: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    fig, ax = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
    titles = {
        Reno: "Reno: AIMD sawtooth (halve on loss, +1 packet per RTT)",
        Cubic: "CUBIC: concave then convex growth around W_max (x0.7 on loss)",
        Vegas: "Vegas: cwnd settles where 2-4 packets are queued (no loss needed)",
        BBRv3: "BBRv3: ProbeBW DOWN / CRUISE / REFILL / UP around the bottleneck rate",
    }
    for a, cls in zip(ax, (Reno, Cubic, Vegas, BBRv3)):
        net = Network(Link(BW, DELAY, queue=2 * BDP, rng=random.Random(1)), [cls()], log_dt=0.05)
        net.run_until(40.0)
        t = np.array(net.log["t"])
        f = net.log["flows"][0]
        if cls is BBRv3:
            a.plot(t, f["rate"], lw=1, label="pacing rate")
            a.axhline(BW, color="gray", ls="--", lw=0.8, label="link rate")
            a.set_ylabel("pkt/s")
            a.legend(loc="lower right", fontsize=8)
        else:
            a.plot(t, f["cwnd"], lw=1)
            a.axhline(3 * BDP, color="gray", ls="--", lw=0.8)
            a.axhline(BDP, color="gray", ls=":", lw=0.8)
            a.text(40, 3 * BDP, " BDP + queue", va="bottom", ha="right", fontsize=8, color="gray")
            a.text(40, BDP, " BDP", va="bottom", ha="right", fontsize=8, color="gray")
            a.set_ylabel("cwnd (packets)")
        a.set_title(titles[cls], fontsize=10, loc="left")
    ax[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "validate_windows.png"), dpi=130)
    plt.close(fig)

    m = out["mathis"]
    fig, a = plt.subplots(figsize=(5, 4))
    a.loglog(m["p"], m["theory"], "k--", label="Mathis et al.: sqrt(3/2p) / RTT")
    a.loglog(m["p"], m["measured"], "o-", label="simulated Reno")
    from matplotlib.ticker import FixedLocator, NullLocator

    a.xaxis.set_major_locator(FixedLocator(m["p"]))
    a.xaxis.set_minor_locator(NullLocator())
    a.set_xticklabels([f"{p * 100:g}%" for p in m["p"]])
    yt = [150, 200, 300, 500, 700]
    a.yaxis.set_major_locator(FixedLocator(yt))
    a.yaxis.set_minor_locator(NullLocator())
    a.set_yticklabels([str(v) for v in yt])
    a.set_xlabel("random loss probability p")
    a.set_ylabel("throughput (pkt/s)")
    a.legend(fontsize=8)
    a.set_title("Reno throughput vs. loss rate", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "validate_mathis.png"), dpi=130)
    plt.close(fig)
