"""Turn results/e*.json into figures/*.png and results/summary.json."""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict
from typing import Any, Callable

import numpy as np

STYLE: dict[str, tuple[str, str, str]] = {
    "reno": ("#888780", "^", "Reno"),
    "cubic": ("#185FA5", "o", "CUBIC"),
    "vegas": ("#7F77DD", "P", "Vegas"),
    "bbr3": ("#0F6E56", "s", "BBRv3"),
    "bbr": ("#2E9C7A", "s", "BBR (simplified)"),
    "bbr1": ("#5DCAA5", "s", "BBR (v1 behaviour)"),
}
AURORA_COLORS = ["#D85A30", "#993556", "#BA7517", "#E24B4A"]
ASTRAEA_COLORS = ["#B88A00", "#6B5A1E"]


def style(cc: str) -> tuple[str, str, str]:
    if cc in STYLE:
        return STYLE[cc]
    if cc.startswith("aurora_s"):
        k = int(cc.split("_s")[1]) if cc.split("_s")[1].isdigit() else 0
        return AURORA_COLORS[k % len(AURORA_COLORS)], "D", f"Aurora (seed {k})"
    if cc.startswith("astraea_s"):
        k = int(cc.split("_s")[1]) if cc.split("_s")[1].isdigit() else 0
        return ASTRAEA_COLORS[k % len(ASTRAEA_COLORS)], "v", f"Astraea (seed {k})"
    return "#444441", "x", cc


def order(ccs: set[str]) -> list[str]:
    base = [c for c in STYLE if c in ccs]
    return base + sorted(c for c in ccs if c not in STYLE)


def agg(runs: list[dict], key: Callable, val: Callable) -> dict[str, tuple[list, np.ndarray, np.ndarray]]:
    g: dict[str, dict[Any, list]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        g[r["cc"]][key(r)].append(val(r))
    out = {}
    for cc, d in g.items():
        xs = sorted(d)
        out[cc] = (xs, np.array([np.mean(d[x]) for x in xs]), np.array([np.std(d[x]) for x in xs]))
    return out


def table(data: dict) -> dict[str, dict[str, float]]:
    return {cc: {str(x): round(float(m), 4) for x, m in zip(v[0], v[1])} for cc, v in data.items()}


class Figures:
    def __init__(self, results_dir: str = "results", fig_dir: str = "figures", models_dir: str = "models") -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.plt = plt
        self.rd, self.fd, self.md = results_dir, fig_dir, models_dir
        os.makedirs(fig_dir, exist_ok=True)
        self.summary: dict[str, Any] = {}

    def load(self, e: str) -> tuple[list[dict], dict]:
        with open(os.path.join(self.rd, f"{e}.json")) as f:
            d = json.load(f)
        return d["runs"], d["train_range"]

    def lines(self, ax: Any, data: dict) -> None:
        for cc in order(set(data)):
            xs, m, s = data[cc]
            col, mk, lab = style(cc)
            ax.errorbar(xs, m, yerr=s, color=col, marker=mk, ms=4, lw=1.3, capsize=2, label=lab)

    def shade(self, ax: Any, lo: float, hi: float) -> None:
        ax.axvspan(lo, hi, color="#FAEEDA", alpha=0.7, lw=0, label="Aurora training range")

    def save(self, fig: Any, name: str, rect: tuple = (0, 0, 1, 1)) -> None:
        fig.tight_layout(rect=rect)
        fig.savefig(os.path.join(self.fd, name), dpi=130)
        self.plt.close(fig)

    # ------------------------------------------------------------------
    def training(self) -> None:
        curves = sorted(glob.glob(os.path.join(self.md, "aurora_s*_curve.json")))
        if not curves:
            return
        fig, ax = self.plt.subplots(figsize=(6, 3.6))
        for f in curves:
            lab = os.path.basename(f).replace("_curve.json", "")
            with open(f) as fh:
                c = json.load(fh)
            ax.plot(
                [r["steps"] / 1e6 for r in c], [r["ep_rew_mean"] for r in c], color=style(lab)[0], label=style(lab)[2]
            )
            self.summary.setdefault("training", {})[lab] = {
                "steps": c[-1]["steps"],
                "final_reward": c[-1]["ep_rew_mean"],
            }
        ax.set_xlabel("training steps (millions)")
        ax.set_ylabel("mean episode reward (last 50)")
        ax.set_title("Aurora training (PPO)", fontsize=10, loc="left")
        ax.legend(fontsize=8)
        self.save(fig, "training_curve.png")

    def e1(self) -> None:
        runs, tr = self.load("e1")
        links = sorted({(r["bw"], r["delay"]) for r in runs})
        fig, ax = self.plt.subplots(2, len(links), figsize=(3.6 * len(links), 6.4), squeeze=False)
        for j, (bw, d) in enumerate(links):
            sub = [r for r in runs if r["bw"] == bw and r["delay"] == d]
            inside = tr["bw"][0] <= bw <= tr["bw"][1] and tr["delay"][0] <= d <= tr["delay"][1]
            tag = f"{bw:g} pkt/s, {d * 1000:g} ms ({'inside' if inside else 'outside'} training range)"
            u = agg(sub, lambda r: r["x"], lambda r: r["util"])
            lo = agg(sub, lambda r: r["x"], lambda r: r["flows"][0]["loss"] * 100)
            self.lines(ax[0][j], u)
            self.lines(ax[1][j], lo)
            ax[0][j].set_title(tag, fontsize=9, loc="left")
            ax[0][j].set_ylim(0, 1.1)
            ax[1][j].set_xlabel("initial rate (x bottleneck bandwidth)")
            self.summary.setdefault("e1_util", {})[f"{bw}@{d}"] = table(u)
            self.summary.setdefault("e1_loss_pct", {})[f"{bw}@{d}"] = table(lo)
            spread = {cc: round(float(v[1].max() - v[1].min()), 4) for cc, v in u.items()}
            self.summary.setdefault("e1_util_spread", {})[f"{bw}@{d}"] = spread
        ax[0][0].set_ylabel("final utilization")
        ax[1][0].set_ylabel("loss rate (%)")
        handles, labels = ax[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
        fig.suptitle(
            "E1 Find: does the end point depend on the starting point? (flat = converges)",
            fontsize=11,
            x=0.01,
            ha="left",
        )
        self.save(fig, "e1_convergence.png", rect=(0, 0.05, 1, 1))

    def e2(self) -> None:
        runs, tr = self.load("e2")
        fig, ax = self.plt.subplots(3, 2, figsize=(10, 9), sharex="col")
        metrics = [
            (lambda r: r["util"], "link utilization"),
            (lambda r: r["flows"][0]["rtt"] / r["base_rtt"], "mean RTT / base RTT"),
            (lambda r: r["flows"][0]["loss"] * 100, "loss rate (%)"),
        ]
        for j, (sw, xl, rng) in enumerate(
            (("bw", "bottleneck rate (pkt/s)", tr["bw"]), ("delay", "one-way propagation delay (s)", tr["delay"]))
        ):
            sub = [r for r in runs if r["sweep"] == sw]
            for i, (fn, yl) in enumerate(metrics):
                a = ax[i][j]
                self.shade(a, *rng)
                d = agg(sub, lambda r: r["x"], fn)
                self.lines(a, d)
                a.set_xscale("log")
                a.set_ylabel(yl)
                self.summary.setdefault("e2_" + sw, {})[yl] = table(d)
            ax[1][j].set_yscale("log")
            ax[2][j].set_xlabel(xl)
        ax[0][0].legend(fontsize=7)
        ax[0][0].set_title("E2 Stay: one flow, inside vs. outside the training range", fontsize=10, loc="left")
        self.save(fig, "e2_link_sweep.png")

        sub = [r for r in runs if r["sweep"] == "trace"]
        if not sub:
            return
        names = sorted({r["x"] for r in sub})
        ccs = order({r["cc"] for r in sub})
        fig, ax = self.plt.subplots(1, 2, figsize=(11, 4))
        for a, (fn, yl) in zip(
            ax,
            (
                (lambda r: r["util"], "link utilization"),
                (lambda r: r["flows"][0]["rtt_p95"] * 1e3, "95th-percentile RTT (ms)"),
            ),
        ):
            d = agg(sub, lambda r: r["x"], fn)
            w = 0.8 / len(ccs)
            for k, cc in enumerate(ccs):
                xs, m, s = d[cc]
                a.bar(np.arange(len(names)) + k * w, m, w, yerr=s, color=style(cc)[0], label=style(cc)[2], capsize=2)
            a.set_xticks(np.arange(len(names)) + 0.4 - w / 2)
            a.set_xticklabels(
                [n.replace("-LTE-driving", "").replace(" (scaled)", "\n(scaled)") for n in names], fontsize=8
            )
            a.set_ylabel(yl)
            self.summary.setdefault("e2_trace", {})[yl] = table(d)
        ax[0].legend(fontsize=7)
        ax[0].set_title("E2 Stay: real LTE capacity traces (Mahimahi)", fontsize=10, loc="left")
        self.save(fig, "e2_traces.png")

    def e3(self) -> None:
        runs, tr = self.load("e3")
        fig, ax = self.plt.subplots(figsize=(6.5, 4))
        self.shade(ax, tr["loss"][0] * 100, tr["loss"][1] * 100)
        d = agg(runs, lambda r: r["x"] * 100, lambda r: r["util"])
        self.lines(ax, d)
        ax.set_xlabel("random loss rate (%)")
        ax.set_ylabel("link utilization")
        ax.legend(fontsize=7)
        ax.set_title("E3: random (non-congestion) loss", fontsize=10, loc="left")
        self.save(fig, "e3_random_loss.png")
        self.summary["e3_util"] = table(d)

    def e4(self) -> None:
        runs, _ = self.load("e4")
        fig, ax = self.plt.subplots(1, 3, figsize=(14, 4.2))
        sub = [r for r in runs if r["test"] == "same"]
        ns = sorted({r["n"] for r in sub})
        d = agg(sub, lambda r: r["n"], lambda r: r["jain"])
        ccs = order(set(d))
        w = 0.8 / len(ns)
        for k, n in enumerate(ns):
            vals = [d[c][1][d[c][0].index(n)] if n in d[c][0] else np.nan for c in ccs]
            errs = [d[c][2][d[c][0].index(n)] if n in d[c][0] else 0 for c in ccs]
            ax[0].bar(
                np.arange(len(ccs)) + k * w,
                vals,
                w,
                yerr=errs,
                capsize=2,
                color=[style(c)[0] for c in ccs],
                alpha=1 - 0.35 * k,
                label=f"{n} flows",
            )
        ax[0].set_xticks(np.arange(len(ccs)) + w * (len(ns) - 1) / 2)
        ax[0].set_xticklabels([style(c)[2].replace(" (", "\n(") for c in ccs], fontsize=7)
        ax[0].set_ylim(0, 1.05)
        ax[0].set_ylabel("Jain's fairness index")
        ax[0].legend(fontsize=7)
        ax[0].set_title("n flows of the same algorithm", fontsize=10, loc="left")
        self.summary["e4_same_jain"] = table(d)

        sub = [r for r in runs if r["test"] == "vs_cubic"]

        def share(r: dict) -> float:
            mine = [f["thr"] for f in r["flows"] if f["name"] != "cubic"][0]
            return mine / max(sum(f["thr"] for f in r["flows"]), 1e-9)

        d = agg(sub, lambda r: r["x"], share)
        self.lines(ax[1], d)
        ax[1].axhline(0.5, color="gray", ls="--", lw=0.8)
        ax[1].set_xscale("log")
        ax[1].set_xticks([0.5, 1, 2, 5])
        ax[1].set_xticklabels(["0.5", "1", "2", "5"])
        ax[1].minorticks_off()
        ax[1].set_ylim(0, 1)
        ax[1].set_xlabel("buffer size (x BDP)")
        ax[1].set_ylabel("share vs. one CUBIC flow (both start orders)")
        ax[1].legend(fontsize=7)
        ax[1].set_title("friendliness to CUBIC (0.5 = fair)", fontsize=10, loc="left")
        self.summary["e4_share_vs_cubic"] = table(d)

        sub = [r for r in runs if r["test"] == "rtt"]
        d = agg(sub, lambda r: r["x"], lambda r: r["flows"][1]["thr"] / max(sum(f["thr"] for f in r["flows"]), 1e-9))
        self.lines(ax[2], d)
        ax[2].axhline(0.5, color="gray", ls="--", lw=0.8)
        ax[2].set_ylim(0, 1)
        ax[2].set_xticks([2, 4])
        ax[2].set_xlabel("RTT of flow 2 / RTT of flow 1 (simultaneous start)")
        ax[2].set_ylabel("share of the long-RTT flow")
        ax[2].set_title("RTT fairness (0.5 = fair)", fontsize=10, loc="left")
        self.summary["e4_long_rtt_share"] = table(d)
        fig.suptitle("E4 Share", fontsize=11, x=0.01, ha="left")
        self.save(fig, "e4_fairness.png")

    def e5(self) -> None:
        runs, _ = self.load("e5")
        ccs = order({r["cc"] for r in runs})
        fig, ax = self.plt.subplots(1, len(ccs), figsize=(3.8 * len(ccs), 4.6), squeeze=False)
        bw = 300
        for a, cc in zip(ax[0], ccs):
            a.plot([0, bw], [0, bw], color="#3B6D11", ls="--", lw=0.9, label="fairness line")
            a.plot([0, bw], [bw, 0], color="#A32D2D", ls="--", lw=0.9, label="efficiency line")
            finals = []
            for r in [r for r in runs if r["cc"] == cc]:
                k = 8
                x = np.convolve(np.array(r["log"]["thr"][0]), np.ones(k) / k, "valid")
                y = np.convolve(np.array(r["log"]["thr"][1]), np.ones(k) / k, "valid")
                h = len(x) // 2
                a.plot(x, y, lw=0.7, color=style(cc)[0], alpha=0.75)
                a.plot(x[0], y[0], "o", ms=5, mfc="white", mec="black")
                a.plot(x[h:].mean(), y[h:].mean(), "*", ms=11, color="black")
                finals.append(
                    {"start": r["start"], "end": [round(float(x[h:].mean()), 1), round(float(y[h:].mean()), 1)]}
                )
            self.summary.setdefault("e5_phase", {})[cc] = finals
            a.set_xlim(0, bw * 1.1)
            a.set_ylim(0, bw * 1.1)
            a.set_aspect("equal")
            a.set_xlabel("flow 1 (pkt/s)")
            a.set_ylabel("flow 2 (pkt/s)")
            a.set_title(style(cc)[2], fontsize=10, loc="left")
        ax[0][0].legend(fontsize=7, loc="upper right")
        fig.suptitle(
            "E5 Chiu-Jain phase plane (circle = start, star = mean of second half)", fontsize=11, x=0.01, ha="left"
        )
        self.save(fig, "e5_phase_plane.png")

    def all(self) -> dict[str, Any]:
        self.training()
        for e in ("e1", "e2", "e3", "e4", "e5"):
            if os.path.exists(os.path.join(self.rd, f"{e}.json")):
                getattr(self, e)()
        with open(os.path.join(self.rd, "summary.json"), "w") as f:
            json.dump(self.summary, f, indent=1)
        return self.summary
