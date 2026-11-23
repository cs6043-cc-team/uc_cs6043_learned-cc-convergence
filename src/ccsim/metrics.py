"""Summary metrics for a logged run."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def jain(xs: Sequence[float]) -> float:
    """Jain's fairness index (sum x)^2 / (n * sum x^2); 1 = equal shares, 1/n = one flow takes all."""
    arr = np.asarray(xs, dtype=float)
    if arr.size == 0 or arr.sum() == 0:
        return 1.0
    return float(arr.sum() ** 2 / (arr.size * (arr**2).sum()))


def summarize(net: Any, t_from: float = 0.0) -> dict[str, Any]:
    """Per-flow mean throughput, RTT and loss over [t_from, end] of a logged run."""
    lg = net.log
    t = np.array(lg["t"])
    m = t > t_from
    out = []
    for f, fl in zip(net.flows, lg["flows"]):
        thr = np.array(fl["thr"])[m]
        rtt = np.array([r if r is not None else np.nan for r in fl["rtt"]])[m]
        ok = ~np.isnan(rtt)
        lost = np.array(fl["loss"])[m].sum()
        acked = thr.sum() * net.log_dt
        out.append(
            {
                "name": f.name,
                "thr": float(thr.mean()) if thr.size else 0.0,
                "rtt": float((rtt[ok] * thr[ok]).sum() / max(thr[ok].sum(), 1e-9)) if ok.any() else float("nan"),
                "rtt_p95": float(np.percentile(rtt[ok], 95)) if ok.any() else float("nan"),
                "loss": float(lost / max(lost + acked, 1e-9)),
            }
        )
    bw = float(np.array(lg["bw"])[m].mean())
    return {
        "flows": out,
        "bw": bw,
        "util": float(sum(o["thr"] for o in out) / bw),
        "jain": jain([o["thr"] for o in out]),
    }
