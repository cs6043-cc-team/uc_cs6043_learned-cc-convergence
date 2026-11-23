"""Export logged runs for the demo page -> demo/data.js.

The demo replays these logs in the browser; nothing is simulated there.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .scenarios import run
from .traces import load_mahimahi

DT = 0.2


def _pack(r: dict[str, Any], flows: list[str], **meta: Any) -> dict[str, Any]:
    lg = r["log"]
    return dict(
        meta,
        dt=DT,
        flows=flows,
        jain=round(r["jain"], 3),
        util=round(r["util"], 3),
        bw=[round(x) for x in lg["bw"]],
        queue=[round(x) for x in lg["queue"]],
        thr=[[round(x) for x in f["thr"]] for f in lg["flows"]],
        rtt=[[round(x * 1000) if x else None for x in f["rtt"]] for f in lg["flows"]],
        loss=[f["loss"] for f in lg["flows"]],
        mean_thr=[round(f["thr"]) for f in r["flows"]],
        mean_rtt=[round(f["rtt"] * 1000) for f in r["flows"]],
        loss_pct=[round(f["loss"] * 100, 2) for f in r["flows"]],
    )


def export_demo(policy: str, out: str = "demo/data.js", traces_dir: str = "traces") -> str:
    spec = {"cubic": {"cc": "cubic"}, "bbr": {"cc": "bbr"}, "aurora": {"cc": "aurora", "policy": policy}}
    data: dict[str, Any] = {"fair": [], "loss": {}, "bw": {}, "lte": []}
    pairs = [("cubic", "cubic"), ("bbr", "bbr"), ("aurora", "aurora"), ("aurora", "cubic"), ("cubic", "aurora")]
    for a, b in pairs:
        r = run(300, 0.05, 60, [spec[a], dict(spec[b], start=20.0)], 160, seed=0, log_dt=DT, keep_log=True, warmup=80)
        data["fair"].append(_pack(r, [a, b], cap=300, qcap=60, start2=20))
    for p in [0, 1, 2, 3, 5, 8]:
        data["loss"][str(p)] = [
            _pack(
                run(300, 0.05, 30, [spec[c]], 60, loss=p / 100, seed=0, log_dt=DT, keep_log=True), [c], cap=300, qcap=30
            )
            for c in spec
        ]
    for bw in [25, 50, 100, 300, 500, 1000, 4000]:
        q = max(2, round(bw * 0.1))
        data["bw"][str(bw)] = [
            _pack(run(bw, 0.05, q, [spec[c]], 60, seed=0, log_dt=DT, keep_log=True), [c], cap=bw, qcap=q) for c in spec
        ]
    path = os.path.join(traces_dir, "Verizon-LTE-driving.down")
    if os.path.exists(path):
        tr = load_mahimahi(path, seconds=120)
        mean = sum(tr[1]) / len(tr[1])
        data["lte"] = [
            _pack(
                run(0, 0.05, round(mean * 0.2), [spec[c]], 120, trace=tr, seed=0, log_dt=DT, keep_log=True, warmup=10),
                [c],
                cap=round(max(tr[1])),
                qcap=round(mean * 0.2),
            )
            for c in spec
        ]
    data["train"] = {"bw": [100, 500], "loss": [0, 5]}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        f.write("window.DEMO=" + json.dumps(data, separators=(",", ":")) + ";")
    return out
