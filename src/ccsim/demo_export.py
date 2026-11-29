"""Export logged runs for the guided demo page -> demo/data.js.

The page replays these logs in the browser; nothing is simulated there.
Every Aurora policy found in ``models/aurora_s*_policy.json`` is included.

    ccsim demo                     # uses models/ and traces/
    ccsim demo --procs 4
"""

from __future__ import annotations

import datetime as _dt
import glob
import json
import os
from multiprocessing import Pool
from typing import Any

import numpy as np

from .env import TRAIN_RANGE
from .scenarios import run
from .traces import load_mahimahi

CLASSIC = ["reno", "cubic", "vegas", "bbr3"]
PHASE_STARTS = [(0.8, 0.2), (0.6, 0.4), (0.5, 0.5), (0.3, 0.1), (0.9, 0.6)]
CONV_LINKS = [(50, 0.05), (300, 0.05), (300, 0.25), (2000, 0.05)]
CONV_INITS = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0]
LOSS_LEVELS = [0, 0.5, 1, 2, 3, 5, 7.5, 10]
SEEDS = (0, 1, 2)


def _algos(models_dir: str) -> dict[str, dict[str, Any]]:
    specs = {c: {"cc": c} for c in CLASSIC}
    for p in sorted(glob.glob(os.path.join(models_dir, "aurora_s*_policy.json"))):
        lab = os.path.basename(p).replace("_policy.json", "")
        specs[lab] = {"cc": "aurora", "policy": p, "label": lab}
    for p in sorted(glob.glob(os.path.join(models_dir, "astraea_s*_policy.json"))):
        lab = os.path.basename(p).replace("_policy.json", "")
        specs[lab] = {"cc": "astraea", "policy": p, "label": lab}
    return specs


def _smooth(a: list[float], k: int) -> list[float]:
    x = np.asarray(a, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        lo = max(0, i - k + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return [round(float(v), 1) for v in out]


def _job(task: tuple[str, Any, dict[str, Any]]) -> tuple[str, Any, dict[str, Any]]:
    kind, key, kw = task
    r = run(keep_log=True, **kw)
    lg = r["log"]
    out: dict[str, Any] = {
        "util": round(r["util"], 4),
        "jain": round(r["jain"], 4),
        "loss": [round(f["loss"] * 100, 2) for f in r["flows"]],
        "rtt": [round(f["rtt"] * 1000) for f in r["flows"]],
    }
    if kind == "phase":
        out["x"] = _smooth(lg["flows"][0]["thr"], 8)
        out["y"] = _smooth(lg["flows"][1]["thr"], 8)
        h = len(out["x"]) // 2
        out["end"] = [round(float(np.mean(out["x"][h:])), 1), round(float(np.mean(out["y"][h:])), 1)]
    elif kind in ("conv", "lte"):
        out["thr"] = _smooth(lg["flows"][0]["thr"], 4)
        if kind == "lte":
            out["bw"] = [round(b) for b in lg["bw"]]
    elif kind == "single":
        f = lg["flows"][0]
        out.update(
            thr=[round(x) for x in f["thr"]],
            queue=[round(q, 1) for q in lg["queue"]],
            drops=f["loss"],
            cwnd=[round(c, 1) for c in f["cwnd"]],
            rate=[round(c) for c in f["rate"]],
        )
    return kind, key, out


def export_demo(
    out: str = "demo/data.js",
    models_dir: str = "models",
    traces_dir: str = "traces",
    procs: int = 2,
    policy: str | None = None,
) -> str:
    specs = _algos(models_dir)
    if policy and os.path.exists(policy) and not any(s.get("policy") == policy for s in specs.values()):
        specs["aurora_s0"] = {"cc": "aurora", "policy": policy, "label": "aurora_s0"}
    names = list(specs)
    tasks: list[tuple[str, Any, dict[str, Any]]] = []

    # chapter 1: one flow through the bottleneck
    for a in ("cubic", "vegas", "bbr3"):
        tasks.append(
            (
                "single",
                a,
                dict(bw=300, delay=0.05, queue=60, flows=[specs[a]], duration=30, seed=0, log_dt=0.1, warmup=5),
            )
        )
    # chapters 2-3: phase plane
    for a in names:
        for i, (x, y) in enumerate(PHASE_STARTS):
            tasks.append(
                (
                    "phase",
                    (a, i),
                    dict(
                        bw=300,
                        delay=0.05,
                        queue=60,
                        seed=0,
                        log_dt=0.5,
                        duration=200,
                        flows=[dict(specs[a], init=x), dict(specs[a], init=y)],
                    ),
                )
            )
    # chapter 4: start point x link
    for li, (bw, d) in enumerate(CONV_LINKS):
        for a in names:
            for ii, f in enumerate(CONV_INITS):
                tasks.append(
                    (
                        "conv",
                        (li, a, ii),
                        dict(
                            bw=bw,
                            delay=d,
                            queue=max(2, round(bw * 2 * d)),
                            seed=0,
                            log_dt=0.5,
                            duration=max(80, 300 * d),
                            flows=[dict(specs[a], init=f)],
                        ),
                    )
                )
    # chapter 5: random loss and a real trace, same setup and seeds as experiment E3
    for a in names:
        for li, p in enumerate(LOSS_LEVELS):
            for seed in SEEDS:
                kw = dict(bw=300, delay=0.05, queue=30, loss=p / 100, seed=seed, duration=90, log_dt=0.5)
                tasks.append(("loss", (a, li, seed), dict(kw, flows=[specs[a]])))
    trace = os.path.join(traces_dir, "Verizon-LTE-driving.down")
    tr = load_mahimahi(trace, seconds=120, scale_to_mean=300) if os.path.exists(trace) else None
    if tr:
        for a in names:
            for seed in SEEDS:
                kw = dict(bw=0, delay=0.05, queue=60, trace=tr, seed=seed, log_dt=0.5, duration=120, warmup=10)
                tasks.append(("lte", (a, seed), dict(kw, flows=[specs[a]])))

    if procs > 1:
        with Pool(procs) as pool:
            results = pool.map(_job, tasks, chunksize=2)
    else:
        results = [_job(t) for t in tasks]

    data: dict[str, Any] = {
        "meta": {
            "generated": _dt.date.today().isoformat(),
            "algos": names,
            "train": {
                "bw": list(TRAIN_RANGE["bw"]),
                "delay": list(TRAIN_RANGE["delay"]),
                "loss": [x * 100 for x in TRAIN_RANGE["loss"]],
            },
        },
        "single": {"dt": 0.1, "cap": 300, "qcap": 60, "runs": {}},
        "phase": {
            "dt": 0.5,
            "cap": 300,
            "starts": PHASE_STARTS,
            "runs": {a: [None] * len(PHASE_STARTS) for a in names},
        },
        "conv": {
            "dt": 0.5,
            "inits": CONV_INITS,
            "links": [
                {
                    "bw": bw,
                    "delay": d,
                    "inside": TRAIN_RANGE["bw"][0] <= bw <= TRAIN_RANGE["bw"][1]
                    and TRAIN_RANGE["delay"][0] <= d <= TRAIN_RANGE["delay"][1],
                }
                for bw, d in CONV_LINKS
            ],
            "runs": [{a: [None] * len(CONV_INITS) for a in names} for _ in CONV_LINKS],
        },
        "loss": {"levels": LOSS_LEVELS, "seeds": len(SEEDS), "util": {a: [None] * len(LOSS_LEVELS) for a in names}},
        "lte": None,
    }
    lte: dict[str, Any] = {"name": "Verizon LTE (driving), rescaled to a 300 pkt/s mean", "dt": 0.5, "runs": {}}
    loss_acc: dict[tuple, list[float]] = {}
    lte_acc: dict[str, list[float]] = {}
    for kind, key, r in results:
        if kind == "single":
            data["single"]["runs"][key] = r
        elif kind == "phase":
            data["phase"]["runs"][key[0]][key[1]] = {k: r[k] for k in ("x", "y", "end", "jain")}
        elif kind == "conv":
            li, a, ii = key
            data["conv"]["runs"][li][a][ii] = {"thr": r["thr"], "util": r["util"], "loss": r["loss"][0]}
        elif kind == "loss":
            loss_acc.setdefault(key[:2], []).append(r["util"])
        elif kind == "lte":
            a, seed = key
            lte_acc.setdefault(a, []).append(r["util"])
            if seed == SEEDS[0]:  # replay one run; report the seed average
                lte["bw"] = r.pop("bw")
                lte["runs"][a] = {"thr": r["thr"], "rtt": r["rtt"][0]}
    for (a, li), v in loss_acc.items():
        data["loss"]["util"][a][li] = round(float(np.mean(v)), 4)
    for a, v in lte_acc.items():
        lte["runs"][a]["util"] = round(float(np.mean(v)), 4)
        lte["runs"][a]["util_range"] = [round(min(v), 4), round(max(v), 4)]
    if lte["runs"]:
        data["lte"] = lte
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        f.write("window.DEMO=" + json.dumps(data, separators=(",", ":")) + ";\n")
    return out
