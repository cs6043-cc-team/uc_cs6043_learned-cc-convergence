"""Experiments E1-E5 (see README, section 5).

Each experiment is a list of jobs ``(meta, run_kwargs)``. ``quick=True`` shrinks
every sweep so the whole suite finishes in about a minute (used by CI).
Results are written to ``results/<exp>.json``.
"""

from __future__ import annotations

import glob
import json
import os
from multiprocessing import Pool
from typing import Any, Callable

from .env import TRAIN_RANGE
from .scenarios import run
from .traces import load_mahimahi

Job = tuple[dict[str, Any], dict[str, Any]]
CLASSIC = ["reno", "cubic", "vegas", "bbr3"]
TRACES = ["Verizon-LTE-driving", "ATT-LTE-driving", "TMobile-LTE-driving"]


def controllers(models_dir: str = "models", extra: tuple[str, ...] = ()) -> list[tuple[str, dict[str, Any]]]:
    """[(label, flow spec)] for every controller under test. Aurora policies are
    picked up from ``models/aurora_s*_policy.json``, Astraea policies from
    ``models/astraea_s*_policy.json``."""
    out = [(c, {"cc": c}) for c in CLASSIC + list(extra)]
    for p in sorted(glob.glob(os.path.join(models_dir, "aurora_s*_policy.json"))):
        label = os.path.basename(p).replace("_policy.json", "")
        out.append((label, {"cc": "aurora", "policy": p, "label": label}))
    for p in sorted(glob.glob(os.path.join(models_dir, "astraea_s*_policy.json"))):
        label = os.path.basename(p).replace("_policy.json", "")
        out.append((label, {"cc": "astraea", "policy": p, "label": label}))
    return out


def _seeds(quick: bool, n: int = 3) -> range:
    return range(1 if quick else n)


# --------------------------------------------------------------------- E1
def e1_jobs(ccs: list, quick: bool = False, traces_dir: str = "traces") -> list[Job]:
    """J1 Find: does the final operating point depend on the starting point?"""
    jobs = []
    links = [(50, 0.05), (300, 0.05), (300, 0.25), (2000, 0.05)]
    inits = [0.1, 0.5, 1.0, 2.0] if quick else [0.1, 0.25, 0.5, 1.0, 1.5, 2.0]
    for bw, d in links[:2] if quick else links:
        for lab, spec in ccs:
            for f in inits:
                for s in _seeds(quick):
                    jobs.append(
                        (
                            {"bw": bw, "delay": d, "x": f, "cc": lab, "seed": s},
                            dict(
                                bw=bw,
                                delay=d,
                                queue=max(2, round(bw * 2 * d)),
                                flows=[dict(spec, init=f)],
                                duration=20 if quick else max(80, 300 * d),
                                seed=s,
                            ),
                        )
                    )
    return jobs


# --------------------------------------------------------------------- E2
def e2_jobs(ccs: list, quick: bool = False, traces_dir: str = "traces") -> list[Job]:
    """J2 Stay: link rate and delay sweeps, and real LTE capacity traces."""
    jobs = []
    bws = [50, 300, 2000] if quick else [25, 50, 100, 200, 300, 500, 1000, 2000, 4000]
    delays = [0.01, 0.1] if quick else [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
    dur = 20 if quick else 60
    for bw in bws:
        for lab, spec in ccs:
            for s in _seeds(quick):
                jobs.append(
                    (
                        {"sweep": "bw", "x": bw, "cc": lab, "seed": s},
                        dict(bw=bw, delay=0.05, queue=max(2, round(bw * 0.1)), flows=[spec], duration=dur, seed=s),
                    )
                )
    for d in delays:
        for lab, spec in ccs:
            for s in _seeds(quick):
                jobs.append(
                    (
                        {"sweep": "delay", "x": d, "cc": lab, "seed": s},
                        dict(
                            bw=300,
                            delay=d,
                            queue=max(2, round(300 * 2 * d)),
                            flows=[spec],
                            duration=max(dur, 300 * d),
                            seed=s,
                        ),
                    )
                )
    for name in TRACES[:1] if quick else TRACES:
        path = os.path.join(traces_dir, name + ".down")
        if not os.path.exists(path):
            print(f"  [e2] skipping trace {name}: {path} not found (run scripts/get_traces.sh)")
            continue
        for scaled in (False, True):
            tr = load_mahimahi(path, seconds=30 if quick else 150, scale_to_mean=300 if scaled else None)
            mean = sum(tr[1]) / len(tr[1])
            for lab, spec in ccs:
                for s in _seeds(quick):
                    jobs.append(
                        (
                            {
                                "sweep": "trace",
                                "x": name + (" (scaled)" if scaled else ""),
                                "cc": lab,
                                "seed": s,
                                "trace_mean": mean,
                            },
                            dict(
                                bw=0,
                                delay=0.05,
                                queue=max(2, round(mean * 0.2)),
                                trace=tr,
                                flows=[spec],
                                duration=30 if quick else 150,
                                seed=s,
                                warmup=10,
                            ),
                        )
                    )
    return jobs


# --------------------------------------------------------------------- E3
def e3_jobs(ccs: list, quick: bool = False, traces_dir: str = "traces") -> list[Job]:
    """J2 Stay: random (non-congestion) loss."""
    jobs = []
    losses = [0, 0.01, 0.05] if quick else [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
    # BBRv1 behaviour (no loss bound) is added here to show what BBRv3's loss response costs
    for p in losses:
        for lab, spec in ccs + [("bbr1", {"cc": "bbr1"})]:
            for s in _seeds(quick):
                jobs.append(
                    (
                        {"x": p, "cc": lab, "seed": s},
                        dict(bw=300, delay=0.05, queue=30, loss=p, flows=[spec], duration=20 if quick else 90, seed=s),
                    )
                )
    return jobs


# --------------------------------------------------------------------- E4
def e4_jobs(ccs: list, quick: bool = False, traces_dir: str = "traces") -> list[Job]:
    """J3 Share: n flows of the same algorithm, RTT fairness, friendliness to CUBIC."""
    jobs = []
    bw, d = 300, 0.05
    bdp = bw * 2 * d
    gap = 10.0 if quick else 30.0
    dur = 60 if quick else 300
    seeds = range(1) if quick else range(5)
    for lab, spec in ccs:
        for n in (2,) if quick else (2, 4):
            for s in seeds:
                fl = [dict(spec, start=i * gap) for i in range(n)]
                jobs.append(
                    (
                        {"test": "same", "n": n, "cc": lab, "seed": s},
                        dict(
                            bw=bw,
                            delay=d,
                            queue=2 * bdp,
                            flows=fl,
                            duration=dur,
                            seed=s,
                            warmup=(n - 1) * gap + 0.4 * dur,
                        ),
                    )
                )
        for mult in (4,) if quick else (2, 4):  # simultaneous start removes the start-order confound
            for s in seeds:
                fl = [dict(spec), dict(spec, extra_delay=(mult - 1) * 2 * d)]
                jobs.append(
                    (
                        {"test": "rtt", "x": mult, "cc": lab, "seed": s},
                        dict(bw=bw, delay=d, queue=2 * bdp, flows=fl, duration=dur, seed=s, warmup=0.5 * dur),
                    )
                )
        if lab == "cubic":
            continue
        for q in (1,) if quick else (0.5, 1, 2, 5):
            for s in seeds:
                for order in ("first", "second"):
                    fl = (
                        [spec, {"cc": "cubic", "start": gap}]
                        if order == "first"
                        else [{"cc": "cubic"}, dict(spec, start=gap)]
                    )
                    jobs.append(
                        (
                            {"test": "vs_cubic", "x": q, "cc": lab, "seed": s, "order": order},
                            dict(
                                bw=bw,
                                delay=d,
                                queue=max(2, round(q * bdp)),
                                flows=fl,
                                duration=dur,
                                seed=s,
                                warmup=gap + 0.4 * dur,
                            ),
                        )
                    )
    return jobs


# --------------------------------------------------------------------- E5
def e5_jobs(ccs: list, quick: bool = False, traces_dir: str = "traces") -> list[Job]:
    """J1 + J3: Chiu-Jain phase plane from unequal starting points."""
    jobs = []
    bw, d = 300, 0.05
    starts = [(0.8, 0.2), (0.3, 0.1)] if quick else [(0.8, 0.2), (0.6, 0.4), (0.5, 0.5), (0.3, 0.1), (0.9, 0.6)]
    for lab, spec in ccs:
        for a, b in starts:
            jobs.append(
                (
                    {"cc": lab, "start": [a, b]},
                    dict(
                        bw=bw,
                        delay=d,
                        queue=60,
                        flows=[dict(spec, init=a), dict(spec, init=b)],
                        duration=60 if quick else 200,
                        seed=0,
                        log_dt=0.5,
                        keep_log=True,
                    ),
                )
            )
    return jobs


EXPERIMENTS: dict[str, Callable[..., list[Job]]] = {
    "e1": e1_jobs,
    "e2": e2_jobs,
    "e3": e3_jobs,
    "e4": e4_jobs,
    "e5": e5_jobs,
}


def _job(args: Job) -> dict[str, Any]:
    meta, kw = args
    r = run(**kw)
    if "log" in r:
        lg = r["log"]  # keep only what the phase-plane figure needs
        r["log"] = {"t": lg["t"], "thr": [f["thr"] for f in lg["flows"]]}
    return dict(meta, **r)


def run_experiments(
    which: list[str],
    procs: int = 2,
    quick: bool = False,
    models_dir: str = "models",
    traces_dir: str = "traces",
    results_dir: str = "results",
) -> None:
    os.makedirs(results_dir, exist_ok=True)
    ccs = controllers(models_dir)
    if not any(spec["cc"] == "aurora" for _, spec in ccs):
        print(f"  note: no Aurora policies in {models_dir}/ - running classic algorithms only")
    for e in which:
        jobs = EXPERIMENTS[e](ccs, quick=quick, traces_dir=traces_dir)
        print(f"{e}: {len(jobs)} runs", flush=True)
        if procs > 1:
            with Pool(procs) as pool:
                res = pool.map(_job, jobs, chunksize=1)
        else:
            res = [_job(j) for j in jobs]
        with open(os.path.join(results_dir, f"{e}.json"), "w") as f:
            json.dump(
                {"train_range": TRAIN_RANGE, "quick": quick, "controllers": [lab for lab, _ in ccs], "runs": res}, f
            )
        print(f"{e}: done", flush=True)
