"""Command-line interface.

ccsim validate                      # E0: textbook checks
ccsim train --seed 0                # train one Aurora policy
ccsim train --algo astraea --seed 0 # train one Astraea policy
ccsim run e1 e2 e3 e4 e5 [--quick]  # experiments
ccsim figures                       # plots + results/summary.json
ccsim demo --policy models/aurora_s0_policy.json
ccsim sim --cc cubic --bw 300 --delay 0.05 --duration 60   # one ad-hoc run
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="ccsim", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="E0: check classic senders against textbook behaviour")
    v.add_argument("--no-plots", action="store_true")

    t = sub.add_parser("train", help="train Aurora (PPO) or Astraea (multi-agent DDPG)")
    t.add_argument("--algo", choices=["aurora", "astraea"], default="aurora")
    t.add_argument("--steps", type=int, default=4_000_000, help="Aurora: environment steps")
    t.add_argument("--episodes", type=int, default=1500, help="Astraea: 30 s episodes")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default=None, help="default: models/<algo>_s<seed>")
    t.add_argument("--envs", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--ent", type=float, default=0.01)
    t.add_argument("--resume", default=None, help="continue from a saved .zip")

    r = sub.add_parser("run", help="run experiments")
    r.add_argument("experiments", nargs="*", default=["e1", "e2", "e3", "e4", "e5"])
    r.add_argument("--procs", type=int, default=2)
    r.add_argument("--quick", action="store_true", help="small sweeps, about one minute")
    r.add_argument("--models", default="models")
    r.add_argument("--traces", default="traces")
    r.add_argument("--results", default="results")

    f = sub.add_parser("figures", help="make figures and results/summary.json")
    f.add_argument("--results", default="results")
    f.add_argument("--out", default="figures")
    f.add_argument("--models", default="models")

    d = sub.add_parser("demo", help="export demo/data.js for the guided demo page")
    d.add_argument("--out", default="demo/data.js")
    d.add_argument("--models", default="models", help="Aurora policies: <models>/aurora_s*_policy.json")
    d.add_argument("--traces", default="traces")
    d.add_argument("--procs", type=int, default=2)
    d.add_argument("--policy", default=None, help=argparse.SUPPRESS)

    s = sub.add_parser("sim", help="one ad-hoc simulation, prints a JSON summary")
    s.add_argument("--cc", nargs="+", default=["cubic"], help="one or more of reno cubic vegas bbr bbr1 bbr3 aurora")
    s.add_argument("--policy", default="models/aurora_s0_policy.json")
    s.add_argument("--bw", type=float, default=300.0, help="pkt/s")
    s.add_argument("--delay", type=float, default=0.05, help="one-way, s")
    s.add_argument("--queue", type=float, default=None, help="packets (default: 1 BDP)")
    s.add_argument("--loss", type=float, default=0.0)
    s.add_argument("--duration", type=float, default=60.0)
    s.add_argument("--stagger", type=float, default=0.0, help="start flows this many seconds apart")
    s.add_argument("--seed", type=int, default=0)

    a = p.parse_args(argv)

    if a.cmd == "validate":
        from .validate import run_validation

        out = run_validation(plots=not a.no_plots)
        print(json.dumps(out["checks"], indent=1))
        return 0 if all(out["checks"].values()) else 1
    if a.cmd == "train" and a.algo == "astraea":
        from .astraea_train import train as train_astraea

        print(train_astraea(a.episodes, a.out or f"models/astraea_s{a.seed}", a.seed))
        return 0
    if a.cmd == "train":
        from .train import train

        print(train(a.steps, a.out or f"models/aurora_s{a.seed}", a.seed, a.envs, a.lr, a.ent, a.resume))
        return 0
    if a.cmd == "run":
        from .experiments import EXPERIMENTS, run_experiments

        bad = [e for e in a.experiments if e not in EXPERIMENTS]
        if bad:
            p.error(f"unknown experiment(s): {bad}; choose from {list(EXPERIMENTS)}")
        run_experiments(a.experiments, a.procs, a.quick, a.models, a.traces, a.results)
        return 0
    if a.cmd == "figures":
        from .figures import Figures

        Figures(a.results, a.out, a.models).all()
        print(f"figures written to {a.out}/")
        return 0
    if a.cmd == "demo":
        from .demo_export import export_demo

        print(export_demo(a.out, a.models, a.traces, a.procs, a.policy))
        return 0
    if a.cmd == "sim":
        from .scenarios import run

        flows = [
            {"cc": c, "start": i * a.stagger, **({"policy": a.policy} if c == "aurora" else {})}
            for i, c in enumerate(a.cc)
        ]
        q = a.queue if a.queue is not None else max(2, round(a.bw * 2 * a.delay))
        res = run(a.bw, a.delay, q, flows, a.duration, loss=a.loss, seed=a.seed)
        print(json.dumps(res, indent=1))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
