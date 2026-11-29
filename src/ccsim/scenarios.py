"""Build and run one simulation from a plain-dict description.

A flow spec is a dict::

    {"cc": "reno" | "cubic" | "vegas" | "bbr" | "bbr1" | "bbr3" | "aurora" | "astraea",
     "start": 0.0,          # start time, s
     "extra_delay": 0.0,    # extra RTT for this flow only, s
     "init": 1.0,           # optional: initial rate as a fraction of link rate
     "policy": "path.json"} # aurora and astraea only
"""

from __future__ import annotations

import random
from typing import Any, Optional, Sequence

from .metrics import summarize
from .network import Flow, Link, Network
from .senders.astraea import Astraea, ReluTanhPolicy
from .senders.aurora import Aurora, MLPPolicy
from .senders.bbr3 import BBRv3
from .senders.classic import BBR, Cubic, Reno, Vegas

WINDOW_CC = {"reno": Reno, "cubic": Cubic, "vegas": Vegas}
_policy_cache: dict[str, Any] = {}


def make_flow(spec: dict[str, Any], link_bw: float, base_rtt: float, rng: random.Random) -> Flow:
    kw = {"start_time": spec.get("start", 0.0), "extra_delay": spec.get("extra_delay", 0.0)}
    cc = spec["cc"]
    init = spec.get("init")  # fraction of the link rate
    if cc in WINDOW_CC:
        if init is not None:
            kw["init_cwnd"] = max(init * link_bw * (base_rtt + kw["extra_delay"]), 2.0)
        return WINDOW_CC[cc](**kw)
    if cc in ("bbr", "bbr1"):
        f = BBR(
            loss_thresh=None if cc == "bbr1" else 0.02, init_rate=init * link_bw if init is not None else 100.0, **kw
        )
        f.name = cc
        return f
    if cc == "bbr3":
        return BBRv3(init_rate=init * link_bw if init is not None else 100.0, **kw)
    if cc == "astraea":
        path = spec["policy"]
        if path not in _policy_cache:
            _policy_cache[path] = ReluTanhPolicy.load(path)
        if init is not None:
            kw["init_cwnd"] = max(init * link_bw * (base_rtt + kw["extra_delay"]), 2.0)
        f = Astraea(policy=_policy_cache[path], **kw)
        f.name = spec.get("label", "astraea")
        return f
    if cc == "aurora":
        path = spec["policy"]
        if path not in _policy_cache:
            _policy_cache[path] = MLPPolicy.load(path)
        # same start-rate distribution as in training unless given
        frac = init if init is not None else rng.uniform(0.3, 1.5)
        f = Aurora(policy=_policy_cache[path], init_rate=frac * link_bw, **kw)
        f.name = spec.get("label", "aurora")
        return f
    raise ValueError(f"unknown congestion control: {cc}")


def run(
    bw: float,
    delay: float,
    queue: float,
    flows: Sequence[dict[str, Any]],
    duration: float,
    loss: float = 0.0,
    trace: Optional[tuple[float, Sequence[float]]] = None,
    seed: int = 0,
    log_dt: float = 0.1,
    warmup: Optional[float] = None,
    keep_log: bool = False,
) -> dict[str, Any]:
    """Run one scenario and return summary metrics (and optionally the full log)."""
    rng = random.Random(seed)
    link = Link(bw, delay, queue, loss, trace=trace, rng=random.Random(seed + 1))
    fl = [make_flow(s, link.mean_bw(), 2 * delay, rng) for s in flows]
    net = Network(link, fl, log_dt=log_dt)
    net.run_until(duration)
    if warmup is None:
        warmup = max(s.get("start", 0.0) for s in flows) + 0.3 * duration
    out = summarize(net, warmup)
    out["base_rtt"] = 2 * delay
    out["drops_queue"], out["drops_random"] = link.drops_queue, link.drops_random
    if keep_log:
        out["log"] = net.log
    return out
