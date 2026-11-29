"""Astraea (Liao et al., EuroSys 2024): learned congestion control with fairness in the reward.

Follows the paper (arXiv 2403.01798, section 4 and Table 4):

* Control every monitoring time period (MTP) of 30 ms.
* Local state per flow, stacked over the last w = 5 MTPs (8 features each):
  throughput / max throughput, max throughput, latency / min latency, min latency,
  cwnd / (max throughput x min latency), loss / max throughput,
  inflight / cwnd, pacing rate / max throughput.
* Action a in (-1, 1): cwnd *= (1 + 0.025 a) if a >= 0 else cwnd /= (1 - 0.025 a);
  pacing rate = cwnd / sRTT.
* Actor: MLP 256-128-64, shared by all flows. The centralized critic (training only,
  ``ccsim.astraea_train``) also sees a global state.

Scaling to this simulator: throughput is in packets/s and divided by 1000, latency in
seconds. Hidden layers use ReLU and the output tanh (the paper does not state them).
"""

from __future__ import annotations

import json
from collections import deque
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..network import EV_MI, PacedFlow, Packet

HISTORY = 5
N_FEATURES = 8
MTP = 0.030  # s
ALPHA = 0.025
MIN_CWND, MAX_CWND = 2.0, 1e4
MAX_RATE = 20000.0  # pkt/s, as for Aurora
THR_SCALE = 1000.0  # pkt/s -> state units

Policy = Callable[[np.ndarray], float]


class Astraea(PacedFlow):
    name = "astraea"

    def __init__(
        self,
        policy: Optional[Policy] = None,
        init_cwnd: float = 10.0,
        max_rate: float = MAX_RATE,
        max_cwnd: float = MAX_CWND,
        **kw: Any,
    ) -> None:
        super().__init__(init_rate=100.0, **kw)
        self.policy = policy
        self.max_rate = max_rate
        self.max_cwnd = max_cwnd
        self.cwnd = float(init_cwnd)
        self.max_thr = 0.0
        self.min_lat: Optional[float] = None
        self.hist: deque[list[float]] = deque([[0.0] * N_FEATURES] * HISTORY, maxlen=HISTORY)
        self.thr_hist: deque[float] = deque(maxlen=HISTORY)
        self.last: dict[str, float] = {"thr": 0.0, "lat": 0.0, "loss": 0.0, "loss_frac": 0.0}
        self._reset_mtp(0.0)

    # ---- measurement ---------------------------------------------------------------
    def _reset_mtp(self, now: float) -> None:
        self.mtp_start = now
        self.mtp_acked0 = self.acked
        self.mtp_lost0 = self.lost
        self.mtp_rtts: list[float] = []

    def on_ack(self, pkt: Packet, rtt: float, now: float) -> None:
        self._update_rtt(rtt)
        self.mtp_rtts.append(rtt)
        self._pace()

    def _pace(self) -> None:
        rtt = self.srtt or (2.0 * self.net.link.delay + self.extra_delay if self.net else 0.1)
        self.rate = min(max(self.cwnd / rtt, 1.0), self.max_rate)

    def finish_mtp(self, now: float) -> dict[str, float]:
        """Close the current MTP, append its features to the history, start the next."""
        dur = max(now - self.mtp_start, 1e-6)
        thr = (self.acked - self.mtp_acked0) / dur
        loss = (self.lost - self.mtp_lost0) / dur
        lat = float(np.mean(self.mtp_rtts)) if self.mtp_rtts else (self.last["lat"] or (self.srtt or 0.0))
        self.max_thr = max(self.max_thr, thr)
        if self.mtp_rtts:
            m = min(self.mtp_rtts)
            self.min_lat = m if self.min_lat is None else min(self.min_lat, m)
        mt = max(self.max_thr, 1e-6)
        ml = self.min_lat or lat or 1e-3
        feats = [
            thr / mt,
            self.max_thr / THR_SCALE,
            (lat / ml) if lat else 1.0,
            ml,
            self.cwnd / max(mt * ml, 1.0),
            loss / mt,
            self.inflight / max(self.cwnd, 1.0),
            self.rate / mt,
        ]
        self.hist.append([float(min(max(x, -10.0), 10.0)) for x in feats])
        self.thr_hist.append(thr)
        n_ack, n_lost = self.acked - self.mtp_acked0, self.lost - self.mtp_lost0
        frac = n_lost / (n_ack + n_lost) if n_ack + n_lost else 0.0
        self.last = {"thr": thr, "lat": lat, "loss": loss, "loss_frac": frac}
        self._reset_mtp(now)
        return self.last

    def obs(self) -> np.ndarray:
        return np.asarray(self.hist, dtype=np.float32).reshape(-1)

    def apply_action(self, a: float) -> None:
        a = float(np.clip(a, -1.0, 1.0)) * ALPHA
        c = self.cwnd * (1.0 + a) if a >= 0 else self.cwnd / (1.0 - a)
        self.cwnd = min(max(c, MIN_CWND), self.max_cwnd)
        self._pace()

    # ---- autonomous mode (evaluation) -----------------------------------------------
    def on_start(self, now: float) -> None:
        self._pace()
        super().on_start(now)
        self._reset_mtp(now)
        if self.policy is not None:
            self.net.schedule(now + MTP, EV_MI, self, None)

    def on_mi(self, now: float) -> None:
        self.finish_mtp(now)
        self.apply_action(self.policy(self.obs()))
        self.net.schedule(now + MTP, EV_MI, self, None)

    def current_cwnd(self) -> float:
        return self.cwnd


class ReluTanhPolicy:
    """Actor in plain numpy: ReLU hidden layers, tanh output. Stored as JSON."""

    def __init__(self, layers: Sequence[tuple[Any, Any]]) -> None:
        self.layers = [(np.asarray(w, dtype=np.float64), np.asarray(b, dtype=np.float64)) for w, b in layers]

    def __call__(self, obs: np.ndarray) -> float:
        x = np.asarray(obs, dtype=np.float64)
        for w, b in self.layers[:-1]:
            x = np.maximum(w @ x + b, 0.0)
        w, b = self.layers[-1]
        return float(np.tanh(w @ x + b)[0])

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"kind": "relu-tanh", "layers": [[w.tolist(), b.tolist()] for w, b in self.layers]}, f)

    @classmethod
    def load(cls, path: str) -> "ReluTanhPolicy":
        with open(path) as f:
            d = json.load(f)
        return cls(d["layers"])
