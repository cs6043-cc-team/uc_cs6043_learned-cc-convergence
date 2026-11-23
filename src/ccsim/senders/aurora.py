"""Aurora (Jay et al., ICML 2019): a rate-based sender driven by a learned policy.

Time is divided into monitor intervals (MIs). At the end of each MI the sender
summarises what it saw in three scale-free statistics, and the policy maps the
last ``HISTORY`` MIs to a rate change. Definitions follow the released Aurora
code (PCC-RL, src/common/sender_obs.py):

    latency inflation = (mean RTT of 2nd half - mean RTT of 1st half) / MI length
    latency ratio     = mean RTT in the MI / smallest MI-mean RTT seen so far
    send ratio        = send rate / receive rate

    action a  ->  rate *= (1 + 0.025 a)   if a >= 0
                  rate /= (1 - 0.025 a)   otherwise

Deviation from the original: the rate is clamped to [10, 20000] pkt/s instead
of [40, 1000], so that links outside the training range can be tested.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..network import EV_MI, PacedFlow, Packet

HISTORY = 10
N_FEATURES = 3
DELTA_SCALE = 0.025
MIN_RATE, MAX_RATE = 10.0, 20000.0
BLANK = (0.0, 1.0, 1.0)  # features of an empty MI

Policy = Callable[[np.ndarray], float]


class Aurora(PacedFlow):
    name = "aurora"

    def __init__(self, policy: Optional[Policy] = None, init_rate: float = 100.0, **kw: Any) -> None:
        super().__init__(init_rate=init_rate, **kw)
        self.policy = policy
        self.history: list[tuple[float, float, float]] = [BLANK] * HISTORY
        self.conn_min_lat: Optional[float] = None
        self.mi_dur: Optional[float] = None
        self.last_mi: Optional[dict[str, float]] = None
        self._reset_mi(0.0)

    # -- monitor-interval bookkeeping --------------------------------------
    def _reset_mi(self, now: float) -> None:
        self.mi_start = now
        self.mi_sent0 = self.sent
        self.mi_acked0 = self.acked
        self.mi_lost0 = self.lost
        self.mi_rtts: list[float] = []

    def on_ack(self, pkt: Packet, rtt: float, now: float) -> None:
        self._update_rtt(rtt)
        self.mi_rtts.append(rtt)

    def finish_mi(self, now: float) -> dict[str, float]:
        """Close the current MI; return its statistics and update the history."""
        dur = now - self.mi_start
        sent = self.sent - self.mi_sent0
        acked = self.acked - self.mi_acked0
        lost = self.lost - self.mi_lost0
        rtts = self.mi_rtts
        avg_lat = float(np.mean(rtts)) if rtts else 0.0
        half = len(rtts) // 2
        lat_inc = float(np.mean(rtts[half:]) - np.mean(rtts[:half])) if half >= 1 else 0.0
        thr = max(acked - 1, 0) / dur if dur > 0 else 0.0  # pkt/s, as in the original
        send_rate = sent / dur if dur > 0 else 0.0
        if avg_lat > 0.0 and (self.conn_min_lat is None or avg_lat < self.conn_min_lat):
            self.conn_min_lat = avg_lat
        infl = lat_inc / dur if dur > 0 else 0.0
        lat_ratio = avg_lat / self.conn_min_lat if self.conn_min_lat else 1.0
        if lat_ratio == 0.0:
            lat_ratio = 1.0
        send_ratio = send_rate / thr if (thr > 0 and send_rate < 1000 * thr) else 1.0
        self.history = self.history[1:] + [(infl, lat_ratio, send_ratio)]
        self.last_mi = {
            "thr": thr,
            "lat": avg_lat,
            "dur": dur,
            "loss": lost / (lost + acked) if lost + acked > 0 else 0.0,
        }
        self._reset_mi(now)
        return self.last_mi

    def obs(self) -> np.ndarray:
        return np.asarray(self.history, dtype=np.float32).reshape(-1)

    def apply_action(self, a: float) -> None:
        d = float(a) * DELTA_SCALE
        r = self.rate * (1.0 + d) if d >= 0 else self.rate / (1.0 - d)
        self.rate = min(max(r, MIN_RATE), MAX_RATE)

    # -- autonomous mode (evaluation): the network drives the MI clock -------
    def on_start(self, now: float) -> None:
        super().on_start(now)
        self._reset_mi(now)
        if self.policy is not None:
            self.mi_dur = 3.0 * (self.net.link.delay + self.extra_delay / 2.0)
            self.net.schedule(now + 2 * self.mi_dur, EV_MI, self, "warmup")

    def on_mi(self, now: float) -> None:
        if self.mi_start <= self.start_time:  # end of warm-up: start the first real MI
            self._reset_mi(now)
        else:
            mi = self.finish_mi(now)
            self.apply_action(self.policy(self.obs()))
            if mi["lat"] > 0:
                self.mi_dur = 0.5 * mi["lat"]
        self.net.schedule(now + self.mi_dur, EV_MI, self, None)


class MLPPolicy:
    """Deterministic tanh-MLP policy in plain numpy, stored as JSON.

    Inference needs no deep-learning framework, so trained policies run
    anywhere numpy runs.
    """

    def __init__(self, layers: Sequence[tuple[Any, Any]]) -> None:
        self.layers = [(np.asarray(w, dtype=np.float64), np.asarray(b, dtype=np.float64)) for w, b in layers]

    def __call__(self, obs: np.ndarray) -> float:
        x = np.asarray(obs, dtype=np.float64)
        for w, b in self.layers[:-1]:
            x = np.tanh(w @ x + b)
        w, b = self.layers[-1]
        return float((w @ x + b)[0])

    @classmethod
    def from_sb3(cls, model: Any) -> "MLPPolicy":
        import torch

        layers = []
        for m in model.policy.mlp_extractor.policy_net:
            if isinstance(m, torch.nn.Linear):
                layers.append((m.weight.detach().numpy(), m.bias.detach().numpy()))
        a = model.policy.action_net
        layers.append((a.weight.detach().numpy(), a.bias.detach().numpy()))
        return cls(layers)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump([[w.tolist(), b.tolist()] for w, b in self.layers], f)

    @classmethod
    def load(cls, path: str) -> "MLPPolicy":
        with open(path) as f:
            return cls(json.load(f))
