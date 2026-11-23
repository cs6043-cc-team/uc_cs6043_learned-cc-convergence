"""Gymnasium training environment for Aurora.

Mirrors ``SimulatedNetworkEnv`` from the released Aurora code: one sender on
one randomly drawn link per episode, 400 monitor intervals per episode, and

    reward = 0.001 * (10 * throughput[pkt/s] - 1000 * latency[s] - 2000 * loss)

Default training ranges are Aurora's:
    bandwidth 100-500 pkt/s, one-way delay 50-500 ms,
    queue 1 + exp(U(0, 8)) packets (2 to ~3000), random loss 0-5 %.
"""

from __future__ import annotations

import random
from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .network import Link, Network
from .senders.aurora import HISTORY, Aurora

TRAIN_RANGE: dict[str, tuple[float, float]] = {
    "bw": (100.0, 500.0),
    "delay": (0.05, 0.5),
    "log_queue": (0.0, 8.0),
    "loss": (0.0, 0.05),
}
MAX_STEPS = 400


class AuroraEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, ranges: Optional[dict[str, tuple[float, float]]] = None, seed: Optional[int] = None) -> None:
        self.ranges = dict(TRAIN_RANGE, **(ranges or {}))
        self.rng = random.Random(seed)
        lo = np.tile(np.array([-1.0, 1.0, 0.0], dtype=np.float32), HISTORY)
        hi = np.tile(np.array([10.0, 1e4, 1e3], dtype=np.float32), HISTORY)
        self.observation_space = spaces.Box(lo, hi, dtype=np.float32)
        self.action_space = spaces.Box(-1e6, 1e6, shape=(1,), dtype=np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = random.Random(seed)
        r, u = self.ranges, self.rng.uniform
        bw, delay, loss = u(*r["bw"]), u(*r["delay"]), u(*r["loss"])
        queue = 1 + int(np.exp(u(*r["log_queue"])))
        self.params = {"bw": bw, "delay": delay, "queue": queue, "loss": loss}
        link = Link(bw, delay, queue, loss, rng=random.Random(self.rng.random()))
        self.sender = Aurora(policy=None, init_rate=u(0.3, 1.5) * bw)
        self.net = Network(link, [self.sender])
        self.run_dur = 3.0 * delay
        self.net.run_until(2 * self.run_dur)  # warm-up, as in the original
        self.sender._reset_mi(self.net.now)
        self.steps = 0
        return self.sender.obs(), {}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict]:
        self.sender.apply_action(float(np.asarray(action).reshape(-1)[0]))
        self.net.run_until(self.net.now + self.run_dur)
        mi = self.sender.finish_mi(self.net.now)
        reward = 0.001 * (10.0 * mi["thr"] - 1e3 * mi["lat"] - 2e3 * mi["loss"])
        if mi["lat"] > 0.0:
            self.run_dur = 0.5 * mi["lat"]
        self.steps += 1
        return self.sender.obs(), reward, False, self.steps >= MAX_STEPS, dict(mi)
