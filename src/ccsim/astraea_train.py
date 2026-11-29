"""Train Astraea: multi-agent DDPG with a shared actor and a centralized critic.

Paper settings (Liao et al., EuroSys 2024, Table 4): MTP 30 ms, history w = 5,
action coefficient 0.025, actor and critic MLP 256-128-64, learning rate 1e-3,
gamma 0.98, batch 192, 20 updates every 5 s of experience, reward coefficients
c0..c4 = 0.1, 0.02, 1, 0.02, 0.01, total reward bounded to (-0.1, 0.1).

Training environment (paper: 40-160 Mbps, base RTT 10-140 ms, buffer 0.1-16 BDP,
2-5 flows with random start times and heterogeneous RTTs), with bandwidth scaled to
this simulator: 100-500 pkt/s, the same range Aurora is trained on.

Choices the paper does not state, made here and reported in the README:
the loss term is each flow's loss fraction (lost / (lost + delivered)) and the total reward
is scaled into (-0.1, 0.1) with 0.1 * tanh(r / 0.1) (hard clipping removed the learning
signal whenever loss was high);
beta = 0.1 in the latency term, which is measured as RTT / base RTT;
replay buffer 300k transitions; soft target update tau = 0.005;
Gaussian exploration noise 0.2 decaying linearly to 0.05; episodes of 30 s;
flow arrivals with exponential gaps (mean 3 s); during training the pacing rate is
capped at 5x the link rate and cwnd at 2 x (BDP at the largest RTT + buffer), so that an
untrained policy cannot flood the simulator or drift so far that recovery takes longer
than the discount horizon; a small penalty (1e-3) on the actor's pre-tanh output keeps
it from saturating at +-1 (a standard DDPG safeguard).

    ccsim train --algo astraea --seed 0 --episodes 1500
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from typing import Any, Optional

import numpy as np

from .network import Link, Network
from .senders.astraea import HISTORY, MTP, N_FEATURES, Astraea, ReluTanhPolicy

TRAIN_RANGE = {"bw": (100.0, 500.0), "base_rtt": (0.010, 0.140), "buffer_bdp": (0.1, 16.0), "flows": (2, 5)}
C = (0.1, 0.02, 1.0, 0.02, 0.01)  # c0..c4
BETA = 0.1
EPISODE = 30.0  # s
UPDATE_EVERY = 5.0  # s of experience
UPDATE_STEPS = 20
GAMMA = 0.98
BATCH = 192
LR = 1e-3
TAU = 0.005
BUFFER = 300_000
PRE_PENALTY = 1e-3
LOCAL_DIM = HISTORY * N_FEATURES
GLOBAL_DIM = 13


class AstraeaEnv:
    """2-5 Astraea flows on one bottleneck; one step = one MTP for every active flow."""

    def __init__(self, seed: int = 0, ranges: Optional[dict[str, Any]] = None) -> None:
        self.rng = random.Random(seed)
        self.r = dict(TRAIN_RANGE, **(ranges or {}))

    def reset(self) -> None:
        u = self.rng.uniform
        self.bw = u(*self.r["bw"])
        base_rtt = u(*self.r["base_rtt"])
        self.d0 = base_rtt / 2.0
        self.bdp = self.bw * base_rtt
        f = math.exp(u(math.log(self.r["buffer_bdp"][0]), math.log(self.r["buffer_bdp"][1])))
        self.buffer = max(2, round(f * self.bdp))
        n = self.rng.randint(*self.r["flows"])
        starts = [0.0]
        for _ in range(n - 1):
            starts.append(min(starts[-1] + self.rng.expovariate(1 / 3.0), EPISODE / 2))
        hi = self.r["base_rtt"][1]
        self.flows = [
            Astraea(
                start_time=s,
                max_rate=5.0 * self.bw,
                max_cwnd=2.0 * (self.bw * hi + self.buffer),
                extra_delay=u(0.0, max(hi - base_rtt, 0.0)) if i else 0.0,
            )
            for i, s in enumerate(starts)
        ]
        self.net = Network(Link(self.bw, self.d0, self.buffer, 0.0, rng=random.Random(self.rng.random())), self.flows)
        self.t = 0.0
        self.base = {id(f): 2 * self.d0 + f.extra_delay for f in self.flows}

    def active(self) -> list[Astraea]:
        return [f for f in self.flows if f.start_time <= self.t]

    def global_state(self, act: list[Astraea]) -> np.ndarray:
        if not act:
            return np.zeros(GLOBAL_DIM, dtype=np.float32)
        thr = np.array([f.last["thr"] for f in act]) / self.bw
        cw = np.array([f.cwnd for f in act]) / max(self.bdp, 1.0)
        lat = np.mean([f.last["lat"] / self.base[id(f)] if f.last["lat"] else 1.0 for f in act])
        loss = np.mean([f.last["loss"] / max(f.last["thr"], 1.0) for f in act])
        g = [
            thr.sum(),
            thr.min(),
            thr.max(),
            thr.mean(),
            lat,
            cw.min(),
            cw.max(),
            cw.mean(),
            loss,
            len(act) / 5.0,
            self.d0 * 10,
            self.buffer / max(self.bdp, 1.0) / 16.0,
            self.bw / 1000.0,
        ]
        return np.clip(np.asarray(g, dtype=np.float32), -10, 10)

    def reward(self, act: list[Astraea]) -> float:
        if not act:
            return 0.0
        thr = np.array([f.last["thr"] for f in act])
        r_thr = thr.sum() / self.bw
        lat = np.mean([f.last["lat"] / self.base[id(f)] if f.last["lat"] else 1.0 for f in act])
        r_lat = max(0.0, lat - (1.0 + BETA))
        r_loss = float(np.mean([f.last["loss_frac"] for f in act]))
        avg = np.array([np.mean(f.thr_hist) if f.thr_hist else 0.0 for f in act])
        r_fair = float(np.sqrt(np.sum((avg - avg.mean()) ** 2) / (len(act) * max(avg.sum(), 1e-6) ** 2)))
        stab = []
        for f, m in zip(act, avg):
            h = np.array(f.thr_hist) if f.thr_hist else np.zeros(1)
            stab.append(np.sqrt(np.sum((h - m) ** 2) / (HISTORY * max(m, 1e-6) ** 2)))
        r_stab = float(np.mean(stab))
        r = C[0] * r_thr - C[1] * r_lat - C[2] * r_loss - C[3] * r_fair - C[4] * r_stab
        return float(0.1 * np.tanh(r / 0.1))  # scaled smoothly into (-0.1, 0.1)

    def step_to(self, t: float) -> None:
        self.net.run_until(t)
        self.t = t


def train(episodes: int, out: str, seed: int = 0) -> str:
    try:
        import torch
        from torch import nn
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Training needs the RL extras: pip install -e '.[rl]'") from e

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    def mlp(i: int, o: int, out_act: Optional[nn.Module]) -> nn.Sequential:
        layers: list[nn.Module] = [
            nn.Linear(i, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, o),
        ]
        if out_act is not None:
            layers.append(out_act)
        return nn.Sequential(*layers)

    actor, actor_t = mlp(LOCAL_DIM, 1, nn.Tanh()), mlp(LOCAL_DIM, 1, nn.Tanh())
    critic, critic_t = mlp(GLOBAL_DIM + LOCAL_DIM + 1, 1, None), mlp(GLOBAL_DIM + LOCAL_DIM + 1, 1, None)
    actor_t.load_state_dict(actor.state_dict())
    critic_t.load_state_dict(critic.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), lr=LR)
    opt_c = torch.optim.Adam(critic.parameters(), lr=LR)

    dim = GLOBAL_DIM + LOCAL_DIM
    buf_x = np.zeros((BUFFER, dim), np.float32)
    buf_a = np.zeros((BUFFER, 1), np.float32)
    buf_r = np.zeros((BUFFER, 1), np.float32)
    buf_x2 = np.zeros((BUFFER, dim), np.float32)
    buf_d = np.zeros((BUFFER, 1), np.float32)
    n_buf, ptr = 0, 0

    def update() -> None:
        idx = np_rng.integers(0, n_buf, BATCH)
        x, a, r, x2, d = (torch.from_numpy(b[idx]) for b in (buf_x, buf_a, buf_r, buf_x2, buf_d))
        with torch.no_grad():
            a2 = actor_t(x2[:, GLOBAL_DIM:])
            y = r + GAMMA * (1 - d) * critic_t(torch.cat([x2, a2], 1))
        lc = ((critic(torch.cat([x, a], 1)) - y) ** 2).mean()
        opt_c.zero_grad()
        lc.backward()
        opt_c.step()
        pre = actor[:-1](x[:, GLOBAL_DIM:])  # pre-tanh output
        la = -critic(torch.cat([x, torch.tanh(pre)], 1)).mean() + PRE_PENALTY * (pre**2).mean()
        opt_a.zero_grad()
        la.backward()
        opt_a.step()
        with torch.no_grad():
            for net, tgt in ((actor, actor_t), (critic, critic_t)):
                for p, q in zip(net.parameters(), tgt.parameters()):
                    q.mul_(1 - TAU).add_(TAU * p)

    env = AstraeaEnv(seed)
    curve: list[dict[str, Any]] = []
    t0 = time.time()
    total_updates = 0
    for ep in range(episodes):
        sigma = 0.2 - 0.15 * min(ep / max(episodes * 0.8, 1), 1.0)
        env.reset()
        prev: dict[int, tuple[np.ndarray, float]] = {}
        ep_r, steps, jains = 0.0, 0, []
        next_update = UPDATE_EVERY
        t = MTP
        while t <= EPISODE + 1e-9:
            env.step_to(t)
            act = env.active()
            for f in act:
                f.finish_mtp(t)
            g = env.global_state(act)
            r = env.reward(act)
            done = t + MTP > EPISODE + 1e-9
            obs = {id(f): f.obs() for f in act}
            for f in act:
                k = id(f)
                x2 = np.concatenate([g, obs[k]])
                if k in prev:
                    x, a = prev[k]
                    buf_x[ptr], buf_a[ptr], buf_r[ptr], buf_x2[ptr], buf_d[ptr] = x, a, r, x2, float(done)
                    ptr = (ptr + 1) % BUFFER
                    n_buf = min(n_buf + 1, BUFFER)
            if act:
                with torch.no_grad():
                    mu = actor(torch.from_numpy(np.stack([obs[id(f)] for f in act]))).numpy()[:, 0]
                for f, m in zip(act, mu):
                    a = float(np.clip(m + np_rng.normal(0, sigma), -1, 1))
                    f.apply_action(a)
                    prev[id(f)] = (np.concatenate([g, obs[id(f)]]), a)
                thr = np.array([f.last["thr"] for f in act])
                if len(act) > 1 and thr.sum() > 0:
                    jains.append(thr.sum() ** 2 / (len(act) * (thr**2).sum()))
            ep_r += r
            steps += 1
            if t >= next_update and n_buf >= BATCH:
                for _ in range(UPDATE_STEPS):
                    update()
                total_updates += UPDATE_STEPS
                next_update += UPDATE_EVERY
            t = round(t + MTP, 6)
        util = sum(f.acked for f in env.flows) / (env.bw * EPISODE)
        row = {
            "episode": ep,
            "reward": round(ep_r, 3),
            "util": round(util, 3),
            "jain": round(float(np.mean(jains)) if jains else 1.0, 3),
            "flows": len(env.flows),
            "sigma": round(sigma, 3),
            "updates": total_updates,
            "time": round(time.time() - t0, 1),
        }
        curve.append(row)
        if ep % 25 == 0 or ep == episodes - 1:
            print(json.dumps(row), flush=True)
            _save(actor, out, curve)
    _save(actor, out, curve)
    return out + "_policy.json"


def _save(actor: Any, out: str, curve: list[dict[str, Any]]) -> None:
    import torch

    layers = [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in actor if isinstance(m, torch.nn.Linear)]
    ReluTanhPolicy(layers).save(out + "_policy.json")
    torch.save(actor.state_dict(), out + "_actor.pt")
    with open(out + "_curve.json", "w") as f:
        json.dump(curve, f)
