"""Train Aurora with PPO (Stable-Baselines3).

Hyper-parameters follow the released Aurora script (stable_solve.py, PPO1):
MLP 32-16 tanh, gamma 0.99, 8192 steps per update, minibatch 2048, 4 epochs,
step size 1e-3 (constant), entropy coefficient 0.01, clip 0.2.
The original trains for about 3.9 M steps.

Outputs, for ``--out models/aurora_s0``:
    models/aurora_s0.zip          full SB3 checkpoint (for resuming)
    models/aurora_s0_policy.json  numpy policy used by the simulator
    models/aurora_s0_curve.json   training curve
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Optional


def train(
    steps: int,
    out: str,
    seed: int = 0,
    envs: int = 8,
    lr: float = 1e-3,
    ent: float = 0.01,
    resume: Optional[str] = None,
) -> str:
    try:
        import numpy as np
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Training needs the RL extras: pip install -e '.[rl]'") from e

    from .env import AuroraEnv
    from .senders.aurora import MLPPolicy

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.set_num_threads(1)

    class Log(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.rows: list[dict[str, Any]] = []
            self.ep: list[float] = []
            self.t0 = time.time()

        def _on_step(self) -> bool:
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.ep.append(info["episode"]["r"])
            return True

        def _on_rollout_end(self) -> None:
            if self.ep:
                row = {
                    "steps": int(self.num_timesteps),
                    "ep_rew_mean": float(np.mean(self.ep[-50:])),
                    "wall_s": round(time.time() - self.t0),
                }
                self.rows.append(row)
                print(row, flush=True)
                with open(out + "_curve.json", "w") as f:
                    json.dump(self.rows, f)
                MLPPolicy.from_sb3(self.model).save(out + "_policy.json")

    env = DummyVecEnv([(lambda i=i: Monitor(AuroraEnv(seed=seed * 1000 + i))) for i in range(envs)])
    cb = Log()
    if resume:
        model = PPO.load(resume, env=env, device="cpu")
        prev = resume.replace(".zip", "") + "_curve.json"
        if os.path.exists(prev):
            with open(prev) as f:
                cb.rows = json.load(f)
    else:
        model = PPO(
            "MlpPolicy",
            env,
            seed=seed,
            gamma=0.99,
            gae_lambda=0.95,
            n_steps=max(8192 // envs, 64),
            batch_size=min(2048, max(8192 // envs, 64) * envs),
            n_epochs=4,
            learning_rate=lr,
            clip_range=0.2,
            ent_coef=ent,
            policy_kwargs={"net_arch": {"pi": [32, 16], "vf": [32, 16]}, "activation_fn": torch.nn.Tanh},
            device="cpu",
        )
    model.learn(total_timesteps=steps, callback=cb, reset_num_timesteps=not resume)
    model.save(out)
    MLPPolicy.from_sb3(model).save(out + "_policy.json")
    return out + "_policy.json"
