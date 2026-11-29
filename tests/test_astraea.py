import numpy as np
import pytest

from ccsim.astraea_train import GLOBAL_DIM, LOCAL_DIM, AstraeaEnv
from ccsim.scenarios import run
from ccsim.senders.astraea import ALPHA, Astraea, ReluTanhPolicy


def test_action_scales_cwnd_like_aurora():
    f = Astraea(init_cwnd=100.0)
    f.apply_action(1.0)
    assert f.cwnd == pytest.approx(100.0 * (1 + ALPHA))
    f.apply_action(-1.0)
    assert f.cwnd == pytest.approx(100.0)


def test_env_shapes_and_bounded_reward():
    env = AstraeaEnv(seed=3)
    env.reset()
    t = 0.03
    for _ in range(200):
        env.step_to(t)
        act = env.active()
        for f in act:
            f.finish_mtp(t)
            f.apply_action(0.5)
        assert env.global_state(act).shape == (GLOBAL_DIM,)
        assert all(f.obs().shape == (LOCAL_DIM,) for f in act)
        assert -0.1 <= env.reward(act) <= 0.1
        t += 0.03


def test_policy_round_trip_and_run(tmp_path):
    rng = np.random.default_rng(0)
    layers = [(rng.normal(size=(8, LOCAL_DIM)) * 0.1, np.zeros(8)), (rng.normal(size=(1, 8)) * 0.1, np.zeros(1))]
    p = tmp_path / "astraea_s9_policy.json"
    ReluTanhPolicy(layers).save(str(p))
    pol = ReluTanhPolicy.load(str(p))
    assert -1.0 <= pol(np.ones(LOCAL_DIM)) <= 1.0
    r = run(300, 0.05, 30, [{"cc": "astraea", "policy": str(p), "init": 0.5}], 10, seed=0)
    assert 0.0 < r["util"] <= 1.01
