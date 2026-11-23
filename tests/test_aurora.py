import numpy as np
import pytest

from ccsim.env import AuroraEnv
from ccsim.scenarios import run
from ccsim.senders.aurora import DELTA_SCALE, HISTORY, MAX_RATE, MIN_RATE, Aurora, MLPPolicy


def test_action_is_multiplicative_and_symmetric():
    a = Aurora(init_rate=100)
    a.apply_action(1.0)
    assert a.rate == pytest.approx(100 * (1 + DELTA_SCALE))
    a.apply_action(-1.0)
    assert a.rate == pytest.approx(100.0)


def test_rate_is_clamped():
    a = Aurora(init_rate=100)
    for _ in range(2000):
        a.apply_action(10)
    assert a.rate == MAX_RATE
    for _ in range(4000):
        a.apply_action(-10)
    assert a.rate == MIN_RATE


def test_env_contract():
    env = AuroraEnv(seed=0)
    obs, _ = env.reset()
    assert obs.shape == (HISTORY * 3,)
    assert env.observation_space.shape == obs.shape
    total, steps, trunc = 0.0, 0, False
    while not trunc:
        obs, r, term, trunc, info = env.step(np.array([0.0]))
        total += r
        steps += 1
    assert steps == 400 and not term
    assert {"thr", "lat", "loss"} <= set(info)
    assert np.isfinite(total)


def test_env_is_reproducible():
    a, b = AuroraEnv(seed=3), AuroraEnv(seed=3)
    a.reset(), b.reset()
    assert a.params == b.params


def test_policy_roundtrip_and_simulation(tmp_path):
    rng = np.random.default_rng(0)
    pol = MLPPolicy([(rng.normal(size=(4, 30)), np.zeros(4)), (rng.normal(size=(1, 4)) * 0.01, np.zeros(1))])
    path = tmp_path / "p.json"
    pol.save(str(path))
    loaded = MLPPolicy.load(str(path))
    x = rng.normal(size=30)
    assert loaded(x) == pytest.approx(pol(x))
    res = run(300, 0.05, 30, [{"cc": "aurora", "policy": str(path), "init": 1.0}], 20, seed=0)
    assert 0.0 < res["util"] <= 1.01
