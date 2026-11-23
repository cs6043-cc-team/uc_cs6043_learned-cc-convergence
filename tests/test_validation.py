import pytest

from ccsim.validate import mathis_check


@pytest.mark.slow
def test_reno_matches_mathis_formula():
    m = mathis_check(ps=(0.005, 0.02), seeds=2, duration=120)
    assert all(0.8 < r < 1.25 for r in m["ratio"])
