import numpy as np
import pytest

from ccsim.metrics import jain, summarize
from ccsim.senders.classic import BBR, Cubic, Reno, Vegas

ALL = [Reno, Cubic, Vegas, BBR]


@pytest.mark.parametrize("cls", ALL)
def test_single_flow_fills_link(make_net, cls):
    net = make_net([cls()])
    net.run_until(60)
    assert summarize(net, 10)["util"] > 0.95


def test_reno_halves_on_loss(make_net):
    f = Reno()
    net = make_net([f], queue=16)
    net.run_until(30)
    cw = np.array(net.log["flows"][0]["cwnd"])
    drops = np.where(np.diff(cw) < -1)[0]
    assert len(drops) > 3
    ratios = cw[drops + 1] / cw[drops]
    assert np.all(np.abs(ratios[1:] - 0.5) < 0.1)


def test_cubic_reduces_by_beta(make_net):
    net = make_net([Cubic()], queue=16)
    net.run_until(30)
    cw = np.array(net.log["flows"][0]["cwnd"])
    drops = np.where(np.diff(cw) < -1)[0]
    ratios = cw[drops + 1] / cw[drops]
    assert np.all(np.abs(ratios[1:] - Cubic.BETA) < 0.1)


def test_cubic_handles_window_at_floor():
    """Regression: w_max below cwnd used to give a complex cube root."""
    c = Cubic()
    c.cwnd, c.w_last_max = 2.0, 1.0

    class P:
        send_time = 1.0

    c.net = type("N", (), {"phase_jitter": False, "now": 1.0})()
    c._fill = lambda: None
    c.on_loss(P(), 1.0)
    assert isinstance(c.k, float)


def test_vegas_keeps_alpha_beta_packets_queued(make_net):
    net = make_net([Vegas()], queue=64)
    net.run_until(60)
    q = np.mean(net.log["queue"][100:])
    assert Vegas.ALPHA - 0.5 <= q <= Vegas.BETA + 0.5
    assert summarize(net, 10)["flows"][0]["loss"] == 0.0


def test_bbr_keeps_queue_small(make_net):
    net = make_net([BBR()], queue=64)
    net.run_until(60)
    assert np.mean(net.log["queue"][100:]) < 8


@pytest.mark.parametrize("cls", ALL)
def test_two_flows_converge_to_fair_share(make_net, cls):
    net = make_net([cls(), cls(start_time=20)], queue=32, log_dt=0.5)
    net.run_until(200)
    assert summarize(net, 100)["jain"] > 0.95


def test_jain_index():
    assert jain([1, 1, 1]) == pytest.approx(1.0)
    assert jain([1, 0]) == pytest.approx(0.5)
    assert jain([]) == 1.0
