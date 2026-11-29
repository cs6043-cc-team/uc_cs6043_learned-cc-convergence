import numpy as np
import pytest

from ccsim.metrics import jain, summarize
from ccsim.senders.bbr3 import BBRv3
from ccsim.senders.classic import BBR, Cubic, Reno, Vegas

ALL = [Reno, Cubic, Vegas, BBR, BBRv3]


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


@pytest.mark.parametrize("cls", [BBR, BBRv3])
def test_bbr_keeps_queue_small(make_net, cls):
    net = make_net([cls()], queue=64)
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


def test_bbr3_cycles_through_probe_bw_phases(make_net):
    f = BBRv3()
    net = make_net([f], queue=64)
    seen = set()
    for k in range(1, 300):
        net.run_until(k * 0.1)
        seen.add(f.state)
    assert {"startup", "drain", "down", "cruise", "refill", "up"} <= seen


def test_bbr3_loss_lowers_short_term_bound(make_net):
    f = BBRv3()
    net = make_net([f], queue=64, loss=0.05)
    net.run_until(30)
    assert f.inflight_shortterm < float("inf") or f.inflight_longterm < float("inf")


def test_bbr3_enters_probe_rtt_with_standing_queue(make_net):
    """Regression: an expired 5 s ProbeRTT filter must trigger ProbeRTT, not be refreshed silently."""
    f = BBRv3()
    net = make_net([f, Cubic()], queue=128)
    seen = set()
    for k in range(1, 400):
        net.run_until(k * 0.1)
        seen.add(f.state)
    assert "probe_rtt" in seen
