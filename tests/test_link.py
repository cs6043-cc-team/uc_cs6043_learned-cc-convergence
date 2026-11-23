import random

import pytest

from ccsim.network import DROP_NONE, DROP_QUEUE, DROP_RANDOM, Link


def test_queue_fills_and_drops():
    link = Link(bw=100, delay=0.01, queue=5)
    kinds = [link.enqueue(0.0)[0] for _ in range(7)]
    assert kinds[:5] == [DROP_NONE] * 5
    assert kinds[5:] == [DROP_QUEUE, DROP_QUEUE]


def test_queue_drains_at_link_rate():
    link = Link(bw=100, delay=0.01, queue=50)
    for _ in range(10):
        link.enqueue(0.0)
    assert link.queue_len(0.05) == pytest.approx(5.0)
    assert link.queue_len(1.0) == 0.0


def test_service_delay_matches_backlog():
    link = Link(bw=200, delay=0.01, queue=50)
    _, d1 = link.enqueue(0.0)
    _, d2 = link.enqueue(0.0)
    assert d1 == pytest.approx(1 / 200)
    assert d2 == pytest.approx(2 / 200)


def test_random_loss_rate():
    link = Link(bw=1e6, delay=0.01, queue=1e9, loss=0.1, rng=random.Random(0))
    n = 20000
    lost = sum(link.enqueue(i * 1e-3)[0] == DROP_RANDOM for i in range(n))
    assert lost / n == pytest.approx(0.1, abs=0.01)


def test_trace_capacity_and_outage():
    # 1 s at 100 pkt/s, then 1 s outage, repeating
    link = Link(bw=0, delay=0.01, queue=1000, trace=(1.0, [100.0, 0.0]))
    assert link.bw_at(0.5) == 100 and link.bw_at(1.5) == 0 and link.bw_at(2.5) == 100
    assert link.mean_bw() == pytest.approx(50.0)
    # mid-bin, an empty queue serves one packet in 1/100 s
    _, d = link.enqueue(0.5)
    assert d == pytest.approx(0.01)
    # a packet that cannot finish before the outage (needs 0.01 s, has 0.005 s)
    # gets half its service now and the rest when capacity returns at t = 2 s
    link2 = Link(bw=0, delay=0.01, queue=1000, trace=(1.0, [100.0, 0.0]))
    _, d = link2.enqueue(0.995)
    assert 0.995 + d == pytest.approx(2.005)
