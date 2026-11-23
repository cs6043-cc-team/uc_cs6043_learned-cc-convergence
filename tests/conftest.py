import random

import pytest

from ccsim.network import Link, Network


@pytest.fixture
def make_net():
    def _make(flows, bw=400.0, delay=0.02, queue=32, loss=0.0, seed=1, log_dt=0.1, **kw):
        return Network(Link(bw, delay, queue, loss, rng=random.Random(seed), **kw), flows, log_dt=log_dt)

    return _make
