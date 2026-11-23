"""Packet-level, event-driven simulator of a single bottleneck.

The link model follows the simulator released with Aurora
(Jay et al., ICML 2019; github.com/PCCproject/PCC-RL, Apache-2.0): a FIFO
drop-tail queue drained at the link rate, a fixed propagation delay and
i.i.d. random loss. This is a rewrite, not a copy. Additions:

* any number of flows share the bottleneck (the original has one),
* flows may be window-based (ACK-clocked) or rate-based (paced),
* the link rate may follow a time-varying capacity trace,
* every run can be logged as a time series for plotting and the demo.

Units: packets and seconds. Rates are packets per second (1 packet = 1,500 bytes).
"""

from __future__ import annotations

import bisect
import heapq
import random
from typing import Any, Optional, Sequence

EV_TIMER = 0  # pacing timer (paced flows) or send timer (window flows)
EV_ACK = 1  # ACK or loss notification reaches the sender
EV_MI = 2  # end of a monitor interval (learned senders)
EV_START = 3  # flow start

DROP_NONE = 0
DROP_RANDOM = 1
DROP_QUEUE = 2


class Link:
    """Bottleneck link: FIFO drop-tail queue + propagation delay + random loss.

    With ``trace=(dt, [bw0, bw1, ...])`` the link rate is piecewise constant in
    bins of ``dt`` seconds and repeats cyclically. Departure times are computed
    from the cumulative capacity curve, so a packet queued just before an
    outage correctly waits for capacity to return.
    """

    def __init__(
        self,
        bw: float,
        delay: float,
        queue: float,
        loss: float = 0.0,
        trace: Optional[tuple[float, Sequence[float]]] = None,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.bw = float(bw)  # packets / s (ignored if a trace is given)
        self.delay = float(delay)  # one-way propagation delay, s
        self.queue = float(queue)  # queue capacity, packets
        self.loss = float(loss)  # random (non-congestion) loss probability
        self.rng = rng or random.Random(0)
        self.backlog = 0.0
        self.last_t = 0.0
        self.drops_queue = 0
        self.drops_random = 0
        self.trace: Optional[list[float]] = None
        if trace:
            self.tr_dt = float(trace[0])
            self.trace = [float(x) for x in trace[1]]
            self.tr_cum = [0.0]
            for x in self.trace:
                self.tr_cum.append(self.tr_cum[-1] + x * self.tr_dt)
            self.tr_total = self.tr_cum[-1]
            self.tr_len = self.tr_dt * len(self.trace)
            if self.tr_total <= 0:
                raise ValueError("trace has no capacity")

    # -- capacity curve ----------------------------------------------------
    def bw_at(self, t: float) -> float:
        if self.trace is None:
            return self.bw
        return self.trace[int((t % self.tr_len) / self.tr_dt) % len(self.trace)]

    def mean_bw(self) -> float:
        return self.bw if self.trace is None else self.tr_total / self.tr_len

    def _cum(self, t: float) -> float:
        cyc, r = divmod(t, self.tr_len)
        i = min(int(r / self.tr_dt), len(self.trace) - 1)
        return cyc * self.tr_total + self.tr_cum[i] + self.trace[i] * (r - i * self.tr_dt)

    def _cum_inv(self, c: float) -> float:
        cyc, r = divmod(c, self.tr_total)
        i = min(bisect.bisect_right(self.tr_cum, r) - 1, len(self.trace) - 1)
        while self.trace[i] <= 0.0:
            i = (i + 1) % len(self.trace)
        return cyc * self.tr_len + i * self.tr_dt + (r - self.tr_cum[i]) / self.trace[i]

    def _wait(self, t: float, pkts: float) -> float:
        """Time needed to serve ``pkts`` packets of backlog starting at t."""
        if self.trace is None:
            return pkts / self.bw
        return max(self._cum_inv(self._cum(t) + pkts) - t, 0.0)

    def _drain(self, t: float) -> None:
        if t > self.last_t:
            if self.trace is None:
                served = self.bw * (t - self.last_t)
            else:
                served = self._cum(t) - self._cum(self.last_t)
            self.backlog = max(self.backlog - served, 0.0)
            self.last_t = t

    def queue_len(self, t: float) -> float:
        self._drain(t)
        return self.backlog

    def enqueue(self, t: float) -> tuple[int, float]:
        """Offer one packet at time t. Returns (drop_kind, delay until served)."""
        self._drain(t)
        if self.loss > 0.0 and self.rng.random() < self.loss:
            self.drops_random += 1
            return DROP_RANDOM, self._wait(t, self.backlog)
        if self.backlog + 1.0 > self.queue:
            self.drops_queue += 1
            return DROP_QUEUE, self._wait(t, self.backlog)
        self.backlog += 1.0
        return DROP_NONE, self._wait(t, self.backlog)


class Packet:
    __slots__ = ("send_time", "delivered", "delivered_time", "drop")

    def __init__(self, send_time: float, delivered: int, delivered_time: float) -> None:
        self.send_time = send_time
        self.delivered = delivered  # flow.delivered when this packet was sent
        self.delivered_time = delivered_time  # time of that delivery
        self.drop = DROP_NONE


class Network:
    """Event loop connecting flows to one bottleneck link.

    ``phase_jitter``: ACK-clocked senders wait a random time of up to one
    bottleneck service time before transmitting. Without it a deterministic
    drop-tail queue phase-locks with them and one flow can be starved
    artificially (Floyd & Jacobson, "On Traffic Phase Effects in
    Packet-Switched Gateways", 1992); a random sender processing time is the
    fix they recommend.
    """

    def __init__(
        self,
        link: Link,
        flows: Sequence["Flow"],
        log_dt: Optional[float] = None,
        phase_jitter: bool = True,
    ) -> None:
        self.link = link
        self.flows = list(flows)
        self.phase_jitter = phase_jitter
        self.now = 0.0
        self._q: list[tuple[float, int, int, Flow, Any]] = []
        self._n = 0
        self.log_dt = log_dt
        self._next_log = log_dt if log_dt else float("inf")
        self.log: dict[str, Any] = {
            "t": [],
            "queue": [],
            "bw": [],
            "flows": [{"thr": [], "rate": [], "cwnd": [], "rtt": [], "loss": []} for _ in flows],
        }
        for i, f in enumerate(self.flows):
            f.idx = i
            f.net = self
            self.schedule(f.start_time, EV_START, f, None)

    def schedule(self, t: float, kind: int, flow: "Flow", data: Any) -> None:
        self._n += 1
        heapq.heappush(self._q, (t, self._n, kind, flow, data))

    def transmit(self, flow: "Flow") -> Packet:
        """``flow`` sends one packet now."""
        now = self.now
        pkt = Packet(now, flow.delivered, flow.delivered_time)
        drop, qd = self.link.enqueue(now)
        pkt.drop = drop
        flow.sent += 1
        flow.inflight += 1
        flow.i_sent += 1
        self.schedule(now + qd + 2.0 * self.link.delay + flow.extra_delay, EV_ACK, flow, pkt)
        return pkt

    def run_until(self, t_end: float) -> None:
        q = self._q
        while q and q[0][0] <= t_end:
            t, _, kind, flow, data = heapq.heappop(q)
            while t >= self._next_log:
                self._write_log(self._next_log)
                self._next_log += self.log_dt
            self.now = t
            if kind == EV_ACK:
                flow.inflight -= 1
                if data.drop:
                    flow.lost += 1
                    flow.i_lost += 1
                    flow.on_loss(data, t)
                else:
                    rtt = t - data.send_time
                    flow.acked += 1
                    flow.i_acked += 1
                    flow.i_rtt_sum += rtt
                    flow.delivered += 1
                    flow.delivered_time = t
                    flow.on_ack(data, rtt, t)
            elif kind == EV_TIMER:
                flow.on_timer(t)
            elif kind == EV_MI:
                flow.on_mi(t)
            else:
                flow.on_start(t)
        while t_end >= self._next_log:
            self._write_log(self._next_log)
            self._next_log += self.log_dt
        self.now = t_end

    def _write_log(self, t: float) -> None:
        lg = self.log
        lg["t"].append(round(t, 4))
        lg["queue"].append(round(self.link.queue_len(t), 2))
        lg["bw"].append(self.link.bw_at(t))
        for f, fl in zip(self.flows, lg["flows"]):
            fl["thr"].append(f.i_acked / self.log_dt)
            fl["rate"].append(round(f.current_rate(), 2))
            fl["cwnd"].append(round(f.current_cwnd(), 2))
            fl["rtt"].append(round(f.i_rtt_sum / f.i_acked, 5) if f.i_acked else None)
            fl["loss"].append(f.i_lost)
            f.i_acked = f.i_lost = f.i_sent = 0
            f.i_rtt_sum = 0.0


class Flow:
    """Base class for congestion controllers."""

    name = "base"

    def __init__(self, start_time: float = 0.0, extra_delay: float = 0.0) -> None:
        self.start_time = start_time
        self.extra_delay = extra_delay  # extra RTT for this flow only
        self.net: Optional[Network] = None
        self.idx = 0
        self.sent = self.acked = self.lost = 0
        self.inflight = 0
        self.delivered = 0
        self.delivered_time = 0.0
        self.i_sent = self.i_acked = self.i_lost = 0
        self.i_rtt_sum = 0.0
        self.srtt: Optional[float] = None
        self.min_rtt: Optional[float] = None

    def _update_rtt(self, rtt: float) -> None:
        self.srtt = rtt if self.srtt is None else 0.875 * self.srtt + 0.125 * rtt
        if self.min_rtt is None or rtt < self.min_rtt:
            self.min_rtt = rtt

    # hooks -----------------------------------------------------------------
    def on_start(self, now: float) -> None: ...
    def on_ack(self, pkt: Packet, rtt: float, now: float) -> None: ...
    def on_loss(self, pkt: Packet, now: float) -> None: ...
    def on_timer(self, now: float) -> None: ...
    def on_mi(self, now: float) -> None: ...

    def current_rate(self) -> float:
        return 0.0

    def current_cwnd(self) -> float:
        return 0.0


class WindowFlow(Flow):
    """ACK-clocked sender: transmits whenever inflight < cwnd."""

    def __init__(self, init_cwnd: float = 10.0, **kw: Any) -> None:
        super().__init__(**kw)
        self.cwnd = float(init_cwnd)
        self._pending = False

    def on_start(self, now: float) -> None:
        self._fill()

    def _fill(self) -> None:
        net = self.net
        if net.phase_jitter:
            if not self._pending and self.inflight < int(self.cwnd):
                self._pending = True
                wait = net.link.rng.random() / max(net.link.bw_at(net.now), 1.0)
                net.schedule(net.now + wait, EV_TIMER, self, None)
            return
        while self.inflight < int(self.cwnd):
            net.transmit(self)

    def on_timer(self, now: float) -> None:
        self._pending = False
        while self.inflight < int(self.cwnd):
            self.net.transmit(self)

    def current_cwnd(self) -> float:
        return self.cwnd

    def current_rate(self) -> float:
        return self.cwnd / self.srtt if self.srtt else 0.0


class PacedFlow(Flow):
    """Rate-based sender: one packet every 1/rate seconds, optionally cwnd-capped."""

    jitter = 0.0  # +- fraction of random variation in the pacing gap

    def __init__(self, init_rate: float = 100.0, **kw: Any) -> None:
        super().__init__(**kw)
        self.rate = float(init_rate)
        self.cwnd = float("inf")

    def on_start(self, now: float) -> None:
        self.on_timer(now)

    def on_timer(self, now: float) -> None:
        if self.inflight < self.cwnd:
            self.net.transmit(self)
        gap = 1.0 / self.rate
        if self.jitter:
            gap *= 1.0 + self.jitter * (2.0 * self.net.link.rng.random() - 1.0)
        self.net.schedule(now + gap, EV_TIMER, self, None)

    def current_rate(self) -> float:
        return self.rate

    def current_cwnd(self) -> float:
        return self.cwnd if self.cwnd != float("inf") else 0.0
