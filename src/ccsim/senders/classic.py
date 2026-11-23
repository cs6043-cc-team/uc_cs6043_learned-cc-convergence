"""Hand-designed congestion control: Reno, CUBIC, Vegas and a simplified BBR.

Loss detection is idealised: the simulator notifies the sender of each lost
packet at the time its ACK would have arrived, so there are no
retransmission timeouts and no SACK machinery. A sender reduces its window at
most once per recovery epoch (packets sent before the last reduction do not
trigger another one), as in TCP fast recovery.
"""

from __future__ import annotations

from typing import Any, Optional

from ..network import PacedFlow, Packet, WindowFlow


class Reno(WindowFlow):
    """TCP Reno / NewReno congestion avoidance (RFC 5681): AIMD."""

    name = "reno"

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.ssthresh = float("inf")
        self.recovery_start = -1.0

    def on_ack(self, pkt: Packet, rtt: float, now: float) -> None:
        self._update_rtt(rtt)
        if self.cwnd < self.ssthresh:
            self.cwnd += 1.0  # slow start
        else:
            self.cwnd += 1.0 / self.cwnd  # additive increase: +1 packet per RTT
        self._fill()

    def on_loss(self, pkt: Packet, now: float) -> None:
        if pkt.send_time > self.recovery_start:
            self.ssthresh = max(self.cwnd / 2.0, 2.0)  # multiplicative decrease
            self.cwnd = self.ssthresh
            self.recovery_start = now
        self._fill()


class Cubic(WindowFlow):
    """CUBIC (RFC 9438) without HyStart."""

    name = "cubic"
    C = 0.4
    BETA = 0.7

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.ssthresh = float("inf")
        self.recovery_start = -1.0
        self.w_max = 0.0
        self.w_last_max = 0.0
        self.epoch_start: Optional[float] = None
        self.k = 0.0
        self.w_est = 0.0

    def on_ack(self, pkt: Packet, rtt: float, now: float) -> None:
        self._update_rtt(rtt)
        if self.cwnd < self.ssthresh:
            self.cwnd += 1.0
            self._fill()
            return
        if self.epoch_start is None:  # first congestion-avoidance ACK, no loss yet
            self.epoch_start = now
            self.w_max = self.cwnd
            self.k = 0.0
            self.w_est = self.cwnd
        t = now - self.epoch_start
        # Reno-friendly estimate (RFC 9438, section 4.3)
        alpha = 1.0 if self.w_est >= self.w_max else 3.0 * (1.0 - self.BETA) / (1.0 + self.BETA)
        self.w_est += alpha / self.cwnd
        w_cubic = self.C * (t - self.k) ** 3 + self.w_max
        if w_cubic < self.w_est:
            self.cwnd = max(self.cwnd, self.w_est)
        else:
            target = self.C * (t + self.srtt - self.k) ** 3 + self.w_max
            target = min(max(target, self.cwnd), 1.5 * self.cwnd)
            self.cwnd += (target - self.cwnd) / self.cwnd
        self._fill()

    def on_loss(self, pkt: Packet, now: float) -> None:
        if pkt.send_time > self.recovery_start:
            if self.cwnd < self.w_last_max:  # fast convergence
                self.w_last_max = self.cwnd
                self.w_max = self.cwnd * (1.0 + self.BETA) / 2.0
            else:
                self.w_last_max = self.w_max = self.cwnd
            self.cwnd = max(self.cwnd * self.BETA, 2.0)
            self.ssthresh = self.cwnd
            self.epoch_start = now
            self.k = (max(self.w_max - self.cwnd, 0.0) / self.C) ** (1.0 / 3.0)
            self.w_est = self.cwnd
            self.recovery_start = now
        self._fill()


class Vegas(WindowFlow):
    """TCP Vegas congestion avoidance (Brakmo & Peterson, IEEE JSAC 1995).

    Once per RTT the sender compares the rate it expects with an empty queue,
    cwnd / BaseRTT, with the rate it actually gets, cwnd / RTT. The difference,
    expressed in packets, estimates how many of its packets sit in the queue:

        diff = (cwnd / BaseRTT - cwnd / RTT) * BaseRTT

    diff < alpha: cwnd += 1;  diff > beta: cwnd -= 1;  otherwise unchanged.
    Each flow therefore keeps between alpha and beta packets queued.

    Simplifications: slow start grows by one packet per ACK and ends when
    diff exceeds gamma (the original doubles every other RTT); on loss cwnd is
    multiplied by 0.75.
    """

    name = "vegas"
    ALPHA, BETA, GAMMA = 2.0, 4.0, 1.0

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.slow_start = True
        self.epoch_end = -1.0  # packets sent after this time start a new RTT
        self.epoch_rtts: list[float] = []
        self.recovery_start = -1.0

    def on_ack(self, pkt: Packet, rtt: float, now: float) -> None:
        self._update_rtt(rtt)
        self.epoch_rtts.append(rtt)
        if pkt.send_time >= self.epoch_end:  # one RTT has elapsed
            rtt_now = min(self.epoch_rtts)  # Vegas uses a low RTT sample per RTT
            diff = (self.cwnd / self.min_rtt - self.cwnd / rtt_now) * self.min_rtt
            if self.slow_start:
                if diff > self.GAMMA:
                    self.slow_start = False
            elif diff < self.ALPHA:
                self.cwnd += 1.0
            elif diff > self.BETA:
                self.cwnd = max(self.cwnd - 1.0, 2.0)
            self.epoch_rtts = []
            self.epoch_end = now
        if self.slow_start:
            self.cwnd += 1.0
        self._fill()

    def on_loss(self, pkt: Packet, now: float) -> None:
        if pkt.send_time > self.recovery_start:
            self.cwnd = max(self.cwnd * 0.75, 2.0)
            self.slow_start = False
            self.recovery_start = now
        self._fill()


class BBR(PacedFlow):
    """Simplified BBR.

    Implements the BBRv1 state machine (Startup, Drain, ProbeBW gain cycling,
    ProbeRTT) with a windowed-max bandwidth filter and a windowed-min RTT
    filter (Cardwell et al., 2016).

    With ``loss_thresh`` set (default 2 %), it adds the core BBRv3 idea
    (draft-ietf-ccwg-bbr): a round whose loss rate exceeds the threshold lowers
    an upper bound on inflight data (``inflight_hi``) to max(packets delivered
    in that round, 0.7 * inflight_hi). This is checked only in rounds that
    overlap Startup or a probing phase, and a probe round without excess loss
    raises the bound by 25 %. BBRv3's ``bw_lo`` / ``inflight_lo``, ECN handling
    and its ProbeBW DOWN/CRUISE/REFILL/UP phases are NOT implemented.
    Pass ``loss_thresh=None`` for BBRv1 behaviour.
    """

    name = "bbr"
    STARTUP_GAIN = 2.77
    CYCLE = (1.25, 0.75, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    BW_WINDOW = 10  # rounds
    MIN_RTT_WINDOW = 10.0  # seconds
    PROBE_RTT_DUR = 0.2

    def __init__(self, loss_thresh: Optional[float] = 0.02, init_rate: float = 100.0, **kw: Any) -> None:
        super().__init__(init_rate=init_rate, **kw)
        self.loss_thresh = loss_thresh
        self.mode = "startup"
        self.pacing_gain = self.STARTUP_GAIN
        self.cwnd_gain = 2.0
        self.cwnd = 10.0
        self.bw_samples: list[tuple[int, float]] = []
        self.btl_bw = 0.0
        self.rt_prop: Optional[float] = None
        self.rt_prop_stamp = 0.0
        self.round = 0
        self.next_round_delivered = 0
        self.full_bw = 0.0
        self.full_bw_count = 0
        self.cycle_idx = 0
        self.cycle_stamp = 0.0
        self.probe_rtt_done: Optional[float] = None
        self.inflight_hi = float("inf")
        self.round_lost = 0
        self.round_delivered = 0

    def _bdp(self) -> float:
        if not self.btl_bw or self.rt_prop is None:
            return 10.0
        return self.btl_bw * self.rt_prop

    def _set_rate(self) -> None:
        if self.btl_bw > 0:
            self.rate = max(self.pacing_gain * self.btl_bw, 1.0)
        if self.mode == "probe_rtt":
            self.cwnd = 4.0
        else:
            self.cwnd = min(max(self.cwnd_gain * self._bdp(), 4.0), self.inflight_hi)

    def on_ack(self, pkt: Packet, rtt: float, now: float) -> None:
        self._update_rtt(rtt)
        expired = now - self.rt_prop_stamp > self.MIN_RTT_WINDOW
        if self.rt_prop is None or rtt <= self.rt_prop or expired:
            if self.rt_prop is None or rtt <= self.rt_prop or self.mode == "probe_rtt":
                self.rt_prop = rtt
                self.rt_prop_stamp = now
        round_start = False
        self.round_delivered += 1
        if pkt.delivered >= self.next_round_delivered:
            self.next_round_delivered = self.delivered
            self.round += 1
            round_start = True
        dt = now - pkt.delivered_time
        if dt > 0:  # delivery-rate sample -> windowed max filter
            sample = (self.delivered - pkt.delivered) / dt
            bs = self.bw_samples
            while bs and bs[-1][1] <= sample:
                bs.pop()
            bs.append((self.round, sample))
            while bs[0][0] < self.round - self.BW_WINDOW:
                bs.pop(0)
            self.btl_bw = bs[0][1]
        if round_start:
            self._on_round(now)
        self._state_machine(now, expired)
        self._set_rate()

    def on_loss(self, pkt: Packet, now: float) -> None:
        self.round_lost += 1

    def _on_round(self, now: float) -> None:
        probing = self.mode == "startup" or (self.mode == "probe_bw" and self.pacing_gain != 1.0)
        if self.loss_thresh is not None and probing:
            total = self.round_lost + self.round_delivered
            if total > 0 and self.round_lost / total > self.loss_thresh:
                hi = self.inflight_hi if self.inflight_hi != float("inf") else self.cwnd
                self.inflight_hi = max(self.round_delivered, 0.7 * hi, 4.0)
                if self.mode == "startup":
                    self._enter_drain()
            elif self.pacing_gain > 1.0 and self.inflight_hi != float("inf"):
                self.inflight_hi *= 1.25  # probing succeeded: raise the bound
        self.round_lost = self.round_delivered = 0
        if self.mode == "startup":  # has the pipe filled?
            if self.btl_bw >= self.full_bw * 1.25:
                self.full_bw = self.btl_bw
                self.full_bw_count = 0
            else:
                self.full_bw_count += 1
                if self.full_bw_count >= 3:
                    self._enter_drain()

    def _enter_drain(self) -> None:
        self.mode = "drain"
        self.pacing_gain = 1.0 / self.STARTUP_GAIN

    def _advance_cycle(self, now: float) -> None:
        self.cycle_idx = (self.cycle_idx + 1) % len(self.CYCLE)
        self.cycle_stamp = now
        self.pacing_gain = self.CYCLE[self.cycle_idx]

    def _enter_probe_bw(self, now: float) -> None:
        self.mode = "probe_bw"
        self.cycle_idx = 2
        self.cycle_stamp = now
        self.pacing_gain = 1.0

    def _state_machine(self, now: float, rt_expired: bool) -> None:
        if self.mode == "drain" and self.inflight <= self._bdp():
            self._enter_probe_bw(now)
        elif self.mode == "probe_bw":
            elapsed = now - self.cycle_stamp > self.rt_prop
            if self.pacing_gain == 0.75:
                if elapsed or self.inflight <= self._bdp():
                    self._advance_cycle(now)
            elif elapsed:
                self._advance_cycle(now)
        if self.mode not in ("probe_rtt", "startup") and rt_expired:
            self.mode = "probe_rtt"
            self.pacing_gain = 1.0
            self.probe_rtt_done = None
        if self.mode == "probe_rtt":
            if self.probe_rtt_done is None and self.inflight <= 4:
                self.probe_rtt_done = now + self.PROBE_RTT_DUR
            elif self.probe_rtt_done is not None and now >= self.probe_rtt_done:
                self.rt_prop_stamp = now
                self._enter_probe_bw(now)
