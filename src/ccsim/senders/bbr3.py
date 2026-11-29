"""BBRv3, following draft-ietf-ccwg-bbr-06 (July 2026).

Implemented from the draft's pseudocode:

* Startup (pacing gain 2.77, cwnd gain 2), exit on a full pipe (three rounds with
  less than 25 % delivery-rate growth) or on high loss.
* Drain (pacing gain 0.5), exit when inflight <= BDP or after three rounds.
* ProbeBW with four phases: DOWN (0.9), CRUISE (1.0), REFILL (1.0), UP (1.25, cwnd
  gain 2.25). The time between bandwidth probes is 2-3 s of wall-clock time or the
  Reno-coexistence round count min(BDP in packets, 63), whichever comes first.
* Max-bandwidth filter over the current and the previous ProbeBW cycle.
* Long-term model ``inflight_longterm`` (the v2 ``inflight_hi``): cut to
  max(inflight_latest, Beta * target inflight) when a probing round loses more than
  2 %; raised in UP with a slope that doubles every round.
* Short-term model ``bw_shortterm`` / ``inflight_shortterm`` (``bw_lo`` /
  ``inflight_lo``): multiplied toward Beta = 0.7 in each lossy round outside
  probing, reset at the start of REFILL.
* Cwnd bounded by inflight_longterm in ProbeBW, by inflight_longterm minus 15 %
  headroom in CRUISE and ProbeRTT, and by inflight_shortterm.
* ProbeRTT every 5 s for max(200 ms, one round) at cwnd = 0.5 BDP; MinRTT filter 10 s.

Simplifications, because the simulator works per packet without SACK blocks:

* "Loss rate over a round" is lost / (lost + delivered) among packets whose ACK or
  loss notice arrived in that round; the draft uses per-packet ``tx_in_flight``.
* Startup's "at least 6 discontiguous lost ranges" becomes "at least 6 lost packets
  in the round".
* No ECN, no ACK-aggregation term (``extra_acked``), no application-limited
  samples, no idle restart, no pacing-margin undo.
"""

from __future__ import annotations

from typing import Any, Optional

from ..network import PacedFlow, Packet

INF = float("inf")


class BBRv3(PacedFlow):
    name = "bbr3"

    STARTUP_PACING_GAIN = 2.77
    DRAIN_PACING_GAIN = 0.5
    DEFAULT_CWND_GAIN = 2.0
    PACING_MARGIN = 0.01
    LOSS_THRESH = 0.02
    BETA = 0.7
    HEADROOM = 0.15
    MIN_PIPE_CWND = 4.0
    MIN_RTT_FILTER = 10.0  # s
    PROBE_RTT_INTERVAL = 5.0  # s
    PROBE_RTT_DURATION = 0.2  # s
    PROBE_RTT_CWND_GAIN = 0.5
    STARTUP_FULL_LOSS_CNT = 6

    PHASE_GAINS = {  # pacing gain, cwnd gain
        "down": (0.90, 2.0),
        "cruise": (1.0, 2.0),
        "refill": (1.0, 2.0),
        "up": (1.25, 2.25),
    }

    def __init__(self, init_rate: float = 100.0, **kw: Any) -> None:
        super().__init__(init_rate=init_rate, **kw)
        self.state = "startup"
        self.pacing_gain = self.STARTUP_PACING_GAIN
        self.cwnd_gain = self.DEFAULT_CWND_GAIN
        self.cwnd = 10.0
        # rounds
        self.round_count = 0
        self.next_round_delivered = 0
        self.round_start = False
        # model
        self.max_bw_cur = 0.0  # max delivery rate in the current ProbeBW cycle
        self.max_bw_prev = 0.0  # ... and in the previous one
        self.min_rtt: Optional[float] = None
        self.min_rtt_stamp = 0.0
        self.probe_rtt_min: Optional[float] = None
        self.probe_rtt_min_stamp = 0.0
        self.inflight_longterm = INF
        self.bw_shortterm = INF
        self.inflight_shortterm = INF
        # per-round samples
        self.bw_latest = 0.0
        self.inflight_latest = 0.0
        self.round_lost = 0
        self.round_delivered = 0
        # full-pipe estimator
        self.full_bw = 0.0
        self.full_bw_count = 0
        self.full_bw_now = False
        self.full_bw_reached = False
        # drain / probe_bw
        self.drain_start_round = 0
        self.cycle_stamp = 0.0
        self.bw_probe_wait = 2.5
        self.rounds_since_probe = 0
        self.prev_probe_too_high = False
        self.probe_up_rounds = 0
        self.probe_up_acked = 0.0
        self.probe_up_per_inc = INF
        # probe_rtt
        self.probe_rtt_done: Optional[float] = None
        self.probe_rtt_expired = False
        self.prior_state = "down"

    # ---- model helpers ------------------------------------------------------------
    @property
    def max_bw(self) -> float:
        return max(self.max_bw_cur, self.max_bw_prev)

    @property
    def bw(self) -> float:
        return min(self.max_bw, self.bw_shortterm)

    def bdp(self, bw: Optional[float] = None) -> float:
        b = self.bw if bw is None else bw
        if not b or self.min_rtt is None:
            return 10.0
        return b * self.min_rtt

    def _target_inflight(self) -> float:
        return min(self.bdp(), self.cwnd)

    def _inflight_with_headroom(self) -> float:
        if self.inflight_longterm == INF:
            return INF
        headroom = max(1.0, self.HEADROOM * self.inflight_longterm)
        return max(self.inflight_longterm - headroom, self.MIN_PIPE_CWND)

    def _is_probing(self) -> bool:
        return self.state in ("startup", "refill", "up")

    def _set_phase(self, state: str, now: float) -> None:
        self.state = state
        self.pacing_gain, self.cwnd_gain = self.PHASE_GAINS[state]

    def _pick_probe_wait(self) -> None:
        rng = self.net.link.rng if self.net is not None else None
        r = rng.random() if rng is not None else 0.5
        self.rounds_since_probe = 0 if r < 0.5 else 1
        self.bw_probe_wait = 2.0 + (rng.random() if rng is not None else 0.5)

    # ---- ProbeBW phase entries ------------------------------------------------------
    def _start_down(self, now: float) -> None:
        self.probe_up_per_inc = INF
        self._pick_probe_wait()
        self.cycle_stamp = now
        # a new cycle: the cycle that just probed becomes "previous" in the max filter
        self.max_bw_prev, self.max_bw_cur = self.max_bw_cur, 0.0
        self._set_phase("down", now)

    def _start_cruise(self, now: float) -> None:
        self._set_phase("cruise", now)

    def _start_refill(self, now: float) -> None:
        self.bw_shortterm = INF  # ResetShortTermModel
        self.inflight_shortterm = INF
        self.probe_up_rounds = 0
        self.probe_up_acked = 0.0
        self.rounds_since_probe = 0
        self._set_phase("refill", now)

    def _start_up(self, now: float) -> None:
        self.full_bw = self.bw_latest  # reset and reseed the full-bw estimator
        self.full_bw_count = 0
        self.full_bw_now = False
        self.cycle_stamp = now
        self._set_phase("up", now)
        self._raise_longterm_slope()

    def _raise_longterm_slope(self) -> None:
        growth = 1 << self.probe_up_rounds
        self.probe_up_rounds = min(self.probe_up_rounds + 1, 30)
        self.probe_up_per_inc = max(self.cwnd / growth, 1.0)

    def _is_time_to_probe(self, now: float) -> bool:
        reno_rounds = min(self._target_inflight(), 63)
        if now > self.cycle_stamp + self.bw_probe_wait or self.rounds_since_probe >= reno_rounds:
            self._start_refill(now)
            return True
        return False

    def _is_time_to_cruise(self) -> bool:
        if self.inflight > self._inflight_with_headroom():
            return False
        return self.inflight <= self.bdp(self.max_bw)

    # ---- ACK / loss processing ----------------------------------------------------
    def on_loss(self, pkt: Packet, now: float) -> None:
        self.round_lost += 1
        self._check_round(pkt)
        if self.round_start:
            self._on_round_end(now)

    def on_ack(self, pkt: Packet, rtt: float, now: float) -> None:
        self._update_rtt(rtt)
        self._update_min_rtt(rtt, now)
        self.round_delivered += 1
        dt = now - pkt.delivered_time
        if dt > 0:
            rate = (self.delivered - pkt.delivered) / dt
            self.bw_latest = max(self.bw_latest, rate)
            self.max_bw_cur = max(self.max_bw_cur, rate)
        self.inflight_latest = max(self.inflight_latest, self.delivered - pkt.delivered)
        self._check_round(pkt)
        if self.round_start:
            self._on_round_end(now)
        if self.state == "up":
            self._probe_longterm_upward()
        self._update_state(now)
        self._set_control()

    def _check_round(self, pkt: Packet) -> None:
        self.round_start = False
        if pkt.delivered >= self.next_round_delivered:
            self.next_round_delivered = self.delivered
            self.round_count += 1
            self.rounds_since_probe += 1
            self.round_start = True

    def _update_min_rtt(self, rtt: float, now: float) -> None:
        """UpdateMinRTT: refresh the 5 s ProbeRTT filter and the 10 s MinRTT filter.

        Whether the ProbeRTT filter has expired is decided BEFORE the sample refreshes
        it, so an expired filter triggers ProbeRTT (CheckProbeRTT) instead of silently
        accepting a queue-inflated sample.
        """
        self.probe_rtt_expired = now > self.probe_rtt_min_stamp + self.PROBE_RTT_INTERVAL
        if self.probe_rtt_min is None or rtt <= self.probe_rtt_min or self.probe_rtt_expired:
            self.probe_rtt_min = rtt
            self.probe_rtt_min_stamp = now
        min_rtt_expired = now > self.min_rtt_stamp + self.MIN_RTT_FILTER
        if self.min_rtt is None or self.probe_rtt_min < self.min_rtt or min_rtt_expired:
            self.min_rtt = self.probe_rtt_min
            self.min_rtt_stamp = self.probe_rtt_min_stamp

    def _on_round_end(self, now: float) -> None:
        """Once per packet-timed round: loss response, full-pipe check, then reset samples."""
        total = self.round_lost + self.round_delivered
        too_high = total > 0 and self.round_lost > self.LOSS_THRESH * total
        if self.state == "startup":
            if too_high and self.round_lost >= self.STARTUP_FULL_LOSS_CNT:
                self.full_bw_reached = True
                self.inflight_longterm = max(self.bdp(), self.inflight_latest)
                self._enter_drain(now)
        elif self.state in ("refill", "up"):
            if too_high:  # HandleInflightTooHigh
                self.prev_probe_too_high = True
                self.inflight_longterm = max(self.inflight_latest, self._target_inflight() * self.BETA)
                if self.state == "up":
                    self._start_down(now)
            elif self.inflight_longterm != INF:
                self.inflight_longterm = max(self.inflight_longterm, self.inflight_latest)
        elif self.state in ("down", "cruise", "drain") and self.round_lost > 0:
            # AdaptLowerBoundsFromCongestion: not probing and the round saw loss
            if self.bw_shortterm == INF:
                self.bw_shortterm = self.max_bw
            if self.inflight_shortterm == INF:
                self.inflight_shortterm = self.cwnd
            self.bw_shortterm = max(self.bw_latest, self.BETA * self.bw_shortterm)
            self.inflight_shortterm = max(self.inflight_latest, self.BETA * self.inflight_shortterm)
        if self.state in ("startup", "up"):
            self._check_full_bw()
        if self.state == "up" and self.round_start:
            self._raise_longterm_slope()
        if self.state == "refill":
            self._start_up(now)
        self.round_lost = self.round_delivered = 0
        self.bw_latest = 0.0
        self.inflight_latest = 0.0

    def _check_full_bw(self) -> None:
        if self.bw_latest >= self.full_bw * 1.25:
            self.full_bw = self.bw_latest
            self.full_bw_count = 0
            return
        self.full_bw_count += 1
        self.full_bw_now = self.full_bw_count >= 3
        if self.full_bw_now:
            self.full_bw_reached = True

    def _probe_longterm_upward(self) -> None:
        if self.inflight_longterm == INF or self.cwnd < self.inflight_longterm:
            return
        self.probe_up_acked += 1.0
        if self.probe_up_acked >= self.probe_up_per_inc:
            delta = int(self.probe_up_acked / self.probe_up_per_inc)
            self.probe_up_acked -= delta * self.probe_up_per_inc
            self.inflight_longterm += delta

    # ---- state machine ------------------------------------------------------------
    def _enter_drain(self, now: float) -> None:
        self.state = "drain"
        self.pacing_gain = self.DRAIN_PACING_GAIN
        self.cwnd_gain = self.DEFAULT_CWND_GAIN
        self.drain_start_round = self.round_count

    def _update_state(self, now: float) -> None:
        if self.state == "startup" and self.full_bw_reached:
            self._enter_drain(now)
        if self.state == "drain":
            if self.inflight <= self.bdp() or self.round_count > self.drain_start_round + 3:
                self._start_down(now)
        elif self.state == "down":
            if not self._is_time_to_probe(now) and self._is_time_to_cruise():
                self._start_cruise(now)
        elif self.state == "cruise":
            self._is_time_to_probe(now)
        elif self.state == "up":
            if self.prev_probe_too_high and self.inflight >= self.inflight_longterm:
                self.prev_probe_too_high = False
                self._start_down(now)
            elif self.full_bw_now:
                self.prev_probe_too_high = False
                self._start_down(now)
        self._check_probe_rtt(now)

    def _check_probe_rtt(self, now: float) -> None:
        if self.state not in ("probe_rtt", "startup") and self.probe_rtt_expired:
            self.prior_state = self.state
            self.state = "probe_rtt"
            self.pacing_gain, self.cwnd_gain = 1.0, self.PROBE_RTT_CWND_GAIN
            self.probe_rtt_done = None
        if self.state == "probe_rtt":
            if self.probe_rtt_done is None and self.inflight <= self._probe_rtt_cwnd():
                self.probe_rtt_done = now + max(self.PROBE_RTT_DURATION, self.min_rtt or 0.0)
            elif self.probe_rtt_done is not None and now >= self.probe_rtt_done:
                self.probe_rtt_min_stamp = now
                self._start_down(now)

    def _probe_rtt_cwnd(self) -> float:
        return max(self.PROBE_RTT_CWND_GAIN * self.bdp(), self.MIN_PIPE_CWND)

    def _set_control(self) -> None:
        bw = self.bw
        if bw > 0:
            rate = self.pacing_gain * bw * (1.0 - self.PACING_MARGIN)
            if self.full_bw_reached or rate > self.rate:
                self.rate = max(rate, 1.0)
        if self.state == "probe_rtt":
            cwnd = self._probe_rtt_cwnd()
        else:
            cwnd = max(self.cwnd_gain * self.bdp(), self.MIN_PIPE_CWND)
        cap = INF
        if self.state in ("down", "refill", "up"):
            cap = self.inflight_longterm
        elif self.state in ("cruise", "probe_rtt"):
            cap = self._inflight_with_headroom()
        cap = min(cap, self.inflight_shortterm)
        self.cwnd = max(min(cwnd, cap), self.MIN_PIPE_CWND)

    def current_cwnd(self) -> float:
        return self.cwnd
