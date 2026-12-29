"""Rolling BSE Sensex 1m/5m bar aggregator and anti-cluster cooldown state machine.

Pure stdlib, zero daily OR5 latch (supports mid-day restarts and --allow-reentry).
1m microstructure stats (ER15, VR5, BPV) are exposed strictly for shadow logging.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from enum import StrEnum

from algotrader.move_gate import Bar5m

_IST_TZ = timezone(timedelta(hours=5, minutes=30))
_SESSION_START_SEC = 9 * 3600 + 15 * 60  # 09:15 IST
_SESSION_END_SEC = 15 * 3600 + 30 * 60  # 15:30 IST
_OR5_BUCKET_MIN = 9 * 60 + 15  # 09:15..09:19:59 IST
_MAX_1M_BARS = 120
_MAX_5M_BARS = 60


@dataclass(frozen=True, slots=True)
class OhlcBar:
    """Immutable completed 1-minute or 5-minute Sensex spot OHLC bar."""

    bucket_min: int
    open: float
    high: float
    low: float
    close: float
    tick_count: int
    max_gap_sec: int


@dataclass(frozen=True, slots=True)
class ShadowMicro1m:
    """Shadow-only 1m Sensex microstructure metrics (never fed into Stage-1 spot ML)."""

    er_15m: float = 0.0
    vr_5m: float = 1.0
    bpv_30m_bps: float = 0.0
    rv_15m_bps: float = 0.0


@dataclass(frozen=True, slots=True)
class IntradayFeatureSnapshot:
    """Completed 5m rolling Sensex feature snapshot (strictly causal up to closed bar).

    `tod_min` is the bar-CLOSE decision minute (e.g. 560 = 09:20 IST for the 09:15-09:19:59 bar),
    matching training-time indexing in `move_gate_intraday.py` exactly.
    """

    bar: Bar5m
    tod_min: int
    rv_15m_bps: float
    rv_30m_bps: float
    rv_1h_bps: float
    rv_2h_bps: float
    prev_1h_range_bps: float
    rv_tod_so_far_bps: float
    dist_from_day_open_abs_bps: float
    cum_day_range_bps: float
    or5_range_bps: float
    signed_ret_15m_bps: float
    signed_ret_1h_bps: float
    bars_completed: int
    max_gap_sec: int
    shadow_1m: ShadowMicro1m
    has_gap: bool = False
    gap_bars: int = 0


class _OpenBar:
    __slots__ = ("bucket", "close", "high", "last_sec", "low", "max_gap_sec", "open", "ticks")

    def __init__(self, bucket: int, price: float, sec_of_day: int) -> None:
        self.bucket = bucket
        self.open = price
        self.high = price
        self.low = price
        self.close = price
        self.ticks = 1
        self.last_sec = sec_of_day
        self.max_gap_sec = 0

    def update(self, price: float, sec_of_day: int) -> None:
        if price > self.high:
            self.high = price
        if price < self.low:
            self.low = price
        self.ticks += 1
        if sec_of_day >= self.last_sec:
            gap = sec_of_day - self.last_sec
            if gap > self.max_gap_sec:
                self.max_gap_sec = gap
            self.close = price
            self.last_sec = sec_of_day


def _log_ret_bps(prev_px: float, cur_px: float) -> float:
    if prev_px <= 0.0 or cur_px <= 0.0:
        return 0.0
    return math.log(cur_px / prev_px) * 10_000.0


def _compute_shadow_1m(bars: deque[OhlcBar]) -> ShadowMicro1m:
    if len(bars) < 16:
        return ShadowMicro1m()
    tail = list(bars)
    rets = [
        _log_ret_bps(tail[i - 1].close, tail[i].close)
        if i > 0
        else _log_ret_bps(tail[0].open, tail[0].close)
        for i in range(len(tail))
    ]
    r15 = rets[-15:]
    rv15 = math.sqrt(sum(r * r for r in r15))
    c16 = [b.close for b in tail[-16:]]
    path_abs = sum(abs(c16[i] - c16[i - 1]) for i in range(1, len(c16)))
    er15 = abs(c16[-1] - c16[0]) / path_abs if path_abs > 1e-9 else 0.0

    r5 = [sum(r15[i : i + 5]) for i in range(len(r15) - 4)]
    mean1 = sum(r15) / len(r15)
    var1 = sum((r - mean1) ** 2 for r in r15) / len(r15)
    mean5 = sum(r5) / len(r5)
    var5 = sum((r - mean5) ** 2 for r in r5) / len(r5)
    vr5 = (var5 / (5.0 * var1)) if var1 > 1e-9 else 1.0

    bv_slice = rets[-31:-1] if len(rets) >= 31 else rets[:-1]
    if len(bv_slice) >= 2:
        n_bv = len(bv_slice)
        bv_sum = sum(abs(bv_slice[i] * bv_slice[i - 1]) for i in range(1, n_bv))
        bpv = math.sqrt((math.pi / 2.0) * (n_bv / max(n_bv - 1, 1)) * bv_sum)
    else:
        bpv = 0.0
    return ShadowMicro1m(er_15m=er15, vr_5m=vr5, bpv_30m_bps=bpv, rv_15m_bps=rv15)


class SensexIntradayBars:
    """Rolling Sensex spot 1m + 5m aggregator emitting strictly causal completed bars."""

    def __init__(self, trade_date: date) -> None:
        self._trade_date = trade_date
        self._open_1m: _OpenBar | None = None
        self._open_5m: _OpenBar | None = None
        self._last_emitted_1m = -1
        self._last_emitted_5m = -1
        self._bars_1m: deque[OhlcBar] = deque(maxlen=_MAX_1M_BARS)
        self._bars_5m: deque[OhlcBar] = deque(maxlen=_MAX_5M_BARS)
        self._rets_5m: deque[float] = deque(maxlen=_MAX_5M_BARS)
        self._day_open: float = 0.0
        self._day_high: float = 0.0
        self._day_low: float = 0.0
        self._or5_range_bps: float = 0.0
        self._cum_ret_sq: float = 0.0
        self._bars_done: int = 0
        self._prev_5m_close: float = 0.0
        self._last_snapshot: IntradayFeatureSnapshot | None = None

    @property
    def trade_date(self) -> date:
        return self._trade_date

    @property
    def last_snapshot(self) -> IntradayFeatureSnapshot | None:
        return self._last_snapshot

    @property
    def bars_1m_count(self) -> int:
        return len(self._bars_1m)

    @property
    def bars_5m_count(self) -> int:
        return self._bars_done

    @property
    def or5_range_bps(self) -> float:
        return self._or5_range_bps

    @property
    def latest_shadow_1m(self) -> ShadowMicro1m:
        return _compute_shadow_1m(self._bars_1m)

    def reset_for_date(self, trade_date: date) -> None:
        self.__init__(trade_date)

    def ingest_spot_tick(
        self,
        price_inr: float,
        ist_sec_of_day: int,
    ) -> tuple[OhlcBar | None, IntradayFeatureSnapshot | None]:
        """Update rolling bars; returns (completed_1m, completed_5m_snapshot) on roll."""
        if (
            not math.isfinite(price_inr)
            or price_inr <= 0.0
            or ist_sec_of_day < _SESSION_START_SEC
            or ist_sec_of_day >= _SESSION_END_SEC
        ):
            return None, None
        min_of_day = ist_sec_of_day // 60
        bucket_5m = (min_of_day // 5) * 5
        # Reject stale out-of-order ticks from already-closed buckets BEFORE updating day extrema.
        if min_of_day <= self._last_emitted_1m and bucket_5m <= self._last_emitted_5m:
            return None, None
        if self._open_5m is not None and bucket_5m < self._open_5m.bucket:
            return None, None

        if self._day_open <= 0.0:
            self._day_open = price_inr
            self._day_high = price_inr
            self._day_low = price_inr
        else:
            self._day_high = max(self._day_high, price_inr)
            self._day_low = min(self._day_low, price_inr)

        done_1m = self._roll_1m(min_of_day, price_inr, ist_sec_of_day)
        done_5m = self._roll_5m(bucket_5m, price_inr, ist_sec_of_day)
        return done_1m, done_5m

    def flush(self) -> tuple[OhlcBar | None, IntradayFeatureSnapshot | None]:
        """Finalize currently open 1m/5m bars once (idempotent against duplicate flushes)."""
        done_1m: OhlcBar | None = None
        if self._open_1m is not None and self._open_1m.bucket > self._last_emitted_1m:
            done_1m = self._finalize_1m(self._open_1m)
        self._open_1m = None
        done_5m: IntradayFeatureSnapshot | None = None
        if self._open_5m is not None and self._open_5m.bucket > self._last_emitted_5m:
            done_5m = self._finalize_5m(self._open_5m)
        self._open_5m = None
        return done_1m, done_5m

    def _roll_1m(self, bucket: int, price: float, sec: int) -> OhlcBar | None:
        if bucket <= self._last_emitted_1m:
            return None
        if self._open_1m is None:
            self._open_1m = _OpenBar(bucket, price, sec)
            return None
        if bucket == self._open_1m.bucket:
            self._open_1m.update(price, sec)
            return None
        if bucket < self._open_1m.bucket:
            return None
        completed = self._finalize_1m(self._open_1m)
        self._open_1m = _OpenBar(bucket, price, sec)
        return completed

    def _finalize_1m(self, bar: _OpenBar) -> OhlcBar:
        closed = OhlcBar(
            bucket_min=bar.bucket,
            open=bar.open,
            high=bar.high,
            low=bar.low,
            close=bar.close,
            tick_count=bar.ticks,
            max_gap_sec=bar.max_gap_sec,
        )
        self._last_emitted_1m = bar.bucket
        self._bars_1m.append(closed)
        return closed

    def _roll_5m(self, bucket: int, price: float, sec: int) -> IntradayFeatureSnapshot | None:
        if bucket <= self._last_emitted_5m:
            return None
        if self._open_5m is None:
            self._open_5m = _OpenBar(bucket, price, sec)
            return None
        if bucket == self._open_5m.bucket:
            self._open_5m.update(price, sec)
            return None
        if bucket < self._open_5m.bucket:
            return None
        snap = self._finalize_5m(self._open_5m)
        self._open_5m = _OpenBar(bucket, price, sec)
        return snap

    def _finalize_5m(self, bar: _OpenBar) -> IntradayFeatureSnapshot:
        ts_ist = datetime(
            self._trade_date.year,
            self._trade_date.month,
            self._trade_date.day,
            bar.bucket // 60,
            bar.bucket % 60,
            tzinfo=_IST_TZ,
        )
        closed_5m = Bar5m(ts_ist=ts_ist, open=bar.open, high=bar.high, low=bar.low, close=bar.close)
        ohlc_bar = OhlcBar(
            bucket_min=bar.bucket,
            open=bar.open,
            high=bar.high,
            low=bar.low,
            close=bar.close,
            tick_count=bar.ticks,
            max_gap_sec=bar.max_gap_sec,
        )
        gap_bars = (
            max(0, ((bar.bucket - self._last_emitted_5m) // 5) - 1)
            if self._last_emitted_5m >= 0
            else 0
        )
        has_gap = gap_bars > 0
        self._last_emitted_5m = bar.bucket
        ref_prev = self._prev_5m_close if self._bars_done > 0 else bar.open
        ret_bps = _log_ret_bps(ref_prev, bar.close)
        self._prev_5m_close = bar.close
        self._bars_5m.append(ohlc_bar)
        self._rets_5m.append(ret_bps)
        self._cum_ret_sq += ret_bps * ret_bps
        self._bars_done += 1

        if bar.bucket == _OR5_BUCKET_MIN and bar.open > 0.0:
            self._or5_range_bps = ((bar.high - bar.low) / bar.open) * 10_000.0

        rets = list(self._rets_5m)
        bars = list(self._bars_5m)
        rv_15m = math.sqrt(sum(r * r for r in rets[-3:]))
        rv_30m = math.sqrt(sum(r * r for r in rets[-6:]))
        rv_1h = math.sqrt(sum(r * r for r in rets[-12:]))
        rv_2h = math.sqrt(sum(r * r for r in rets[-24:]))
        last_12 = bars[-12:]
        hi_1h = max(b.high for b in last_12)
        lo_1h = min(b.low for b in last_12)
        prev_1h_rng = ((hi_1h - lo_1h) / max(bar.close, 1e-6)) * 10_000.0
        rv_tod = math.sqrt((self._cum_ret_sq / max(self._bars_done, 1)) * 12.0)
        dist_open = (abs(bar.close - self._day_open) / max(self._day_open, 1e-6)) * 10_000.0
        cum_rng = ((self._day_high - self._day_low) / max(self._day_open, 1e-6)) * 10_000.0
        sr_15m = sum(rets[-3:]) if len(rets) >= 3 else 0.0
        sr_1h = sum(rets[-12:]) if len(rets) >= 12 else 0.0

        snap = IntradayFeatureSnapshot(
            bar=closed_5m,
            tod_min=bar.bucket + 5,
            rv_15m_bps=rv_15m,
            rv_30m_bps=rv_30m,
            rv_1h_bps=rv_1h,
            rv_2h_bps=rv_2h,
            prev_1h_range_bps=prev_1h_rng,
            rv_tod_so_far_bps=rv_tod,
            dist_from_day_open_abs_bps=dist_open,
            cum_day_range_bps=cum_rng,
            or5_range_bps=self._or5_range_bps,
            signed_ret_15m_bps=sr_15m,
            signed_ret_1h_bps=sr_1h,
            bars_completed=self._bars_done,
            max_gap_sec=bar.max_gap_sec,
            shadow_1m=_compute_shadow_1m(self._bars_1m),
            has_gap=has_gap,
            gap_bars=gap_bars,
        )
        self._last_snapshot = snap
        return snap


class GatePhase(StrEnum):
    FLAT = "FLAT"
    PENDING = "PENDING"
    IN_POSITION = "IN_POSITION"
    COOLDOWN = "COOLDOWN"


@dataclass(frozen=True, slots=True)
class IntradayGateState:
    """Anti-cluster cooldown state (2h default matching label horizon)."""

    phase: GatePhase = GatePhase.FLAT
    cooldown_until_sec: int = 0
    trades_taken: int = 0


class IntradayGateStateMachine:
    """Prevents re-entering overlapping 2h signals or post-reversal whipsaws."""

    def __init__(self, cooldown_sec: int = 7200, max_trades_per_day: int = 1) -> None:
        if cooldown_sec < 0:
            raise ValueError(f"cooldown_sec must be >= 0, got {cooldown_sec}")
        if max_trades_per_day < 1:
            raise ValueError(f"max_trades_per_day must be >= 1, got {max_trades_per_day}")
        self._cooldown_sec = cooldown_sec
        self._max_trades = max_trades_per_day

    def seed_from_restored(
        self,
        *,
        trades_today: int,
        in_position: bool,
        last_closed_ist_sec: int,
        now_ist_sec: int = -1,
    ) -> IntradayGateState:
        """Restore trade cap and cooldown state cleanly after a mid-day process restart."""
        if in_position:
            return IntradayGateState(
                phase=GatePhase.IN_POSITION,
                cooldown_until_sec=0,
                trades_taken=max(1, trades_today),
            )
        if last_closed_ist_sec >= 0:
            until = last_closed_ist_sec + self._cooldown_sec
            if now_ist_sec < 0 or now_ist_sec < until:
                return IntradayGateState(
                    phase=GatePhase.COOLDOWN,
                    cooldown_until_sec=until,
                    trades_taken=max(0, trades_today),
                )
        return IntradayGateState(
            phase=GatePhase.FLAT,
            cooldown_until_sec=0,
            trades_taken=max(0, trades_today),
        )

    def can_enter(self, state: IntradayGateState, now_ist_sec: int) -> bool:
        if state.trades_taken >= self._max_trades:
            return False
        if state.phase in (GatePhase.PENDING, GatePhase.IN_POSITION):
            return False
        return not (state.phase is GatePhase.COOLDOWN and now_ist_sec < state.cooldown_until_sec)

    def on_signal(self, state: IntradayGateState, now_ist_sec: int) -> IntradayGateState:
        if not self.can_enter(state, now_ist_sec):
            return state
        return IntradayGateState(
            phase=GatePhase.PENDING,
            cooldown_until_sec=state.cooldown_until_sec,
            trades_taken=state.trades_taken,
        )

    def on_fill(self, state: IntradayGateState, *, target_trades: int = 0) -> IntradayGateState:
        next_trades = (
            max(state.trades_taken + 1, target_trades)
            if target_trades > 0
            else state.trades_taken + 1
        )
        if state.phase is GatePhase.IN_POSITION and state.trades_taken >= next_trades:
            return state
        return IntradayGateState(
            phase=GatePhase.IN_POSITION,
            cooldown_until_sec=state.cooldown_until_sec,
            trades_taken=next_trades,
        )

    def on_cancel_pending(self, state: IntradayGateState) -> IntradayGateState:
        """Release PENDING back to FLAT when an entry aborts/expires with zero fills."""
        if state.phase is not GatePhase.PENDING:
            return state
        return IntradayGateState(
            phase=GatePhase.FLAT,
            cooldown_until_sec=state.cooldown_until_sec,
            trades_taken=state.trades_taken,
        )

    def on_exit(self, state: IntradayGateState, now_ist_sec: int) -> IntradayGateState:
        return IntradayGateState(
            phase=GatePhase.COOLDOWN,
            cooldown_until_sec=now_ist_sec + self._cooldown_sec,
            trades_taken=state.trades_taken,
        )

    def on_tick(self, state: IntradayGateState, now_ist_sec: int) -> IntradayGateState:
        if state.phase is GatePhase.COOLDOWN and now_ist_sec >= state.cooldown_until_sec:
            return IntradayGateState(
                phase=GatePhase.FLAT,
                cooldown_until_sec=0,
                trades_taken=state.trades_taken,
            )
        return state
