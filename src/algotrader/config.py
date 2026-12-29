from __future__ import annotations

import ipaddress
import math
import os
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Literal

from algotrader.dynamic_pair import DynamicPairConfig
from algotrader.limit_ladder import LimitLadderConfig
from algotrader.premium_roll import TargetPremiumRollConfig

DEFAULT_PROFIT_LADDER_RUNGS: tuple[tuple[int, int], ...] = (
    (2000, 1000),
    (7000, 5000),
    (12000, 10000),
    (17000, 15000),
    (22000, 20000),
    (27000, 25000),
    (32000, 30000),
    (37000, 35000),
    (42000, 40000),
)


def parse_ist_time_sec(hhmmss: str) -> int:
    """Convert an 'HH:MM:SS' IST time string to integer seconds since midnight."""
    parts = hhmmss.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid IST time format '{hhmmss}'; expected HH:MM:SS")
    hours, minutes, seconds = (int(p) for p in parts)
    if not (0 <= hours <= 23 and 0 <= minutes <= 59 and 0 <= seconds <= 59):
        raise ValueError(f"Out-of-range IST time '{hhmmss}'")
    return hours * 3600 + minutes * 60 + seconds


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    lots: int = 1
    otm_offset_mode: Literal["points", "percent"] = "points"
    otm_offset_value: float = 500.0
    min_dte: int = 0
    max_dte: int = 7
    entry_start_ist: str = "09:20:00"
    entry_end_ist: str = "09:30:00"
    squareoff_ist: str = "15:10:00"
    expiry_day_squareoff_ist: str = "12:00:00"
    balance_premium_max_steps: int = 0
    balance_premium_max_skew_bps: int = 2500
    stagnation_check_sec: int | None = None
    stagnation_min_spot_move_bps: int = 25
    stagnation_max_loss_bps: int = 1500
    stagnation_max_profit_bps: int = 1500
    sl_pct: float = 0.50
    sl_limit_buffer_bps: int = 500
    sl_limit_min_ticks: int = 2
    sl_fill_grace_ns: int = 1_500_000_000
    tp_multiplier: float | None = None
    tp_anchor: Literal["entry", "post_entry_low"] = "entry"
    tp_near_bps: int = 0
    tp_confirm_on_bid: bool = False
    close_loser_on_winner_tp: bool = False
    trail_mode: Literal["continuous", "step_ladder"] = "continuous"
    exit_profile: Literal["leg_default", "comb50_no_r1"] = "leg_default"
    combined_sl_pct: float | None = None
    max_hold_sec: int | None = None
    profit_ladder_rungs: tuple[tuple[int, int], ...] = DEFAULT_PROFIT_LADDER_RUNGS
    trail_activate_pct: float | None = None
    trail_activation_mode: Literal["pct", "net_breakeven"] = "pct"
    min_net_profit_paise: int = 0
    trail_distance_pct: float = 0.25
    trail_step_ticks: int = 4
    trail_modify_cooldown_ns: int = 500_000_000
    loser_tighten_on_winner_rung: bool = False
    loser_tighten_drop_bps: int = 1000
    sl_trigger_basis: Literal["ltp", "bid"] = "ltp"
    move_winner_sl_to_cost: bool = True
    move_to_cost_mode: Literal["leg_entry", "net_breakeven"] = "leg_entry"
    allow_reentry: bool = False
    reentry_cooldown_sec: int = 300
    max_order_qty: int = 1000
    min_option_premium_paise: int = 500
    max_bid_ask_spread_bps: int = 1000
    require_bid_ask_quotes: bool = False
    entry_order_type: Literal["MARKET", "LIMIT"] = "MARKET"
    entry_limit_slippage_bps: int = 100
    exit_order_type: Literal["MARKET", "LIMIT"] = "MARKET"
    exit_limit_slippage_bps: int = 200
    max_exit_retries: int = 3
    allow_raw_market_orders: bool = True
    limit_ladder: LimitLadderConfig = field(default_factory=LimitLadderConfig)
    entry_mode: Literal["immediate", "dynamic_buy_stop", "target_premium_roll"] = "immediate"
    dynamic_pair: DynamicPairConfig | None = None
    premium_roll: TargetPremiumRollConfig | None = None
    ltp_max_age_ns: int = 10_000_000_000

    # Precomputed integer hot-path thresholds (derived in __post_init__).
    entry_start_sec: int = field(init=False)
    entry_end_sec: int = field(init=False)
    squareoff_sec: int = field(init=False)
    expiry_day_squareoff_sec: int = field(init=False)
    sl_bps: int = field(init=False)
    tp_bps: int = field(init=False)
    trail_activate_bps: int = field(init=False)
    trail_distance_bps: int = field(init=False)

    def __post_init__(self) -> None:
        self._validate_fields()
        start_sec = parse_ist_time_sec(self.entry_start_ist)
        end_sec = parse_ist_time_sec(self.entry_end_ist)
        sq_sec = parse_ist_time_sec(self.squareoff_ist)
        exp_sq_sec = parse_ist_time_sec(self.expiry_day_squareoff_ist)
        if not (start_sec <= end_sec < sq_sec):
            raise ValueError("Invalid time ordering: require entry_start <= entry_end < squareoff")
        if not (end_sec < exp_sq_sec <= sq_sec):
            raise ValueError("Require entry_end < expiry_day_squareoff <= squareoff")

        object.__setattr__(self, "entry_start_sec", start_sec)
        object.__setattr__(self, "entry_end_sec", end_sec)
        object.__setattr__(self, "squareoff_sec", sq_sec)
        object.__setattr__(self, "expiry_day_squareoff_sec", exp_sq_sec)
        sl_bps = round(self.sl_pct * 10_000)
        if not (1 <= sl_bps < 10_000):
            raise ValueError(f"sl_pct must be strictly between 0 and 1; got {self.sl_pct}")
        trail_dist_bps = round(self.trail_distance_pct * 10_000)
        if trail_dist_bps < 1:
            raise ValueError(
                f"trail_distance_pct too small ({self.trail_distance_pct}); rounds below 1 bps"
            )
        object.__setattr__(self, "sl_bps", sl_bps)
        object.__setattr__(
            self,
            "tp_bps",
            round(self.tp_multiplier * 10_000) if self.tp_multiplier is not None else 0,
        )
        object.__setattr__(
            self,
            "trail_activate_bps",
            round(self.trail_activate_pct * 10_000) if self.trail_activate_pct is not None else 0,
        )
        object.__setattr__(self, "trail_distance_bps", trail_dist_bps)

    def effective_squareoff_sec(self, is_expiry_day: bool) -> int:
        return self.expiry_day_squareoff_sec if is_expiry_day else self.squareoff_sec

    def _validate_fields(self) -> None:
        self._validate_entry_and_dte()
        self._validate_stagnation()
        self._validate_stops_and_exits()

    def _validate_stagnation(self) -> None:
        if self.stagnation_check_sec is not None and self.stagnation_check_sec <= 0:
            raise ValueError("stagnation_check_sec must be > 0")
        if (
            self.stagnation_min_spot_move_bps < 0
            or self.stagnation_max_loss_bps < 0
            or self.stagnation_max_profit_bps < 0
        ):
            raise ValueError("stagnation thresholds must be non-negative")

    def _validate_entry_and_dte(self) -> None:
        if self.lots < 1:
            raise ValueError(f"lots must be >= 1, got {self.lots}")
        if self.otm_offset_mode not in ("points", "percent"):
            raise ValueError(f"Invalid otm_offset_mode: {self.otm_offset_mode}")
        if not math.isfinite(self.otm_offset_value) or self.otm_offset_value < 0:
            raise ValueError(f"otm_offset_value must be finite >= 0, got {self.otm_offset_value}")
        if self.min_dte < 0 or self.max_dte < self.min_dte:
            raise ValueError(f"Invalid DTE range [{self.min_dte}, {self.max_dte}]")
        if self.balance_premium_max_steps < 0 or self.balance_premium_max_skew_bps < 0:
            raise ValueError("balance_premium bounds must be non-negative")
        if self.min_option_premium_paise <= 0 or self.max_bid_ask_spread_bps < 0:
            raise ValueError("Premium/spread bounds must be positive/non-negative")
        self._validate_entry_order_modes()

    def _validate_entry_order_modes(self) -> None:
        if self.entry_order_type not in ("MARKET", "LIMIT"):
            raise ValueError(f"Invalid entry_order_type: {self.entry_order_type}")
        if not (0 <= self.entry_limit_slippage_bps < 10_000):
            raise ValueError("entry_limit_slippage_bps must be in [0, 10000)")
        if self.entry_mode not in ("immediate", "dynamic_buy_stop", "target_premium_roll"):
            raise ValueError(f"Invalid entry_mode: {self.entry_mode}")
        if self.entry_mode == "dynamic_buy_stop" and self.dynamic_pair is None:
            raise ValueError("dynamic_pair config is required when entry_mode='dynamic_buy_stop'")
        if self.entry_mode == "target_premium_roll" and self.premium_roll is None:
            raise ValueError(
                "premium_roll config is required when entry_mode='target_premium_roll'"
            )
        if not self.allow_raw_market_orders and (
            self.entry_order_type == "MARKET" or self.exit_order_type == "MARKET"
        ):
            raise ValueError(
                "allow_raw_market_orders=False requires LIMIT entry_order_type and exit_order_type"
            )

    def _validate_stops_and_exits(self) -> None:
        if not math.isfinite(self.sl_pct) or not (0.0 < self.sl_pct < 1.0):
            raise ValueError(f"sl_pct must be in (0, 1), got {self.sl_pct}")
        if not (0 <= self.sl_limit_buffer_bps < 10_000):
            raise ValueError("sl_limit_buffer_bps must be in [0, 10000)")
        if self.sl_limit_min_ticks < 1 or self.sl_fill_grace_ns < 0:
            raise ValueError("sl_limit_min_ticks >= 1 and sl_fill_grace_ns >= 0 required")
        if self.tp_multiplier is not None and (
            not math.isfinite(self.tp_multiplier) or self.tp_multiplier <= 1.0
        ):
            raise ValueError(f"tp_multiplier must be finite > 1.0, got {self.tp_multiplier}")
        self._validate_trail_and_exit_bounds()

    def _validate_profit_ladder_rungs(self) -> None:
        if not self.profit_ladder_rungs:
            raise ValueError("profit_ladder_rungs must be non-empty")
        prev_trig = -1
        prev_lock = -1
        for trig_bps, lock_bps in self.profit_ladder_rungs:
            if (
                isinstance(trig_bps, bool)
                or isinstance(lock_bps, bool)
                or not isinstance(trig_bps, int)
                or not isinstance(lock_bps, int)
                or lock_bps < 0
                or trig_bps <= lock_bps
            ):
                raise ValueError(f"Invalid ladder rung ({trig_bps!r}, {lock_bps!r})")
            if trig_bps <= prev_trig or lock_bps < prev_lock:
                raise ValueError("profit_ladder_rungs must be strictly increasing")
            prev_trig, prev_lock = trig_bps, lock_bps

    def _validate_exit_profile(self) -> None:
        if self.exit_profile not in ("leg_default", "comb50_no_r1"):
            raise ValueError(f"Invalid exit_profile: {self.exit_profile}")
        if self.combined_sl_pct is not None and (
            not math.isfinite(self.combined_sl_pct) or not (0.0 < self.combined_sl_pct < 1.0)
        ):
            raise ValueError(f"combined_sl_pct must be in (0, 1), got {self.combined_sl_pct}")
        if self.max_hold_sec is not None and (
            isinstance(self.max_hold_sec, bool) or self.max_hold_sec <= 0
        ):
            raise ValueError(f"max_hold_sec must be a positive int, got {self.max_hold_sec!r}")
        if self.exit_profile == "comb50_no_r1":
            comb_sl = 0.50 if self.combined_sl_pct is None else self.combined_sl_pct
            object.__setattr__(self, "combined_sl_pct", comb_sl)
            if self.max_hold_sec is None:
                object.__setattr__(self, "max_hold_sec", 7200)
            if self.sl_pct <= comb_sl:
                raise ValueError(
                    f"exit_profile='comb50_no_r1' requires catastrophic leg sl_pct > "
                    f"combined_sl_pct ({comb_sl}), got sl_pct={self.sl_pct} "
                    f"(pass e.g. --sl-pct 0.90)"
                )

    def _validate_sell_mode_bounds(self) -> None:
        if self.tp_anchor not in ("entry", "post_entry_low"):
            raise ValueError(f"Invalid tp_anchor: {self.tp_anchor}")
        if not (0 <= self.tp_near_bps < 5_000):
            raise ValueError("tp_near_bps must be in [0, 5000)")
        self._validate_exit_profile()
        if self.trail_mode not in ("continuous", "step_ladder"):
            raise ValueError(f"Invalid trail_mode: {self.trail_mode}")
        self._validate_profit_ladder_rungs()
        if not (1 <= self.loser_tighten_drop_bps < 10_000):
            raise ValueError("loser_tighten_drop_bps must be in [1, 10000)")
        if self.trail_activation_mode not in ("pct", "net_breakeven"):
            raise ValueError(f"Invalid trail_activation_mode: {self.trail_activation_mode}")
        if self.min_net_profit_paise < 0:
            raise ValueError("min_net_profit_paise must be >= 0")
        if self.sl_trigger_basis not in ("ltp", "bid"):
            raise ValueError(f"Invalid sl_trigger_basis: {self.sl_trigger_basis}")
        if self.move_to_cost_mode not in ("leg_entry", "net_breakeven"):
            raise ValueError(f"Invalid move_to_cost_mode: {self.move_to_cost_mode}")

    def _validate_trail_and_exit_bounds(self) -> None:
        if self.trail_activate_pct is not None and (
            not math.isfinite(self.trail_activate_pct) or self.trail_activate_pct <= 0.0
        ):
            raise ValueError("trail_activate_pct must be finite > 0")
        if not math.isfinite(self.trail_distance_pct) or not (0.0 < self.trail_distance_pct < 1.0):
            raise ValueError("trail_distance_pct must be in (0, 1)")
        self._validate_sell_mode_bounds()
        if self.trail_step_ticks < 1 or self.max_exit_retries < 1:
            raise ValueError("trail_step_ticks >= 1 and max_exit_retries >= 1 required")
        if self.trail_modify_cooldown_ns < 0 or self.ltp_max_age_ns < 0:
            raise ValueError("trail_modify_cooldown_ns and ltp_max_age_ns must be >= 0")
        if self.reentry_cooldown_sec < 0 or self.max_order_qty <= 0:
            raise ValueError("reentry_cooldown_sec >= 0 and max_order_qty > 0 required")
        if self.exit_order_type not in ("MARKET", "LIMIT") or not (
            0 <= self.exit_limit_slippage_bps < 10_000
        ):
            raise ValueError(f"Invalid exit order settings: {self.exit_order_type}")


@dataclass(frozen=True, slots=True)
class CostConfig:
    """BSE F&O transaction cost parameters in integer paise and parts-per-million (ppm)."""

    brokerage_per_order_paise: int = 2000  # Rs 20 flat per executed order
    stt_sell_ppm: int = 1500  # 0.15% on option sell turnover (effective 01-Apr-2026)
    exchange_txn_ppm: int = 325  # 0.0325% BSE options txn fee (355 ppm from 01-Jan-2027)
    sebi_turnover_ppm: int = 1  # Rs 10 per crore
    stamp_duty_buy_ppm: int = 30  # 0.003% on buy turnover
    gst_bps: int = 1800  # 18% GST on brokerage + exchange + SEBI fees
    slippage_bps: int = 25  # 0.25% default simulated slippage
    slippage_ticks: int = 1

    def __post_init__(self) -> None:
        for name, val in (
            ("brokerage_per_order_paise", self.brokerage_per_order_paise),
            ("stt_sell_ppm", self.stt_sell_ppm),
            ("exchange_txn_ppm", self.exchange_txn_ppm),
            ("sebi_turnover_ppm", self.sebi_turnover_ppm),
            ("stamp_duty_buy_ppm", self.stamp_duty_buy_ppm),
            ("gst_bps", self.gst_bps),
            ("slippage_bps", self.slippage_bps),
            ("slippage_ticks", self.slippage_ticks),
        ):
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise ValueError(f"CostConfig.{name} must be a non-negative int, got {val!r}")
        for name, val in (
            ("stt_sell_ppm", self.stt_sell_ppm),
            ("exchange_txn_ppm", self.exchange_txn_ppm),
            ("sebi_turnover_ppm", self.sebi_turnover_ppm),
            ("stamp_duty_buy_ppm", self.stamp_duty_buy_ppm),
        ):
            if val >= 1_000_000:
                raise ValueError(f"CostConfig.{name} must be < 1_000_000 ppm, got {val}")
        for name, val in (("gst_bps", self.gst_bps), ("slippage_bps", self.slippage_bps)):
            if val >= 10_000:
                raise ValueError(f"CostConfig.{name} must be < 10_000 bps, got {val}")

    @staticmethod
    def _statutory_stt_ppm(trade_date: date) -> int:
        if trade_date >= date(2026, 4, 1):
            return 1500
        if trade_date >= date(2024, 10, 1):
            return 1000
        return 625

    @classmethod
    def for_trade_date(cls, trade_date: date) -> CostConfig:
        """Return CostConfig with date-effective BSE txn & Finance Act STT schedule."""
        txn_ppm = 355 if trade_date >= date(2027, 1, 1) else 325
        return cls(exchange_txn_ppm=txn_ppm, stt_sell_ppm=cls._statutory_stt_ppm(trade_date))

    def for_date(self, trade_date: date) -> CostConfig:
        """Apply date-effective statutory rates only to fields still at class defaults."""
        updates: dict[str, int] = {}
        if self.exchange_txn_ppm in (325, 355):
            updates["exchange_txn_ppm"] = 355 if trade_date >= date(2027, 1, 1) else 325
        if self.stt_sell_ppm in (625, 1000, 1500):
            updates["stt_sell_ppm"] = self._statutory_stt_ppm(trade_date)
        return replace(self, **updates) if updates else self


@dataclass(frozen=True, slots=True)
class RiskConfig:
    max_ops: int = 8  # Must stay strictly below exchange 10 OPS retail cap
    max_daily_loss_paise: int = 500_000  # Rs 5,000 daily loss halt
    max_trades_per_day: int = 1
    max_combined_premium_paise: int = 2_000_000
    expected_static_ipv4: str | None = None
    expected_static_ipv6: str | None = None
    require_static_ip_for_live: bool = True
    kill_switch_file: str = "KILL_SWITCH"
    quote_max_age_ns: int = 5_000_000_000

    def __post_init__(self) -> None:
        if not (1 <= self.max_ops <= 9):
            raise ValueError(f"max_ops must be in [1, 9] (< 10 OPS cap), got {self.max_ops}")
        if self.max_daily_loss_paise <= 0:
            raise ValueError("max_daily_loss_paise must be > 0")
        if self.max_trades_per_day < 1:
            raise ValueError("max_trades_per_day must be >= 1")
        if self.max_combined_premium_paise <= 0:
            raise ValueError("max_combined_premium_paise must be > 0")
        if not self.kill_switch_file.strip():
            raise ValueError("kill_switch_file must be a non-empty path")
        if self.quote_max_age_ns <= 0:
            raise ValueError("quote_max_age_ns must be > 0")
        if self.expected_static_ipv4 is not None:
            ipaddress.IPv4Address(self.expected_static_ipv4.strip())
        if self.expected_static_ipv6 is not None:
            ipaddress.IPv6Address(self.expected_static_ipv6.strip())


@dataclass(frozen=True, slots=True)
class BrokerConfig:
    api_key: str = field(default="", repr=False)
    client_code: str = field(default="", repr=False)
    pin: str = field(default="", repr=False)
    totp_secret: str = field(default="", repr=False)
    scrip_master_cache_path: str = "data/scrip_master_bfo.json"
    state_db_path: str = "data/algotrader_state.json"
    ws_reconnect_base_sec: float = 1.0
    ws_reconnect_max_sec: float = 30.0
    ws_ping_timeout_sec: float = 5.0
    ws_stale_timeout_sec: float = 15.0
    rest_fallback_after_sec: float = 5.0
    ip_recheck_interval_sec: float = 60.0
    use_ipv6_endpoint: bool = False
    product_type: Literal["INTRADAY", "CARRYFORWARD"] = "INTRADAY"

    def __post_init__(self) -> None:
        for val in (
            self.ws_reconnect_base_sec,
            self.ws_reconnect_max_sec,
            self.ws_ping_timeout_sec,
            self.ws_stale_timeout_sec,
            self.rest_fallback_after_sec,
            self.ip_recheck_interval_sec,
        ):
            if not math.isfinite(val) or val <= 0:
                raise ValueError("BrokerConfig timeout/interval settings must be finite > 0")
        if self.ws_reconnect_max_sec < self.ws_reconnect_base_sec:
            raise ValueError("ws_reconnect_max_sec must be >= ws_reconnect_base_sec")
        if self.product_type not in ("INTRADAY", "CARRYFORWARD"):
            raise ValueError(
                f"product_type must be 'INTRADAY' or 'CARRYFORWARD', got {self.product_type!r}"
            )


def _strip_env_quotes(value: str) -> str:
    stripped = value.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in ('"', "'"):
        return stripped[1:-1]
    return stripped


def _parse_env_file(path: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    if not path.exists():
        return parsed
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        parsed[key.strip()] = _strip_env_quotes(val)
    return parsed


def load_broker_config_from_env(
    env_file: str | Path | None = ".env",
) -> tuple[BrokerConfig, str | None]:
    """Load Angel One SmartAPI credentials & static IP from OS env or .env file."""
    file_vars = _parse_env_file(Path(env_file)) if env_file is not None else {}

    def _get(name: str, default: str = "") -> str:
        if name in os.environ:
            return os.environ[name]
        return file_vars.get(name, default)

    static_ip = _get("ANGEL_STATIC_IPV4").strip() or None
    use_v6_raw = _get("ANGEL_USE_IPV6_ENDPOINT", "false").strip().lower()
    use_ipv6 = use_v6_raw in ("1", "true", "yes", "on")
    product_raw = _get("ANGEL_PRODUCT_TYPE", "INTRADAY").strip().upper() or "INTRADAY"
    product_type: Literal["INTRADAY", "CARRYFORWARD"]
    if product_raw == "INTRADAY":
        product_type = "INTRADAY"
    elif product_raw == "CARRYFORWARD":
        product_type = "CARRYFORWARD"
    else:
        raise ValueError(f"product_type must be 'INTRADAY' or 'CARRYFORWARD', got {product_raw!r}")
    cfg = BrokerConfig(
        api_key=_get("ANGEL_API_KEY"),
        client_code=_get("ANGEL_CLIENT_CODE"),
        pin=_get("ANGEL_PIN"),
        totp_secret=_get("ANGEL_TOTP_SECRET"),
        scrip_master_cache_path=_get("ALGOTRADER_SCRIP_MASTER", "data/scrip_master_bfo.json"),
        state_db_path=_get("ALGOTRADER_STATE_PATH", "data/algotrader_state.json"),
        use_ipv6_endpoint=use_ipv6,
        product_type=product_type,
    )
    return cfg, static_ip


def load_static_ips_from_env(
    env_file: str | Path | None = ".env",
) -> tuple[str | None, str | None]:
    """Load (ANGEL_STATIC_IPV4, ANGEL_STATIC_IPV6) from OS env or .env file."""
    file_vars = _parse_env_file(Path(env_file)) if env_file is not None else {}
    v4_raw = (
        os.environ["ANGEL_STATIC_IPV4"]
        if "ANGEL_STATIC_IPV4" in os.environ
        else file_vars.get("ANGEL_STATIC_IPV4", "")
    )
    v6_raw = (
        os.environ["ANGEL_STATIC_IPV6"]
        if "ANGEL_STATIC_IPV6" in os.environ
        else file_vars.get("ANGEL_STATIC_IPV6", "")
    )
    v4 = v4_raw.strip()
    v6 = v6_raw.strip()
    return (v4 or None), (v6 or None)
