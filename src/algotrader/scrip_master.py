from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from algotrader.models import OptionContract, OptionType

_EXPIRY_FORMATS = ("%d%b%Y", "%Y-%m-%d", "%d-%b-%Y")
_MAX_SCRIP_MASTER_BYTES = 250 * 1024 * 1024


def parse_expiry_date(raw: str) -> date:
    """Parse Angel One ScripMaster expiry strings such as '17DEC2026'."""
    cleaned = raw.strip().upper()
    for fmt in _EXPIRY_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized expiry date format: '{raw}'")


def _parse_strike_paise(raw_strike: object) -> int:
    if raw_strike is None or isinstance(raw_strike, bool):
        raise ValueError(f"Invalid strike value: {raw_strike!r}")
    val = float(str(raw_strike))
    if not math.isfinite(val):
        raise ValueError(f"Non-finite strike value: {raw_strike!r}")
    return round(val)


def _parse_tick_size_paise(raw_tick: object) -> int:
    if raw_tick is None or isinstance(raw_tick, bool):
        return 5
    val = float(str(raw_tick))
    if not math.isfinite(val) or val <= 0:
        return 5
    # Values < 1.0 represent rupees (0.05 -> 5 paise); >= 1.0 already represent paise.
    rounded = round(val * 100) if val < 1.0 else round(val)
    return rounded if rounded > 0 else 5


def _infer_option_type(symbol: str) -> OptionType | None:
    upper = symbol.strip().upper()
    if upper.endswith("CE"):
        return OptionType.CE
    if upper.endswith("PE"):
        return OptionType.PE
    return None


class SensexScripMaster:
    """Fast O(log N) Sensex BFO option chain lookup with dynamic lot sizes."""

    def __init__(
        self,
        contracts_by_expiry: dict[date, dict[tuple[int, OptionType], OptionContract]],
        ce_strikes_by_expiry: dict[date, list[int]],
        pe_strikes_by_expiry: dict[date, list[int]],
        token_map: dict[str, OptionContract],
    ) -> None:
        self._contracts_by_expiry = contracts_by_expiry
        self._ce_strikes_by_expiry = ce_strikes_by_expiry
        self._pe_strikes_by_expiry = pe_strikes_by_expiry
        self._token_map = token_map
        self._sorted_expiries = sorted(contracts_by_expiry.keys())

    @property
    def contract_count(self) -> int:
        return len(self._token_map)

    def get_by_token(self, token: str) -> OptionContract | None:
        return self._token_map.get(token)

    @classmethod
    def from_json_file(cls, path: str | Path) -> SensexScripMaster:
        file_path = Path(path)
        if file_path.stat().st_size > _MAX_SCRIP_MASTER_BYTES:
            raise ValueError(f"ScripMaster file exceeds {_MAX_SCRIP_MASTER_BYTES} bytes")
        raw_text = file_path.read_text(encoding="utf-8")
        records = json.loads(raw_text)
        if not isinstance(records, list):
            raise ValueError("ScripMaster JSON root must be a list of contract records")
        return cls.from_records(records)

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, object]]) -> SensexScripMaster:
        by_expiry: dict[date, dict[tuple[int, OptionType], OptionContract]] = {}
        ce_sets: dict[date, set[int]] = {}
        pe_sets: dict[date, set[int]] = {}
        token_map: dict[str, OptionContract] = {}

        for row in records:
            contract = cls._parse_sensex_row(row)
            if contract is None:
                continue
            exp_date = date.fromisoformat(contract.expiry)
            by_expiry.setdefault(exp_date, {})[(contract.strike_paise, contract.option_type)] = (
                contract
            )
            target_set = ce_sets if contract.option_type is OptionType.CE else pe_sets
            target_set.setdefault(exp_date, set()).add(contract.strike_paise)
            token_map[contract.token] = contract

        return cls(
            by_expiry,
            {exp: sorted(strikes) for exp, strikes in ce_sets.items()},
            {exp: sorted(strikes) for exp, strikes in pe_sets.items()},
            token_map,
        )

    @staticmethod
    def _parse_sensex_row(row: Mapping[str, object]) -> OptionContract | None:
        if (
            row.get("exch_seg") != "BFO"
            or row.get("instrumenttype") != "OPTIDX"
            or row.get("name") != "SENSEX"
        ):
            return None

        symbol = str(row.get("symbol") or "").strip()
        opt_type = _infer_option_type(symbol)
        expiry_raw = str(row.get("expiry") or "").strip()
        token_raw = row.get("token")
        strike_raw = row.get("strike")
        lot_raw = row.get("lotsize")
        if opt_type is None or not expiry_raw or token_raw is None:
            return None
        if strike_raw is None or lot_raw is None:
            return None

        exp_date = parse_expiry_date(expiry_raw)
        strike_paise = _parse_strike_paise(strike_raw)
        lot_val = float(str(lot_raw))
        if not math.isfinite(lot_val):
            return None
        lot_size = round(lot_val)
        if lot_size <= 0 or strike_paise <= 0:
            return None

        freeze_raw = row.get("freeze_qty")
        if freeze_raw not in (None, ""):
            freeze_val = float(str(freeze_raw))
            freeze_qty = round(freeze_val) if math.isfinite(freeze_val) and freeze_val > 0 else 1000
        else:
            freeze_qty = 1000
        if freeze_qty <= 0:
            freeze_qty = 1000

        return OptionContract(
            symbol=symbol,
            token=str(token_raw),
            expiry=exp_date.isoformat(),
            strike_paise=strike_paise,
            option_type=opt_type,
            lot_size=lot_size,
            tick_size_paise=_parse_tick_size_paise(row.get("tick_size")),
            exchange="BFO",
            freeze_qty=freeze_qty,
        )

    def select_expiry(self, today: date, min_dte: int = 0, max_dte: int = 7) -> date:
        """Pick the nearest Sensex option expiry within [min_dte, max_dte]."""
        for exp in self._sorted_expiries:
            dte = (exp - today).days
            if min_dte <= dte <= max_dte:
                return exp
        raise LookupError(
            f"No Sensex BFO expiry found for {today} within DTE [{min_dte}, {max_dte}]"
        )

    @staticmethod
    def _pick_nearest_strike(
        strikes: list[int],
        idx: int,
        target_paise: int,
        *,
        tie_high: bool,
    ) -> int:
        if idx == 0:
            return strikes[0]
        if idx >= len(strikes):
            return strikes[-1]
        before = strikes[idx - 1]
        after = strikes[idx]
        if tie_high:
            return after if (after - target_paise) <= (target_paise - before) else before
        return before if (target_paise - before) <= (after - target_paise) else after

    @staticmethod
    def _nearest_strike(
        strikes: list[int],
        target_paise: int,
        direction: Literal["ge", "le", "nearest", "nearest_out_high"],
    ) -> int:
        if not strikes:
            raise LookupError("No strikes available for expiry")
        idx = bisect_left(strikes, target_paise)
        if direction == "ge":
            if idx >= len(strikes):
                raise LookupError(f"No strike >= {target_paise} on chain")
            return strikes[idx]
        if direction == "le":
            if idx < len(strikes) and strikes[idx] == target_paise:
                return strikes[idx]
            if idx == 0:
                raise LookupError(f"No strike <= {target_paise} on chain")
            return strikes[idx - 1]
        if direction in ("nearest", "nearest_out_high"):
            return SensexScripMaster._pick_nearest_strike(
                strikes, idx, target_paise, tie_high=(direction == "nearest_out_high")
            )
        raise ValueError(f"Invalid strike direction: {direction}")

    def select_strangle_contracts(
        self,
        expiry: date,
        spot_paise: int,
        offset_mode: Literal["points", "percent"],
        offset_value: float,
    ) -> tuple[OptionContract, OptionContract]:
        """Select symmetric OTM Call (above spot) and Put (below spot) contracts."""
        if expiry not in self._contracts_by_expiry:
            raise LookupError(f"Expiry {expiry.isoformat()} not found in Sensex ScripMaster")
        if spot_paise <= 0:
            raise ValueError(f"spot_paise must be > 0, got {spot_paise}")

        if offset_mode == "points":
            offset_paise = round(offset_value * 100.0)
        elif offset_mode == "percent":
            offset_paise = round(spot_paise * (offset_value / 100.0))
        else:
            raise ValueError(f"Invalid offset_mode: {offset_mode}")

        ce_strikes = self._ce_strikes_by_expiry.get(expiry, [])
        pe_strikes = self._pe_strikes_by_expiry.get(expiry, [])
        chain = self._contracts_by_expiry[expiry]

        ce_strike = self._nearest_strike(ce_strikes, spot_paise + offset_paise, "nearest_out_high")
        pe_strike = self._nearest_strike(pe_strikes, spot_paise - offset_paise, "nearest")

        # Ensure OTM ordering if offset > 0 and strikes allow it.
        if offset_paise > 0 and ce_strike <= spot_paise:
            ce_strike = self._nearest_strike(ce_strikes, spot_paise + 1, "ge")
        if offset_paise > 0 and pe_strike >= spot_paise:
            pe_strike = self._nearest_strike(pe_strikes, spot_paise - 1, "le")

        ce_contract = chain.get((ce_strike, OptionType.CE))
        pe_contract = chain.get((pe_strike, OptionType.PE))
        if ce_contract is None or pe_contract is None:
            raise LookupError(
                f"Missing CE/PE contract at strikes ({ce_strike}, {pe_strike}) for {expiry}"
            )
        return ce_contract, pe_contract

    def select_balanced_strangle_contracts(
        self,
        expiry: date,
        spot_paise: int,
        offset_mode: Literal["points", "percent"],
        offset_value: float,
        ltp_by_token: Mapping[str, int],
        max_adjust_steps: int = 2,
        max_skew_bps: int = 2500,
        min_option_premium_paise: int = 0,
        *,
        bid_ask_by_token: Mapping[str, tuple[int, int]] | None = None,
        max_spread_bps: int = 0,
    ) -> tuple[OptionContract, OptionContract]:
        """Anchor at equal spot distance, then nudge within steps to balance CE/PE premiums."""
        base_ce, base_pe = self.select_strangle_contracts(
            expiry, spot_paise, offset_mode, offset_value
        )
        if max_adjust_steps <= 0:
            return base_ce, base_pe

        ce_ltp = ltp_by_token.get(base_ce.token, 0)
        pe_ltp = ltp_by_token.get(base_pe.token, 0)
        if ce_ltp <= 0 or pe_ltp <= 0:
            if bid_ask_by_token is not None and max_spread_bps > 0:
                raise LookupError("Missing live LTP quote for base strangle contracts")
            return base_ce, base_pe

        base_ok = (
            ce_ltp >= min_option_premium_paise
            and pe_ltp >= min_option_premium_paise
            and self._is_spread_acceptable(base_ce.token, bid_ask_by_token, max_spread_bps)
            and self._is_spread_acceptable(base_pe.token, bid_ask_by_token, max_spread_bps)
        )
        hi = max(ce_ltp, pe_ltp)
        skew_bps = (abs(ce_ltp - pe_ltp) * 10_000) // hi
        if base_ok and skew_bps <= max_skew_bps:
            return base_ce, base_pe

        ce_strikes = self._ce_strikes_by_expiry[expiry]
        pe_strikes = self._pe_strikes_by_expiry[expiry]
        chain = self._contracts_by_expiry[expiry]
        ce_idx = bisect_left(ce_strikes, base_ce.strike_paise)
        pe_idx = bisect_left(pe_strikes, base_pe.strike_paise)

        ce_cands = self._otm_candidates(
            ce_strikes,
            ce_idx,
            max_adjust_steps,
            OptionType.CE,
            spot_paise,
            chain,
            ltp_by_token,
            min_option_premium_paise,
            bid_ask_by_token=bid_ask_by_token,
            max_spread_bps=max_spread_bps,
        )
        pe_cands = self._otm_candidates(
            pe_strikes,
            pe_idx,
            max_adjust_steps,
            OptionType.PE,
            spot_paise,
            chain,
            ltp_by_token,
            min_option_premium_paise,
            bid_ask_by_token=bid_ask_by_token,
            max_spread_bps=max_spread_bps,
        )
        best_pair: tuple[OptionContract, OptionContract] | None = None
        best_score: tuple[int, int, int, int] | None = None
        for d_ce, inw_ce, cand_ce in ce_cands:
            for d_pe, inw_pe, cand_pe in pe_cands:
                c_ltp = ltp_by_token[cand_ce.token]
                p_ltp = ltp_by_token[cand_pe.token]
                diff = abs(c_ltp - p_ltp)
                cand_skew_bps = (diff * 10_000) // max(c_ltp, p_ltp)
                # Prefer relative skew balance, minimal drift, outward tie-break, smaller abs gap.
                score = (cand_skew_bps, d_ce + d_pe, int(inw_ce) + int(inw_pe), diff)
                if best_score is None or score < best_score:
                    best_score = score
                    best_pair = (cand_ce, cand_pe)
        if best_pair is None:
            raise LookupError("No strangle pair passes premium/spread filters")
        return best_pair

    @staticmethod
    def _is_spread_acceptable(
        token: str,
        bid_ask_by_token: Mapping[str, tuple[int, int]] | None,
        max_spread_bps: int,
    ) -> bool:
        if bid_ask_by_token is None or max_spread_bps <= 0:
            return True
        ba = bid_ask_by_token.get(token)
        if ba is None:
            return False
        bid, ask = ba
        if bid <= 0 or ask <= 0 or ask < bid:
            return False
        return (ask - bid) * 20_000 <= max_spread_bps * (bid + ask)

    @staticmethod
    def _otm_candidates(
        strikes: list[int],
        base_idx: int,
        max_steps: int,
        opt_type: OptionType,
        spot_paise: int,
        chain: dict[tuple[int, OptionType], OptionContract],
        ltp_by_token: Mapping[str, int],
        min_option_premium_paise: int = 0,
        *,
        bid_ask_by_token: Mapping[str, tuple[int, int]] | None = None,
        max_spread_bps: int = 0,
    ) -> list[tuple[int, bool, OptionContract]]:
        candidates: list[tuple[int, bool, OptionContract]] = []
        floor_px = max(0, min_option_premium_paise)
        for delta in range(-max_steps, max_steps + 1):
            idx = base_idx + delta
            if not (0 <= idx < len(strikes)):
                continue
            strike = strikes[idx]
            if opt_type is OptionType.CE and strike <= spot_paise:
                continue
            if opt_type is OptionType.PE and strike >= spot_paise:
                continue
            contract = chain.get((strike, opt_type))
            if contract is None:
                continue
            ltp = ltp_by_token.get(contract.token, 0)
            if (
                ltp > 0
                and ltp >= floor_px
                and SensexScripMaster._is_spread_acceptable(
                    contract.token, bid_ask_by_token, max_spread_bps
                )
            ):
                is_inward = (opt_type is OptionType.CE and delta < 0) or (
                    opt_type is OptionType.PE and delta > 0
                )
                candidates.append((abs(delta), is_inward, contract))
        return candidates

    def _quoted_otm_candidates(
        self,
        expiry: date,
        spot_paise: int,
        opt_type: OptionType,
        ltp_by_token: Mapping[str, int],
    ) -> list[tuple[int, OptionContract, int]]:
        chain = self._contracts_by_expiry[expiry]
        strikes = (
            self._ce_strikes_by_expiry.get(expiry, [])
            if opt_type is OptionType.CE
            else self._pe_strikes_by_expiry.get(expiry, [])
        )
        out: list[tuple[int, OptionContract, int]] = []
        for strike in strikes:
            dist = (strike - spot_paise) if opt_type is OptionType.CE else (spot_paise - strike)
            if dist <= 0:
                continue
            contract = chain[(strike, opt_type)]
            ltp = ltp_by_token.get(contract.token, 0)
            if ltp > 0:
                out.append((dist, contract, ltp))
        return out

    @staticmethod
    def _band_penalty(px: int, target_min_paise: int, target_max_paise: int) -> int:
        if target_min_paise <= px <= target_max_paise:
            return 0
        return (target_min_paise - px) if px < target_min_paise else (px - target_max_paise)

    def _pick_best_symmetric_pair(
        self,
        ce_cands: list[tuple[int, OptionContract, int]],
        pe_cands: list[tuple[int, OptionContract, int]],
        target_min_paise: int,
        target_max_paise: int,
        max_distance_skew_paise: int,
        *,
        target_premium_paise: int | None = None,
        strict_band: bool = False,
        prefer_lowest_combined: bool = False,
        max_combined_paise: int = 0,
        bid_ask_by_token: Mapping[str, tuple[int, int]] | None = None,
    ) -> tuple[OptionContract, OptionContract] | None:
        mid_target = (
            target_premium_paise
            if target_premium_paise is not None
            else (target_min_paise + target_max_paise) // 2
        )
        best_pair: tuple[OptionContract, OptionContract] | None = None
        best_score: tuple[int, ...] | None = None
        for d_ce, ce, ce_px in ce_cands:
            for d_pe, pe, pe_px in pe_cands:
                dist_skew = abs(d_ce - d_pe)
                if dist_skew > max_distance_skew_paise:
                    continue
                combined = ce_px + pe_px
                if max_combined_paise > 0 and combined > max_combined_paise:
                    continue
                penalty = self._band_penalty(
                    ce_px, target_min_paise, target_max_paise
                ) + self._band_penalty(pe_px, target_min_paise, target_max_paise)
                if strict_band and penalty > 0:
                    continue
                px_skew = abs(ce_px - pe_px)
                if prefer_lowest_combined:
                    spread_bps = self._pair_spread_bps(ce.token, pe.token, bid_ask_by_token)
                    score: tuple[int, ...] = (
                        penalty,
                        combined,
                        px_skew,
                        dist_skew,
                        spread_bps,
                    )
                else:
                    score = (
                        penalty,
                        dist_skew,
                        abs(ce_px - mid_target) + abs(pe_px - mid_target),
                        px_skew,
                    )
                if best_score is None or score < best_score:
                    best_score = score
                    best_pair = (ce, pe)
        return best_pair

    @staticmethod
    def _pair_spread_bps(
        ce_token: str,
        pe_token: str,
        bid_ask_by_token: Mapping[str, tuple[int, int]] | None,
    ) -> int:
        if bid_ask_by_token is None:
            return 0
        total = 0
        for tok in (ce_token, pe_token):
            ba = bid_ask_by_token.get(tok)
            if ba is None:
                continue
            bid, ask = ba
            if bid > 0 and ask >= bid:
                total += ((ask - bid) * 20_000) // (bid + ask)
        return total

    def select_symmetric_target_premium_contracts(
        self,
        expiry: date,
        spot_paise: int,
        target_min_paise: int,
        target_max_paise: int,
        ltp_by_token: Mapping[str, int],
        *,
        max_distance_skew_paise: int = 30_000,
        target_premium_paise: int | None = None,
        strict_band: bool = False,
        prefer_lowest_combined: bool = False,
        max_combined_paise: int = 0,
        bid_ask_by_token: Mapping[str, tuple[int, int]] | None = None,
    ) -> tuple[OptionContract, OptionContract]:
        """Select OTM CE & PE at almost equal distance from spot in [min, max] premium band."""
        if expiry not in self._contracts_by_expiry:
            raise LookupError(f"Expiry {expiry.isoformat()} not found in Sensex ScripMaster")
        if spot_paise <= 0 or target_min_paise <= 0 or target_max_paise < target_min_paise:
            raise ValueError("Invalid spot_paise or target premium bounds")

        ce_cands = self._quoted_otm_candidates(expiry, spot_paise, OptionType.CE, ltp_by_token)
        pe_cands = self._quoted_otm_candidates(expiry, spot_paise, OptionType.PE, ltp_by_token)
        if not ce_cands or not pe_cands:
            raise LookupError("Insufficient live CE/PE option quotes for target-premium selection")

        best_pair = self._pick_best_symmetric_pair(
            ce_cands,
            pe_cands,
            target_min_paise,
            target_max_paise,
            max_distance_skew_paise,
            target_premium_paise=target_premium_paise,
            strict_band=strict_band,
            prefer_lowest_combined=prefer_lowest_combined,
            max_combined_paise=max_combined_paise,
            bid_ask_by_token=bid_ask_by_token,
        )
        if best_pair is None:
            raise LookupError(
                f"No OTM CE/PE pair within distance skew {max_distance_skew_paise} paise"
            )
        return best_pair

    def tokens_near_spot(
        self,
        expiry: date,
        spot_paise: int,
        band_paise: int = 200_000,
    ) -> list[str]:
        """Return all BFO CE/PE tokens within ±band_paise of spot_paise for WS subscription."""
        chain = self._contracts_by_expiry.get(expiry, {})
        low = spot_paise - band_paise
        high = spot_paise + band_paise
        return [
            contract.token for (strike, _opt), contract in chain.items() if low <= strike <= high
        ]
