"""Hand-built Phase 8 trade tables for the Phase 9 analysis tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from smc.backtest.models import TRADE_COLUMNS, TRADE_DTYPES

RESULT_R = {"TP": 2.0, "SL": -1.0, "GAP_EXIT": -1.5}


class TradeTable:
    """Collects trade rows in the Phase 8 schema. Entry 100 and risk 10 unless stated."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, outcome="TP", *, timeframe="1h", structure="BOS", zone="FVG", sweep=False,
            direction="LONG", year=2021, gross=None, fee=0.1, target=True, anchor=None,
            count=1) -> TradeTable:
        for _ in range(count):
            setup_id = len(self.rows)
            resolved = outcome in RESULT_R
            filled = resolved or outcome in ("AMBIGUOUS_INTRABAR", "END_OF_DATA", "DATA_GAP")
            value = (RESULT_R[outcome] if gross is None else gross) if resolved else np.nan
            sign = 1.0 if direction == "LONG" else -1.0
            created = pd.Timestamp(year=year, month=1, day=1, tz="UTC") + pd.Timedelta(
                hours=setup_id
            )
            has_zone = zone != "NONE"
            self.rows.append(
                {
                    "setup_id": setup_id,
                    "anchor_id": setup_id if anchor is None else anchor,
                    "timeframe": timeframe,
                    "direction": direction,
                    "confirmation_event": structure,
                    "zone_type": zone,
                    "zone_source_id": setup_id if has_zone else None,
                    "has_sweep": sweep,
                    "setup_time": created,
                    "entry_model": "LIMIT_NEAR_EDGE" if has_zone else "NONE",
                    "entry_price": 100.0 if has_zone else np.nan,
                    "sl_price": 100.0 - sign * 10.0,
                    "target_price": (100.0 + sign * 20.0) if target else np.nan,
                    "risk": 10.0 if has_zone else np.nan,
                    "trade_id": setup_id if filled else None,
                    "outcome": outcome,
                    "ambiguity": "STOP_AND_TARGET" if outcome == "AMBIGUOUS_INTRABAR" else "",
                    "entry_touch_time": created + pd.Timedelta(minutes=30) if filled else pd.NaT,
                    "entry_fill_time": created + pd.Timedelta(minutes=30) if filled else pd.NaT,
                    "entry_fill_price": 100.0 if filled else np.nan,
                    "exit_time": created + pd.Timedelta(hours=1) if resolved else pd.NaT,
                    "exit_price": 100.0 + sign * value * 10.0 if resolved else np.nan,
                    "exit_fill_price": 100.0 + sign * value * 10.0 if resolved else np.nan,
                    "same_candle_exit": False,
                    "gross_r": value,
                    "slippage_r": 0.0 if resolved else np.nan,
                    "fees_r": fee if resolved else np.nan,
                    "net_r": value - fee if resolved else np.nan,
                    "holding_bars": 1 if resolved else None,
                    "holding_seconds": 1800 if resolved else None,
                    "concurrent_at_entry": 0 if filled else None,
                }
            )
        return self

    def frame(self) -> pd.DataFrame:
        frame = pd.DataFrame(self.rows, columns=TRADE_COLUMNS)
        for name in ("setup_time", "entry_touch_time", "entry_fill_time", "exit_time"):
            frame[name] = pd.to_datetime(frame[name], utc=True).dt.as_unit("ms")
        return frame.astype(TRADE_DTYPES)
