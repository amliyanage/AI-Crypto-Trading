"""Backtest vocabulary: settings, outcomes, events and table schemas."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from smc.config import Settings

LONG = "LONG"
SHORT = "SHORT"

# How a limit order is judged filled.
FILL_THROUGH = "THROUGH"  # a candle traded strictly beyond the entry price
FILL_TOUCH = "TOUCH"  # a candle traded at the entry price
FILL_RULES = (FILL_THROUGH, FILL_TOUCH)

# Outcomes of a setup that was filled.
TP = "TP"
SL = "SL"
GAP_EXIT = "GAP_EXIT"  # the candle opened at or beyond the stop; exit at the open
AMBIGUOUS_INTRABAR = "AMBIGUOUS_INTRABAR"  # the order of events inside one candle is unknown
DATA_GAP = "DATA_GAP"  # a candle is missing while the position was open
END_OF_DATA = "END_OF_DATA"  # still open when the data ended
# Outcomes of a setup that was never filled.
SUPERSEDED = "SUPERSEDED"  # the next BOS / CHoCH arrived first
CANCELLED_GAP = "CANCELLED_GAP"  # a candle is missing while the order was pending
PENDING_END_OF_DATA = "PENDING_END_OF_DATA"
NO_ENTRY = "NO_ENTRY"  # a Phase 7 row without a zone, hence without an entry price

RESOLVED = (TP, SL, GAP_EXIT)  # outcomes with a definite price result
FILLED = (*RESOLVED, AMBIGUOUS_INTRABAR, DATA_GAP, END_OF_DATA)
NOT_FILLED = (SUPERSEDED, CANCELLED_GAP, PENDING_END_OF_DATA, NO_ENTRY)

# Why a trade is ambiguous.
ENTRY_AND_TARGET = "ENTRY_AND_TARGET"  # filled and reached the target on one candle
STOP_AND_TARGET = "STOP_AND_TARGET"  # reached the stop and the target on one candle

# Events.
SETUP_PENDING = "SETUP_PENDING"
SETUP_NO_ENTRY = "SETUP_NO_ENTRY"
ENTRY_TOUCH = "ENTRY_TOUCH"
ENTRY_FILL = "ENTRY_FILL"
EXIT = "EXIT"
CANCELLED = "CANCELLED"

# Bump when the execution rules change, so results stored under older rules are detectable.
DEFINITION_VERSION = 1

DEFAULT_CONFIG_PATH = Path("config") / "backtest.yaml"


@dataclass(frozen=True)
class BacktestConfig:
    """Execution assumptions. None of them changes a Phase 7 setup.

    fill_rule            THROUGH (default) or TOUCH
    maker_fee_bps        fee for limit fills: the entry and the target exit
    taker_fee_bps        fee for market fills: the stop exit and the gap exit
    entry_slippage_bps   makes the entry fill worse by this many basis points of the entry price
    exit_slippage_bps    makes every exit fill worse by this many basis points of the exit price
    """

    fill_rule: str = FILL_THROUGH
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    entry_slippage_bps: float = 0.0
    exit_slippage_bps: float = 0.0

    def __post_init__(self) -> None:
        if self.fill_rule not in FILL_RULES:
            raise ValueError(f"fill_rule must be one of {FILL_RULES}, got {self.fill_rule!r}")
        for name in (
            "maker_fee_bps",
            "taker_fee_bps",
            "entry_slippage_bps",
            "exit_slippage_bps",
        ):
            value = getattr(self, name)
            if not (isinstance(value, int | float) and 0 <= value < 10_000):
                raise ValueError(f"{name} must be a number >= 0, got {value!r}")


def load_backtest_config(path: Path | None = None, **overrides) -> BacktestConfig:
    """Read config/backtest.yaml (optional) and apply explicit overrides on top.

    A missing file means the documented defaults. Overrides that are None are ignored.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    values: dict = {}
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        fees = loaded.get("fees", {}) or {}
        slippage = loaded.get("slippage", {}) or {}
        for key, source, name in (
            ("fill_rule", loaded, "fill_rule"),
            ("maker_fee_bps", fees, "maker_bps"),
            ("taker_fee_bps", fees, "taker_bps"),
            ("entry_slippage_bps", slippage, "entry_bps"),
            ("exit_slippage_bps", slippage, "exit_bps"),
        ):
            if name in source:
                values[key] = source[name]
    elif path is not None:
        raise FileNotFoundError(f"Backtest config not found: {config_path}")
    values.update({key: value for key, value in overrides.items() if value is not None})
    return BacktestConfig(**values)


def backtests_dir(settings: Settings) -> Path:
    """Default output root: data/backtests, next to data/features."""
    return Path(settings.paths.features_dir).parent / "backtests"


_TIME = "datetime64[ms, UTC]"

# Taken unchanged from the Phase 7 setup row (creation_time is stored here as setup_time).
STATIC_DTYPES = {
    "setup_id": "int64",
    "anchor_id": "int64",
    "timeframe": "str",
    "direction": "str",
    "confirmation_event": "str",
    "zone_type": "str",
    "zone_source_id": "Int64",
    "has_sweep": "bool",
    "setup_time": _TIME,
    "entry_model": "str",
    "entry_price": "float64",
    "sl_price": "float64",
    "target_price": "float64",
    "risk": "float64",
}
RESULT_DTYPES = {
    "trade_id": "Int64",
    "outcome": "str",
    "ambiguity": "str",
    "entry_touch_time": _TIME,
    "entry_fill_time": _TIME,
    "entry_fill_price": "float64",
    "exit_time": _TIME,
    "exit_price": "float64",
    "exit_fill_price": "float64",
    "same_candle_exit": "bool",
    "gross_r": "float64",
    "slippage_r": "float64",
    "fees_r": "float64",
    "net_r": "float64",
    "holding_bars": "Int64",
    "holding_seconds": "Int64",
    "concurrent_at_entry": "Int64",
}
TRADE_DTYPES = {**STATIC_DTYPES, **RESULT_DTYPES}
TRADE_COLUMNS = list(TRADE_DTYPES)

_NULLABLE = {"int64": "Int64", "bool": "boolean"}
_STATIC_IN_EVENTS = [name for name in STATIC_DTYPES if name != "setup_id"]
EVENT_DTYPES = {
    "timestamp": _TIME,
    "setup_id": "int64",
    "event": "str",
    "price": "float64",
    "outcome": "str",
    "ambiguity": "str",
    "trade_id": "Int64",
    "entry_fill_price": "float64",
    "exit_fill_price": "float64",
    "gross_r": "float64",
    "slippage_r": "float64",
    "fees_r": "float64",
    "net_r": "float64",
    **{name: _NULLABLE.get(STATIC_DTYPES[name], STATIC_DTYPES[name]) for name in _STATIC_IN_EVENTS},
}
EVENT_COLUMNS = list(EVENT_DTYPES)

EQUITY_DTYPES = {
    "trade_number": "int64",
    "timestamp": _TIME,
    "setup_id": "int64",
    "net_r": "float64",
    "cumulative_net_r": "float64",
    "peak_net_r": "float64",
    "drawdown_r": "float64",
}
EQUITY_COLUMNS = list(EQUITY_DTYPES)


def empty_frame(dtypes: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series([], dtype=dtype) for name, dtype in dtypes.items()})
