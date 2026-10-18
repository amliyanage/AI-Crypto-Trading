"""Anti-look-ahead audit of the stored setup-feature dataset, on the stored market data.

For real setups of one timeframe it recomputes feature rows under conditions in which the
future is absent or different, and requires every one of the 48 values to equal the stored row:

    truncation      all market data after T removed (T = the setup's creation time)
    future candles  every candle not closed at T replaced by different prices
    future state    every later event, and every lifecycle column, rewritten
    higher timeframe  setups created exactly at, just before and just after a higher-timeframe
                    close: the value equals an independent calculation from candles closed by T,
                    and rewriting every candle still open at T changes nothing

It reads candles and the Phase 2-7 feature engines only. It reads no outcome.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from smc.config import Settings
from smc.datasets.register import BANNED_COLUMNS, FEATURE_NAMES, HIGHER_TIMEFRAMES
from smc.datasets.setup_features import (
    SHORT_WINDOW,
    build_setup_features,
    higher_timeframe,
)
from smc.datasets.store import DatasetError, read_setup_features
from smc.features.fvg import fvg_config_for
from smc.features.liquidity import liquidity_config_for
from smc.features.ob import prepare_ob_candles
from smc.features.setups import LONG, SetupResult, detect_setups
from smc.features.swings import swing_config_for
from smc.store.parquet import read_candles
from smc.timeutils import interval_ms, to_ms

PRICES = ["open", "high", "low", "close"]
FUTURE_CANDLES = 3000  # candles kept after T in the "different future" runs
SAMPLE_ROWS = 150


def _detect(settings: Settings, candles: pd.DataFrame, timeframe: str) -> SetupResult:
    return detect_setups(
        candles,
        timeframe,
        swing_config_for(settings, timeframe),
        liquidity_config_for(settings, timeframe),
        fvg_config_for(settings),
    )


def _higher_names(timeframe: str) -> list[str]:
    return [name for name in HIGHER_TIMEFRAMES if interval_ms(name) > interval_ms(timeframe)]


def _contexts(settings, timeframe, *, end_ms=None, as_of_ms=None, change=None) -> list:
    out = []
    for name in _higher_names(timeframe):
        candles = read_candles(settings.paths.candles_dir, settings.symbol, name, end_ms=end_ms)
        if change is not None:
            candles = change(candles, name)
        out.append(higher_timeframe(candles, name, swing_config_for(settings, name),
                                    as_of_ms=as_of_ms))
    return out


def _require_equal(stored: pd.DataFrame, rebuilt: pd.DataFrame, what: str) -> int:
    """Every feature of every rebuilt row equals the stored row with the same setup_id."""
    expected = stored.set_index("setup_id").reindex(rebuilt["setup_id"].to_numpy())
    if expected["setup_key"].isna().any():
        raise DatasetError(f"{what}: a rebuilt setup is not in the stored dataset")
    for name in FEATURE_NAMES:
        left = expected[name].to_numpy(dtype="float64")
        right = rebuilt[name].to_numpy(dtype="float64")
        if not np.array_equal(left, right, equal_nan=True):
            raise DatasetError(f"{what}: feature {name} differs from the stored dataset")
    return len(rebuilt)


def _scaled(candles: pd.DataFrame, from_row: np.ndarray, rng: np.random.Generator):
    """Candles with every row in `from_row` moved to different, still valid, prices."""
    out = candles.copy()
    factor = 1.0 + rng.uniform(0.25, 0.75, int(from_row.sum()))
    for name in PRICES:
        out.loc[from_row, name] = out.loc[from_row, name].to_numpy() * factor
    return out


def _sample(setups: pd.DataFrame, moment: int, rng: np.random.Generator) -> pd.DataFrame:
    """Setups known at `moment`: the latest ones and a random draw of earlier ones."""
    known = setups[to_ms(setups["creation_time"]) <= moment]
    latest = known.tail(SAMPLE_ROWS)
    earlier = known.iloc[: max(len(known) - SAMPLE_ROWS, 0)]
    drawn = earlier.iloc[np.sort(rng.choice(len(earlier), min(SAMPLE_ROWS, len(earlier)),
                                            replace=False))]
    return pd.concat([drawn, latest])


def _poison(frame: pd.DataFrame, columns) -> pd.DataFrame:
    frame = frame.copy()
    for name in columns:
        kind = frame[name].dtype
        if isinstance(kind, pd.DatetimeTZDtype):
            frame[name] = pd.Timestamp("1999-01-01", tz="UTC")
        elif pd.api.types.is_bool_dtype(kind):
            frame[name] = ~frame[name].astype(bool)
        elif pd.api.types.is_numeric_dtype(kind):
            frame[name] = frame[name] * 0 - 999
        else:
            frame[name] = "POISON"
    return frame


def _rewrite_future_state(result: SetupResult, moment: int) -> tuple[pd.DataFrame, dict]:
    """Setups and feature tables in which everything after `moment` is different."""
    cutoff = pd.Timestamp(moment, unit="ms", tz="UTC")
    features = dict(result.features)

    levels = features["levels"].copy()
    ends_later = levels["end_time"] > cutoff
    levels.loc[ends_later, ["status", "end_reason"]] = ["INVALIDATED", "GAP"]
    levels.loc[ends_later, "end_time"] = levels.loc[ends_later, "end_time"] + pd.Timedelta(days=30)
    levels.loc[levels["creation_time"] > cutoff, "level_price"] *= 2.0
    features["levels"] = levels

    for table, prices in (("fvg", ["lower_price", "upper_price", "gap_size"]),
                          ("ob", ["lower_price", "upper_price", "displacement_bps"])):
        frame = _poison(features[table], BANNED_COLUMNS[table])
        later = frame["creation_time"] > cutoff
        for name in prices:
            frame.loc[later, name] = frame.loc[later, name] * 2.0
        features[table] = frame

    structure = features["structure"].copy()
    structure.loc[structure["confirmation_time"] > cutoff, "distance"] *= 9.0
    features["structure"] = structure
    sweeps = _poison(features["sweeps"], BANNED_COLUMNS["sweeps"])
    sweeps.loc[sweeps["confirmation_time"] > cutoff, "penetration"] *= 9.0
    features["sweeps"] = sweeps
    return _poison(result.setups, BANNED_COLUMNS["setups"]), features


def _reference_position(candles: pd.DataFrame, name: str, moment: int, long: bool,
                        price: float) -> float:
    """htf_<name>_range_position worked out directly from the candles closed by `moment`."""
    step = interval_ms(name)
    open_ms, _, high, low, _, _ = prepare_ob_candles(candles, name)
    closed = open_ms + step <= moment
    open_ms, high, low = open_ms[closed][-SHORT_WINDOW:], high[closed][-SHORT_WINDOW:], \
        low[closed][-SHORT_WINDOW:]
    complete = len(open_ms) == SHORT_WINDOW and bool((np.diff(open_ms) == step).all())
    if not complete or open_ms[-1] + step <= moment - step or high.max() <= low.min():
        return float("nan")
    return ((price - low.min()) if long else (high.max() - price)) / (high.max() - low.min())


def _audit_higher(settings, timeframe, stored, candles, result, moment, rng) -> dict:
    """Higher-timeframe closes: exactly at T, one candle before T, one candle after."""
    step = interval_ms(timeframe)
    known = result.setups[to_ms(result.setups["creation_time"]) <= moment]
    created = to_ms(known["creation_time"])
    counts = {}
    for name in _higher_names(timeframe):
        higher_step = interval_ms(name)
        full = read_candles(settings.paths.candles_dir, settings.symbol, name)
        picked = []
        for label, offset in (("at_close", 0), ("after_close", step),
                              ("before_close", higher_step - step)):
            rows = np.nonzero(created % higher_step == offset)[0]
            rows = rows[np.sort(rng.choice(len(rows), min(40, len(rows)), replace=False))]
            counts[f"{name}_{label}"] = len(rows)
            picked.append(rows)
        subset = known.iloc[np.unique(np.concatenate(picked))]
        if subset.empty:
            continue
        values = stored.set_index("setup_id")[f"htf_{name}_range_position"]
        for row in subset.itertuples():
            instant = int(to_ms([row.creation_time])[0])
            expected = _reference_position(full, name, instant, row.direction == LONG,
                                           row.reference_price)
            got = values.loc[row.setup_id]
            if not (np.isnan(got) and np.isnan(expected)) and not np.isclose(
                got, expected, rtol=1e-12, atol=0.0
            ):
                raise DatasetError(f"{timeframe}: htf_{name}_range_position of setup "
                                   f"{row.setup_id} is not the value known at its T")

        # every higher-timeframe candle still open at the latest of these setups is rewritten
        latest = int(to_ms(subset["creation_time"]).max())
        last_rows = subset[to_ms(subset["creation_time"]) == latest]

        def open_at_latest(frame, higher_name, latest=latest):
            still_open = to_ms(frame["open_time"]) + interval_ms(higher_name) > latest
            frame = frame.copy()
            frame.loc[still_open, "high"] = 1e9
            frame.loc[still_open, "low"] = 1e-9
            return frame

        contexts = _contexts(settings, timeframe, change=open_at_latest)
        rebuilt = build_setup_features(candles, timeframe, last_rows, result.features, contexts)
        counts[f"{name}_open_candle_rewritten"] = _require_equal(
            stored, rebuilt, f"{timeframe} open {name} candle")
    return counts


def audit_setup_features(
    settings: Settings, timeframe: str, directory: Path, *, samples: int = 4,
    seed: int = 20250101,
) -> dict:
    """Run the audit for one timeframe. Raises DatasetError on the first difference."""
    stored = read_setup_features(directory, timeframe)
    step = interval_ms(timeframe)
    rng = np.random.default_rng(seed)
    instants = np.unique(to_ms(stored["setup_time"]))
    report: dict = {"timeframe": timeframe, "stored_rows": len(stored)}

    # 1. truncation: nothing after T exists at all
    picks = instants[np.linspace((len(instants) - 1) * 0.1, len(instants) - 1,
                                 samples).astype(int)]
    rows = 0
    for moment in picks.tolist():
        candles = read_candles(settings.paths.candles_dir, settings.symbol, timeframe,
                               end_ms=moment)
        result = _detect(settings, candles, timeframe)
        at_moment = result.setups[to_ms(result.setups["creation_time"]) == moment]
        stored_ids = stored.loc[to_ms(stored["setup_time"]) == moment, "setup_id"].tolist()
        if at_moment["setup_id"].tolist() != stored_ids:
            raise DatasetError(f"{timeframe}: truncation at {moment} gives other setups")
        contexts = _contexts(settings, timeframe, end_ms=moment, as_of_ms=moment)
        rebuilt = build_setup_features(candles, timeframe, at_moment, result.features, contexts)
        rows += _require_equal(stored, rebuilt, f"{timeframe} truncated at {moment}")
    report["truncation"] = {"instants": len(picks), "rows": rows}

    # the remaining checks share one instant in the middle of the history
    moment = int(instants[len(instants) // 2])
    horizon = moment + FUTURE_CANDLES * step
    candles = read_candles(settings.paths.candles_dir, settings.symbol, timeframe,
                           end_ms=horizon)

    # 2. future candles: every candle not closed at T has different prices
    def different(frame, name):
        return _scaled(frame, (to_ms(frame["open_time"]) + interval_ms(name) > moment), rng)

    changed = different(candles, timeframe)
    result = _detect(settings, changed, timeframe)
    sample = _sample(result.setups, moment, rng)
    contexts = _contexts(settings, timeframe, end_ms=horizon, change=different)
    rebuilt = build_setup_features(changed, timeframe, sample, result.features, contexts)
    report["future_candles"] = {
        "rows": _require_equal(stored, rebuilt, f"{timeframe} future candles changed"),
        "candles_changed": int((to_ms(candles["open_time"]) + step > moment).sum()),
    }

    # 3. future state: later events and every lifecycle column are different
    result = _detect(settings, candles, timeframe)
    sample = _sample(result.setups, moment, rng)
    setups, features = _rewrite_future_state(result, moment)
    contexts = _contexts(settings, timeframe, end_ms=horizon)
    rebuilt = build_setup_features(candles, timeframe, setups.loc[sample.index], features,
                                   contexts)
    report["future_state"] = {
        "rows": _require_equal(stored, rebuilt, f"{timeframe} future state changed")
    }

    # 4. higher-timeframe close boundary
    report["higher_timeframe"] = _audit_higher(settings, timeframe, stored, candles, result,
                                               moment, rng)
    return report

