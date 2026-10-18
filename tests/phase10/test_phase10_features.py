"""Phase 10 setup-time features: formulas, as-of rules and look-ahead protection.

No outcome is used anywhere in this file. Inputs are synthetic candles run through the locked
setup engine, or small hand-built tables with a known answer for every feature.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

import smc.analysis.phase10 as protocol_module
import smc.datasets.register as register_module
import smc.datasets.setup_features as features_module
from phase10_helpers import START, closed_by, pipeline, resample, walk
from smc.datasets.register import (
    ALLOWED_COLUMNS,
    AS_OF_ONLY_COLUMNS,
    BANNED_COLUMNS,
    FEATURE_NAMES,
    RegisterError,
    feature_view,
)
from smc.datasets.setup_features import (
    KEY_COLUMNS,
    HigherTimeframe,
    build_setup_features,
    higher_timeframe,
)
from smc.features.liquidity import ACTIVE, BSL, SSL, levels_as_of
from smc.features.setups import IMMUTABLE_DTYPES, detect_setups
from smc.timeutils import interval_ms, to_ms

STEP = interval_ms("5m")
HOUR = interval_ms("1h")
FEATURES = list(FEATURE_NAMES)


def at(ms_value: int) -> pd.Timestamp:
    return pd.Timestamp(ms_value, unit="ms", tz="UTC")


def close_of(k: int) -> pd.Timestamp:
    return at(START + (k + 1) * STEP)


def open_of(k: int) -> pd.Timestamp:
    return at(START + k * STEP)


def same(left: pd.DataFrame, right: pd.DataFrame) -> None:
    """Every feature value identical, empties in the same places."""
    assert len(left) == len(right) and len(left) > 0
    for name in FEATURES:
        a, b = left[name].to_numpy(), right[name].to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b)), name
        assert np.allclose(a, b, rtol=1e-12, atol=0.0, equal_nan=True), name


# --- 1. truncation at T -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("timeframe", "higher", "count", "seed", "samples"),
    [("5m", ("1h", "4h"), 6000, 7, 12), ("1h", ("4h",), 2500, 11, 5)],
)
def test_features_equal_those_built_from_data_cut_at_t(timeframe, higher, count, seed, samples):
    candles = walk(count, seed, timeframe)
    full, _ = pipeline(candles, timeframe, higher=higher)
    moments = np.unique(to_ms(full["creation_time"]))
    picks = moments[np.linspace(len(moments) * 0.2, len(moments) - 1, samples).astype(int)]
    compared = set()
    for moment in picks.tolist():
        cut, _ = pipeline(candles, timeframe, higher=higher, as_of_ms=moment)
        known_then = cut[to_ms(cut["creation_time"]) == moment].reset_index(drop=True)
        known_now = full[to_ms(full["creation_time"]) == moment].reset_index(drop=True)
        assert known_then[KEY_COLUMNS].equals(known_now[KEY_COLUMNS])
        same(known_then, known_now)
        compared |= set(known_now.columns[known_now.notna().any()])
    # the comparison is not vacuous: nearly every feature had a value in some sampled setup
    assert len(compared & set(FEATURES)) >= len(FEATURES) - 8


# --- 2. future tampering ------------------------------------------------------------------------


def test_changing_everything_after_t_changes_no_feature():
    candles = walk()
    cut_index = 4000
    moment = int(to_ms(candles["open_time"])[cut_index])  # close of candle cut_index - 1
    tampered = candles.copy()
    rng = np.random.default_rng(3)
    factor = 1.0 + rng.uniform(0.2, 0.6, len(candles) - cut_index)
    for name in ("open", "high", "low", "close"):
        tampered.loc[cut_index:, name] = tampered.loc[cut_index:, name].to_numpy() * factor

    before, _ = pipeline(candles)
    after, _ = pipeline(tampered)
    early = lambda table: table[to_ms(table["creation_time"]) <= moment].reset_index(drop=True)  # noqa: E731
    assert len(early(before)) > 200
    assert early(before)[KEY_COLUMNS].equals(early(after)[KEY_COLUMNS])
    same(early(before), early(after))
    # the tampering was real: later setups differ
    assert not before[KEY_COLUMNS].equals(after[KEY_COLUMNS])


def test_features_take_no_outcome_and_import_no_backtest():
    assert list(inspect.signature(build_setup_features).parameters) == [
        "candles", "timeframe", "setups", "features", "higher",
    ]
    for module in (features_module, register_module, protocol_module):
        source = inspect.getsource(module)
        assert "smc.backtest" not in source and "read_trades" not in source, module.__name__
        for outcome in ("net_r", "gross_r", "exit_time", "exit_price"):
            assert f'"{outcome}"' not in source, (module.__name__, outcome)


# --- 3. banned columns --------------------------------------------------------------------------


def test_banned_columns_are_the_lifecycle_columns():
    assert set(BANNED_COLUMNS["setups"]) == {
        "status", "entry_touch_time", "entry_through_time", "bars_to_entry",
        "sl_reached_on_entry_candle", "end_time", "end_reason",
    }
    assert set(BANNED_COLUMNS["fvg"]) == {
        "status", "first_touch_time", "bars_to_first_touch", "full_fill_time",
        "bars_to_full_fill", "filled_by_close", "max_penetration", "fill_percentage", "end_time",
        "end_reason",
    }
    assert set(BANNED_COLUMNS["ob"]) == {
        "status", "first_touch_time", "bars_to_first_touch", "full_penetration_time",
        "max_penetration", "penetration_percentage", "end_time", "end_reason", "bars_to_end",
    }
    assert set(BANNED_COLUMNS["levels"]) == {"status", "end_time", "end_reason"}
    for table, banned in BANNED_COLUMNS.items():
        assert not set(banned) & set(ALLOWED_COLUMNS[table]), table
    assert set(ALLOWED_COLUMNS["setups"]) == set(IMMUTABLE_DTYPES)
    assert AS_OF_ONLY_COLUMNS == {"levels": ("end_time",)}
    assert not {"volume", "quote_volume", "trades", "taker_buy_volume"} & set(
        ALLOWED_COLUMNS["candles"]
    )


def test_feature_view_removes_banned_columns_and_refuses_outcome_tables():
    _, result = pipeline(walk(1500))
    tables = {"setups": result.setups, "fvg": result.features["fvg"],
              "ob": result.features["ob"], "levels": result.features["levels"]}
    for table, frame in tables.items():
        view = feature_view(table, frame)
        assert set(BANNED_COLUMNS[table]) <= set(frame.columns)
        assert not set(BANNED_COLUMNS[table]) & set(view.columns)
    for table in ("trades", "backtest_events", "equity", "anything_else"):
        with pytest.raises(RegisterError):
            feature_view(table, result.setups)


def poisoned(frame: pd.DataFrame, columns) -> pd.DataFrame:
    frame = frame.copy()
    for name in columns:
        kind = frame[name].dtype
        if isinstance(kind, pd.DatetimeTZDtype):
            frame[name] = pd.Timestamp("1999-01-01", tz="UTC")
        elif pd.api.types.is_bool_dtype(kind):
            frame[name] = ~frame[name]
        elif pd.api.types.is_numeric_dtype(kind):
            frame[name] = frame[name] * 0 - 999
        else:
            frame[name] = "POISON"
    return frame


def test_poisoning_every_banned_column_changes_no_feature():
    candles = walk()
    result = detect_setups(candles, "5m")
    contexts = [higher_timeframe(resample(candles, name), name) for name in ("1h", "4h")]
    clean = build_setup_features(candles, "5m", result.setups, result.features, contexts)

    features = dict(result.features)
    for table in ("fvg", "ob"):
        features[table] = poisoned(features[table], BANNED_COLUMNS[table])
    features["sweeps"] = poisoned(features["sweeps"], BANNED_COLUMNS["sweeps"])
    setups = poisoned(result.setups, BANNED_COLUMNS["setups"])
    same(clean, build_setup_features(candles, "5m", setups, features, contexts))


def test_a_level_end_after_t_is_invisible():
    candles = walk()
    result = detect_setups(candles, "5m")
    clean = build_setup_features(candles, "5m", result.setups, result.features)
    moment = int(np.median(to_ms(clean["creation_time"])))
    early = lambda table: table[to_ms(table["creation_time"]) <= moment].reset_index(drop=True)  # noqa: E731

    levels = result.features["levels"]
    later = levels["end_time"] > at(moment)
    assert later.sum() > 50
    never = levels.copy()  # as if those levels never ended
    never.loc[later, ["status", "end_reason"]] = ["ACTIVE", ""]
    never.loc[later, "end_time"] = pd.NaT
    other = levels.copy()  # as if they ended later, and differently
    other.loc[later, ["status", "end_reason"]] = ["INVALIDATED", "GAP"]
    other.loc[later, "end_time"] = other.loc[later, "end_time"] + pd.Timedelta(days=30)
    for future in (never, other):
        changed = build_setup_features(candles, "5m", result.setups,
                                       {**result.features, "levels": future})
        same(early(clean), early(changed))
    # the same change does reach setups created after those levels really ended
    changed = build_setup_features(candles, "5m", result.setups,
                                   {**result.features, "levels": never})
    names = ["profit_side_levels_within_leg", "opposing_liquidity_distance_r"]
    assert not clean[names].equals(changed[names])


def test_active_levels_follow_the_locked_as_of_rule():
    candles = walk()
    result = detect_setups(candles, "5m")
    table = build_setup_features(candles, "5m", result.setups, result.features)
    levels, setups = result.features["levels"], result.setups
    checked = 0
    for row in np.linspace(0, len(table) - 1, 60).astype(int).tolist():
        setup = setups.iloc[row]
        moment = int(to_ms([setup["creation_time"]])[0])
        known = levels_as_of(levels, moment)
        known = known[known["status"] == ACTIVE]
        long = setup["direction"] == "LONG"
        price = setup["reference_price"]
        leg = table["leg_range_bps"].iloc[row] * price / 1e4
        if long:
            side = known.loc[known["side"] == BSL, "level_price"]
            expected = ((side > price) & (side <= price + leg)).sum()
        else:
            side = known.loc[known["side"] == SSL, "level_price"]
            expected = ((side < price) & (side >= price - leg)).sum()
        assert table["profit_side_levels_within_leg"].iloc[row] == expected
        if setup["zone_type"] == "NONE":
            continue
        entry, risk = setup["entry_price"], setup["risk"]
        if long:
            below = known.loc[(known["side"] == SSL) & (known["level_price"] < entry),
                              "level_price"]
            distance = (entry - below.max()) / risk if len(below) else np.nan
        else:
            above = known.loc[(known["side"] == BSL) & (known["level_price"] > entry),
                              "level_price"]
            distance = (above.min() - entry) / risk if len(above) else np.nan
        got = table["opposing_liquidity_distance_r"].iloc[row]
        assert (np.isnan(got) and np.isnan(distance)) or got == pytest.approx(distance)
        checked += 1
    assert checked > 40


def test_level_pools_do_not_change_any_answer(monkeypatch):
    candles = walk()
    result = detect_setups(candles, "5m")
    batched = build_setup_features(candles, "5m", result.setups, result.features)
    monkeypatch.setattr(features_module, "_LEVEL_BATCH", 1)  # a fresh pool for every instant
    same(batched, build_setup_features(candles, "5m", result.setups, result.features))
    monkeypatch.setattr(features_module, "_LEVEL_BATCH", 10**9)  # one pool for everything
    same(batched, build_setup_features(candles, "5m", result.setups, result.features))
    # the formulas read the as-of state only, never the final end of a level
    assert "end_time" not in inspect.getsource(features_module)


# --- 5. hand-built formula cases ----------------------------------------------------------------


class HandCase:
    """One anchor with a known answer for every feature.

    Candles are 5m. The anchor break candle is `anchor`, so T is its close. Prices are flat at
    100 until 20 candles before the anchor, then alternate +1 / -0.5 so the anchor closes at
    P = 105. Every candle spans close +/- 1. The leg is the last 11 candles.

    short=True reflects every price around 105 and swaps every side, so the same setup is seen
    from the SHORT side with the same P.
    """

    def __init__(self, short: bool = False, anchor: int = 125) -> None:
        self.short, self.anchor = short, anchor
        self.flip = (lambda value: 210.0 - value) if short else (lambda value: float(value))
        moves = np.where(np.arange(1, 21) % 2 == 1, 1.0, -0.5)
        base = np.concatenate([np.full(anchor - 19, 100.0), 100.0 + np.cumsum(moves),
                               np.full(4, 105.0)])
        self.base_close = base
        self.close = np.array([self.flip(value) for value in base])
        self.moment = close_of(anchor)

    def candles(self, drop: tuple[int, ...] = ()) -> pd.DataFrame:
        count = len(self.close)
        frame = pd.DataFrame(
            {
                "open_time": [open_of(k) for k in range(count)],
                "open": np.concatenate([[self.close[0]], self.close[:-1]]),
                "high": self.close + 1.0,
                "low": self.close - 1.0,
                "close": self.close,
            }
        )
        return frame.drop(index=list(drop)).reset_index(drop=True)

    def setups(self, **changes) -> pd.DataFrame:
        a, flip = self.anchor, self.flip
        zone = sorted((flip(103.0), flip(104.0)))
        rows = []
        for setup_id, (kind, source) in enumerate((("FVG", 7), ("OB", 3))):
            rows.append(
                {
                    "setup_id": setup_id, "anchor_id": 3, "timestamp": self.moment,
                    "creation_time": self.moment, "timeframe": "5m",
                    "direction": "SHORT" if self.short else "LONG",
                    "setup_family": "STRUCTURE_LEG", "confirmation_event": "CHOCH",
                    "anchor_break_time": open_of(a), "prior_trend": "BEARISH",
                    "leg_start_time": open_of(a - 10), "has_sweep": True, "sweep_count": 2,
                    "sweep_time": open_of(a - 4), "sweep_level_price": flip(100.0),
                    "sweep_level_id": 5, "fvg_count": 1, "ob_count": 2, "zone_type": kind,
                    "zone_source_id": source, "zone_creation_time": close_of(a - 5),
                    "zone_lower": zone[0], "zone_upper": zone[1],
                    "zone_status_at_creation": "ACTIVE", "zone_penetration_at_creation": 25.0,
                    "entry_model": "LIMIT_NEAR_EDGE", "entry_price": flip(104.0),
                    "reference_price": 105.0, "sl_price": flip(102.0), "risk": 2.0,
                    "target_price": flip(108.0), "target_level_id": 1, "rr": 2.0,
                    **changes,
                }
            )
        frame = pd.DataFrame(rows)
        for name, kind in IMMUTABLE_DTYPES.items():
            if kind.startswith("datetime64"):
                frame[name] = pd.to_datetime(frame[name], utc=True)
        return frame.astype(IMMUTABLE_DTYPES)

    def features(self) -> dict[str, pd.DataFrame]:
        a, flip = self.anchor, self.flip
        up, down = ("BEARISH", "BULLISH") if self.short else ("BULLISH", "BEARISH")
        events = [("BOS", a - 65, "NONE", down, 1.0), ("BOS", a - 45, down, down, 1.0),
                  ("INTERNAL_BREAK", a - 35, down, up, 1.0), ("BOS", a - 25, down, down, 1.0),
                  ("INTERNAL_BREAK", a - 15, down, up, 1.0),
                  ("INTERNAL_BREAK", a - 7, down, up, 1.0), ("CHOCH", a, down, up, 2.1)]
        structure = pd.DataFrame(
            {
                "type": [event[0] for event in events],
                "confirmation_time": [close_of(event[1]) for event in events],
                "prior_trend": [event[2] for event in events],
                "direction": [event[3] for event in events],
                "distance": [event[4] for event in events],
            }
        )
        sweeps = pd.DataFrame(
            {
                "level_id": [2, 5], "confirmation_time": [close_of(a - 30), close_of(a - 4)],
                "penetration": [9.0, 0.5], "level_price": [flip(90.0), flip(100.0)],
                "source": ["SWING_LOW", "EQUAL_HIGH" if self.short else "EQUAL_LOW"],
                "source_count": [1, 3],
            }
        )
        stop_side, profit_side = ("BSL", "SSL") if self.short else ("SSL", "BSL")
        levels = [
            (stop_side, 103.0, 50, None),  # active, but not the nearest
            (stop_side, 103.5, 60, a - 1),  # ended before T
            (stop_side, 103.8, 60, a + 2),  # ends after T: still active at T, the nearest
            (stop_side, 103.9, a + 1, None),  # created after T
            (profit_side, 106.0, 10, None),  # inside the band
            (profit_side, 110.0, 10, None),  # on the far edge of the band: counted
            (profit_side, 110.5, 10, None),  # beyond the band
            (profit_side, 107.0, 20, a),  # ended exactly at T: gone
            (profit_side, 108.0, a, None),  # created exactly at T: active
            (profit_side, 109.0, a + 1, None),  # created after T
            (profit_side, 105.0, 10, None),  # exactly at P: not beyond it
        ]
        level_table = pd.DataFrame(
            {
                "side": [level[0] for level in levels],
                "level_price": [flip(level[1]) for level in levels],
                "creation_time": [close_of(level[2]) for level in levels],
                "end_time": pd.to_datetime(
                    [None if level[3] is None else close_of(level[3]) for level in levels],
                    utc=True,
                ),
                "status": ["ACTIVE" if level[3] is None else "SWEPT" for level in levels],
                "end_reason": ["" if level[3] is None else "SWEPT" for level in levels],
            }
        )
        fvg = pd.DataFrame({"fvg_id": [7], "gap_size": [1.0],
                            "source_candle_2_time": [open_of(a - 6)]})
        ob = pd.DataFrame({"ob_id": [3], "source_run_length": [2], "displacement_bps": [12.5],
                           "bars_to_trigger": [4]})
        return {"structure": structure, "sweeps": sweeps, "levels": level_table, "fvg": fvg,
                "ob": ob}

    def higher(self) -> list[HigherTimeframe]:
        flip = self.flip
        up, down = ("BEARISH", "BULLISH") if self.short else ("BULLISH", "BEARISH")
        day = pd.Timestamp("2024-01-01", tz="UTC")

        def candle_table(first: pd.Timestamp, hours: int, count: int, special: dict):
            rows = []
            for k in range(count):
                opened = first + pd.Timedelta(hours=hours * k)
                high, low = special.get(opened, (110.0, 100.0))
                high, low = max(flip(high), flip(low)), min(flip(high), flip(low))
                rows.append({"open_time": opened, "open": 105.0, "high": high, "low": low,
                             "close": 105.0})
            return pd.DataFrame(rows)

        hourly = candle_table(day - pd.Timedelta(hours=14), 1, 27, {
            day - pd.Timedelta(hours=11): (150.0, 100.0),  # older than the 20-candle window
            day + pd.Timedelta(hours=2): (115.0, 100.0),
            day + pd.Timedelta(hours=5): (110.0, 90.0),
            day + pd.Timedelta(hours=10): (200.0, 1.0),  # still open at T
        })
        hourly_events = pd.DataFrame(
            {
                "type": ["BOS", "CHOCH", "INTERNAL_BREAK", "BOS"],
                "direction": [up, down, up, up],
                "confirmation_time": [day + pd.Timedelta(hours=h) for h in (3, 8, 10, 11)],
            }
        )
        four_hour = candle_table(day - pd.Timedelta(hours=80), 4, 23, {
            day - pd.Timedelta(hours=40): (120.0, 100.0),
            day - pd.Timedelta(hours=20): (110.0, 80.0),
            day + pd.Timedelta(hours=8): (300.0, 1.0),  # still open at T
        })
        no_events = pd.DataFrame(
            {"type": pd.Series([], dtype="str"), "direction": pd.Series([], dtype="str"),
             "confirmation_time": pd.to_datetime([], utc=True)}
        )
        return [HigherTimeframe("1h", hourly, hourly_events),
                HigherTimeframe("4h", four_hour, no_events)]

    def build(self, **changes) -> pd.DataFrame:
        return build_setup_features(self.candles(), "5m", self.setups(**changes),
                                    self.features(), self.higher())


def hand_expected(case: HandCase) -> dict[str, float]:
    """The answers worked out from the definitions, not from the code."""
    close = case.close
    last = case.anchor
    window = close[last - 19 : last + 1]
    long_window = close[last - 99 : last + 1]
    returns = np.diff(np.log(close[last - 20 : last + 1]))
    range_20 = float(np.mean(2.0 / window))
    range_100 = float(np.mean(2.0 / long_window))
    entry = case.flip(104.0)
    return {
        "is_choch": 1.0,
        "leg_range_bps": 5.0 / 105.0 * 1e4,  # leg spans 101.5 .. 106.5
        "leg_bars": 11.0,
        "break_distance_bps": 2.1 / 105.0 * 1e4,
        "bars_since_prev_structure": 25.0,
        "bos_run_length": 3.0,
        "internal_breaks_since_prev": 2.0,
        "has_sweep": 1.0,
        "sweep_count": 2.0,
        "sweep_age_bars": 4.0,
        "sweep_penetration_bps": 0.5 / case.flip(100.0) * 1e4,
        "sweep_is_equal_pool": 1.0,
        "sweep_source_count": 3.0,
        "opposing_liquidity_distance_r": 0.2 / 2.0,  # nearest active stop-side level is 103.8
        "profit_side_levels_within_leg": 3.0,  # 106, 108 and 110
        "zone_width_bps": 1.0 / 105.0 * 1e4,
        "zone_width_over_risk": 0.5,
        "zone_age_bars": 5.0,
        "zone_position_in_leg": 2.0 / 5.0,  # midpoint 103.5 in 101.5 .. 106.5
        "entry_retrace_bps": 1.0 / 105.0 * 1e4,
        "entry_retrace_over_risk": 0.5,
        "zone_penetration_at_creation": 25.0,
        "fvg_count": 1.0,
        "ob_count": 2.0,
        "gap_over_middle_candle_range": 0.5,  # gap 1.0 over a candle spanning 2.0
        "risk_bps": 2.0 / entry * 1e4,
        "rr": 2.0,
        "has_target": 1.0,
        "protected_distance_bps": 3.0 / 105.0 * 1e4,
        "hour_utc": 10.0,
        "day_of_week": 0.0,  # 2024-01-01 is a Monday
        "month": 1.0,
        "range_20": range_20,
        "range_100": range_100,
        "range_ratio": range_20 / range_100,
        "realized_vol_20": float(np.std(returns, ddof=1)),
        "risk_over_range_20": 2.0 / entry / range_20,
        "directional_move_100": 5.0 / 105.0,  # 100 -> 105 in the trade direction
        "efficiency_20": 5.0 / 15.0,  # net 5 over a path of 10 * 1 + 10 * 0.5
        "htf_1h_trend_aligned": -1.0,  # latest 1h BOS / CHoCH at or before T is against it
        "htf_1h_bars_since_structure": 2.5,  # confirmed 08:00, T is 10:30
        "htf_1h_range_position": 15.0 / 25.0,  # P = 105 in 90 .. 115
        "htf_4h_range_position": 25.0 / 40.0,  # P = 105 in 80 .. 120
    }


OB_ONLY = {"source_run_length": 2.0, "displacement_bps": 12.5, "bars_to_trigger": 4.0}


@pytest.mark.parametrize("short", [False, True])
def test_hand_built_case_gives_the_worked_answer_for_every_feature(short):
    case = HandCase(short=short)
    assert case.close[case.anchor] == 105.0 and case.moment == pd.Timestamp(
        "2024-01-01 10:30", tz="UTC"
    )
    table = case.build()
    expected = hand_expected(case)
    gap_row, block_row = table.iloc[0], table.iloc[1]
    for name, value in expected.items():
        assert gap_row[name] == pytest.approx(value, rel=1e-12), name
    for name, value in OB_ONLY.items():
        assert np.isnan(gap_row[name]), name  # an FVG setup has no order-block attribute
        assert block_row[name] == pytest.approx(value), name
    assert np.isnan(block_row["gap_over_middle_candle_range"])
    # no 4h BOS / CHoCH exists, so those two stay empty
    assert np.isnan(gap_row["htf_4h_trend_aligned"])
    assert np.isnan(gap_row["htf_4h_bars_since_structure"])
    assert set(expected) | set(OB_ONLY) | {
        "htf_4h_trend_aligned", "htf_4h_bars_since_structure"
    } == set(FEATURES)


def test_direction_handling_makes_long_and_short_mirror_images_agree():
    long, short = HandCase(short=False).build().iloc[0], HandCase(short=True).build().iloc[0]
    signed = [
        "leg_range_bps", "zone_position_in_leg", "entry_retrace_bps", "entry_retrace_over_risk",
        "protected_distance_bps", "opposing_liquidity_distance_r",
        "profit_side_levels_within_leg", "directional_move_100", "efficiency_20", "rr",
        "htf_1h_trend_aligned", "htf_1h_range_position", "htf_4h_range_position",
        "zone_width_bps", "zone_width_over_risk", "break_distance_bps",
    ]
    for name in signed:
        assert short[name] == pytest.approx(long[name], rel=1e-12), name


# --- 4. higher-timeframe close boundary ---------------------------------------------------------


def hourly_context(moment: pd.Timestamp, special: dict, events: list) -> HigherTimeframe:
    first = moment.floor("h") - pd.Timedelta(hours=30)
    rows = []
    for k in range(40):
        opened = first + pd.Timedelta(hours=k)
        high, low = special.get(opened, (110.0, 100.0))
        rows.append({"open_time": opened, "open": 105.0, "high": high, "low": low,
                     "close": 105.0})
    structure = pd.DataFrame(
        {"type": [event[0] for event in events], "direction": [event[1] for event in events],
         "confirmation_time": [event[2] for event in events]}
    )
    return HigherTimeframe("1h", pd.DataFrame(rows), structure)


def test_higher_timeframe_candle_is_used_only_once_it_has_closed():
    case = HandCase(anchor=119)  # T = 10:00 exactly, a 1h boundary
    moment = case.moment
    assert moment == pd.Timestamp("2024-01-01 10:00", tz="UTC")
    just_closed, still_open = moment - pd.Timedelta(hours=1), moment

    def position(special: dict) -> float:
        context = hourly_context(moment, special, [])
        table = build_setup_features(case.candles(), "5m", case.setups(), case.features(),
                                     [context])
        return table["htf_1h_range_position"].iloc[0]

    assert position({}) == pytest.approx(0.5)  # 105 in 100 .. 110
    # the candle that closes exactly at T is known at T
    assert position({just_closed: (110.0, 90.0)}) == pytest.approx(15.0 / 20.0)
    # the candle that opens at T is not, whatever it holds
    assert position({still_open: (500.0, 1.0)}) == pytest.approx(0.5)
    # one candle too old for the 20-candle window is ignored as well
    assert position({moment - pd.Timedelta(hours=21): (500.0, 1.0)}) == pytest.approx(0.5)
    assert position({moment - pd.Timedelta(hours=20): (130.0, 100.0)}) == pytest.approx(5 / 30)


def test_higher_timeframe_event_is_used_only_once_it_is_confirmed():
    case = HandCase(anchor=119)
    moment = case.moment

    def trend(events: list) -> tuple[float, float]:
        context = hourly_context(moment, {}, events)
        table = build_setup_features(case.candles(), "5m", case.setups(), case.features(),
                                     [context])
        row = table.iloc[0]
        return row["htf_1h_trend_aligned"], row["htf_1h_bars_since_structure"]

    earlier = ("BOS", "BEARISH", moment - pd.Timedelta(hours=3))
    assert trend([earlier]) == (-1.0, 3.0)
    assert trend([earlier, ("CHOCH", "BULLISH", moment)]) == (1.0, 0.0)  # confirmed exactly at T
    later = ("CHOCH", "BULLISH", moment + pd.Timedelta(milliseconds=1))
    assert trend([earlier, later]) == (-1.0, 3.0)
    internal = ("INTERNAL_BREAK", "BULLISH", moment - pd.Timedelta(hours=1))
    assert trend([earlier, internal]) == (-1.0, 3.0)  # internal breaks do not set the trend


def test_higher_timeframe_candles_built_from_partial_data_agree_at_t():
    candles = walk(3000, seed=5)
    moment = START + 2000 * STEP + 7 * STEP  # not on a 1h boundary
    assert moment % HOUR != 0
    full = higher_timeframe(resample(candles, "1h"), "1h")
    partial = higher_timeframe(resample(closed_by(candles, "5m", moment), "1h"), "1h",
                               as_of_ms=moment)
    closed = to_ms(full.candles["open_time"]) + HOUR <= moment
    pd.testing.assert_frame_equal(full.candles[closed].reset_index(drop=True), partial.candles)
    assert (to_ms(partial.candles["open_time"]) + HOUR <= moment).all()


# --- 6. missing values --------------------------------------------------------------------------


def test_missing_values_stay_empty_and_are_never_zero_filled():
    case = HandCase()
    bare = case.build(
        zone_type="NONE", zone_source_id=None, zone_creation_time=pd.NaT, zone_lower=np.nan,
        zone_upper=np.nan, zone_penetration_at_creation=np.nan, entry_price=np.nan, risk=np.nan,
        target_price=np.nan, rr=np.nan, has_sweep=False, sweep_count=0, sweep_time=pd.NaT,
        sweep_level_id=None, sweep_level_price=np.nan, fvg_count=0, ob_count=0,
    ).iloc[0]
    empty = [
        "zone_width_bps", "zone_width_over_risk", "zone_age_bars", "zone_position_in_leg",
        "entry_retrace_bps", "entry_retrace_over_risk", "zone_penetration_at_creation",
        "risk_bps", "rr", "has_target", "risk_over_range_20", "opposing_liquidity_distance_r",
        "sweep_age_bars", "sweep_penetration_bps", "sweep_is_equal_pool", "sweep_source_count",
        "source_run_length", "displacement_bps", "bars_to_trigger",
        "gap_over_middle_candle_range",
    ]
    for name in empty:
        assert np.isnan(bare[name]), name
    # facts that exist without a zone or a sweep are still filled, with true zeros
    assert (bare["has_sweep"], bare["sweep_count"], bare["fvg_count"]) == (0.0, 0.0, 0.0)
    assert bare["leg_bars"] == 11.0 and bare["protected_distance_bps"] > 0
    assert bare["profit_side_levels_within_leg"] == 3.0

    no_target = case.build(target_price=np.nan, rr=np.nan).iloc[0]
    assert no_target["has_target"] == 0.0 and np.isnan(no_target["rr"])


def test_a_gap_inside_a_window_empties_the_features_that_need_it():
    case = HandCase()
    full = case.build().iloc[0]

    def with_gap(position: int) -> pd.Series:
        table = build_setup_features(case.candles(drop=(position,)), "5m", case.setups(),
                                     case.features(), case.higher())
        return table.iloc[0]

    old = with_gap(case.anchor - 50)  # inside the 100-candle window only
    for name in ("range_100", "range_ratio", "directional_move_100"):
        assert np.isnan(old[name]), name
    for name in ("range_20", "realized_vol_20", "efficiency_20", "risk_over_range_20"):
        assert old[name] == pytest.approx(full[name]), name

    recent = with_gap(case.anchor - 15)  # inside both windows
    for name in ("range_20", "range_100", "range_ratio", "realized_vol_20", "efficiency_20",
                 "risk_over_range_20", "directional_move_100"):
        assert np.isnan(recent[name]), name

    edge = with_gap(case.anchor - 20)  # 20 candles remain, the 21st is missing
    assert edge["range_20"] == pytest.approx(full["range_20"])
    assert np.isnan(edge["realized_vol_20"]) and np.isnan(edge["efficiency_20"])


def test_higher_timeframe_features_are_empty_when_the_timeframe_is_not_higher():
    table, _ = pipeline(walk(2500, 11, "1h"), "1h", higher=("1h", "4h"))
    assert len(table) > 50
    for name in ("htf_1h_trend_aligned", "htf_1h_bars_since_structure", "htf_1h_range_position"):
        assert table[name].isna().all(), name
    assert table["htf_4h_range_position"].notna().any()

    stale = HandCase()
    old_only = hourly_context(stale.moment - pd.Timedelta(hours=6), {}, [])
    old_only = HigherTimeframe("1h", old_only.candles.iloc[:30], old_only.structure)
    table = build_setup_features(stale.candles(), "5m", stale.setups(), stale.features(),
                                 [old_only])
    # the newest closed 1h candle is hours old: the range is not known "as of T"
    assert np.isnan(table["htf_1h_range_position"].iloc[0])


def test_feature_table_shape_and_types():
    table, result = pipeline(walk(2000))
    assert list(table.columns) == KEY_COLUMNS + FEATURES
    assert len(table) == len(result.setups)
    assert table["setup_id"].tolist() == result.setups["setup_id"].tolist()
    assert all(table[name].dtype == "float64" for name in FEATURES)
    with pytest.raises(ValueError, match="not built from these candles"):
        build_setup_features(walk(2000, seed=99), "5m", result.setups, result.features)
