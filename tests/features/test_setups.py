"""Setup engine unit tests (no store, no network).

Two kinds of test:

* Rule tests feed `run_setups` small hand-built feature tables through the `Scenario` helper, so
  every qualification rule can be hit exactly. Candle k opens at 00:00 + 5k minutes and, unless
  a test changes it, trades between 104 and 106.
* End-to-end tests run the real Phase 2-6 engines on candles through `detect_setups`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from helpers import ms, random_walk_candles
from smc.features.fvg import fvg_as_of
from smc.features.liquidity import levels_as_of
from smc.features.ob import ob_as_of
from smc.features.setups import (
    CANCELLED,
    CREATED,
    ENTRY_THROUGH,
    ENTRY_TOUCHED,
    EVENT_COLUMNS,
    LONG,
    NO_ZONE,
    PENDING,
    SETUP_COLUMNS,
    SHORT,
    _times,
    detect_setups,
    empty_events,
    empty_setups,
    run_setups,
    setups_as_of,
)
from smc.features.swings import SwingConfig
from smc.timeutils import from_ms, interval_ms, to_ms

START = ms("2024-01-01 00:00")
BULLISH, BEARISH = "BULLISH", "BEARISH"
CFG1 = SwingConfig(left_bars=1, right_bars=1)
CFG3 = SwingConfig(left_bars=3, right_bars=3)


class Scenario:
    """Hand-built candles and feature tables for one timeframe."""

    def __init__(self, count: int = 40, timeframe: str = "5m") -> None:
        self.timeframe, self.step = timeframe, interval_ms(timeframe)
        self.high = np.full(count, 106.0)
        self.low = np.full(count, 104.0)
        self.present = np.ones(count, dtype=bool)
        self.anchors: list[dict] = []
        self.fvgs: list[dict] = []
        self.obs: list[dict] = []
        self.sweeps: list[dict] = []
        self.levels: list[dict] = []

    def open(self, k: int) -> int:
        return START + k * self.step

    def close(self, k: int) -> int:
        return START + (k + 1) * self.step

    def at(self, k: int) -> pd.Timestamp:
        return pd.Timestamp(self.open(k), unit="ms", tz="UTC")

    def candle(self, k: int, *, high: float | None = None, low: float | None = None) -> None:
        if high is not None:
            self.high[k] = high
        if low is not None:
            self.low[k] = low

    def drop(self, k: int) -> None:
        self.present[k] = False

    def anchor(self, k, direction=BULLISH, *, kind="BOS", leg=4, stop=95.0, close=105.0,
               prior="NONE") -> None:
        self.anchors.append(
            {"timestamp": self.close(k), "break_time": self.open(k), "type": kind,
             "direction": direction, "prior_trend": prior, "broken_swing_time": self.open(leg),
             "protected_price": stop, "break_price": close}
        )

    def _zone(self, created_k, first_k, lower, upper, direction, touched, later, ended) -> dict:
        history = [(self.close(created_k), 0.0)]
        for event in (touched, later):
            if event is not None:
                history.append((self.close(event[0]), float(event[1])))
        return {
            "direction": direction, "lower_price": lower, "upper_price": upper,
            "creation_time": self.close(created_k), "first_candle": self.open(first_k),
            "first_touch_time": None if touched is None else self.close(touched[0]),
            "end_time": None if ended is None else self.close(ended), "history": history,
        }

    def fvg(self, first, lower, upper, direction=BULLISH, *, touched=None, later=None,
            ended=None) -> None:
        """An FVG on candles first, first+1, first+2 (known at the close of first+2)."""
        self.fvgs.append(self._zone(first + 2, first, lower, upper, direction, touched, later,
                                    ended))

    def ob(self, source, trigger, lower, upper, direction=BULLISH, *, touched=None, later=None,
           ended=None) -> None:
        self.obs.append(self._zone(trigger, source, lower, upper, direction, touched, later, ended))

    def sweep(self, k, side, price, level_id=0) -> None:
        self.sweeps.append(
            {"side": side, "sweep_time": self.open(k), "level_price": price, "level_id": level_id}
        )

    def level(self, side, price, created=0, ended=None) -> int:
        self.levels.append(
            {"level_id": len(self.levels), "side": side, "level_price": price,
             "creation_time": self.close(created),
             "end_time": None if ended is None else self.close(ended)}
        )
        return len(self.levels) - 1

    def _zone_tables(self, zones, id_column, first_column, percentage_column):
        zones = sorted(zones, key=lambda zone: zone["creation_time"])
        table = pd.DataFrame(
            {
                id_column: np.arange(len(zones), dtype="int64"),
                "direction": pd.Series([z["direction"] for z in zones], dtype="str"),
                "lower_price": np.array([z["lower_price"] for z in zones], dtype="float64"),
                "upper_price": np.array([z["upper_price"] for z in zones], dtype="float64"),
                "creation_time": _times([z["creation_time"] for z in zones]),
                first_column: _times([z["first_candle"] for z in zones]),
                "first_touch_time": _times([z["first_touch_time"] for z in zones]),
                "end_time": _times([z["end_time"] for z in zones]),
            }
        )
        history = sorted(
            (stamp, zone_id, pct) for zone_id, z in enumerate(zones) for stamp, pct in z["history"]
        )
        events = pd.DataFrame(
            {
                "timestamp": _times([row[0] for row in history]),
                id_column: np.array([row[1] for row in history], dtype="int64"),
                percentage_column: np.array([row[2] for row in history], dtype="float64"),
            }
        )
        return table, events

    def run(self):
        index = np.nonzero(self.present)[0]
        open_ms = START + index.astype("int64") * self.step
        anchors = sorted(self.anchors, key=lambda anchor: anchor["timestamp"])
        structure = pd.DataFrame(
            {
                "timestamp": _times([a["timestamp"] for a in anchors]),
                "break_time": _times([a["break_time"] for a in anchors]),
                "type": pd.Series([a["type"] for a in anchors], dtype="str"),
                "direction": pd.Series([a["direction"] for a in anchors], dtype="str"),
                "prior_trend": pd.Series([a["prior_trend"] for a in anchors], dtype="str"),
                "broken_swing_time": _times([a["broken_swing_time"] for a in anchors]),
                "protected_price": np.array([a["protected_price"] for a in anchors], dtype=float),
                "break_price": np.array([a["break_price"] for a in anchors], dtype=float),
            }
        )
        sweeps = sorted(self.sweeps, key=lambda sweep: sweep["sweep_time"])
        sweep_table = pd.DataFrame(
            {
                "side": pd.Series([s["side"] for s in sweeps], dtype="str"),
                "sweep_time": _times([s["sweep_time"] for s in sweeps]),
                "level_price": np.array([s["level_price"] for s in sweeps], dtype="float64"),
                "level_id": np.array([s["level_id"] for s in sweeps], dtype="int64"),
            }
        )
        level_table = pd.DataFrame(
            {
                "level_id": np.array([lv["level_id"] for lv in self.levels], dtype="int64"),
                "side": pd.Series([lv["side"] for lv in self.levels], dtype="str"),
                "level_price": np.array([lv["level_price"] for lv in self.levels], dtype=float),
                "creation_time": _times([lv["creation_time"] for lv in self.levels]),
                "end_time": _times([lv["end_time"] for lv in self.levels]),
            }
        )
        fvg, fvg_events = self._zone_tables(
            self.fvgs, "fvg_id", "source_candle_1_time", "fill_percentage"
        )
        ob, ob_events = self._zone_tables(
            self.obs, "ob_id", "source_candle_time", "penetration_percentage"
        )
        return run_setups(
            open_ms, self.high[index], self.low[index], structure, sweep_table, level_table,
            fvg, fvg_events, ob, ob_events, self.timeframe,
        )


def base() -> Scenario:
    """A bullish BOS at candle 10 (known 00:55); its leg starts at candle 4; stop 95, close 105."""
    scenario = Scenario()
    scenario.anchor(10)
    return scenario


def log(events: pd.DataFrame) -> list[tuple]:
    return list(zip(events["timestamp"], events["setup_id"], events["event"], strict=True))


# --- rows: anchors and zones ---------------------------------------------------------------


def test_bos_with_fvg():
    s = base()
    s.fvg(6, 100.0, 102.0)  # candles 6-8, known at the close of candle 8
    setups, events, _ = s.run()

    assert list(setups.columns) == SETUP_COLUMNS
    assert len(setups) == 1
    row = setups.iloc[0]
    assert (row["setup_id"], row["anchor_id"], row["setup_family"]) == (0, 0, "STRUCTURE_LEG")
    assert (row["direction"], row["confirmation_event"]) == (LONG, "BOS")
    assert row["timestamp"] == row["creation_time"] == s.at(11)  # close of the break candle
    assert (row["anchor_break_time"], row["leg_start_time"]) == (s.at(10), s.at(4))
    assert (row["zone_type"], row["zone_source_id"]) == ("FVG", 0)
    assert (row["zone_lower"], row["zone_upper"], row["zone_creation_time"]) == (
        100.0, 102.0, s.at(9),
    )
    assert (row["zone_status_at_creation"], row["zone_penetration_at_creation"]) == ("ACTIVE", 0.0)
    assert (row["entry_model"], row["entry_price"]) == ("LIMIT_NEAR_EDGE", 102.0)  # upper edge
    assert (row["reference_price"], row["sl_price"], row["risk"]) == (105.0, 95.0, 7.0)
    assert (row["fvg_count"], row["ob_count"]) == (1, 0)
    assert row["status"] == PENDING and pd.isna(row["entry_touch_time"])
    assert log(events) == [(s.at(11), 0, CREATED)]


def test_choch_with_ob_short():
    s = Scenario()
    s.anchor(10, BEARISH, kind="CHOCH", stop=115.0, close=105.0, prior="BULLISH")
    s.ob(6, 7, 108.0, 110.0, BEARISH)
    row = s.run()[0].iloc[0]
    assert (row["direction"], row["confirmation_event"], row["prior_trend"]) == (
        SHORT, "CHOCH", "BULLISH",
    )
    assert (row["zone_type"], row["zone_creation_time"]) == ("OB", s.at(8))
    assert row["entry_price"] == 108.0  # the lower edge is the near edge of a bearish zone
    assert (row["sl_price"], row["risk"]) == (115.0, 7.0)


def test_internal_break_is_not_an_anchor():
    s = Scenario()
    s.anchor(10, kind="INTERNAL_BREAK")
    s.fvg(6, 100.0, 102.0)
    setups, events, diag = s.run()
    assert setups.empty and events.empty and diag.anchors == 0
    assert list(setups.columns) == SETUP_COLUMNS and list(events.columns) == EVENT_COLUMNS
    assert setups.dtypes.equals(empty_setups().dtypes)
    assert events.dtypes.equals(empty_events().dtypes)


def test_one_row_per_anchor_and_zone_including_overlapping_and_nested_zones():
    s = base()
    s.fvg(5, 100.0, 103.0)
    s.fvg(6, 101.0, 102.0)  # nested inside the first
    s.ob(6, 8, 99.0, 102.5)  # overlaps both
    setups = s.run()[0]
    # FVG rows first, then OB rows, each in creation order; nothing is ranked or merged
    assert setups[["zone_type", "zone_source_id", "entry_price"]].values.tolist() == [
        ["FVG", 0, 103.0],
        ["FVG", 1, 102.0],
        ["OB", 0, 102.5],
    ]
    assert setups["anchor_id"].tolist() == [0, 0, 0]
    assert setups["setup_id"].tolist() == [0, 1, 2]
    assert setups["fvg_count"].tolist() == [2, 2, 2] and setups["ob_count"].tolist() == [1, 1, 1]


def test_anchor_without_a_zone_gives_exactly_one_no_zone_row():
    setups, events, _ = base().run()
    assert len(setups) == 1
    row = setups.iloc[0]
    assert (row["zone_type"], row["entry_model"], row["status"]) == ("NONE", "NONE", NO_ZONE)
    assert pd.isna(row["zone_source_id"]) and pd.isna(row["zone_creation_time"])
    assert np.isnan(row["entry_price"]) and np.isnan(row["risk"]) and np.isnan(row["rr"])
    assert (row["sl_price"], row["reference_price"]) == (95.0, 105.0)  # structure info is kept
    assert (row["fvg_count"], row["ob_count"]) == (0, 0)
    assert log(events) == [(s_at(11), 0, CREATED)]


def s_at(k: int) -> pd.Timestamp:
    return Scenario().at(k)


def test_no_zone_row_is_never_touched_or_cancelled():
    s = base()
    s.candle(12, low=50.0)
    s.anchor(20)
    setups, events, _ = s.run()
    assert setups["status"].tolist() == [NO_ZONE, NO_ZONE]
    assert [event for _, _, event in log(events)] == [CREATED, CREATED]


def test_zone_must_lie_inside_the_leg():
    s = base()  # the leg is candles 4..10
    s.fvg(3, 100.0, 101.0)  # first candle before the leg: excluded
    s.fvg(4, 100.0, 102.0)  # first candle is the leg's first candle: included
    s.ob(3, 6, 99.0, 100.5)  # source before the leg: excluded
    s.ob(4, 6, 99.0, 103.0)  # source is the leg's first candle: included
    setups = s.run()[0]
    assert setups[["zone_type", "entry_price"]].values.tolist() == [["FVG", 102.0], ["OB", 103.0]]


def test_zone_created_after_the_anchor_close_is_excluded():
    s = base()
    s.fvg(9, 100.0, 101.0)  # third candle is 11, after the break candle 10
    s.ob(9, 11, 99.0, 100.0)  # trigger candle 11
    s.fvg(8, 100.0, 102.0)  # third candle is the break candle itself: known exactly at T
    s.ob(8, 10, 99.0, 103.0)  # trigger is the break candle itself
    setups = s.run()[0]
    assert setups[["zone_type", "entry_price"]].values.tolist() == [["FVG", 102.0], ["OB", 103.0]]
    assert (setups["zone_creation_time"] <= setups["creation_time"]).all()


def test_zone_already_ended_at_the_anchor_close_is_excluded():
    s = base()
    s.fvg(5, 100.0, 101.0, ended=9)  # filled before T
    s.fvg(6, 100.0, 101.5, ended=10)  # filled by the break candle, i.e. exactly at T
    s.ob(5, 6, 99.0, 100.0, ended=8)  # invalidated before T
    s.fvg(6, 100.0, 102.0, ended=15)  # still open at T; it ends later
    setups = s.run()[0]
    assert setups[["zone_type", "entry_price"]].values.tolist() == [["FVG", 102.0]]


def test_zone_state_is_the_state_known_at_the_anchor_close():
    s = base()
    # 25% filled before T, 60% after T, ended later still
    s.fvg(5, 100.0, 104.0, touched=(9, 25.0), later=(14, 60.0), ended=18)
    s.ob(5, 6, 99.0, 103.0, touched=(10, 50.0), later=(13, 100.0))  # touched by the break candle
    s.ob(6, 7, 99.0, 102.0, touched=(12, 40.0))  # first touched after T
    setups = s.run()[0]
    columns = ["zone_type", "zone_status_at_creation", "zone_penetration_at_creation"]
    assert setups[columns].values.tolist() == [
        ["FVG", "PARTIALLY_FILLED", 25.0],
        ["OB", "MITIGATED", 50.0],
        ["OB", "ACTIVE", 0.0],
    ]


def test_zone_whose_near_edge_is_beyond_the_anchor_close_is_excluded():
    s = base()  # close 105
    s.fvg(5, 100.0, 107.0)  # price closed inside the zone
    s.fvg(6, 100.0, 105.0)  # near edge exactly at the close: allowed
    setups, _, diag = s.run()
    assert setups["entry_price"].tolist() == [105.0]
    assert diag.zones_rejected_beyond_close == 1

    short = Scenario()
    short.anchor(10, BEARISH, stop=115.0, close=105.0)
    short.fvg(5, 103.0, 110.0, BEARISH)  # lower edge below the close
    short.fvg(6, 105.0, 110.0, BEARISH)
    assert short.run()[0]["entry_price"].tolist() == [105.0]


def test_zone_without_strictly_positive_risk_is_not_a_setup():
    s = base()  # stop 95
    s.fvg(5, 90.0, 95.0)  # entry would equal the stop: zero risk
    s.fvg(6, 90.0, 94.0)  # entry below the stop: negative risk
    setups, _, diag = s.run()
    assert diag.zones_rejected_risk == 2
    assert setups["zone_type"].tolist() == ["NONE"]  # the anchor is kept as a structure-only row
    assert setups["status"].tolist() == [NO_ZONE]

    s.fvg(7, 90.0, 95.5)  # the smallest positive risk is fine
    setups, _, _ = s.run()
    assert setups[["zone_type", "risk"]].values.tolist() == [["FVG", 0.5]]
    assert (setups["risk"] > 0).all()

    short = Scenario()
    short.anchor(10, BEARISH, stop=115.0, close=105.0)
    short.ob(5, 6, 115.0, 118.0, BEARISH)  # entry 115 == stop
    setups, _, diag = short.run()
    assert diag.zones_rejected_risk == 1 and setups["zone_type"].tolist() == ["NONE"]


def test_wrong_direction_zones_are_ignored():
    s = base()
    s.fvg(6, 100.0, 102.0, BEARISH)
    s.ob(6, 7, 99.0, 101.0, BEARISH)
    assert s.run()[0]["zone_type"].tolist() == ["NONE"]


# --- sweep metadata ------------------------------------------------------------------------


def test_sweep_of_the_opposite_side_inside_the_leg_is_recorded():
    s = base()
    s.fvg(6, 100.0, 102.0)
    s.sweep(7, "SSL", 98.5, level_id=42)
    row = s.run()[0].iloc[0]
    assert (bool(row["has_sweep"]), row["sweep_count"]) == (True, 1)
    assert (row["sweep_time"], row["sweep_level_price"], row["sweep_level_id"]) == (
        s.at(7), 98.5, 42,
    )


def test_sweep_side_and_leg_boundaries():
    def sweep_info(build) -> tuple[bool, int]:
        s = base()
        build(s)
        row = s.run()[0].iloc[0]
        return bool(row["has_sweep"]), int(row["sweep_count"])

    assert sweep_info(lambda s: s.sweep(7, "BSL", 110.0)) == (False, 0)  # wrong side for a LONG
    assert sweep_info(lambda s: s.sweep(3, "SSL", 98.0)) == (False, 0)  # before the leg
    assert sweep_info(lambda s: s.sweep(11, "SSL", 98.0)) == (False, 0)  # after the break candle
    assert sweep_info(lambda s: s.sweep(4, "SSL", 98.0)) == (True, 1)  # first candle of the leg
    assert sweep_info(lambda s: s.sweep(10, "SSL", 98.0)) == (True, 1)  # the break candle itself

    short = Scenario()
    short.anchor(10, BEARISH, stop=115.0, close=105.0)
    short.sweep(7, "BSL", 112.0)
    short.sweep(8, "SSL", 98.0)
    row = short.run()[0].iloc[0]
    assert (bool(row["has_sweep"]), row["sweep_count"], row["sweep_level_price"]) == (
        True, 1, 112.0,
    )


def test_several_sweeps_keep_the_most_recent_as_reference():
    s = base()
    s.sweep(5, "SSL", 99.0, level_id=1)
    s.sweep(8, "SSL", 98.0, level_id=2)  # most recent candle, listed first
    s.sweep(8, "SSL", 97.0, level_id=3)  # same candle, a second level
    row = s.run()[0].iloc[0]
    assert (row["sweep_count"], row["sweep_time"], row["sweep_level_id"]) == (3, s.at(8), 2)
    assert pd.isna(base().run()[0].iloc[0]["sweep_time"])  # no sweep: empty reference


# --- target metadata -----------------------------------------------------------------------


def test_target_is_the_nearest_active_level_beyond_the_close():
    s = base()
    s.fvg(6, 100.0, 102.0)
    s.level("BSL", 108.0)
    near = s.level("BSL", 107.0)
    s.level("BSL", 105.0)  # not strictly beyond the close (105)
    s.level("BSL", 104.0)  # on the wrong side of the close
    s.level("SSL", 106.5)  # sell-side: not a target for a LONG
    s.level("BSL", 106.0, ended=8)  # ended before T
    s.level("BSL", 106.2, ended=10)  # ended exactly at T
    s.level("BSL", 106.4, created=11)  # created after T
    row = s.run()[0].iloc[0]
    assert (row["target_price"], row["target_level_id"]) == (107.0, near)
    assert row["rr"] == pytest.approx((107.0 - 102.0) / (102.0 - 95.0))


def test_target_tie_uses_the_lowest_level_id_and_short_is_the_mirror():
    s = base()
    s.fvg(6, 100.0, 102.0)
    first = s.level("BSL", 107.0)
    s.level("BSL", 107.0)
    assert s.run()[0].iloc[0]["target_level_id"] == first

    short = Scenario()
    short.anchor(10, BEARISH, stop=115.0, close=105.0)
    short.ob(6, 7, 108.0, 110.0, BEARISH)
    short.level("SSL", 99.0)
    target = short.level("SSL", 100.0)
    short.level("BSL", 103.0)
    row = short.run()[0].iloc[0]
    assert (row["target_price"], row["target_level_id"]) == (100.0, target)
    assert row["rr"] == pytest.approx((108.0 - 100.0) / (115.0 - 108.0))  # reward / risk, positive


def test_missing_target_leaves_the_setup_valid():
    s = base()
    s.fvg(6, 100.0, 102.0)
    row = s.run()[0].iloc[0]
    assert pd.isna(row["target_price"]) and pd.isna(row["target_level_id"]) and np.isnan(row["rr"])
    assert row["status"] == PENDING and row["risk"] == 7.0


def test_target_snapshot_does_not_change_when_the_level_ends_later():
    s = base()
    s.fvg(6, 100.0, 102.0)
    level = s.level("BSL", 107.0, ended=13)  # swept three candles after the anchor
    row = s.run()[0].iloc[0]
    assert (row["target_price"], row["target_level_id"]) == (107.0, level)


# --- lifecycle -----------------------------------------------------------------------------


def with_fvg() -> Scenario:
    s = base()
    s.fvg(6, 100.0, 102.0)  # entry 102, stop 95
    return s


def test_exact_entry_touch_is_not_a_trade_through():
    s = with_fvg()
    s.candle(13, low=102.0)  # trades exactly at the entry price
    setups, events, _ = s.run()
    row = setups.iloc[0]
    assert row["status"] == ENTRY_TOUCHED
    assert (row["entry_touch_time"], row["bars_to_entry"]) == (s.at(14), 3)
    assert pd.isna(row["entry_through_time"])
    assert bool(row["sl_reached_on_entry_candle"]) is False
    assert pd.isna(row["end_time"]) and row["end_reason"] == ""
    assert log(events) == [(s.at(11), 0, CREATED), (s.at(14), 0, ENTRY_TOUCHED)]
    assert events.iloc[1]["price"] == 102.0


def test_entry_through_on_the_same_candle_and_on_a_later_one():
    s = with_fvg()
    s.candle(13, low=101.0)  # trades through 102
    setups, events, _ = s.run()
    row = setups.iloc[0]
    assert row["entry_touch_time"] == row["entry_through_time"] == s.at(14)
    assert log(events)[1:] == [(s.at(14), 0, ENTRY_TOUCHED), (s.at(14), 0, ENTRY_THROUGH)]

    s = with_fvg()
    s.candle(13, low=102.0)  # touch only
    s.candle(16, low=101.5)  # the trade-through comes three candles later
    row = s.run()[0].iloc[0]
    assert (row["status"], row["entry_touch_time"], row["entry_through_time"]) == (
        ENTRY_TOUCHED, s.at(14), s.at(17),
    )


def test_candles_that_do_not_reach_the_entry_change_nothing():
    s = with_fvg()
    s.candle(13, low=102.5)
    setups, events, _ = s.run()
    assert setups.iloc[0]["status"] == PENDING and len(events) == 1


def test_entry_candle_that_also_reaches_the_stop_sets_only_the_ambiguity_flag():
    for low, expected in ((94.0, True), (95.0, True), (95.5, False)):
        s = with_fvg()
        s.candle(13, low=low)
        row = s.run()[0].iloc[0]
        assert row["status"] == ENTRY_TOUCHED  # no outcome is decided here
        assert bool(row["sl_reached_on_entry_candle"]) is expected
        assert pd.isna(row["end_time"])
    assert set(SETUP_COLUMNS).isdisjoint({"pnl", "result", "sl_hit_time", "tp_hit_time"})


def test_short_entry_touch_and_stop_flag():
    s = Scenario()
    s.anchor(10, BEARISH, stop=115.0, close=105.0)
    s.ob(6, 7, 108.0, 110.0, BEARISH)  # entry 108
    s.candle(13, high=108.0)
    s.candle(15, high=116.0)
    row = s.run()[0].iloc[0]
    assert (row["entry_touch_time"], row["entry_through_time"]) == (s.at(14), s.at(16))
    assert bool(row["sl_reached_on_entry_candle"]) is False  # the stop was reached later


def test_setup_is_never_tested_against_its_own_anchor_candle():
    s = with_fvg()
    s.candle(10, low=50.0)  # the break candle itself traded far below the entry and the stop
    setups, events, _ = s.run()
    assert setups.iloc[0]["status"] == PENDING and len(events) == 1


def test_next_bos_supersedes_pending_setups():
    s = with_fvg()
    s.anchor(20, leg=18)  # the second leg starts after the first anchor's zone
    setups, events, _ = s.run()
    first = setups.iloc[0]
    assert (first["status"], first["end_reason"], first["end_time"]) == (
        CANCELLED, "SUPERSEDED", s.at(21),
    )
    assert pd.isna(first["entry_touch_time"])
    assert setups.iloc[1]["anchor_id"] == 1 and setups.iloc[1]["status"] == NO_ZONE
    assert log(events) == [(s.at(11), 0, CREATED), (s.at(21), 0, CANCELLED), (s.at(21), 1, CREATED)]


def test_opposite_choch_supersedes_pending_setups():
    s = with_fvg()
    s.anchor(20, BEARISH, kind="CHOCH", leg=12, stop=115.0, close=105.0, prior="BULLISH")
    s.ob(14, 15, 108.0, 110.0, BEARISH)
    setups = s.run()[0]
    assert (setups.iloc[0]["status"], setups.iloc[0]["end_reason"]) == (CANCELLED, "SUPERSEDED")
    second = setups.iloc[1]
    assert (second["direction"], second["status"], second["anchor_id"]) == (SHORT, PENDING, 1)
    # long and short setups are never pending at the same time
    assert not ((setups["status"] == PENDING) & (setups["direction"] == LONG)).any()


def test_old_setup_touched_on_the_new_anchor_candle_is_touched_not_superseded():
    s = base()
    s.fvg(5, 100.0, 102.0)  # setup 0, entry 102
    s.fvg(6, 99.0, 100.5)  # setup 1, entry 100.5
    s.anchor(20, leg=14, close=105.0)
    s.candle(20, low=102.0)  # the new break candle trades at 102, not at 100.5
    setups, events, _ = s.run()
    assert setups["status"].tolist() == [ENTRY_TOUCHED, CANCELLED, NO_ZONE]
    assert setups.iloc[0]["entry_touch_time"] == s.at(21) and pd.isna(setups.iloc[0]["end_time"])
    # same timestamp: the touch, then the supersede of what is still pending, then the new row
    assert log(events)[2:] == [
        (s.at(21), 0, ENTRY_TOUCHED),
        (s.at(21), 1, CANCELLED),
        (s.at(21), 2, CREATED),
    ]


def test_touched_setup_is_no_longer_watched_after_the_next_anchor():
    s = with_fvg()
    s.candle(13, low=102.0)  # touch only
    s.anchor(20, leg=14)
    s.candle(25, low=90.0)  # a trade-through after the anchor was replaced
    row = s.run()[0].iloc[0]
    assert row["status"] == ENTRY_TOUCHED and pd.isna(row["entry_through_time"])


def test_gap_cancels_pending_setups():
    s = with_fvg()
    s.candle(17, low=50.0)  # the first candle after the hole trades far below everything
    s.drop(16)
    setups, events, diag = s.run()
    row = setups.iloc[0]
    assert (row["status"], row["end_reason"], row["end_time"]) == (CANCELLED, "GAP", s.at(18))
    assert pd.isna(row["entry_touch_time"]) and diag.resets == 1
    assert log(events) == [(s.at(11), 0, CREATED), (s.at(18), 0, CANCELLED)]


def test_gap_does_not_cancel_a_setup_that_was_already_touched():
    s = with_fvg()
    s.candle(13, low=102.0)
    s.drop(16)
    s.candle(18, low=90.0)
    row = s.run()[0].iloc[0]
    assert row["status"] == ENTRY_TOUCHED and pd.isna(row["end_time"])
    assert pd.isna(row["entry_through_time"])  # nothing is watched across the gap


@pytest.mark.parametrize("timeframe", ["5m", "15m", "1h", "4h"])
def test_same_rules_on_each_timeframe(timeframe):
    s = Scenario(timeframe=timeframe)
    s.anchor(10)
    s.fvg(6, 100.0, 102.0)
    s.candle(13, low=101.0)
    row = s.run()[0].iloc[0]
    assert row["timeframe"] == timeframe
    assert (row["creation_time"], row["entry_touch_time"], row["bars_to_entry"]) == (
        s.at(11), s.at(14), 3,
    )


def test_long_and_short_are_mirror_images():
    long = with_fvg()
    long.level("BSL", 107.0)
    long.sweep(7, "SSL", 98.0)
    long.candle(13, low=101.0)

    short = Scenario()
    short.anchor(10, BEARISH, stop=115.0, close=105.0)  # every price reflected around 105
    short.fvg(6, 108.0, 110.0, BEARISH)
    short.level("SSL", 103.0)
    short.sweep(7, "BSL", 112.0)
    short.candle(13, high=109.0)

    a, b = long.run()[0].iloc[0], short.run()[0].iloc[0]
    assert (a["direction"], b["direction"]) == (LONG, SHORT)
    for column in ("risk", "rr", "status", "bars_to_entry", "sweep_count", "zone_type"):
        assert a[column] == b[column], column
    assert a["entry_price"] - 105.0 == 105.0 - b["entry_price"]
    assert a["target_price"] - 105.0 == 105.0 - b["target_price"]
    assert a["entry_through_time"] == b["entry_through_time"]


# --- event log and as-of reconstruction ----------------------------------------------------


def busy() -> Scenario:
    s = base()
    s.fvg(5, 100.0, 102.0, touched=(9, 25.0), later=(13, 80.0))
    s.ob(6, 8, 99.0, 100.5)
    s.level("BSL", 107.0, ended=14)
    s.sweep(7, "SSL", 98.0, level_id=5)
    s.candle(13, low=101.0)
    s.anchor(20, BEARISH, kind="CHOCH", leg=12, stop=115.0, close=105.0, prior="BULLISH")
    s.ob(14, 15, 108.0, 110.0, BEARISH)
    return s


def test_created_event_carries_the_whole_immutable_snapshot():
    setups, events, _ = busy().run()
    assert list(events.columns) == EVENT_COLUMNS
    created = events[events["event"] == CREATED]
    assert len(created) == len(setups)
    snapshot = [name for name in EVENT_COLUMNS if name in SETUP_COLUMNS and name != "end_reason"]
    for column in snapshot:
        assert created[column].notna().sum() == setups[column].notna().sum(), column
    # lifecycle events carry no snapshot
    later = events[events["event"] != CREATED]
    assert later["direction"].isna().all() and later["entry_price"].isna().all()


def test_table_is_rebuilt_from_the_event_log_alone():
    setups, events, _ = busy().run()
    pd.testing.assert_frame_equal(setups_as_of(events, ms("2024-01-02 00:00")), setups)


def test_as_of_views_show_only_what_was_known():
    s = busy()
    setups, events, _ = s.run()
    assert setups["status"].tolist() == [ENTRY_TOUCHED, CANCELLED, PENDING]

    assert setups_as_of(events, s.open(11) - 1).empty  # before the first anchor closed
    at_creation = setups_as_of(events, s.open(11))
    assert at_creation["status"].tolist() == [PENDING, PENDING]
    assert at_creation["entry_touch_time"].isna().all()
    immutable = [name for name in SETUP_COLUMNS if name not in (
        "status", "entry_touch_time", "entry_through_time", "bars_to_entry",
        "sl_reached_on_entry_candle", "end_time", "end_reason")]
    # the snapshot is identical then and now, including the zone state and the target
    pd.testing.assert_frame_equal(at_creation[immutable], setups.iloc[:2][immutable])
    assert at_creation["zone_penetration_at_creation"].tolist() == [25.0, 0.0]
    assert at_creation["target_price"].tolist() == [107.0, 107.0]

    after_touch = setups_as_of(events, s.open(14))
    assert after_touch["status"].tolist() == [ENTRY_TOUCHED, PENDING]


# --- end-to-end: the real Phase 2-6 engines ------------------------------------------------


def reference_model(result, candles: pd.DataFrame, timeframe: str):
    """Independent model: the locked as-of readers and plain loops, no shared setup code."""
    step = interval_ms(timeframe)
    f = result.features
    open_ms = to_ms(candles["open_time"]).tolist()
    high, low = candles["high"].tolist(), candles["low"].tolist()
    index_of = {t: i for i, t in enumerate(open_ms)}
    anchors = f["structure"][f["structure"]["type"] != "INTERNAL_BREAK"].reset_index(drop=True)
    rows, events = [], []
    for anchor_id, anchor in anchors.iterrows():
        known_at = int(to_ms([anchor["timestamp"]])[0])
        long = anchor["direction"] == "BULLISH"
        stop, close = anchor["protected_price"], anchor["break_price"]
        leg = anchor["broken_swing_time"]
        gaps = fvg_as_of(f["fvg"], f["fvg_events"], known_at)
        blocks = ob_as_of(f["ob"], f["ob_events"], known_at)
        candidates = []
        for kind, table, first, open_states, id_column, pct in (
            ("FVG", gaps, "source_candle_1_time", ("ACTIVE", "PARTIALLY_FILLED"), "fvg_id",
             "fill_percentage"),
            ("OB", blocks, "source_candle_time", ("ACTIVE", "MITIGATED"), "ob_id",
             "penetration_percentage"),
        ):
            pick = table[
                (table["direction"] == anchor["direction"])
                & (table[first] >= leg)
                & table["status"].isin(open_states)
            ]
            for zone in pick.itertuples(index=False):
                near = zone.upper_price if long else zone.lower_price
                risk = near - stop if long else stop - near
                beyond = near > close if long else near < close
                if beyond or risk <= 0:
                    continue
                candidates.append((kind, getattr(zone, id_column), near, zone.status,
                                   getattr(zone, pct)))
        levels = levels_as_of(f["levels"], known_at)
        side = "BSL" if long else "SSL"
        levels = levels[(levels["status"] == "ACTIVE") & (levels["side"] == side)]
        beyond_close = levels["level_price"] > close if long else levels["level_price"] < close
        levels = levels[beyond_close]
        target = None
        if len(levels):
            distance = (levels["level_price"] - close).abs()
            best = levels[distance == distance.min()].sort_values("level_id").iloc[0]
            target = (best["level_price"], best["level_id"])
        sweeps = f["sweeps"]
        sweeps = sweeps[
            (sweeps["side"] == ("SSL" if long else "BSL"))
            & (sweeps["sweep_time"] >= leg)
            & (sweeps["sweep_time"] <= anchor["break_time"])
        ]
        if not candidates:
            candidates = [("NONE", None, None, "", None)]
        next_break = (
            int(to_ms([anchors.loc[anchor_id + 1, "break_time"]])[0])
            if anchor_id + 1 < len(anchors)
            else None
        )
        for kind, zone_id, near, zone_status, penetration in candidates:
            setup_id = len(rows)
            row = {
                "setup_id": setup_id, "anchor_id": anchor_id, "known_at": known_at,
                "direction": "LONG" if long else "SHORT", "zone_type": kind, "zone_id": zone_id,
                "entry": near, "zone_status": zone_status, "penetration": penetration,
                "target": None if target is None else target[0], "sweeps": len(sweeps),
                "status": "NO_ZONE" if kind == "NONE" else "PENDING", "touch": None,
                "through": None, "stop_flag": False, "end": None, "reason": "",
            }
            events.append((known_at, setup_id, "CREATED"))
            if kind != "NONE":
                i = index_of[known_at - step] + 1
                while i < len(open_ms):
                    t = open_ms[i] + step
                    if open_ms[i] - open_ms[i - 1] != step:
                        if row["status"] == "PENDING":
                            row.update(status="CANCELLED", end=t, reason="GAP")
                            events.append((t, setup_id, "CANCELLED"))
                        break
                    extreme = low[i] if long else high[i]
                    at_entry = extreme <= near if long else extreme >= near
                    past_entry = extreme < near if long else extreme > near
                    if row["status"] == "PENDING" and at_entry:
                        row.update(status="ENTRY_TOUCHED", touch=t,
                                   stop_flag=bool(extreme <= stop if long else extreme >= stop))
                        events.append((t, setup_id, "ENTRY_TOUCHED"))
                    if row["status"] == "ENTRY_TOUCHED" and past_entry:
                        row["through"] = t
                        events.append((t, setup_id, "ENTRY_THROUGH"))
                        break
                    if open_ms[i] == next_break:
                        if row["status"] == "PENDING":
                            row.update(status="CANCELLED", end=t, reason="SUPERSEDED")
                            events.append((t, setup_id, "CANCELLED"))
                        break
                    i += 1
            rows.append(row)
    return rows, sorted(events)


def assert_matches_reference(result, candles: pd.DataFrame, timeframe: str) -> None:
    rows, events = reference_model(result, candles, timeframe)
    table = result.setups
    assert len(table) == len(rows)

    def stamps(column):
        return [None if pd.isna(v) else int(to_ms([v])[0]) for v in table[column]]

    def values(column):
        return [None if pd.isna(v) else v for v in table[column]]

    for column, key in (
        ("anchor_id", "anchor_id"), ("direction", "direction"), ("zone_type", "zone_type"),
        ("status", "status"), ("end_reason", "reason"), ("sweep_count", "sweeps"),
    ):
        assert table[column].tolist() == [row[key] for row in rows], column
    for column, key in (("zone_source_id", "zone_id"), ("entry_price", "entry"),
                        ("target_price", "target")):
        assert values(column) == [row[key] for row in rows], column
    with_zone = [row for row in rows if row["zone_type"] != "NONE"]
    zoned = table[table["zone_type"] != "NONE"]
    assert zoned["zone_status_at_creation"].tolist() == [row["zone_status"] for row in with_zone]
    penetration = [row["penetration"] for row in with_zone]
    assert zoned["zone_penetration_at_creation"].tolist() == penetration
    for column, key in (("creation_time", "known_at"), ("entry_touch_time", "touch"),
                        ("entry_through_time", "through"), ("end_time", "end")):
        assert stamps(column) == [row[key] for row in rows], column
    assert table["sl_reached_on_entry_candle"].tolist() == [row["stop_flag"] for row in rows]
    got = sorted(
        zip(to_ms(result.events["timestamp"]).tolist(), result.events["setup_id"],
            result.events["event"], strict=True)
    )
    assert got == events


def trusted(candles: pd.DataFrame) -> pd.DataFrame:
    return candles.sort_values("open_time").reset_index(drop=True)


@pytest.mark.parametrize(("seed", "config"), [(1, CFG1), (2, CFG1), (3, CFG3)])
def test_engine_matches_the_reference_model(seed, config):
    candles = random_walk_candles(START, 1500, seed, "5m")
    result = detect_setups(candles, "5m", config)
    assert len(result.setups) > 30
    assert {"FVG", "OB"} <= set(result.setups["zone_type"])
    assert {ENTRY_TOUCHED, CANCELLED} <= set(result.setups["status"])
    assert_matches_reference(result, trusted(candles), "5m")


def test_engine_matches_the_reference_model_across_gaps():
    candles = random_walk_candles(START, 1500, 11, "5m")
    candles = candles.drop(index=[400, 401, 900, 1300]).reset_index(drop=True)
    result = detect_setups(candles, "5m", CFG1)
    assert result.diagnostics.resets == 3
    assert_matches_reference(result, trusted(candles), "5m")

    # no setup spans a gap: its leg, its anchor and its evidence are all on one side
    step = interval_ms("5m")
    open_ms = set(to_ms(candles["open_time"]).tolist())
    for row in result.setups.itertuples(index=False):
        t = int(to_ms([row.leg_start_time])[0])
        while t <= int(to_ms([row.anchor_break_time])[0]):
            assert t in open_ms
            t += step


def test_setups_use_only_structure_anchors_and_known_zones():
    candles = random_walk_candles(START, 2000, 5, "5m")
    result = detect_setups(candles, "5m", CFG1)
    setups, f = result.setups, result.features
    anchors = f["structure"][f["structure"]["type"] != "INTERNAL_BREAK"]
    assert setups["anchor_id"].nunique() == len(anchors)  # every anchor has at least one row
    assert set(setups["creation_time"]) == set(anchors["timestamp"])
    assert setups.groupby("anchor_id")["zone_type"].apply(
        lambda kinds: (kinds == "NONE").sum() == (1 if (kinds == "NONE").any() else 0)
        and ((kinds == "NONE").all() or not (kinds == "NONE").any())
    ).all()
    zoned = setups[setups["zone_type"] != "NONE"]
    assert (zoned["zone_creation_time"] <= zoned["creation_time"]).all()  # no retroactive joins
    assert (zoned["risk"] > 0).all()
    long = zoned["direction"] == LONG
    assert (zoned.loc[long, "entry_price"] == zoned.loc[long, "zone_upper"]).all()
    assert (zoned.loc[~long, "entry_price"] == zoned.loc[~long, "zone_lower"]).all()
    assert (zoned.loc[long, "entry_price"] <= zoned.loc[long, "reference_price"]).all()
    assert (zoned.loc[long, "sl_price"] < zoned.loc[long, "entry_price"]).all()
    assert (zoned.loc[~long, "sl_price"] > zoned.loc[~long, "entry_price"]).all()
    assert (zoned["rr"].dropna() > 0).all()
    assert (setups["bars_to_entry"].dropna() >= 1).all()  # never the anchor candle itself
    assert not setups["setup_id"].duplicated().any()


def test_table_equals_the_as_of_rebuild_on_random_data():
    result = detect_setups(random_walk_candles(START, 2000, 6, "5m"), "5m", CFG1)
    rebuilt = setups_as_of(result.events, ms("2030-01-01 00:00"))
    pd.testing.assert_frame_equal(rebuilt, result.setups)


def test_repeat_runs_and_shuffled_input_are_identical():
    candles = random_walk_candles(START, 1500, 4, "5m")
    first = detect_setups(candles, "5m", CFG3)
    again = detect_setups(candles.copy(), "5m", CFG3)
    reordered = candles.sample(frac=1.0, random_state=9).reset_index(drop=True)
    shuffled = detect_setups(reordered, "5m", CFG3)
    for other in (again, shuffled):
        pd.testing.assert_frame_equal(other.setups, first.setups)
        pd.testing.assert_frame_equal(other.events, first.events)


def test_event_ordering_is_deterministic():
    events = detect_setups(random_walk_candles(START, 2500, 7, "5m"), "5m", CFG1).events
    assert events["timestamp"].is_monotonic_increasing
    rank = {ENTRY_TOUCHED: 0, ENTRY_THROUGH: 0, CANCELLED: 1, CREATED: 2}
    for _, group in events.groupby("timestamp", sort=False):
        order = [rank[kind] for kind in group["event"]]
        assert order == sorted(order)  # touches, then supersedes, then creations
        created = group[group["event"] == CREATED]
        assert created["setup_id"].is_monotonic_increasing


@pytest.mark.parametrize(
    ("timeframe", "seed", "stride"), [("5m", 1, 1), ("15m", 2, 4), ("1h", 3, 4), ("4h", 4, 4)]
)
def test_prefix_consistency(timeframe, seed, stride):
    """With candles 0..k the log and table equal the full-history output as known at k.

    Every prefix is checked on 5m and every fourth on the other timeframes; each check runs
    all five engines again.
    """
    candles = random_walk_candles(START, 100, seed, timeframe)
    step = interval_ms(timeframe)
    full = detect_setups(candles, timeframe, CFG1)
    assert len(full.setups) >= 8
    stamps = to_ms(full.events["timestamp"])
    open_ms = to_ms(candles["open_time"])

    for k in range(0, len(candles) + 1, stride):
        known_at = int(open_ms[k - 1] + step if k else open_ms[0])
        prefix = detect_setups(candles.iloc[:k], timeframe, CFG1)
        expected_events = full.events.loc[stamps <= known_at].reset_index(drop=True)
        pd.testing.assert_frame_equal(prefix.events, expected_events)
        pd.testing.assert_frame_equal(prefix.setups, setups_as_of(full.events, known_at))
        if k % 5 == 0:  # the as-of switch is equivalent to removing the later candles
            as_of = detect_setups(candles, timeframe, CFG1, as_of_ms=known_at)
            pd.testing.assert_frame_equal(as_of.setups, prefix.setups)


def test_no_setup_exists_before_its_anchor_candle_closes():
    candles = random_walk_candles(START, 400, 9, "5m")
    full = detect_setups(candles, "5m", CFG1)
    open_ms = to_ms(candles["open_time"])
    for row in full.setups.drop_duplicates("anchor_id").head(15).itertuples(index=False):
        closes = int(to_ms([row.creation_time])[0])
        k = int(np.searchsorted(open_ms, closes))  # candles that opened before the anchor closed
        before = detect_setups(candles.iloc[: k - 1], "5m", CFG1).setups  # without the break candle
        assert row.creation_time not in set(before["creation_time"])
        open_still = detect_setups(candles.iloc[:k], "5m", CFG1, as_of_ms=closes - 1).setups
        assert row.creation_time not in set(open_still["creation_time"])
        closed = detect_setups(candles.iloc[:k], "5m", CFG1).setups
        assert row.creation_time in set(closed["creation_time"])


def test_future_tampering_cannot_change_what_was_known():
    candles = random_walk_candles(START, 400, 8, "5m")
    cutoff = 250
    before = detect_setups(candles.iloc[:cutoff], "5m", CFG1)
    assert len(before.setups) > 10

    tampered = candles.copy()
    for column, value in (("high", 1e6), ("low", 1.0), ("close", 500_000.0), ("open", 500_000.0)):
        tampered.loc[cutoff:, column] = value
    after = detect_setups(tampered, "5m", CFG1)

    known_at = int(to_ms(candles["open_time"])[cutoff - 1]) + interval_ms("5m")
    pd.testing.assert_frame_equal(after.events.iloc[: len(before.events)], before.events)
    assert (to_ms(after.events["timestamp"])[len(before.events) :] > known_at).all()
    pd.testing.assert_frame_equal(setups_as_of(after.events, known_at), before.setups)
    # zone snapshot, entry, stop and target of every earlier setup are unchanged
    fixed = [
        "setup_id", "anchor_id", "creation_time", "direction", "zone_type", "zone_source_id",
        "zone_lower", "zone_upper", "zone_status_at_creation", "zone_penetration_at_creation",
        "entry_price", "sl_price", "target_price", "target_level_id", "rr", "sweep_count",
    ]
    earlier = after.setups.iloc[: len(before.setups)]
    pd.testing.assert_frame_equal(earlier[fixed], before.setups[fixed])


def test_bos_with_fvg_end_to_end():
    # hand-designed candles (open, high, low, close); swing window 1/1
    rows = [
        (100, 101, 99, 100),
        (100, 105, 100, 104),  # swing high 105
        (104, 104, 101, 102),
        (102, 103, 100, 101),  # swing low 100
        (101, 104, 101, 103),
        (103, 110, 103.5, 109),  # closes above 105: bullish BOS; low 103.5 > high[k3] 103: FVG
    ]
    data = np.asarray(rows, dtype="float64")
    candles = pd.DataFrame(
        {"open_time": from_ms(START + np.arange(len(rows), dtype="int64") * interval_ms("5m")),
         "open": data[:, 0], "high": data[:, 1], "low": data[:, 2], "close": data[:, 3]}
    )
    result = detect_setups(candles, "5m", CFG1)
    structure = result.features["structure"]
    assert structure[["type", "direction"]].values.tolist() == [["BOS", "BULLISH"]]
    setups = result.setups
    assert (setups["creation_time"] == s_at(6)).all()  # close of the break candle (k5)
    assert (setups["leg_start_time"] == s_at(1)).all()  # the broken swing high's candle
    assert (setups["sl_price"] == 100.0).all()  # the protected low made by the BOS
    fvg_row = setups[setups["zone_type"] == "FVG"].iloc[0]
    assert (fvg_row["zone_lower"], fvg_row["zone_upper"]) == (103.0, 103.5)
    assert fvg_row["entry_price"] == 103.5
    assert fvg_row["zone_creation_time"] == s_at(6)  # known exactly at the anchor close
    assert fvg_row["risk"] == 3.5 and fvg_row["status"] == PENDING


# --- locked R:R formula --------------------------------------------------------------------


def test_short_rr_is_entry_minus_target_over_stop_minus_entry():
    """SHORT R:R is locked as (entry - target) / (sl - entry): reward over risk, positive."""
    s = Scenario()
    s.anchor(10, BEARISH, stop=120.0, close=105.0)
    s.fvg(6, 110.0, 114.0, BEARISH)  # entry 110 (lower edge), stop 120: risk 10
    s.level("SSL", 85.0)  # target 85: reward 25
    row = s.run()[0].iloc[0]
    assert (row["direction"], row["entry_price"], row["sl_price"], row["target_price"]) == (
        SHORT, 110.0, 120.0, 85.0,
    )
    assert row["risk"] == 10.0
    assert row["rr"] == (110.0 - 85.0) / (120.0 - 110.0) == 2.5
    # it is not the negative value that (sl - target) / (entry - sl) would give
    assert row["rr"] != (120.0 - 85.0) / (110.0 - 120.0)

    # the LONG mirror of the same geometry gives the same R:R
    long = Scenario()
    long.anchor(10, stop=90.0, close=105.0)
    long.fvg(6, 96.0, 100.0)  # entry 100, stop 90: risk 10
    long.level("BSL", 125.0)  # reward 25
    assert long.run()[0].iloc[0]["rr"] == 2.5


def test_rr_formula_holds_for_every_row_of_a_real_engine_run():
    setups = detect_setups(random_walk_candles(START, 2500, 12, "5m"), "5m", CFG1).setups
    rows = setups[setups["rr"].notna()]
    short, long = rows[rows["direction"] == SHORT], rows[rows["direction"] == LONG]
    assert len(short) > 20 and len(long) > 20
    expected_short = (short["entry_price"] - short["target_price"]) / (
        short["sl_price"] - short["entry_price"]
    )
    expected_long = (long["target_price"] - long["entry_price"]) / (
        long["entry_price"] - long["sl_price"]
    )
    assert (short["rr"] == expected_short).all() and (long["rr"] == expected_long).all()
    assert (rows["rr"] > 0).all()
    # R:R is empty exactly when there is no target or no zone
    no_rr = setups["target_price"].isna() | (setups["zone_type"] == "NONE")
    assert (setups["rr"].isna() == no_rr).all()
