from __future__ import annotations

import pytest

from helpers import MIN, make_candles, ms
from smc.ingest.validate import validate_candles
from smc.store.resample import resample_candles
from smc.timeutils import interval_ms, to_ms
from smc.verify import compare_candles

START = ms("2024-01-01 00:00")
DAY = 1440


@pytest.mark.parametrize(
    ("interval", "per_bucket"), [("5m", 5), ("15m", 15), ("1h", 60), ("4h", 240)]
)
def test_resample_aggregates_each_bucket(interval, per_bucket):
    base = make_candles(START, DAY)
    out = resample_candles(base, interval)

    assert len(out) == DAY // per_bucket
    assert (out["base_count"] == per_bucket).all()
    assert validate_candles(out, interval).ok

    first = base.iloc[:per_bucket]
    row = out.iloc[0]
    assert to_ms(out["open_time"])[0] == START
    assert row["open"] == first["open"].iloc[0]
    assert row["close"] == first["close"].iloc[-1]
    assert row["high"] == first["high"].max()
    assert row["low"] == first["low"].min()
    assert row["volume"] == pytest.approx(first["volume"].sum())
    assert row["quote_volume"] == pytest.approx(first["quote_volume"].sum())
    assert row["taker_buy_volume"] == pytest.approx(first["taker_buy_volume"].sum())
    assert row["trades"] == first["trades"].sum()
    assert out["volume"].sum() == pytest.approx(base["volume"].sum())


def test_buckets_align_to_utc_grid_not_to_first_row():
    base = make_candles(START + 7 * MIN, 30)  # starts at 00:07
    out = resample_candles(base, "15m")
    assert to_ms(out["open_time"]).tolist() == [START, START + 15 * MIN, START + 30 * MIN]
    assert out["base_count"].tolist() == [8, 15, 7]


def test_four_hour_candles_open_at_utc_multiples_of_four():
    out = resample_candles(make_candles(START, 2 * DAY), "4h")
    hours = {t.hour for t in out["open_time"]}
    assert hours == {0, 4, 8, 12, 16, 20}


def test_only_closed_buckets_are_emitted():
    base = make_candles(START, 14)  # 00:00..00:13, so 00:10 bucket is still forming
    closed_through = START + 14 * MIN
    out = resample_candles(base, "5m", closed_through_ms=closed_through)
    assert to_ms(out["open_time"]).tolist() == [START, START + 5 * MIN]

    # one more minute closes the third bucket
    out = resample_candles(make_candles(START, 15), "5m", closed_through_ms=START + 15 * MIN)
    assert len(out) == 3


def test_gap_in_base_is_visible_in_base_count():
    base = make_candles(START, 10).drop(index=[6, 7]).reset_index(drop=True)
    out = resample_candles(base, "5m")
    assert out["base_count"].tolist() == [5, 3]


def test_empty_result_when_nothing_closed():
    out = resample_candles(make_candles(START, 3), "1h", closed_through_ms=START + 3 * MIN)
    assert out.empty


@pytest.mark.parametrize("interval", ["5m", "15m", "1h", "4h"])
def test_compare_with_native_candles(interval):
    base = make_candles(START, DAY)
    derived = resample_candles(base, interval)
    native = derived.drop(columns="base_count")

    check = compare_candles(derived, native, interval, "test")
    assert check.ok
    assert check.compared == DAY * MIN // interval_ms(interval)

    tampered = native.copy()
    tampered.loc[1, "close"] += 0.1
    tampered = tampered.drop(index=[3])
    check = compare_candles(derived, tampered, interval, "test")
    assert check.mismatched == 1
    assert check.missing_in_native == 1
    assert not check.ok
