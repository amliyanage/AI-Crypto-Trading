"""Hand-built scenarios and an independent reference model for the backtest tests.

The reference model is deliberately simple: it walks each setup forward one candle at a time,
on its own, with the rules written out inline. It shares no code with the production engine.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from helpers import ms
from smc.backtest.engine import BacktestResult, run_backtest, trades_from_events
from smc.backtest.metrics import equity_curve, summarize
from smc.backtest.models import BacktestConfig
from smc.timeutils import from_ms, interval_ms, to_ms

START = ms("2024-01-01 00:00")
NO_FEES = BacktestConfig(maker_fee_bps=0.0, taker_fee_bps=0.0)


class Book:
    """Candles plus Phase 7-shaped setup rows, for one timeframe.

    Candle k opens at 00:00 + k timeframes. Unless a test changes it, every candle opens at 105
    and trades between 104 and 106, so nothing is touched by accident.
    """

    def __init__(self, count: int = 30, timeframe: str = "5m") -> None:
        self.timeframe, self.step = timeframe, interval_ms(timeframe)
        self.open = np.full(count, 105.0)
        self.high = np.full(count, 106.0)
        self.low = np.full(count, 104.0)
        self.present = np.ones(count, dtype=bool)
        self.rows: list[dict] = []

    def open_ms(self, k: int) -> int:
        return START + k * self.step

    def close(self, k: int) -> pd.Timestamp:
        """Close time of candle k: when anything that candle did becomes known."""
        return pd.Timestamp(START + (k + 1) * self.step, unit="ms", tz="UTC")

    def candle(self, k, *, open=None, high=None, low=None) -> None:  # noqa: A002
        if open is not None:
            self.open[k] = open
        if high is not None:
            self.high[k] = high
        if low is not None:
            self.low[k] = low

    def drop(self, k: int) -> None:
        self.present[k] = False

    def setup(self, known_at=2, direction="LONG", *, entry=100.0, stop=95.0, target=110.0,
              zone="FVG", sweep=False, event="BOS") -> int:
        """A setup that becomes known at the close of candle `known_at`. Returns its setup_id."""
        self.rows.append(
            {"creation_ms": START + (known_at + 1) * self.step, "direction": direction,
             "entry": entry, "stop": stop, "target": target, "zone": zone, "sweep": sweep,
             "event": event}
        )
        return len(self.rows) - 1

    def setups(self) -> pd.DataFrame:
        rows = self.rows
        created = [row["creation_ms"] for row in rows]
        anchor = {value: index for index, value in enumerate(sorted(set(created)))}
        has_zone = [row["zone"] != "NONE" for row in rows]
        entry = [row["entry"] if ok else np.nan for row, ok in zip(rows, has_zone, strict=True)]
        risk = [
            abs(row["entry"] - row["stop"]) if ok else np.nan
            for row, ok in zip(rows, has_zone, strict=True)
        ]
        return pd.DataFrame(
            {
                "setup_id": np.arange(len(rows), dtype="int64"),
                "anchor_id": np.array([anchor[value] for value in created], dtype="int64"),
                "timeframe": pd.Series([self.timeframe] * len(rows), dtype="str"),
                "direction": pd.Series([row["direction"] for row in rows], dtype="str"),
                "confirmation_event": pd.Series([row["event"] for row in rows], dtype="str"),
                "zone_type": pd.Series([row["zone"] for row in rows], dtype="str"),
                "zone_source_id": pd.array(
                    [index if ok else None for index, ok in enumerate(has_zone)], dtype="Int64"
                ),
                "has_sweep": np.array([row["sweep"] for row in rows], dtype=bool),
                "creation_time": from_ms(created),
                "entry_model": pd.Series(
                    ["LIMIT_NEAR_EDGE" if ok else "NONE" for ok in has_zone], dtype="str"
                ),
                "entry_price": np.array(entry, dtype="float64"),
                "sl_price": np.array([row["stop"] for row in rows], dtype="float64"),
                "target_price": np.array(
                    [np.nan if row["target"] is None else row["target"] for row in rows],
                    dtype="float64",
                ),
                "risk": np.array(risk, dtype="float64"),
            }
        )

    def candles(self) -> pd.DataFrame:
        index = np.nonzero(self.present)[0]
        return pd.DataFrame(
            {
                "open_time": from_ms(START + index.astype("int64") * self.step),
                "open": self.open[index],
                "high": self.high[index],
                "low": self.low[index],
                "close": self.open[index],
            }
        )

    def run(self, config: BacktestConfig | None = None) -> BacktestResult:
        config = config or NO_FEES
        candles = self.candles()
        events, resets = run_backtest(
            to_ms(candles["open_time"]), candles["open"].to_numpy(), candles["high"].to_numpy(),
            candles["low"].to_numpy(), self.setups(), self.timeframe, config,
        )
        trades = trades_from_events(events, self.timeframe)
        return BacktestResult(
            trades, events, equity_curve(trades), summarize(trades, config), config, resets
        )


def reference_backtest(
    candles: pd.DataFrame, setups: pd.DataFrame, timeframe: str, config: BacktestConfig
) -> pd.DataFrame:
    """One setup at a time, one candle at a time. Returns one row per setup."""
    step = interval_ms(timeframe)
    times = to_ms(candles["open_time"]).tolist()
    opens, highs, lows = (candles[name].tolist() for name in ("open", "high", "low"))
    index_of = {t: i for i, t in enumerate(times)}
    setups = setups.sort_values("setup_id").reset_index(drop=True)
    created = to_ms(setups["creation_time"]).tolist()
    anchor_closes = sorted(set(created))
    out = []
    for n, row in enumerate(setups.itertuples(index=False)):
        known_at = created[n]
        long = row.direction == "LONG"
        result = {"setup_id": row.setup_id, "outcome": None, "ambiguity": "", "touch": None,
                  "fill": None, "exit": None, "exit_price": None, "gross": None, "fees": None,
                  "slippage": None, "net": None}
        if row.entry_model == "NONE":
            result["outcome"] = "NO_ENTRY"
            out.append(result)
            continue
        entry, stop, risk = row.entry_price, row.sl_price, row.risk
        target = None if pd.isna(row.target_price) else row.target_price
        later = [value for value in anchor_closes if value > known_at]
        superseded_at = later[0] if later else None
        # the first candle that opens at or after the setup became known
        i = index_of.get(known_at)
        if i is None:
            i = next((j for j, t in enumerate(times) if t >= known_at), len(times))
        in_position = False
        while i < len(times):
            closes_at = times[i] + step
            o, h, lo = opens[i], highs[i], lows[i]
            if i > 0 and times[i] - times[i - 1] != step:  # a candle is missing
                result["outcome"] = "DATA_GAP" if in_position else "CANCELLED_GAP"
                if in_position:
                    result["exit"] = closes_at
                break
            decision = None  # (outcome, exit price, ambiguity)
            stop_hit = lo <= stop if long else h >= stop
            target_hit = target is not None and (h >= target if long else lo <= target)
            if not in_position:
                at_price = lo <= entry if long else h >= entry
                beyond = lo < entry if long else h > entry
                open_at = o <= entry if long else o >= entry
                open_beyond = o < entry if long else o > entry
                if at_price and result["touch"] is None:
                    result["touch"] = closes_at
                fills = at_price if config.fill_rule == "TOUCH" else beyond
                first = open_at if config.fill_rule == "TOUCH" else open_beyond
                if fills:
                    in_position, result["fill"] = True, closes_at
                    if not first:  # filled somewhere inside the candle
                        if target_hit:
                            decision = ("AMBIGUOUS_INTRABAR", None, "ENTRY_AND_TARGET")
                        elif stop_hit:
                            decision = ("SL", stop, "")
                        stop_hit = target_hit = False  # already judged for this candle
                        whole_candle = False
                    else:
                        whole_candle = True
                else:
                    whole_candle = False
            else:
                whole_candle = True
            if in_position and decision is None and whole_candle:
                gapped_stop = o <= stop if long else o >= stop
                gapped_target = target is not None and (o >= target if long else o <= target)
                if gapped_stop:
                    decision = ("GAP_EXIT", o, "")
                elif gapped_target:
                    decision = ("TP", target, "")
                elif stop_hit and target_hit:
                    decision = ("AMBIGUOUS_INTRABAR", None, "STOP_AND_TARGET")
                elif stop_hit:
                    decision = ("SL", stop, "")
                elif target_hit:
                    decision = ("TP", target, "")
            if decision is not None:
                result["outcome"], result["exit_price"], result["ambiguity"] = decision
                result["exit"] = closes_at
                break
            if not in_position and closes_at == superseded_at:
                result["outcome"] = "SUPERSEDED"
                break
            i += 1
        if result["outcome"] is None:
            result["outcome"] = "END_OF_DATA" if in_position else "PENDING_END_OF_DATA"
        if result["outcome"] in ("TP", "SL", "GAP_EXIT"):
            sign = 1.0 if long else -1.0
            fill_price = entry * (1 + sign * config.entry_slippage_bps / 1e4)
            exit_fill = result["exit_price"] * (1 - sign * config.exit_slippage_bps / 1e4)
            gross = sign * (result["exit_price"] - entry) / risk
            exit_fee = config.maker_fee_bps if result["outcome"] == "TP" else config.taker_fee_bps
            fees = (fill_price * config.maker_fee_bps + exit_fill * exit_fee) / 1e4 / risk
            net = sign * (exit_fill - fill_price) / risk - fees
            result.update(gross=gross, fees=fees, slippage=gross - (net + fees), net=net)
        out.append(result)
    return pd.DataFrame(out)


def assert_matches_reference(trades: pd.DataFrame, reference: pd.DataFrame) -> None:
    assert len(trades) == len(reference)
    assert trades["setup_id"].tolist() == reference["setup_id"].tolist()
    assert trades["outcome"].tolist() == reference["outcome"].tolist()
    assert trades["ambiguity"].tolist() == reference["ambiguity"].tolist()

    def stamps(column: str) -> list:
        values = trades[column]
        as_ms = np.where(values.isna(), -1, to_ms(values.fillna(pd.Timestamp(0, tz="UTC"))))
        return [None if value == -1 else int(value) for value in as_ms]

    for column, key in (("entry_touch_time", "touch"), ("entry_fill_time", "fill"),
                        ("exit_time", "exit")):
        want = [None if pd.isna(value) else int(value) for value in reference[key]]
        assert stamps(column) == want, column
    for column, key in (("exit_price", "exit_price"), ("gross_r", "gross"), ("fees_r", "fees"),
                        ("net_r", "net")):
        got = trades[column].to_numpy(dtype="float64")
        want = pd.to_numeric(reference[key], errors="coerce").to_numpy(dtype="float64")
        assert np.array_equal(np.isnan(got), np.isnan(want)), column
        assert np.allclose(got[~np.isnan(got)], want[~np.isnan(want)], rtol=1e-12, atol=1e-12)
    # trade ids count fills in time order
    filled = trades[trades["entry_fill_time"].notna()].sort_values(["entry_fill_time", "setup_id"])
    assert filled["trade_id"].tolist() == list(range(len(filled)))
