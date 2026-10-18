# Backtesting engine

Implemented in [src/smc/backtest/](../src/smc/backtest/). It takes the locked Phase 7 setup
candidates exactly as they are and works out what happened to each one afterwards: whether the
entry was filled, whether the stop or the target came first, the result in R, and the cost of
fees and slippage.

It adds no filters, ranks nothing, optimises nothing and uses no indicators or models. It never
places an order. **Its results describe the past under stated execution assumptions. They are
not a forecast.**

One timeframe at a time (5m, 15m, 1h, 4h). No multi-timeframe logic.

## Locked assumptions

These are the baseline assumptions of this phase. Changing any of them changes the results, so
each is stated here once and referred to below.

| # | Assumption | Locked value |
|---|---|---|
| 1 | Fill rule | `THROUGH`: a limit order is filled only when a later candle trades strictly beyond the entry price. `TOUCH` remains available as a setting. |
| 2 | Fees | Configurable. Baseline: 2 bps maker (entry, target exit), 5 bps taker (stop exit, gap exit). |
| 3 | Slippage | Configurable. Baseline: 0 bps on entry and 0 bps on exit. |
| 4 | Fill price | The limit price, even when the candle opens beyond the limit. No price improvement is ever credited. |
| 5 | Ambiguous intrabar trades | Excluded from the headline statistics and the equity curve, and reported separately (`ambiguous`, `ambiguous_by_kind`, `ambiguous_rate`). The pessimistic treatment, every ambiguous trade taken as a full stop-out, is reported as `pessimistic_total_net_r`. |
| 6 | Setups without a target | Included, evaluated with the stop as their only exit, and reported separately under `by.has_target`. |
| 7 | Win | A trade whose outcome is `TP`. Net R after fees and slippage is reported separately (`net_r`, `expectancy_r`, `total_net_r`), so a `TP` can still be net negative. |
| 8 | Missing candle while a trade is open | `DATA_GAP`, a terminal outcome with no exit price and no R. |
| 9 | R formula and Phase 7 semantics | Unchanged. LONG `(exit - entry) / (entry - sl)`, SHORT `(entry - exit) / (sl - entry)`, with entry, stop, target and risk taken from Phase 7 as they are. |

The baseline values of 1-3 live in [config/backtest.yaml](../config/backtest.yaml) and are the
defaults of `BacktestConfig`; a test pins them.

## Inputs

- **The Phase 7 setup rows**, rebuilt in-process by the locked setup engine from the same
  candles, so setups and candles cannot be out of step. Only the immutable part of each row is
  used: `direction`, `entry_price`, `sl_price`, `target_price`, `risk`, `creation_time`,
  `anchor_id` and the descriptive fields copied into the trade record. Phase 7's own lifecycle
  columns (`status`, `entry_touch_time`, ...) are **not** inputs; a test scrambles them and the
  result does not change.
- **The candles of the same timeframe**: `open`, `high`, `low`.

The Phase 7 names are kept: the stop is `sl_price`, the zone id is `zone_source_id`.

## What OHLC can and cannot tell us

A candle gives four prices and no order of trades. Two things are still certain:

1. **The open is the first trade of the candle.**
2. **Price cannot reach a level without trading at every level between it and where it was.**

Every rule below uses only these two facts. Where the order of two events cannot be established
from them, the trade is marked `AMBIGUOUS_INTRABAR`. It is never counted as a win.

## Lifecycle

```
                 fill
PENDING order --------> OPEN position ----> TP | SL | GAP_EXIT
     |                        |
     |                        +----------> AMBIGUOUS_INTRABAR | DATA_GAP | END_OF_DATA
     |
     +--> SUPERSEDED | CANCELLED_GAP | PENDING_END_OF_DATA

NO_ENTRY   a Phase 7 row with zone_type NONE: no entry price, so nothing to trade
```

One setup gives at most one trade. After an exit nothing more happens to it; there is no
re-entry. There is no time expiry.

### Outcomes

| Outcome | Filled | Meaning | Has an R result |
|---|---|---|---|
| `TP` | yes | the target was reached | yes |
| `SL` | yes | the stop was reached | yes |
| `GAP_EXIT` | yes | a candle opened at or beyond the stop; exit at that open | yes |
| `AMBIGUOUS_INTRABAR` | yes | the order of events inside one candle is unknown | no |
| `DATA_GAP` | yes | a candle is missing while the position was open | no |
| `END_OF_DATA` | yes | still open when the data ended | no |
| `SUPERSEDED` | no | the next BOS / CHoCH arrived before a fill | no |
| `CANCELLED_GAP` | no | a candle is missing while the order was pending | no |
| `PENDING_END_OF_DATA` | no | still pending when the data ended | no |
| `NO_ENTRY` | no | the setup has no zone | no |

The setup's Phase 7 status and the trade's outcome are separate things. Phase 7's `ENTRY_TOUCHED`
only says price traded at the entry; the outcome says what the backtest concluded.

## Entry

The entry is Phase 7's `LIMIT_NEAR_EDGE` price. The first candle that can fill a setup is the
one **after** the candle at whose close the setup became known. The anchor candle is never used.

| | LONG | SHORT |
|---|---|---|
| entry touched | `low <= entry_price` | `high >= entry_price` |
| entry traded through | `low < entry_price` | `high > entry_price` |

### Fill rule (locked default: THROUGH)

| `fill_rule` | The order is filled when |
|---|---|
| `THROUGH` (default) | a later candle trades **strictly beyond** the entry price |
| `TOUCH` | a later candle trades **at** the entry price |

A limit order rests in a queue. A trade exactly at the price does not show that the order was
reached; a trade beyond it does. `THROUGH` is therefore the cautious choice. Both
`entry_touch_time` and `entry_fill_time` are recorded.

- **Fill price.** Always the limit price, made worse by the configured entry slippage. It is
  never better than the limit, even when a candle opens beyond it.
- **Fill time.** The close of the candle that filled it, the moment it is known from OHLC.

## Stop and target

Taken from Phase 7 unchanged. The stop never moves: no trailing, no break-even, no buffer. The
target is the one fixed at setup creation; no later liquidity is ever substituted.

| | LONG | SHORT |
|---|---|---|
| stop reached | `low <= sl_price` | `high >= sl_price` |
| target reached | `high >= target_price` | `low <= target_price` |

Reaching a level exactly counts.

### No target

A setup without a target (no qualifying liquidity level at creation) is still evaluated. Its
only exit is the stop, so it can lose, gap out, or remain open; it cannot win. It is not
discarded and not given an invented target. Results are reported with and without these trades
(`by.has_target` in the summary).

## Same-candle cases

This table is the core of the engine. "Later candle" means any candle after the fill candle.

| Candle | What it reached | Result | Why |
|---|---|---|---|
| fill candle | entry and stop | `SL` | The stop is beyond the entry. Price must trade at the entry before it can reach the stop, so the stop came after the fill. A certain loss. |
| fill candle | entry and target | `AMBIGUOUS_INTRABAR` (`ENTRY_AND_TARGET`) | The target may have traded before the order was filled. |
| fill candle | entry, stop and target | `AMBIGUOUS_INTRABAR` (`ENTRY_AND_TARGET`) | Same reason; never a win. |
| fill candle that **opens beyond the entry** | anything | treated as a later candle | The open is the first trade, so the fill came first and the rest of the candle is after it. |
| later candle | stop only | `SL` at the stop price | |
| later candle | target only | `TP` at the target price | |
| later candle | stop and target | `AMBIGUOUS_INTRABAR` (`STOP_AND_TARGET`) | Order unknown. |
| later candle that **opens at or beyond the stop** | anything | `GAP_EXIT` at the open | The stop price was never available. Exit at the first price that was. |
| later candle that **opens at or beyond the target** | anything | `TP` at the target price | The open came first. No price improvement is credited. |

An ambiguous trade ends there. It has no exit price and no R, is excluded from every R
statistic and from the equity curve, and is counted separately (`ambiguous`,
`ambiguous_by_kind`, `ambiguous_rate`). The summary also gives `pessimistic_total_net_r`, the
total with every ambiguous trade taken as a full stop-out. That is a lower bound, not an
estimate.

Entry and stop on one candle is deliberately **not** ambiguous: assuming the entry came first
is the only possible order, and it produces a loss, so it is not optimistic.

## Supersession

As in Phase 7, the next BOS or CHoCH on the timeframe cancels the orders still pending from
earlier anchors (`SUPERSEDED`). The candle that brings the new anchor is processed first, so an
order it fills is filled, not cancelled.

Under the `THROUGH` rule an order that was touched but not traded through is still an unfilled
order, and is cancelled at the next anchor like any other.

A position that is already open is not affected by later structure events.

## Gaps

- **Price gap** (the next candle opens away from the previous close): handled by the open rules
  above. A stop is never filled at a price the market did not trade.
- **Data gap before entry** (a candle is missing): the pending order is cancelled
  (`CANCELLED_GAP`), as in Phase 7.
- **Data gap while in a position:** the outcome is `DATA_GAP`, with no exit price and no R. The
  stop or the target may have traded during the missing candles and nothing shows which, so no
  exit is invented.

## R, fees and slippage

`risk` is Phase 7's value: `entry_price - sl_price` for LONG, `sl_price - entry_price` for SHORT.

```
LONG:   gross_r = (exit_price - entry_price) / risk
SHORT:  gross_r = (entry_price - exit_price) / risk
```

| Example | Result |
|---|---|
| LONG, entry 100, stop 90, target 120 | risk 10, target = +2R |
| SHORT, entry 110, stop 120, target 85 | risk 10, target = +2.5R |
| any stop-out | -1R |
| LONG, entry 100, stop 90, candle opens at 85 | gap exit = -1.5R |

`gross_r` uses the raw entry, stop, target or open prices. Costs are kept apart:

```
net_r = gross_r - slippage_r - fees_r
```

### Fees

Charged on each side, in basis points of the fill price, with a maker / taker split.

| Fill | Order type | Fee |
|---|---|---|
| entry | limit | maker |
| target exit | limit | maker |
| stop exit, gap exit | market | taker |

```
fees_r = (entry_fill_price x entry_fee + exit_fill_price x exit_fee) / risk
```

**Defaults: maker 2 bps, taker 5 bps.** That is a common base tier for USDT-margined futures.
It is an assumption, not a statement about your account; set your own rates in
[config/backtest.yaml](../config/backtest.yaml). Because fees are divided by the risk distance,
they are large in R terms when the stop is close to the entry.

### Slippage

Fixed basis points, always against the trade. Not random and not based on volatility.

| Setting | Effect |
|---|---|
| `entry_bps` | LONG fills higher than the limit, SHORT fills lower |
| `exit_bps` | every exit fills worse than its stop, target or gap price |

**Defaults: 0 and 0.** A stop is a market order in practice, so a non-zero exit value is the
more cautious choice. `slippage_r` is what the configured slippage cost, in R.

Fees and slippage never change the setup, the fill decision or the outcome.

## Independence and overlap

Each setup is evaluated on its own. Nothing limits how many positions are open at once, and long
and short positions can coexist. Every trade is one unit of risk (1R); there is no account,
leverage or position sizing. `concurrent_at_entry` records how many other positions were open
when a trade was filled, and the summary gives the maximum.

## Processing order

At the close of each candle:

1. **Data gap.** If the candle does not directly follow the previous one: open positions end as
   `DATA_GAP`, pending orders as `CANCELLED_GAP`.
2. **Positions opened on earlier candles** are checked for an exit, in `setup_id` order.
3. **Pending orders** are checked for a touch and a fill, in `setup_id` order. An order filled
   on this candle is checked for an exit on the same candle.
4. **New setups.** If a BOS / CHoCH closed here, the orders still pending are superseded and the
   new setups are placed.

## Output

Stored under `data/backtests/symbol=BTCUSDT/timeframe=<tf>/`.

### trades.parquet: one row per Phase 7 setup

| Column | Meaning |
|---|---|
| `setup_id`, `anchor_id` | from Phase 7 |
| `timeframe`, `direction`, `confirmation_event`, `zone_type`, `zone_source_id`, `has_sweep` | from Phase 7 |
| `setup_time` | Phase 7 `creation_time`: when the setup became known |
| `entry_model`, `entry_price`, `sl_price`, `target_price`, `risk` | from Phase 7, unchanged |
| `trade_id` | number of the trade in fill order; empty if never filled |
| `outcome`, `ambiguity` | see above |
| `entry_touch_time`, `entry_fill_time`, `entry_fill_price` | entry |
| `exit_time` | close of the candle that ended the trade |
| `exit_price` | the raw stop, target or open price |
| `exit_fill_price` | `exit_price` after slippage |
| `same_candle_exit` | the trade ended on the candle that filled it |
| `gross_r`, `slippage_r`, `fees_r`, `net_r` | empty unless the outcome is TP, SL or GAP_EXIT |
| `holding_bars`, `holding_seconds` | from fill to exit |
| `concurrent_at_entry` | other positions open when this one was filled |

Other Phase 7 fields are available by joining on `setup_id`.

### events.parquet: append-only log

`SETUP_PENDING` / `SETUP_NO_ENTRY`, `ENTRY_TOUCH`, `ENTRY_FILL`, `EXIT`, `CANCELLED`. Every
timestamp is the close of the candle that caused the event. The first event of a setup carries
its whole Phase 7 snapshot, and the `EXIT` event carries the result, so the trade table is built
from this log alone. There is no "end of data" event: a setup that has not ended is simply
reported as pending or open.

### equity.parquet

Resolved trades in exit order: `trade_number`, `timestamp`, `setup_id`, `net_r`,
`cumulative_net_r`, `peak_net_r`, `drawdown_r`. The curve starts at zero; `drawdown_r` is the
distance below the highest value so far. It is a sum of independent 1R results, not an account.

### summary.json

Counts, R statistics, holding times, concurrency and breakdowns by direction, zone type,
confirmation event, target and sweep, plus the configuration used.

| Statistic | Definition |
|---|---|
| `win_rate` | TP / resolved, where resolved = TP + SL + GAP_EXIT |
| `loss_rate` | (SL + GAP_EXIT) / resolved |
| `ambiguous_rate` | ambiguous / filled |
| `expectancy_r`, `average_net_r` | mean `net_r` of resolved trades |
| `median_net_r` | median `net_r` |
| `profit_factor` | sum of positive `net_r` / sum of negative `net_r` (absolute) |
| `max_drawdown_r` | largest `drawdown_r` |
| `total_net_r`, `total_gross_r`, `total_fees_r`, `total_slippage_r` | sums over resolved trades |

Win rate is always shown with expectancy, profit factor and drawdown. On its own it says
nothing about quality: a method can win often and still lose.

## As-of and no look-ahead

- A setup is used only from its creation time, and only on later candles.
- The stop and the target are the Phase 7 values fixed at creation.
- One pass forward in time; each candle changes only orders and positions that already exist.
- The event log is append-only. `read_trades(..., as_of_ms=t)` rebuilds the trade table as it
  was known at `t`.

Tests: for every prefix of a candle series the log equals the full log cut there; history is cut
at several points with the Phase 7 setups rebuilt from the cut candles only, and the results
match; the last 40% of candles is replaced with extreme prices and every earlier trade and event
is unchanged; and a simple reference model, which walks each setup forward one candle at a time,
reproduces the engine on all four timeframes.

## Command

```powershell
smc backtest run                                   # all four timeframes, full history
smc backtest run --timeframe 4h --timeframe 1h
smc backtest run -t 15m --start 2024-01-01 --end 2024-03-31
smc backtest run --fill-rule touch --maker-fee-bps 1 --taker-fee-bps 4
smc backtest run --entry-slippage-bps 0.5 --exit-slippage-bps 2 --output results/cautious
smc backtest run -t 5m --dry-run
```

| Option | Meaning |
|---|---|
| `--symbol` | must be the configured symbol |
| `--timeframe`, `-t` | repeatable |
| `--start`, `--end` | keep setups created in the range (UTC, end inclusive) |
| `--fill-rule`, `--maker-fee-bps`, `--taker-fee-bps`, `--entry-slippage-bps`, `--exit-slippage-bps` | override config/backtest.yaml |
| `--backtest-config` | another settings file |
| `--output` | output folder (default `data/backtests`) |
| `--dry-run` | report without storing |

Everything is computed from the first stored candle. A range keeps the setups created inside it,
with whatever happened to them up to `--end`.

Running twice with the same candles and settings writes byte-identical files.

## Limitations

- **Candle-level only.** The 1m candles could settle many ambiguous cases, but using them is
  multi-timeframe logic and is deferred.
- **Ambiguous trades are excluded, not resolved.** Statistics describe the resolved trades.
- **Independent 1R trades.** Many rows share an anchor and overlap in time, so the equity curve
  is not a tradable account curve and drawdown is not account drawdown.
- **Fees and slippage are assumptions.** Results in R are sensitive to them when stops are tight.
- **No funding costs, no liquidity limits, no partial fills.**
- **No-target trades cannot win.**
- **The setups are unfiltered Phase 7 candidates.** This phase measures them; it does not
  select among them.
- **Past data only.** Nothing here says what will happen next.
