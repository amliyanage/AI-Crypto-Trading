# SMC Analysis - BTCUSDT Binance Futures

AI-assisted Smart Money Concepts (SMC) market analysis and trade planning for the BTCUSDT
USDT-M perpetual contract.

**This project never executes trades.** It only collects public market data and (in later
phases) analyses it. Any trade is placed manually by the user. It holds no API keys, sends no
signed requests and has no order or account code. Nothing it outputs is a guarantee of profit.

## Status

- **Phase 1 - historical market-data pipeline:** done.
- **Phase 2 - swing high / swing low detection:** done. See [docs/swings.md](docs/swings.md).
- **Phase 3 - BOS, CHoCH and internal-break detection (protected-structure model):** done. See
  [docs/structure.md](docs/structure.md).
- **Phase 4 - liquidity levels and liquidity sweeps:** done. See
  [docs/liquidity.md](docs/liquidity.md).
- **Phase 5 - fair value gaps (FVG) and their fills:** done. See [docs/fvg.md](docs/fvg.md).
- **Phase 6 - order blocks (OB) and their mitigation:** done. See
  [docs/order_blocks.md](docs/order_blocks.md).
- **Phase 7 - setup candidates (structure break x zone):** done. See
  [docs/setups.md](docs/setups.md).
- **Phase 8 - backtesting engine:** done. See [docs/backtest.md](docs/backtest.md).
- **Phase 9 - setup performance analysis:** done, LOCKED. Descriptive research only; no group
  is a validated edge. See [docs/analysis.md](docs/analysis.md).

Premium/discount, trade setups, backtesting, ML and the dashboard are not
implemented yet.

- 1-minute candles are the source of truth.
- 5m, 15m, 1h and 4h candles are derived from the 1m data.
- Only closed candles are stored. All timestamps are UTC.

## Install

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

On macOS/Linux use `source .venv/bin/activate` instead of the second line.

## Run

Run the commands from the project root (where `config/settings.yaml` is found), or pass
`--config path\to\settings.yaml`.

```powershell
smc data backfill      # download full 1m history, build 5m/15m/1h/4h
smc data update        # fetch candles closed since the last stored one
smc data verify        # integrity checks + cross-check against Binance native candles
smc data info          # coverage, row counts and size per timeframe
```

smc features swings    # detect confirmed swing highs/lows on 5m, 15m, 1h, 4h
```

Useful options:

```powershell
smc features swings --timeframe 4h --timeframe 1h              # selected timeframes
smc features swings -t 15m --start 2024-01-01 --end 2024-03-31 # date range (UTC)
smc features swings -t 5m --left 5 --right 5 --dry-run         # try a window without storing
```

A swing is only known once its right-hand candles have closed; its `confirmation_time` is the
earliest moment it may be used. The exact definition is in [docs/swings.md](docs/swings.md).

```powershell
smc features structure                                            # BOS / CHoCH / internal breaks
smc features structure -t 4h -t 1h                                # selected timeframes
smc features structure -t 15m --start 2024-01-01 --end 2024-03-31 # date range (UTC)
smc features structure -t 5m --dry-run                            # report without storing
```

A break needs a candle to close beyond a level; wicks do not count. A CHoCH is a close beyond the
protected level left by the last BOS; a counter-trend close beyond a swing alone is an internal break.
An event's `timestamp` is the close of that candle. The exact rules are in
[docs/structure.md](docs/structure.md).

```powershell
smc features liquidity                                            # liquidity levels and sweeps
smc features liquidity -t 4h -t 1h                                # selected timeframes
smc features liquidity -t 15m --start 2024-01-01 --end 2024-03-31 # date range (UTC)
smc features liquidity -t 5m --dry-run                            # report without storing
```

A liquidity level is a confirmed swing high or low (or a pool of equal ones). A sweep is a candle
that trades through a level and closes back inside it; a close beyond the level is a break, not
a sweep. The exact rules are in [docs/liquidity.md](docs/liquidity.md).

```powershell
smc features fvg                                            # fair value gaps and their fills
smc features fvg -t 4h -t 1h                                # selected timeframes
smc features fvg -t 15m --start 2024-01-01 --end 2024-03-31 # date range (UTC)
smc features fvg -t 5m --dry-run                            # report without storing
```

An FVG is a three-candle gap between the first candle's high and the third candle's low (or the
mirror image). It is known when the third candle closes, and its fills are logged candle by
candle. The exact rules are in [docs/fvg.md](docs/fvg.md).

```powershell
smc features ob                                            # order blocks and their mitigation
smc features ob -t 4h -t 1h                                # selected timeframes
smc features ob -t 15m --start 2024-01-01 --end 2024-03-31 # date range (UTC)
smc features ob -t 5m --dry-run                            # report without storing
```

An order block is the last opposing candle before an unbroken run that closes beyond that
candle's range. It is known when the trigger candle closes; wicks into it are mitigation and a
close through it is invalidation. The exact rules are in
[docs/order_blocks.md](docs/order_blocks.md).

```powershell
smc features setups                                            # setup candidates
smc features setups -t 4h -t 1h                                # selected timeframes
smc features setups -t 15m --start 2024-01-01 --end 2024-03-31 # date range (UTC)
smc features setups -t 5m --dry-run                            # report without storing
```

A setup candidate pairs a BOS or CHoCH with an FVG or order block left in that break's leg. It
records a hypothetical limit price, the structural stop level and a liquidity target as
reference points. It is not a trade: an entry touch is not a fill and no outcome is tracked. The
exact rules are in [docs/setups.md](docs/setups.md).

Run order after new data: `smc data update`, then `smc features swings`,
`smc features structure`, `smc features liquidity`, `smc features fvg`, `smc features ob` and
`smc features setups`.

```powershell

```powershell
smc data backfill --start 2024-01 --end 2024-03   # limit the range (months, inclusive)
smc data verify --no-cross-check                  # offline checks only
smc data verify --month 2024-06                   # cross-check one month against native archives
smc data verify --strict                          # also fail if gaps are found
```

The full backfill downloads about 80 monthly files (roughly 250 MB of zips) and takes several
minutes. It can be interrupted and re-run at any time; it continues where it stopped.

## Backtest

```powershell
smc backtest run                                   # evaluate every setup, all four timeframes
smc backtest run -t 1h --start 2024-01-01 --end 2024-06-30
smc backtest run --fill-rule touch --maker-fee-bps 1 --taker-fee-bps 4 --exit-slippage-bps 2
smc backtest run -t 5m --dry-run
```

The backtest takes the Phase 7 setups as they are and records what happened next: fill, stop or
target, R, fees and slippage, drawdown. It adds no filters and optimises nothing. Cases where the
order of events inside one candle cannot be known are marked ambiguous and never counted as wins.
Fee and slippage assumptions live in `config/backtest.yaml`. Results describe the past under
those assumptions; they are not a forecast. The exact rules are in
[docs/backtest.md](docs/backtest.md).

## Analysis

```powershell
smc analysis phase9                                  # needs `smc backtest run` first
smc analysis phase9 -t 1h -t 4h --skip-fill-sensitivity
```

Phase 9 groups the stored backtest results by structure, zone, sweep, direction, timeframe and
year, and reports counts and R statistics with their sample sizes, stability across years, a
discovery / holdout split, and cost and fill-rule sensitivity. It is descriptive research: it
builds no strategy, and no group it reports is a validated edge. Output goes to
`data/analysis/phase9/` as CSV tables and `report.md`. See [docs/analysis.md](docs/analysis.md).

## Data sources

| Source | Used for | Authentication |
|---|---|---|
| `https://data.binance.vision` monthly kline archives | Bulk history (2020-01 onwards), SHA256-verified | None |
| `https://fapi.binance.com/fapi/v1/klines` | Months with no archive: the current month and Sep-Dec 2019 | None |
| `https://fapi.binance.com/fapi/v1/time` | Deciding which candles are closed | None |

The REST client refuses any other endpoint.

## How ingestion works

Each calendar month is one partition and is handled independently:

1. A month that has fully passed is taken from the monthly archive. Once stored from the
   archive it is final and is never downloaded again.
2. A month with no published archive is filled from the public klines endpoint, resuming from
   the last stored candle.
3. When the archive for such a month appears later, the archive copy replaces it.
4. Derived timeframes are rebuilt only for months whose 1m data changed.

Every batch is validated before it is stored. Duplicates are collapsed, and rows with invalid
OHLC values, off-grid timestamps or a candle that is still open are dropped and reported. A
dropped row shows up as a gap, so nothing disappears silently.

## Storage layout

```
data/
  raw/
    archive/BTCUSDT/1m/BTCUSDT-1m-2024-01.zip (+ .CHECKSUM)   # untouched downloads
    rest/BTCUSDT/1m/BTCUSDT-1m-<first>_<last>.csv.gz          # raw REST responses
  candles/
    symbol=BTCUSDT/timeframe=1m/year=2024/month=01/candles.parquet
    symbol=BTCUSDT/timeframe=5m/...
    symbol=BTCUSDT/timeframe=15m/...
    symbol=BTCUSDT/timeframe=1h/...
    symbol=BTCUSDT/timeframe=4h/...
  features/
    swings/symbol=BTCUSDT/timeframe=<tf>/swings.parquet       # Phase 2, never mixed with candles
    structure/symbol=BTCUSDT/timeframe=<tf>/structure.parquet # Phase 3, structure events
    liquidity/symbol=BTCUSDT/timeframe=<tf>/levels.parquet    # Phase 4, liquidity levels
    liquidity/symbol=BTCUSDT/timeframe=<tf>/sweeps.parquet    # Phase 4, liquidity sweeps
    fvg/symbol=BTCUSDT/timeframe=<tf>/fvg.parquet             # Phase 5, fair value gaps
    fvg/symbol=BTCUSDT/timeframe=<tf>/events.parquet          # Phase 5, FVG event log
    ob/symbol=BTCUSDT/timeframe=<tf>/ob.parquet               # Phase 6, order blocks
    ob/symbol=BTCUSDT/timeframe=<tf>/events.parquet           # Phase 6, OB event log
    setups/symbol=BTCUSDT/timeframe=<tf>/setups.parquet       # Phase 7, setup candidates
    setups/symbol=BTCUSDT/timeframe=<tf>/events.parquet       # Phase 7, setup event log
```

Columns: `open_time` (UTC, candle open), `open`, `high`, `low`, `close`, `volume`,
`quote_volume`, `trades`, `taker_buy_volume`, `taker_buy_quote_volume`. Derived timeframes add
`base_count`, the number of 1m candles in the bucket (less than the full count means the
bucket spans a gap in the 1m data).

Reading the data from Python:

```python
from smc.config import load_settings
from smc.store.parquet import read_candles

settings = load_settings()
df = read_candles(settings.paths.candles_dir, settings.symbol, "15m")
```

`data/` is git-ignored. To train on Google Colab or Kaggle later, upload `data/candles/` as a
private dataset; ingestion itself should run locally (see limitations).

## Development

```powershell
pytest
ruff check
```

Tests use synthetic candles and an in-process mock transport; they never touch the network.

## Limitations

- Binance's futures API is blocked in some countries and from most US cloud IPs (including
  Colab and Kaggle). The archive site is usually still reachable there, but `update` is not.
- Monthly archives start at 2020-01. September to December 2019 come from the REST endpoint
  and have no checksum.
- A new monthly archive is published a day or more after the month ends. Until then that month
  is held from REST data and is upgraded automatically on a later run.
- Exchange outages can leave genuine gaps in 1m data. They are reported by `verify`, not filled.
- Candle volume for derived timeframes is a floating-point sum of 1m volumes and can differ
  from Binance's native value in the last decimal digits.

## Project layout

```
config/settings.yaml      settings
src/smc/
  config.py               typed settings
  candles.py              candle schema
  timeutils.py            UTC time helpers
  ingest/archive.py       monthly archives (data.binance.vision)
  ingest/rest.py          public klines endpoint
  ingest/validate.py      duplicates, gaps, OHLC and timestamp checks
  ingest/pipeline.py      resumable sync + derived rebuild
  store/parquet.py        partitioned Parquet store
  store/resample.py       1m -> 5m / 15m / 1h / 4h
  features/swings.py      swing high / swing low detection
  features/structure.py   BOS / CHoCH / internal-break detection
  features/liquidity.py   liquidity levels and sweeps
  features/fvg.py         fair value gaps and fill tracking
  features/ob.py          order blocks and mitigation tracking
  features/setups.py      setup candidates built from the feature engines
  backtest/               historical evaluation of the setup candidates
  analysis/               descriptive research on the backtest results
  verify.py               integrity checks and native cross-checks
  cli.py                  `smc` command
docs/swings.md            swing definition and confirmation rules
docs/structure.md         BOS / CHoCH rules and state machine
docs/liquidity.md         liquidity levels, lifecycle and sweep rules
docs/fvg.md               FVG definition, fill rules and event log
docs/order_blocks.md      order block definition, mitigation and invalidation
docs/setups.md            setup candidate rules, lifecycle and event log
docs/backtest.md          backtest execution rules, outcomes and statistics
docs/analysis.md          Phase 9 groups, metrics, labels and outputs
tests/
```
