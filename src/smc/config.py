"""Typed settings loaded from config/settings.yaml."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from smc.timeutils import INTERVAL_MS, Month

DEFAULT_CONFIG_PATH = Path("config") / "settings.yaml"
CONFIG_ENV_VAR = "SMC_CONFIG"


class Paths(BaseModel):
    raw_dir: Path = Path("data/raw")
    candles_dir: Path = Path("data/candles")
    features_dir: Path = Path("data/features")


class ArchiveSettings(BaseModel):
    base_url: str = "https://data.binance.vision"
    market_path: str = "data/futures/um"
    timeout_seconds: float = 120.0


class RestSettings(BaseModel):
    base_url: str = "https://fapi.binance.com"
    limit: int = Field(default=1500, ge=1, le=1500)
    pause_seconds: float = Field(default=0.25, ge=0)
    timeout_seconds: float = 30.0
    max_retries: int = Field(default=5, ge=0)


class SwingOverride(BaseModel):
    left_bars: int = Field(ge=1)
    right_bars: int = Field(ge=1)


class SwingSettings(BaseModel):
    left_bars: int = Field(default=3, ge=1)
    right_bars: int = Field(default=3, ge=1)
    max_strength_lookback: int = Field(default=200, ge=1)
    # Optional per-timeframe left/right, e.g. {"4h": {"left_bars": 5, "right_bars": 5}}
    overrides: dict[str, SwingOverride] = {}


class LiquiditySettings(BaseModel):
    # How close two swing prices must be to count as equal, in basis points of price.
    equal_tolerance_bps: float = Field(default=3.0, ge=0)
    # Optional per-timeframe tolerance, e.g. {"5m": 1.5, "4h": 12}
    overrides: dict[str, float] = {}

    @field_validator("overrides")
    @classmethod
    def _non_negative(cls, value: dict[str, float]) -> dict[str, float]:
        if any(tolerance < 0 for tolerance in value.values()):
            raise ValueError("equal tolerance overrides must be >= 0")
        return value


class FvgSettings(BaseModel):
    # Smallest fair value gap to record, in basis points of price. 0 records every gap.
    min_gap_bps: float = Field(default=0.0, ge=0)


class FeatureSettings(BaseModel):
    swings: SwingSettings = SwingSettings()
    liquidity: LiquiditySettings = LiquiditySettings()
    fvg: FvgSettings = FvgSettings()


class Settings(BaseModel):
    symbol: str = "BTCUSDT"
    base_interval: str = "1m"
    derived_intervals: list[str] = ["5m", "15m", "1h", "4h"]
    start_date: date = date(2019, 9, 1)
    paths: Paths = Paths()
    archive: ArchiveSettings = ArchiveSettings()
    rest: RestSettings = RestSettings()
    features: FeatureSettings = FeatureSettings()

    @field_validator("symbol")
    @classmethod
    def _upper_symbol(cls, value: str) -> str:
        return value.upper()

    @model_validator(mode="after")
    def _check_intervals(self) -> Settings:
        if self.base_interval != "1m":
            raise ValueError("base_interval must be '1m' (the source of truth)")
        base = INTERVAL_MS[self.base_interval]
        for interval in self.derived_intervals:
            if interval not in INTERVAL_MS:
                raise ValueError(f"Unsupported derived interval {interval!r}")
            if INTERVAL_MS[interval] <= base or INTERVAL_MS[interval] % base:
                raise ValueError(f"{interval} is not a multiple of {self.base_interval}")
        return self

    @property
    def start_month(self) -> Month:
        return self.start_date.year, self.start_date.month


def load_settings(path: Path | None = None) -> Settings:
    """Load settings; relative data paths are resolved against the project root."""
    config_path = Path(path or os.environ.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Config file not found: {config_path}. Run from the project root or pass --config."
        )
    with config_path.open("r", encoding="utf-8") as fh:
        settings = Settings.model_validate(yaml.safe_load(fh) or {})

    # config/settings.yaml -> project root is the parent of the config directory
    root = config_path.parent.parent
    for name in ("raw_dir", "candles_dir", "features_dir"):
        value: Path = getattr(settings.paths, name)
        if not value.is_absolute():
            setattr(settings.paths, name, (root / value).resolve())
    return settings
