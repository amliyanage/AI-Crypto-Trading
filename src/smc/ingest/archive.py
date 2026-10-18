"""Bulk monthly kline archives from data.binance.vision (public, no authentication)."""

from __future__ import annotations

import hashlib
import logging
import os
import zipfile
from pathlib import Path

import httpx
import pandas as pd

from smc.candles import RAW_KLINE_COLUMNS, raw_to_candles

log = logging.getLogger(__name__)


class ChecksumError(RuntimeError):
    """Downloaded archive does not match its published SHA256 checksum."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_checksum(text: str) -> str:
    """A .CHECKSUM file is '<sha256>  <filename>'."""
    return text.split()[0].strip().lower()


def read_kline_zip(path: Path) -> pd.DataFrame:
    """Read a Binance kline archive. Older files have no header row, newer ones do."""
    with zipfile.ZipFile(path) as zf:
        names = [name for name in zf.namelist() if name.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"Expected exactly one CSV in {path.name}, found {names}")
        with zf.open(names[0]) as fh:
            raw = pd.read_csv(fh, header=None, names=RAW_KLINE_COLUMNS, dtype=str)
    if len(raw) and not raw.iloc[0, 0].strip().isdigit():
        raw = raw.iloc[1:]
    return raw_to_candles(raw)


class ArchiveClient:
    """Downloads monthly kline zips into raw_dir/archive and verifies their checksums."""

    def __init__(
        self,
        base_url: str,
        market_path: str,
        raw_dir: Path,
        *,
        client: httpx.Client | None = None,
        timeout: float = 120.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._market_path = market_path.strip("/")
        self._raw_dir = Path(raw_dir)
        self._client = client or httpx.Client(timeout=timeout, follow_redirects=True)

    def close(self) -> None:
        self._client.close()

    @staticmethod
    def month_name(symbol: str, interval: str, year: int, month: int) -> str:
        return f"{symbol}-{interval}-{year:04d}-{month:02d}.zip"

    def month_url(self, symbol: str, interval: str, year: int, month: int) -> str:
        name = self.month_name(symbol, interval, year, month)
        return f"{self._base_url}/{self._market_path}/monthly/klines/{symbol}/{interval}/{name}"

    def month_path(self, symbol: str, interval: str, year: int, month: int) -> Path:
        name = self.month_name(symbol, interval, year, month)
        return self._raw_dir / "archive" / symbol / interval / name

    def download_month(self, symbol: str, interval: str, year: int, month: int) -> Path | None:
        """Ensure the monthly zip is on disk and verified. Returns None if it is not published."""
        zip_path = self.month_path(symbol, interval, year, month)
        sum_path = zip_path.with_name(zip_path.name + ".CHECKSUM")
        if (
            zip_path.exists()
            and sum_path.exists()
            and sha256_file(zip_path) == parse_checksum(sum_path.read_text())
        ):
            return zip_path

        url = self.month_url(symbol, interval, year, month)
        response = self._client.get(url + ".CHECKSUM")
        if response.status_code == 404:
            return None
        response.raise_for_status()
        expected = parse_checksum(response.text)

        zip_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = zip_path.with_name(zip_path.name + ".part")
        for attempt in (1, 2):
            with self._client.stream("GET", url) as stream:
                if stream.status_code == 404:
                    return None
                stream.raise_for_status()
                with part_path.open("wb") as fh:
                    for chunk in stream.iter_bytes():
                        fh.write(chunk)
            if sha256_file(part_path) == expected:
                os.replace(part_path, zip_path)
                sum_path.write_text(response.text)
                return zip_path
            part_path.unlink(missing_ok=True)
            log.warning("Checksum mismatch for %s (attempt %d)", zip_path.name, attempt)
        raise ChecksumError(f"Checksum mismatch for {url}")

    def load_month(self, symbol: str, interval: str, year: int, month: int) -> pd.DataFrame | None:
        path = self.download_month(symbol, interval, year, month)
        return None if path is None else read_kline_zip(path)
