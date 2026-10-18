"""Public Binance USDT-M futures market-data client.

Read-only and unauthenticated by construction: it sends no API key, signs nothing and refuses
any path that is not in ALLOWED_PATHS. Do not add account, order or other signed endpoints.
"""

from __future__ import annotations

import logging
import time

import httpx

from smc.timeutils import interval_ms

log = logging.getLogger(__name__)

KLINES_PATH = "/fapi/v1/klines"
TIME_PATH = "/fapi/v1/time"
ALLOWED_PATHS = frozenset({KLINES_PATH, TIME_PATH})

MAX_LIMIT = 1500


class RestError(RuntimeError):
    pass


class PublicRestClient:
    def __init__(
        self,
        base_url: str,
        *,
        client: httpx.Client | None = None,
        limit: int = MAX_LIMIT,
        pause_seconds: float = 0.25,
        timeout: float = 30.0,
        max_retries: int = 5,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.Client(timeout=timeout)
        self._limit = min(limit, MAX_LIMIT)
        self._pause = pause_seconds
        self._max_retries = max_retries

    def close(self) -> None:
        self._client.close()

    def _get(self, path: str, params: dict | None = None):
        if path not in ALLOWED_PATHS:
            raise RestError(f"Endpoint {path!r} is not an allowed public market-data endpoint")
        url = self._base_url + path
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.get(url, params=params)
            except httpx.TransportError as exc:
                if attempt == self._max_retries:
                    raise RestError(f"Network error calling {path}: {exc}") from exc
                self._sleep(2**attempt)
                continue
            status = response.status_code
            if status == 200:
                return response.json()
            if status in (403, 451):
                raise RestError(
                    f"Binance refused the request (HTTP {status}). The futures API is not "
                    "available from this network location; run ingestion from a permitted region."
                )
            if status in (418, 429) or status >= 500:
                if attempt == self._max_retries:
                    raise RestError(f"HTTP {status} from {path} after {attempt + 1} attempts")
                retry_after = response.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else 2**attempt
                log.warning("HTTP %d from %s; retrying in %.0fs", status, path, delay)
                self._sleep(delay)
                continue
            raise RestError(f"HTTP {status} from {path}: {response.text[:200]}")
        raise RestError(f"Failed to call {path}")  # pragma: no cover

    @staticmethod
    def _sleep(seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)

    def server_time_ms(self) -> int:
        return int(self._get(TIME_PATH)["serverTime"])

    def fetch_klines(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> list[list]:
        """Fetch raw kline rows with start_ms <= open_time < end_ms, paginating as needed.

        The newest row may be a candle that is still forming; callers must filter by close time.
        """
        step = interval_ms(interval)
        rows: list[list] = []
        cursor = start_ms
        while cursor < end_ms:
            batch = self._get(
                KLINES_PATH,
                {
                    "symbol": symbol,
                    "interval": interval,
                    "startTime": cursor,
                    "endTime": end_ms - 1,
                    "limit": self._limit,
                },
            )
            if not batch:
                break
            rows.extend(batch)
            cursor = int(batch[-1][0]) + step
            if len(batch) < self._limit:
                break
            self._sleep(self._pause)
        return rows
