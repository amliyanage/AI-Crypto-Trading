"""Archive and REST clients against an in-process mock transport (no network)."""

from __future__ import annotations

import hashlib
import io
import zipfile

import httpx
import pytest

from helpers import MIN, make_candles, ms
from smc.candles import klines_to_candles
from smc.ingest.archive import ArchiveClient, ChecksumError
from smc.ingest.rest import ALLOWED_PATHS, PublicRestClient, RestError
from smc.timeutils import to_ms

START = ms("2024-01-01 00:00")


def _raw_rows(df) -> list[list]:
    opens = to_ms(df["open_time"])
    return [
        [
            int(opens[i]), str(r.open), str(r.high), str(r.low), str(r.close), str(r.volume),
            int(opens[i]) + MIN - 1, str(r.quote_volume), int(r.trades),
            str(r.taker_buy_volume), str(r.taker_buy_quote_volume), "0",
        ]
        for i, r in enumerate(df.itertuples(index=False))
    ]


def _zip_bytes(df, *, header: bool) -> bytes:
    lines = [",".join(str(v) for v in row) for row in _raw_rows(df)]
    if header:
        lines.insert(
            0,
            "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
            "taker_buy_volume,taker_buy_quote_volume,ignore",
        )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("BTCUSDT-1m-2024-01.csv", "\n".join(lines) + "\n")
    return buffer.getvalue()


def _archive_client(tmp_path, payload: bytes, checksum: str | None = None, counter=None):
    digest = checksum or hashlib.sha256(payload).hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        if counter is not None:
            counter.append(request.url.path)
        if "2024-01" not in request.url.path:
            return httpx.Response(404)
        if request.url.path.endswith(".CHECKSUM"):
            return httpx.Response(200, text=f"{digest}  BTCUSDT-1m-2024-01.zip\n")
        return httpx.Response(200, content=payload)

    return ArchiveClient(
        "https://archive.test",
        "data/futures/um",
        tmp_path,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


@pytest.mark.parametrize("header", [True, False])
def test_archive_month_is_downloaded_verified_and_parsed(tmp_path, header):
    expected = make_candles(START, 30)
    client = _archive_client(tmp_path, _zip_bytes(expected, header=header))

    df = client.load_month("BTCUSDT", "1m", 2024, 1)

    assert df.equals(expected)
    assert str(df["open_time"].dtype) == "datetime64[ms, UTC]"
    raw = tmp_path / "archive" / "BTCUSDT" / "1m" / "BTCUSDT-1m-2024-01.zip"
    assert raw.exists() and raw.with_name(raw.name + ".CHECKSUM").exists()


def test_archive_download_is_cached(tmp_path):
    calls: list[str] = []
    client = _archive_client(tmp_path, _zip_bytes(make_candles(START, 5), header=True), None, calls)
    client.load_month("BTCUSDT", "1m", 2024, 1)
    first = len(calls)
    client.load_month("BTCUSDT", "1m", 2024, 1)
    assert len(calls) == first  # verified local copy is reused


def test_unpublished_archive_month_returns_none(tmp_path):
    client = _archive_client(tmp_path, b"")
    assert client.load_month("BTCUSDT", "1m", 2019, 9) is None


def test_archive_checksum_mismatch_is_rejected(tmp_path):
    client = _archive_client(tmp_path, _zip_bytes(make_candles(START, 5), header=True), "0" * 64)
    with pytest.raises(ChecksumError):
        client.load_month("BTCUSDT", "1m", 2024, 1)
    assert not list(tmp_path.rglob("*.zip"))  # nothing unverified is left behind


def _rest_client(handler, **kwargs) -> PublicRestClient:
    return PublicRestClient(
        "https://rest.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        pause_seconds=0,
        **kwargs,
    )


def test_rest_klines_paginate_over_the_requested_range():
    rows = _raw_rows(make_candles(START, 25))
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        requests.append(params)
        start, end, limit = int(params["startTime"]), int(params["endTime"]), int(params["limit"])
        return httpx.Response(200, json=[r for r in rows if start <= r[0] <= end][:limit])

    client = _rest_client(handler, limit=10)
    fetched = client.fetch_klines("BTCUSDT", "1m", START, START + 25 * MIN)

    assert len(requests) == 3
    assert [int(r["startTime"]) for r in requests] == [START, START + 10 * MIN, START + 20 * MIN]
    assert klines_to_candles(fetched).equals(make_candles(START, 25))


def test_rest_sends_no_credentials():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"serverTime": 1_700_000_000_000})

    assert _rest_client(handler).server_time_ms() == 1_700_000_000_000
    request = seen[0]
    assert "x-mbx-apikey" not in {k.lower() for k in request.headers}
    assert "signature" not in request.url.params


def test_rest_refuses_non_market_data_endpoints():
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("no request may be sent")

    client = _rest_client(handler)
    assert {"/fapi/v1/klines", "/fapi/v1/time"} == ALLOWED_PATHS
    for path in ("/fapi/v1/order", "/fapi/v2/account", "/fapi/v1/listenKey"):
        with pytest.raises(RestError):
            client._get(path)


def test_rest_reports_geo_block_clearly():
    client = _rest_client(lambda request: httpx.Response(451))
    with pytest.raises(RestError, match="not available from this network location"):
        client.server_time_ms()


def test_rest_retries_rate_limits():
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) < 3:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"serverTime": 1})

    assert _rest_client(handler).server_time_ms() == 1
    assert len(attempts) == 3
