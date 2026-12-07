"""Offline unit tests for Fliggy FlyAI adapter, quota ledger, and Windows exit quirks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agent.integrations import flyai
from agent.integrations.flyai import (
    CAPABILITY_FLIGHT,
    CAPABILITY_HOTEL,
    CAPABILITY_POI,
    FlyAIProvider,
    flyai_configuration,
    flyai_specs,
)
from agent.integrations.quota import QuotaStore


class _FakeStream:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._offset = 0

    async def read(self, n: int) -> bytes:
        if self._offset >= len(self._data):
            return b""
        chunk = self._data[self._offset : self._offset + n]
        self._offset += len(chunk)
        return chunk


def _fake_subprocess(stdout_payload: dict[str, Any] | str, returncode: int = 0, calls_log: list[dict[str, Any]] | None = None):
    raw = stdout_payload if isinstance(stdout_payload, str) else json.dumps(stdout_payload, ensure_ascii=False)

    async def _exec(*cmd: str, stdout=None, stderr=None, env: dict[str, str] | None = None):
        if calls_log is not None:
            calls_log.append({"cmd": list(cmd), "env_key": (env or {}).get("FLYAI_API_KEY")})

        class _Proc:
            def __init__(self):
                self.stdout = _FakeStream(raw.encode("utf-8"))
                self.stderr = _FakeStream(b"Assertion failed: UV_HANDLE_CLOSING" if returncode else b"")
                self.returncode = returncode

            async def wait(self) -> int:
                return self.returncode

            def kill(self) -> None:
                self.returncode = -9

        _ = (stdout, stderr)
        return _Proc()

    return _exec


@pytest.mark.asyncio
async def test_flyai_flight_parses_windows_libuv_exit_and_caches_without_reconsuming_quota(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(flyai.settings, "flyai_enabled", True)
    monkeypatch.setattr(flyai.settings, "flyai_daily_limit", 100)
    quota_db = tmp_path / "quotas.sqlite3"
    cache_dir = tmp_path / "cache"
    calls: list[dict[str, Any]] = []

    sample = {
        "data": {
            "itemList": [
                {
                    "ticketPrice": "400.00",
                    "totalDuration": "190",
                    "tags": ["价格最低"],
                    "jumpUrl": "https://router.feizhu.com/ws/demo1",
                    "journeys": [
                        {
                            "journeyType": "直达",
                            "segments": [
                                {
                                    "marketingTransportName": "川航",
                                    "marketingTransportNo": "3U6996",
                                    "depStationName": "浦东国际机场",
                                    "depTerm": "T2",
                                    "depDateTime": "2026-12-10 18:45:00",
                                    "arrStationName": "天府机场",
                                    "arrTerm": "T2",
                                    "arrDateTime": "2026-12-10 21:55:00",
                                    "seatClassName": "经济舱",
                                }
                            ],
                        }
                    ],
                }
            ]
        }
    }
    monkeypatch.setattr(
        flyai.asyncio,
        "create_subprocess_exec",
        _fake_subprocess(sample, returncode=3221226505, calls_log=calls),
    )

    provider = FlyAIProvider(
        CAPABILITY_FLIGHT,
        api_key="test-key",
        cache_dir=cache_dir,
        quota_db=quota_db,
        command=("node", "flyai-bundle.cjs"),
    )
    res = await provider.fetch(origin="上海市", destination="成都", dep_date="2026-12-10", direct_only=True)
    assert res.ok
    assert res.data["flights"][0]["flight_no"] == "3U6996"
    assert res.data["flights"][0]["price_cny"] == 400.0
    assert calls[0]["env_key"] == "test-key"
    assert all("test-key" not in part for part in calls[0]["cmd"])
    assert QuotaStore(quota_db).get_count("flyai", "day") == 1

    # Second identical call hits disk cache with 0 quota and 0 subprocess calls
    cached = await provider.fetch(origin="上海", destination="成都", dep_date="2026-12-10", direct_only=True)
    assert cached.ok
    assert cached.extra.get("cached") is True
    assert len(calls) == 1
    assert QuotaStore(quota_db).get_count("flyai", "day") == 1


@pytest.mark.asyncio
async def test_flyai_hotel_and_poi_normalization_and_daily_quota_guard(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(flyai.settings, "flyai_enabled", True)
    monkeypatch.setattr(flyai.settings, "flyai_daily_limit", 1)
    quota_db = tmp_path / "quotas2.sqlite3"
    cache_dir = tmp_path / "cache2"

    hotel_payload = {
        "data": {
            "itemList": [
                {
                    "shId": "71405024",
                    "name": "成都宽窄巷子希尔顿花园酒店",
                    "address": "西安南路63号",
                    "interestsPoi": "近宽窄巷子景区",
                    "price": "¥322",
                    "star": "豪华型",
                    "latitude": "30.664969",
                    "longitude": "104.046552",
                    "detailUrl": "https://router.feizhu.com/ws/hotel1",
                }
            ]
        }
    }
    monkeypatch.setattr(flyai.asyncio, "create_subprocess_exec", _fake_subprocess(hotel_payload))
    hotel_provider = FlyAIProvider(
        CAPABILITY_HOTEL,
        api_key="test-key",
        cache_dir=cache_dir,
        quota_db=quota_db,
        command=("node", "flyai-bundle.cjs"),
    )
    h1 = await hotel_provider.fetch(destination="成都", poi_name="宽窄巷子", check_in_date="2026-12-10", check_out_date="2026-12-11")
    assert h1.ok
    assert h1.data["hotels"][0]["price_cny"] == 322.0
    assert h1.data["hotels"][0]["geo"] == {"lng": 104.046552, "lat": 30.664969}
    assert h1.data.get("check_in_date") is None
    assert h1.data.get("check_out_date") is None
    assert h1.data["hotels"][0].get("check_in_date") is None
    assert h1.data["hotels"][0].get("check_out_date") is None

    # Exceeding daily limit=1 blocks the next uncached POI call
    poi_provider = FlyAIProvider(
        CAPABILITY_POI,
        api_key="test-key",
        cache_dir=cache_dir,
        quota_db=quota_db,
        command=("node", "flyai-bundle.cjs"),
    )
    blocked = await poi_provider.fetch(city="成都", keyword="熊猫")
    assert not blocked.ok
    assert blocked.error_detail == "FLYAI_DAILY_QUOTA_EXCEEDED"


def test_flyai_hotel_normalization_preserves_supplier_dates_for_each_offer():
    raw = {
        "data": {
            "checkInDate": "2026-12-10",
            "checkOutDate": "2026-12-11",
            "itemList": [
                {"name": "测试酒店", "price": "¥100", "checkInDate": "2026-12-11", "checkOutDate": "2026-12-12"},
                {"name": "缺离店日期酒店", "price": "¥150", "checkInDate": "2026-12-11"},
                {"name": "整批日期酒店", "price": "¥200"},
            ],
        },
    }
    normalized = flyai._normalize_hotels(raw, {"check_in_date": "2026-12-01", "check_out_date": "2026-12-02"}, 3)
    assert normalized["check_in_date"] == "2026-12-10"
    assert normalized["check_out_date"] == "2026-12-11"
    assert normalized["hotels"][0]["check_in_date"] == "2026-12-11"
    assert normalized["hotels"][0]["check_out_date"] == "2026-12-12"
    assert normalized["hotels"][1]["check_in_date"] == "2026-12-11"
    assert normalized["hotels"][1]["check_out_date"] is None
    assert normalized["hotels"][2]["check_in_date"] == "2026-12-10"
    assert normalized["hotels"][2]["check_out_date"] == "2026-12-11"


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_age,legacy", [(30, True), (45 * 60, False), (-60, False)])
async def test_flyai_hotel_refreshes_legacy_expired_or_future_disk_cache(tmp_path, monkeypatch, cache_age, legacy):
    monkeypatch.setattr(flyai.settings, "flyai_enabled", True)
    provider = FlyAIProvider(
        CAPABILITY_HOTEL, api_key="test-key", cache_dir=tmp_path, quota_db=tmp_path / "quota.sqlite3",
        command=("node", "flyai-bundle.cjs"),
    )
    dates = {"check_in_date": "2026-12-10", "check_out_date": "2026-12-11"}
    args = {"destination": "成都", **dates}
    built = provider._build_cli_args(args)
    assert isinstance(built, tuple)
    cache_file = provider._cache_file(built[1])
    old_row = {"name": "旧缓存酒店", "price_cny": 100, **({} if legacy else dates)}
    cache_file.write_text(json.dumps({
        "stored_at": flyai.time.time() - cache_age, "payload": {**args, "hotels": [old_row]},
    }), encoding="utf-8")
    payload = {"data": {"itemList": [{
        "name": "本轮酒店", "price": "¥200", "checkInDate": dates["check_in_date"], "checkOutDate": dates["check_out_date"],
    }]}}
    monkeypatch.setattr(flyai.asyncio, "create_subprocess_exec", _fake_subprocess(payload))

    fetched = await provider.fetch(**args)
    cached = await provider.fetch(**args)

    assert fetched.ok and fetched.data["hotels"][0]["name"] == "本轮酒店"
    assert cached.ok and cached.extra.get("cached") is True
    assert cached.data == fetched.data
    assert cached.fetched_at == fetched.fetched_at


def test_flyai_specs_and_configuration_never_leak_key(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(flyai.settings, "flyai_api_key", "test-key")
    monkeypatch.setattr(flyai.settings, "external_quota_db", str(tmp_path / "cfg_q.sqlite3"))
    cfg = flyai_configuration()
    assert cfg["has_key"] is True
    assert "test-key" not in json.dumps(cfg, ensure_ascii=False)
    specs = flyai_specs()
    assert [s.external_name for s in specs] == [
        "data__flyai_flights",
        "data__flyai_hotels",
        "data__flyai_poi",
    ]
