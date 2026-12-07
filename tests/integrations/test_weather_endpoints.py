"""Optional upstream endpoint configuration stays within the weather server."""

import pytest

from agent.integrations import mcp

ENDPOINTS = ("OPEN_METEO_API_URL", "OPEN_METEO_GEOCODING_API_URL")


def configs(tmp_path, monkeypatch, content=""):
    monkeypatch.setattr(mcp, "PROJECT_ROOT", tmp_path)
    for name in ENDPOINTS:
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "mcp.yaml"
    path.write_text(
        "servers:\n  - alias: open_meteo\n" + content + "  - alias: rail\n",
        encoding="utf-8",
    )
    return path


def test_unconfigured_weather_endpoints_use_upstream_defaults(tmp_path, monkeypatch):
    path = configs(tmp_path, monkeypatch)
    weather = mcp.load_server_configs(path)[0]
    assert not any(name in weather.env for name in ENDPOINTS)
    assert not any(name in mcp._stdio_env(weather) for name in ENDPOINTS)


@pytest.mark.parametrize("origin", ["process", "dotenv"])
def test_weather_endpoints_reach_only_the_weather_child(tmp_path, monkeypatch, origin):
    path = configs(tmp_path, monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:12450")
    values = dict(zip(ENDPOINTS, ["https://forecast.example.test", "https://places.example.test"]))
    if origin == "process":
        for name, value in values.items():
            monkeypatch.setenv(name, value)
    else:
        (tmp_path / ".env").write_text("\n".join(f"{name}={value}" for name, value in values.items()), encoding="utf-8")
    weather, rail = mcp.load_server_configs(path)
    assert all(weather.env.get(name) == value for name, value in values.items())
    child = mcp._stdio_env(weather)
    assert all(child.get(name) == value for name, value in values.items())
    assert not any(name in mcp._stdio_env(rail) for name in ENDPOINTS)
    assert child["NODE_USE_ENV_PROXY"] == "0"
    assert all(child[name] == "" for name in mcp._PROXY_ENV_NAMES)


def test_process_weather_endpoint_wins_and_empty_unsets_dotenv(tmp_path, monkeypatch):
    path = configs(tmp_path, monkeypatch)
    (tmp_path / ".env").write_text(
        "OPEN_METEO_API_URL=https://file.example.test\nOPEN_METEO_GEOCODING_API_URL=https://file-geo.example.test\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPEN_METEO_API_URL", "https://process.example.test")
    monkeypatch.setenv("OPEN_METEO_GEOCODING_API_URL", "")
    weather = mcp.load_server_configs(path)[0]
    assert weather.env.get("OPEN_METEO_API_URL") == "https://process.example.test"
    assert "OPEN_METEO_GEOCODING_API_URL" not in weather.env


def test_explicit_server_endpoint_retains_config_priority(tmp_path, monkeypatch):
    path = configs(tmp_path, monkeypatch, "    env:\n      OPEN_METEO_API_URL: https://configured.example.test\n")
    monkeypatch.setenv("OPEN_METEO_API_URL", "https://process.example.test")
    assert mcp.load_server_configs(path)[0].env["OPEN_METEO_API_URL"] == "https://configured.example.test"
