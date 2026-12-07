"""Private/desktop runtime configuration HTTP endpoints for models and external tools."""

from __future__ import annotations

from starlette.requests import Request
from starlette.responses import JSONResponse

from agent.llm.router import get_router
from agent.user_settings import (
    SettingsConflict,
    public_settings_view,
    test_llm_connection,
    update_user_settings,
)
from agent.web.runs import APIError


def _require_private_mode(request: Request) -> None:
    if getattr(request.app.state, "auth_mode", "private") != "private":
        raise APIError(403, "SETTINGS_FORBIDDEN", "仅本地私网或桌面模式支持在线修改运行配置。")


async def get_settings_route(request: Request) -> JSONResponse:
    from agent.web.app import _route_error

    try:
        _require_private_mode(request)
        return JSONResponse(public_settings_view(), headers={"Cache-Control": "no-store"})
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def put_settings_route(request: Request) -> JSONResponse:
    from agent.web.app import _json_body, _manager, _route_error

    try:
        _require_private_mode(request)
        body = await _json_body(request)
        try:
            updated = update_user_settings(body)
        except SettingsConflict as error:
            raise APIError(409, "SETTINGS_CONFLICT", str(error)) from None
        except (ValueError, TypeError) as error:
            raise APIError(400, "INVALID_SETTINGS", str(error)) from None
        tools_ready = await _manager(request).reset_registry()
        router = get_router()
        return JSONResponse(
            {
                "settings": updated,
                "tools_activation": "ready" if tools_ready else "deferred",
                "default_profile": router.default_profile,
                "models": router.list_profiles(),
            },
            headers={"Cache-Control": "no-store"},
        )
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def test_llm_route(request: Request) -> JSONResponse:
    from agent.web.app import _json_body, _route_error

    try:
        _require_private_mode(request)
        body = await _json_body(request)
        try:
            result = await test_llm_connection(body)
        except (ValueError, TypeError) as error:
            raise APIError(400, "INVALID_SETTINGS", str(error)) from None
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)
