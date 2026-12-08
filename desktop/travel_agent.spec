# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for Windows TravelAgent desktop bundle (--onedir)."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files

ROOT = Path(SPECPATH).resolve().parent

webview_datas, webview_binaries, webview_hiddenimports = collect_all("webview")
pythonnet_datas, pythonnet_binaries, pythonnet_hiddenimports = collect_all("pythonnet")
clr_loader_datas, clr_loader_binaries, clr_loader_hiddenimports = collect_all("clr_loader")

datas = [
    (str(ROOT / "config"), "config"),
    (str(ROOT / "migrations"), "migrations"),
    (str(ROOT / "web" / "dist"), "web/dist"),
    (str(ROOT / "web" / "src" / "data" / "china-regions.json"), "web/src/data"),
    (str(ROOT / "scripts" / "rednote"), "scripts/rednote"),
    (str(ROOT / "scripts" / "start_rednote_browser.ps1"), "scripts"),
    *[
        (str(ROOT / ".mcp" / mcp_name / file_name), f".mcp/{mcp_name}")
        for mcp_name in ("rail", "osm", "flyai")
        for file_name in ("package.json", "package-lock.json")
        if (ROOT / ".mcp" / mcp_name / file_name).is_file()
    ],
    *webview_datas,
    *pythonnet_datas,
    *clr_loader_datas,
    *collect_data_files("tzdata"),
    *collect_data_files("certifi"),
]

hiddenimports = [
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "anyio._backends._asyncio",
    "starlette",
    "pydantic",
    "pydantic_settings",
    "yaml",
    "httpx",
    "httpx2",
    "httpcore2",
    "truststore",
    "openai",
    "mcp",
    "dotenv",
    "agent.tools_local.compute",
    "agent.tools_local.control",
    "agent.tools_local.planning",
    "webview",
    "clr",
    "pythonnet",
    "clr_loader",
    *webview_hiddenimports,
    *pythonnet_hiddenimports,
    *clr_loader_hiddenimports,
]

a = Analysis(
    [str(ROOT / "desktop" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=[*webview_binaries, *pythonnet_binaries, *clr_loader_binaries],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",
        "pytest_asyncio",
        "pygments",
        "respx",
        "ruff",
        "PyInstaller",
        "tkinter",
        "_tkinter",
        "idlelib",
        "pydoc_data",
        "ensurepip",
        "venv",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="TravelAgent",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="TravelAgent",
)
