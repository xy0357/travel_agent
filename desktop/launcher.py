"""Windows desktop entry point wrapping the local Starlette API and built SPA."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import logging
import multiprocessing
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from pathlib import Path

log = logging.getLogger(__name__)

_SINGLE_INSTANCE_MUTEX = "Local\\TravelAgentDesktopInstance"
_ERROR_ALREADY_EXISTS = 183
_DEFAULT_DESKTOP_PORT = 18472
_WINDOWS_USER_HOME_RE = re.compile(r"[A-Za-z]:[/\\]Users[/\\][^\\/\s:;,\"')]+", re.IGNORECASE)


def _safe_app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def _sanitize_log_text(
    text: str,
    *,
    data_root_dir: Path | None = None,
    app_root_dir: Path | None = None,
) -> str:
    """Strip local filesystem roots and Windows user profile directories from desktop logs."""
    result = text
    replacements: list[tuple[str, str]] = []
    for label, path_obj in (("<DATA_ROOT>", data_root_dir), ("<APP_ROOT>", app_root_dir)):
        if path_obj is None:
            continue
        candidates = [str(path_obj)]
        try:
            candidates.append(str(path_obj.resolve()))
        except OSError:
            pass
        for raw in sorted(set(candidates), key=len, reverse=True):
            if raw:
                replacements.append((raw, label))
    try:
        home_raw = str(Path.home())
        if home_raw:
            replacements.append((home_raw, "<USER_HOME>"))
    except (OSError, RuntimeError):
        pass
    for raw, token in sorted(replacements, key=lambda item: len(item[0]), reverse=True):
        result = re.sub(re.escape(raw), token, result, flags=re.IGNORECASE if sys.platform == "win32" else 0)
    return _WINDOWS_USER_HOME_RE.sub("<USER_HOME>", result)


class _SanitizingFormatter(logging.Formatter):
    def __init__(
        self,
        fmt: str,
        *,
        data_root_dir: Path | None = None,
        app_root_dir: Path | None = None,
    ) -> None:
        super().__init__(fmt)
        self._data_root_dir = data_root_dir
        self._app_root_dir = app_root_dir

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        return _sanitize_log_text(
            rendered,
            data_root_dir=self._data_root_dir,
            app_root_dir=self._app_root_dir,
        )


def _bind_port(preferred: int = 0) -> tuple[socket.socket, int]:
    """Bind a local TCP socket once so uvicorn reuses the exact listening fd."""
    if isinstance(preferred, bool) or not (0 <= preferred <= 65535):
        raise ValueError(f"port must be between 0 and 65535 (got {preferred!r})")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", preferred))
        sock.listen(128)
        sock.set_inheritable(False)
        return sock, int(sock.getsockname()[1])
    except Exception:
        sock.close()
        raise


def _configure_desktop_env(*, portable: bool) -> None:
    os.environ["AGENT_AUTH_MODE"] = "private"
    os.environ["AGENT_RUN_DB_PATH"] = ""
    os.environ["TRAVEL_AGENT_DESKTOP"] = "1"
    if portable and not os.environ.get("TRAVEL_AGENT_DATA_ROOT"):
        if getattr(sys, "frozen", False):
            portable_dir = Path(sys.executable).resolve().parent
        else:
            portable_dir = Path(__file__).resolve().parents[1]
        os.environ["TRAVEL_AGENT_DATA_ROOT"] = str(portable_dir)


def _prepend_bundled_node() -> None:
    from agent.paths import resource_root

    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend([exe_dir / "runtime" / "node", exe_dir / "_internal" / "runtime" / "node"])
    candidates.append(resource_root() / "runtime" / "node")
    current_path = os.environ.get("PATH", "")
    parts = [p for p in current_path.split(os.pathsep) if p]
    for candidate in reversed(candidates):
        if (candidate / "node.exe").is_file() or (candidate / "node").is_file():
            text = str(candidate)
            if text not in parts:
                parts.insert(0, text)
    os.environ["PATH"] = os.pathsep.join(parts)


def _setup_logging(log_file: Path, *, data_root_dir: Path | None = None) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    formatter = _SanitizingFormatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        data_root_dir=data_root_dir,
        app_root_dir=_safe_app_root(),
    )
    handlers: list[logging.Handler] = [logging.FileHandler(log_file, encoding="utf-8")]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    for handler in handlers:
        handler.setFormatter(formatter)
    logging.basicConfig(
        level=logging.INFO,
        handlers=handlers,
        force=True,
    )


def _running_url_file(data_root_dir: Path) -> Path:
    return data_root_dir / "data" / "desktop_url.txt"


def _starting_marker_file(data_root_dir: Path) -> Path:
    return data_root_dir / "data" / "desktop_starting"


def _handoff_running_instance(data_root_dir: Path, *, timeout_s: float | None = None) -> bool:
    url_file = _running_url_file(data_root_dir)
    starting_file = _starting_marker_file(data_root_dir)
    if timeout_s is None:
        timeout_s = 15.0 if starting_file.is_file() else 0.3
    deadline = time.monotonic() + max(0.0, timeout_s)
    import httpx

    while True:
        try:
            if url_file.is_file():
                existing_url = url_file.read_text(encoding="utf-8").strip()
                match = re.fullmatch(r"http://127\.0\.0\.1:(\d{1,5})", existing_url)
                if match and (1 <= int(match.group(1)) <= 65535):
                    resp = httpx.get(f"{existing_url}/api/health", timeout=1.0, trust_env=False)
                    if resp.status_code == 200:
                        browser_bin = _find_app_browser()
                        if browser_bin:
                            subprocess.Popen(_app_browser_args(browser_bin, existing_url, data_root_dir))
                        else:
                            webbrowser.open(existing_url)
                        return True
        except Exception as exc:  # noqa: BLE001
            log.debug("Desktop handoff probe failed: %s", exc)
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.15)


def _start_browser_tray(
    base_url: str,
    stop_event: threading.Event,
    server: object | None,
) -> object:
    """Best-effort Windows tray icon for browser fallback mode (Open / Exit)."""
    if sys.platform != "win32":
        return lambda: None
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    except Exception:  # noqa: BLE001
        return lambda: None

    WM_USER = 0x0400
    WM_TRAYICON = WM_USER + 20
    WM_COMMAND = 0x0111
    WM_DESTROY = 0x0002
    WM_RBUTTONUP = 0x0205
    WM_LBUTTONDBLCLK = 0x0203
    NIM_ADD = 0x00000000
    NIM_DELETE = 0x00000002
    NIF_MESSAGE = 0x00000001
    NIF_ICON = 0x00000002
    NIF_TIP = 0x00000004
    TPM_RIGHTBUTTON = 0x0002
    TPM_RETURNCMD = 0x0100
    MF_STRING = 0x00000000
    IDI_APPLICATION = 32512
    CMD_OPEN = 1001
    CMD_EXIT = 1002

    WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

    class WNDCLASSW(ctypes.Structure):
        _fields_ = [
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
        ]

    class NOTIFYICONDATAW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("hWnd", wintypes.HWND),
            ("uID", wintypes.UINT),
            ("uFlags", wintypes.UINT),
            ("uCallbackMessage", wintypes.UINT),
            ("hIcon", wintypes.HICON),
            ("szTip", wintypes.WCHAR * 128),
            ("dwState", wintypes.DWORD),
            ("dwStateMask", wintypes.DWORD),
            ("szInfo", wintypes.WCHAR * 256),
            ("uVersion", wintypes.UINT),
            ("szInfoTitle", wintypes.WCHAR * 64),
            ("dwInfoFlags", wintypes.DWORD),
        ]

    hwnd_holder: list[int | None] = [None]
    ready_event = threading.Event()

    def _run_tray() -> None:
        try:
            hinstance = kernel32.GetModuleHandleW(None)
            class_name = f"TravelAgentTray_{os.getpid()}_{threading.get_ident()}"

            def _wnd_proc(hwnd: int, msg: int, wparam: int, lparam: int) -> int:
                if msg == WM_TRAYICON:
                    if lparam == WM_LBUTTONDBLCLK:
                        webbrowser.open(base_url)
                    elif lparam == WM_RBUTTONUP:
                        menu = user32.CreatePopupMenu()
                        if menu:
                            user32.AppendMenuW(menu, MF_STRING, CMD_OPEN, "打开旅程")
                            user32.AppendMenuW(menu, MF_STRING, CMD_EXIT, "退出服务")
                            pt = wintypes.POINT()
                            user32.GetCursorPos(ctypes.byref(pt))
                            user32.SetForegroundWindow(hwnd)
                            cmd = user32.TrackPopupMenu(
                                menu,
                                TPM_RIGHTBUTTON | TPM_RETURNCMD,
                                pt.x,
                                pt.y,
                                0,
                                hwnd,
                                None,
                            )
                            user32.DestroyMenu(menu)
                            if cmd == CMD_OPEN:
                                webbrowser.open(base_url)
                            elif cmd == CMD_EXIT:
                                stop_event.set()
                                if server is not None:
                                    server.should_exit = True
                                user32.PostMessageW(hwnd, WM_DESTROY, 0, 0)
                    return 0
                if msg == WM_COMMAND and (wparam & 0xFFFF) == CMD_EXIT:
                    stop_event.set()
                    if server is not None:
                        server.should_exit = True
                    user32.PostMessageW(hwnd, WM_DESTROY, 0, 0)
                    return 0
                if msg == WM_DESTROY:
                    user32.PostQuitMessage(0)
                    return 0
                return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

            wnd_proc_cb = WNDPROC(_wnd_proc)
            wc = WNDCLASSW()
            wc.lpfnWndProc = wnd_proc_cb
            wc.hInstance = hinstance
            wc.lpszClassName = class_name
            user32.RegisterClassW(ctypes.byref(wc))
            hwnd = user32.CreateWindowExW(0, class_name, "TravelAgentTray", 0, 0, 0, 0, 0, None, None, hinstance, None)
            if not hwnd:
                ready_event.set()
                return
            hwnd_holder[0] = int(hwnd)
            nid = NOTIFYICONDATAW()
            nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
            nid.hWnd = hwnd
            nid.uID = 1
            nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP
            nid.uCallbackMessage = WM_TRAYICON
            nid.hIcon = user32.LoadIconW(None, IDI_APPLICATION)
            nid.szTip = "旅程 · Travel Agent"
            shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(nid))
            ready_event.set()
            msg = wintypes.MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
            shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid))
        except Exception:  # noqa: BLE001
            ready_event.set()

    thread = threading.Thread(target=_run_tray, name="travel-agent-tray", daemon=True)
    thread.start()
    ready_event.wait(timeout=1.0)

    def _cleanup() -> None:
        hwnd = hwnd_holder[0]
        if hwnd:
            with contextlib.suppress(Exception):
                user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
        thread.join(timeout=1.0)

    return _cleanup


def _desktop_mutex_name(data_root_dir: Path) -> str:
    digest = hashlib.sha256(str(Path(data_root_dir).resolve()).casefold().encode("utf-8")).hexdigest()[:16]
    return f"{_SINGLE_INSTANCE_MUTEX}-{digest}"


def _acquire_single_instance_mutex(name: str = _SINGLE_INSTANCE_MUTEX) -> tuple[bool, int | None]:
    """Acquire a named Windows mutex; returns (acquired, handle)."""
    if sys.platform != "win32":
        return True, None
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.CreateMutexW(None, False, name)
    if not handle:
        return True, None
    if ctypes.get_last_error() == _ERROR_ALREADY_EXISTS:
        kernel32.CloseHandle(handle)
        return False, None
    return True, int(handle)


def _release_single_instance_mutex(handle: int | None) -> None:
    if sys.platform != "win32" or not handle:
        return
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle(wintypes.HANDLE(handle))


def _wait_for_health(
    base_url: str,
    *,
    timeout_s: float = 20.0,
    server_thread: threading.Thread | None = None,
) -> bool:
    import httpx

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server_thread is not None and not server_thread.is_alive():
            return False
        try:
            resp = httpx.get(f"{base_url}/api/health", timeout=1.5, trust_env=False)
            if resp.status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        if server_thread is not None and not server_thread.is_alive():
            return False
        time.sleep(0.15)
    return False


def _find_app_browser() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge"),
        shutil.which("chrome"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def _create_ephemeral_browser_profile() -> Path:
    return Path(tempfile.mkdtemp(prefix="travel-agent-browser-shell-"))


def _app_browser_args(
    browser_bin: str,
    base_url: str,
    data_root_dir: Path | None = None,
    *,
    profile_dir: Path | None = None,
) -> list[str]:
    del data_root_dir  # Never persist browser fallback profiles inside the portable data/ directory.
    target_profile = profile_dir if profile_dir is not None else _create_ephemeral_browser_profile()
    target_profile.mkdir(parents=True, exist_ok=True)
    exe_name = Path(browser_bin).name.lower()
    privacy_flag = "--inprivate" if "edge" in exe_name else "--incognito"
    return [
        browser_bin,
        f"--app={base_url}",
        f"--user-data-dir={target_profile}",
        privacy_flag,
        "--bwsi",
        "--disable-sync",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-background-networking",
        "--disable-features=msImplicitSignIn,msSignInOnFirstRun,msEdgeAccountConsistency",
    ]


def _run_startup_check(base_url: str) -> int:
    import httpx

    for route in ("/api/health", "/api/settings", "/api/models", "/"):
        resp = httpx.get(f"{base_url}{route}", timeout=5.0, trust_env=False)
        if resp.status_code != 200:
            msg = f"STARTUP CHECK FAILED: {route} -> HTTP {resp.status_code}"
            log.error(msg)
            if sys.stderr is not None:
                print(msg, file=sys.stderr)
            return 1
    msg = f"Desktop startup check PASSED: {base_url}"
    log.info(msg)
    if sys.stdout is not None:
        print(msg)
    return 0


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="Launch Travel Agent Desktop")
    parser.add_argument("--port", type=int, default=None, help="Local TCP port (default: 18472 with free-port fallback)")
    parser.add_argument("--portable", action="store_true", help="Store data alongside executable")
    parser.add_argument("--browser", action="store_true", help="Open in external browser app mode")
    parser.add_argument(
        "--check-startup",
        action="store_true",
        help="Verify embedded server + SPA + settings endpoints and exit cleanly",
    )
    args = parser.parse_args(argv)

    _configure_desktop_env(portable=args.portable)

    from agent.paths import data_root

    writable = data_root()
    if not os.environ.get("TRAVEL_AGENT_DATA_ROOT", "").strip():
        os.environ["TRAVEL_AGENT_DATA_ROOT"] = str(writable)
    for folder in ("data", "runs", "artifacts"):
        (writable / folder).mkdir(parents=True, exist_ok=True)
    _setup_logging(writable / "data" / "desktop.log", data_root_dir=writable)

    mutex_handle: int | None = None
    url_file_written: Path | None = None
    starting_marker_written: Path | None = None
    tray_cleanup: object = lambda: None
    if args.port is not None and not (0 <= args.port <= 65535):
        msg = f"Invalid --port {args.port}: port must be between 0 and 65535."
        log.error(msg)
        if sys.stderr is not None:
            print(msg, file=sys.stderr)
        return 1
    if not args.check_startup:
        acquired, mutex_handle = _acquire_single_instance_mutex(_desktop_mutex_name(writable))
        if not acquired:
            log.info("TravelAgent desktop is already running; handing off to existing instance.")
            _handoff_running_instance(writable)
            return 0
        starting_marker_written = _starting_marker_file(writable)
        try:
            starting_marker_written.write_text(str(os.getpid()), encoding="utf-8")
        except OSError:
            starting_marker_written = None

    _prepend_bundled_node()

    import uvicorn

    from agent.web.app import create_app

    sock: socket.socket | None = None
    server: uvicorn.Server | None = None
    server_thread: threading.Thread | None = None
    stop_event = threading.Event()
    browser_proc: list[subprocess.Popen[bytes] | None] = [None]
    ephemeral_profile_dir: list[Path | None] = [None]
    active_webview: list[object | None] = [None]
    previous_handlers: dict[int, object] = {}

    if threading.current_thread() is threading.main_thread():
        def _handle_signal(_signum: int, _frame: object) -> None:
            stop_event.set()
            if server is not None:
                server.should_exit = True
            proc = browser_proc[0]
            if proc is not None and proc.poll() is None:
                proc.terminate()
            wv = active_webview[0]
            if wv is not None:
                for win in list(getattr(wv, "windows", ())):
                    with contextlib.suppress(Exception):
                        win.destroy()

        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)

    try:
        if args.port is not None:
            requested_port = args.port
            fallback_to_ephemeral = False
        elif args.check_startup:
            requested_port = 0
            fallback_to_ephemeral = False
        else:
            requested_port = _DEFAULT_DESKTOP_PORT
            fallback_to_ephemeral = True
        try:
            sock, port = _bind_port(requested_port)
        except (OSError, OverflowError, ValueError) as exc:
            if fallback_to_ephemeral:
                try:
                    sock, port = _bind_port(0)
                except (OSError, OverflowError, ValueError) as fallback_exc:
                    log.error("Desktop backend failed to bind 127.0.0.1:0 (%s)", fallback_exc)
                    return 1
            else:
                log.error("Desktop backend failed to bind 127.0.0.1:%s (%s)", requested_port, exc)
                return 1
        base_url = f"http://127.0.0.1:{port}"
        app = create_app(trace_dir=writable / "runs", auth_mode="private")
        # log_config=None avoids Uvicorn DefaultFormatter crashing when console=False sets stderr=None.
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None, access_log=False)
        server = uvicorn.Server(config)

        server_thread = threading.Thread(
            target=server.run,
            kwargs={"sockets": [sock]},
            name="travel-agent-uvicorn",
            daemon=True,
        )
        server_thread.start()

        if not _wait_for_health(base_url, timeout_s=20.0, server_thread=server_thread):
            log.error("Desktop backend failed to pass health check at %s", base_url)
            return 1

        if args.check_startup:
            return _run_startup_check(base_url)

        url_file_written = _running_url_file(writable)
        try:
            url_file_written.write_text(base_url, encoding="utf-8")
        except OSError:
            url_file_written = None
        if starting_marker_written is not None:
            with contextlib.suppress(OSError):
                starting_marker_written.unlink(missing_ok=True)
            starting_marker_written = None

        if not args.browser:
            try:
                import webview

                webview.create_window(
                    "旅程 · Travel Agent",
                    base_url,
                    width=1360,
                    height=860,
                    min_size=(960, 640),
                )
                active_webview[0] = webview
                try:
                    webview.start(gui="edgechromium", private_mode=True)
                finally:
                    active_webview[0] = None
                return 0
            except Exception as exc:  # noqa: BLE001
                log.info("pywebview unavailable (%s); falling back to browser app window", exc)

        browser_bin = _find_app_browser()
        if browser_bin:
            profile_dir = _create_ephemeral_browser_profile()
            ephemeral_profile_dir[0] = profile_dir
            launched_at = time.monotonic()
            proc = subprocess.Popen(_app_browser_args(browser_bin, base_url, writable, profile_dir=profile_dir))
            browser_proc[0] = proc
            while proc.poll() is None and not stop_event.is_set():
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            # Edge/Chrome returns immediately with code 0 when handing off to an existing browser process.
            if proc.returncode == 0 and (time.monotonic() - launched_at) < 2.5 and not stop_event.is_set():
                log.info("Browser launcher handed off URL %s to an existing window; keeping server running.", base_url)
                tray_cleanup = _start_browser_tray(base_url, stop_event, server)
                try:
                    while server_thread.is_alive() and not stop_event.is_set():
                        time.sleep(0.5)
                except KeyboardInterrupt:
                    pass
            return 0

        tray_cleanup = _start_browser_tray(base_url, stop_event, server)
        webbrowser.open(base_url)
        try:
            while server_thread.is_alive() and not stop_event.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        return 0
    finally:
        if callable(tray_cleanup):
            with contextlib.suppress(Exception):
                tray_cleanup()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        if starting_marker_written is not None:
            with contextlib.suppress(OSError):
                starting_marker_written.unlink(missing_ok=True)
        wv = active_webview[0]
        if wv is not None:
            for win in list(getattr(wv, "windows", ())):
                with contextlib.suppress(Exception):
                    win.destroy()
        proc = browser_proc[0]
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            except OSError:
                pass
        if ephemeral_profile_dir[0] is not None:
            shutil.rmtree(ephemeral_profile_dir[0], ignore_errors=True)
        if server is not None:
            server.should_exit = True
        if server_thread is not None:
            server_thread.join(timeout=5.0)
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if url_file_written is not None:
            try:
                if url_file_written.is_file() and url_file_written.read_text(encoding="utf-8").strip() == base_url:
                    url_file_written.unlink(missing_ok=True)
            except OSError:
                pass
        _release_single_instance_mutex(mutex_handle)


if __name__ == "__main__":
    raise SystemExit(main())
