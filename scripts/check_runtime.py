"""Fail startup before a missing SDK silently removes external research tools."""

import re
import shutil
import subprocess
import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version


def missing_dependencies() -> list[str]:
    missing = []
    for name in ("mcp", "httpx2", "httpx", "openai", "starlette", "uvicorn", "yaml", "dotenv"):
        try:
            module = import_module(name)
            if name == "mcp" and not hasattr(module, "Client"):
                missing.append("mcp>=2,<3")
        except ImportError:
            missing.append(name)
    return missing


def command_version(name: str) -> str | None:
    command = shutil.which(name)
    if not command:
        return None
    try:
        result = subprocess.run(
            [command, "--version"], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = result.stdout.strip()
    return output if result.returncode == 0 and re.fullmatch(r"v?\d+\.\d+\.\d+(?:[-+][\w.-]+)?", output) else None


def main() -> None:
    missing = missing_dependencies()
    print(f"Python: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    if not any(item.startswith("mcp") for item in missing):
        try:
            print(f"MCP SDK: {version('mcp')}")
        except PackageNotFoundError:
            print("MCP SDK: 可用（版本未知）")
    else:
        print("MCP SDK: 缺失或版本不兼容")
    commands = {name: command_version(name) for name in ("node", "npx")}
    for name, value in commands.items():
        print(f"{name}: {value or '缺失或无法执行'}")
    if missing:
        print("后端依赖缺失或版本不兼容：" + ", ".join(missing))
        print("请在当前 Python 环境执行：python -m pip install --require-hashes -r requirements.lock")
    if not all(commands.values()):
        print("请安装 Node.js（包含 npm 和 npx），重新打开终端后重试。")
    if missing or not all(commands.values()):
        raise SystemExit(1)
    print("后端运行依赖检查通过。")


if __name__ == "__main__":
    main()
