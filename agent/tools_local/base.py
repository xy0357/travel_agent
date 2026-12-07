"""本地工具的声明式注册。

本模块只负责描述和注册工具，不访问网络、不修改 messages，也不依赖编排器。
"""

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from agent.errors import ToolNameConflictError

NativeToolFn = Callable[..., Awaitable[Any]]


@dataclass(frozen=True, slots=True)
class NativeToolSpec:
    """本地工具的执行函数及其模型可见元数据。"""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: NativeToolFn
    category: str
    side_effect: str = "none"
    idempotent: bool = True
    costly: bool = False
    timeout_s: float = 2.0
    max_result_chars: int = 8_000


NATIVE_REGISTRY: dict[str, NativeToolSpec] = {}


def native_tool(
    name: str,
    description: str,
    parameters: dict[str, Any],
    *,
    category: str,
    side_effect: str = "none",
    idempotent: bool = True,
    costly: bool = False,
    timeout_s: float = 2.0,
    max_result_chars: int = 8_000,
) -> Callable[[NativeToolFn], NativeToolFn]:
    """用装饰器注册一个本地异步工具。"""

    if not name.strip():
        raise ValueError("本地工具名不能为空")
    if not category.strip():
        raise ValueError("本地工具 category 不能为空")

    def decorate(fn: NativeToolFn) -> NativeToolFn:
        if not inspect.iscoroutinefunction(fn):
            raise TypeError(f"本地工具必须是 async 函数：{name}")
        if name in NATIVE_REGISTRY:
            raise ToolNameConflictError(f"本地工具重名：{name}")
        NATIVE_REGISTRY[name] = NativeToolSpec(
            name=name,
            description=description,
            parameters=parameters,
            fn=fn,
            category=category,
            side_effect=side_effect,
            idempotent=idempotent,
            costly=costly,
            timeout_s=timeout_s,
            max_result_chars=max_result_chars,
        )
        return fn

    return decorate


def bind_declared_deps(fn: Callable[..., Any], deps: dict[str, Any]) -> dict[str, Any]:
    """只注入函数签名声明的 keyword-only 依赖。"""

    signature = inspect.signature(fn)
    keyword_only_names = {
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
    }
    return {name: value for name, value in deps.items() if name in keyword_only_names}
