"""Task-local deadlines and safe attempt metadata for the existing local trace."""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_deadline: ContextVar[float | None] = ContextVar("llm_deadline", default=None)
_observer: ContextVar[Callable[..., None] | None] = ContextVar(
    "llm_attempt_observer", default=None
)
_summary_request: ContextVar[bool] = ContextVar("memory_summary_request", default=False)
_token_budget: ContextVar[int | None] = ContextVar("llm_token_budget", default=None)
_request_start: ContextVar[Callable[[], None] | None] = ContextVar("llm_request_start", default=None)


class RecoveryLimitReached(RuntimeError):
    """No more corrective model requests may start in this run."""


def before_model_request() -> None:
    callback = _request_start.get()
    if callback is not None:
        callback()


@contextmanager
def model_request_limit(callback: Callable[[], None]) -> Iterator[None]:
    token = _request_start.set(callback)
    try:
        yield
    finally:
        _request_start.reset(token)


def is_summary_request() -> bool:
    return _summary_request.get()


@contextmanager
def summary_request() -> Iterator[None]:
    token = _summary_request.set(True)
    try:
        yield
    finally:
        _summary_request.reset(token)


def remaining_seconds() -> float | None:
    deadline = _deadline.get()
    return max(0.0, deadline - time.monotonic()) if deadline is not None else None


def remaining_token_budget() -> int | None:
    return _token_budget.get()


def record_attempt(**metadata) -> None:
    observer = _observer.get()
    if observer is not None:
        observer(**metadata)


@contextmanager
def request_runtime(
    deadline: float, observer: Callable[..., None] | None = None, *, token_budget: int | None = None,
) -> Iterator[None]:
    deadline_token = _deadline.set(deadline)
    observer_token = _observer.set(observer)
    budget_token = _token_budget.set(token_budget)
    try:
        yield
    finally:
        _deadline.reset(deadline_token)
        _observer.reset(observer_token)
        _token_budget.reset(budget_token)
