"""计划步骤、状态和任务计划的数据模型。"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

Capability = Literal[
    "", "geo", "route", "poi", "weather", "flight", "rail", "search", "validate"
]


class StepStatus(str, Enum):
    pending = "pending"
    running = "running"
    done = "done"
    failed = "failed"
    skipped = "skipped"
    deferred = "deferred"


class PlanStep(BaseModel):
    id: str
    goal: str
    capability: Capability = ""
    depends_on: list[str] = Field(default_factory=list)
    tool_hint: list[str] = Field(default_factory=list)
    status: StepStatus = StepStatus.pending
    attempts: int = Field(0, ge=0)
    result_ref: str | None = None
    notes: str = ""


class TaskPlan(BaseModel):
    goal: str
    constraints: dict[str, Any] = Field(default_factory=dict)
    missing_slots: list[str] = Field(default_factory=list)
    steps: list[PlanStep] = Field(default_factory=list)
    replan_count: int = Field(0, ge=0)
    server_handles: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_graph(self) -> "TaskPlan":
        ids = [step.id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("计划步骤 id 必须唯一")
        known = set(ids)
        for step in self.steps:
            unknown = set(step.depends_on) - known
            if unknown:
                raise ValueError(f"步骤 {step.id} 依赖未知步骤：{sorted(unknown)}")
            if step.id in step.depends_on:
                raise ValueError(f"步骤 {step.id} 不能依赖自身")

        visiting: set[str] = set()
        visited: set[str] = set()
        graph = {step.id: step.depends_on for step in self.steps}

        def visit(step_id: str) -> None:
            if step_id in visiting:
                raise ValueError("计划步骤存在循环依赖")
            if step_id in visited:
                return
            visiting.add(step_id)
            for dependency in graph[step_id]:
                visit(dependency)
            visiting.remove(step_id)
            visited.add(step_id)

        for step_id in ids:
            visit(step_id)
        return self

    def ready_steps(self) -> list[PlanStep]:
        done = {
            step.id
            for step in self.steps
            if step.status in {StepStatus.done, StepStatus.deferred}
        }
        return [
            step
            for step in self.steps
            if step.status == StepStatus.pending and set(step.depends_on) <= done
        ]

    def uncovered(self) -> list[PlanStep]:
        return [
            step
            for step in self.steps
            if step.status
            in (StepStatus.pending, StepStatus.running, StepStatus.failed)
        ]

    def mark(self, step_id: str, status: StepStatus, note: str = "") -> None:
        for step in self.steps:
            if step.id != step_id:
                continue
            step.status = status
            if note:
                step.notes = note
            return

    def defer_missing_dates(self) -> list[PlanStep]:
        deferred = []
        for step in self.steps:
            missing_date = (
                step.capability == "rail" and not self.constraints.get("start_date")
            ) or (
                step.capability == "weather"
                and not (
                    self.constraints.get("start_date")
                    or self.constraints.get("weather_sample_date")
                )
            )
            if missing_date and step.status == StepStatus.pending:
                step.status = StepStatus.deferred
                subject = (
                    "铁路班次、时刻、票价与余票"
                    if step.capability == "rail"
                    else "目标日期逐日天气"
                )
                step.notes = f"{step.id}：日期未定，{subject}尚未核验，补充日期后查询。"
                deferred.append(step)
        return deferred


@dataclass(slots=True)
class PlanGeneration:
    plan: TaskPlan
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0
    fallback_reason: str | None = None
    strategy: str = "model"
