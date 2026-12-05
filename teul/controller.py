"""@controller — 추적, 규격 검사, lowering, 제약 삽입, 지연 예산 측정."""

from __future__ import annotations

import functools
import statistics
import time
from typing import Any, Callable, Sequence

import torch
import torch.fx as fx

from .check import SPEC_KEY, propagate_and_lower, resolve_annotations
from .safety import insert_joint_limit_clamp, insert_rate_clamp
from .types import TeulTypeError


class LatencyBudgetError(RuntimeError):
    """측정된 지연이 예산을 넘었다."""


class TeulController:
    def __init__(self, fn, gm: fx.GraphModule, rate: float, budget_ms: float | None):
        self.fn = fn
        self.graph_module = gm
        self.rate = rate
        self.budget_ms = budget_ms
        self.dt = 1.0 / rate if rate else None
        functools.update_wrapper(self, fn)

    def __call__(self, *args, **kwargs):
        return self.graph_module(*args, **kwargs)

    # --- 지연 예산 ---------------------------------------------------------
    def measure(self, example_inputs: Sequence[torch.Tensor], iters: int = 200) -> dict:
        gm = self.graph_module
        with torch.inference_mode():
            for _ in range(max(10, iters // 10)):  # warm-up
                gm(*example_inputs)
            samples = []
            for _ in range(iters):
                t0 = time.perf_counter()
                gm(*example_inputs)
                samples.append((time.perf_counter() - t0) * 1e3)
        samples.sort()
        stats = {
            "mean_ms": statistics.fmean(samples),
            "p50_ms": samples[len(samples) // 2],
            "p99_ms": samples[min(len(samples) - 1, int(len(samples) * 0.99))],
            "max_ms": samples[-1],
        }
        if self.budget_ms is not None and stats["p99_ms"] > self.budget_ms:
            raise LatencyBudgetError(
                f"지연 예산 초과: p99 {stats['p99_ms']:.2f}ms > 예산 {self.budget_ms:.2f}ms "
                f"(@{self.rate}Hz). 측정은 이 머신 기준이며 실기체 보증이 아닙니다."
            )
        return stats

    def specs(self) -> dict[str, str]:
        return {
            n.name: s.describe()
            for n in self.graph_module.graph.nodes
            if (s := n.meta.get(SPEC_KEY)) is not None
        }


def controller(
    *,
    rate: float,
    latency_budget_ms: float | None = None,
    limits: Any = None,
    max_joint_vel: float | None = None,
    max_delta: float | None = None,
    prev_arg: str = "prev_q",
) -> Callable[[Callable], TeulController]:
    """제어기 경계를 선언한다.

    max_joint_vel 은 rad/s 로 주고, 스텝당 한계는 rate 로 나눠 자동 계산한다.
    (max_delta 를 직접 주면 rate 를 바꿀 때 안전 범위가 조용히 달라진다.)
    """
    if max_joint_vel is not None and max_delta is not None:
        raise ValueError("max_joint_vel 과 max_delta 중 하나만 주세요")
    if rate <= 0:
        raise ValueError("rate 는 양수여야 합니다")

    def deco(fn):
        in_specs, out_spec = resolve_annotations(fn)
        tracer = fx.Tracer()
        try:
            graph = tracer.trace(fn)
        except NameError as e:
            if "submodule" in str(e):
                raise TeulTypeError(
                    f"{fn.__name__}: 제어기 안에서 nn.Module 을 직접 호출했습니다. "
                    f"학습된 부분은 @op(out=...) 로 감싸 경계 규격을 선언해야 "
                    f"추적할 수 있습니다."
                ) from None
            raise
        gm = fx.GraphModule(tracer.root, graph, class_name=f"Teul_{fn.__name__}")

        propagate_and_lower(gm, in_specs, out_spec)

        step_delta = max_delta
        if max_joint_vel is not None:
            step_delta = max_joint_vel / rate
        if step_delta is not None:
            insert_rate_clamp(gm, step_delta, prev_arg=prev_arg)
        if limits is not None:
            insert_joint_limit_clamp(gm, limits)  # 물리 한계가 항상 마지막

        ctrl = TeulController(fn, gm, rate, latency_budget_ms)
        ctrl.step_delta = step_delta
        return ctrl

    return deco
