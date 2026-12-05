"""안전 제약을 그래프 안에 심는 패스. 런타임 감시가 아니다."""

from __future__ import annotations

import torch
import torch.fx as fx

from .types import TeulTypeError


def _find(graph: fx.Graph, target: str) -> fx.Node | None:
    """placeholder 를 name 이 아니라 target(원래 인자 이름)으로 찾는다.
    fx 는 name 을 재명명할 수 있으므로 name 매칭은 깨진다."""
    for n in graph.nodes:
        if n.op == "placeholder" and n.target == target:
            return n
    return None


def _output(graph: fx.Graph) -> fx.Node:
    for n in reversed(graph.nodes):
        if n.op == "output":
            return n
    raise TeulTypeError("output 노드가 없습니다")  # pragma: no cover


def insert_rate_clamp(
    gm: fx.GraphModule,
    max_delta: float,
    prev_arg: str = "prev_q",
) -> fx.GraphModule:
    """출력이 이전 스텝 명령에서 max_delta 이상 급변하지 못하게 한다.

    clamp(q_out, prev_q - max_delta, prev_q + max_delta)
    """
    graph = gm.graph
    prev = _find(graph, prev_arg)
    if prev is None:
        raise TeulTypeError(
            f"변화율 제약을 넣을 수 없습니다: 제어기 입력에 {prev_arg!r}가 없습니다. "
            f"이전 스텝 명령을 인자로 받아야 합니다(내보낸 그래프는 상태를 못 가집니다)."
        )
    out = _output(graph)
    raw = out.args[0]
    with graph.inserting_before(out):
        low = graph.call_function(torch.sub, (prev, max_delta))
        high = graph.call_function(torch.add, (prev, max_delta))
        clamped = graph.call_function(torch.clamp, (raw,), {"min": low, "max": high})
    clamped.meta.update(raw.meta if isinstance(raw, fx.Node) else {})
    out.args = (clamped,)
    graph.lint()
    gm.recompile()
    return gm


def insert_joint_limit_clamp(
    gm: fx.GraphModule,
    limits: tuple[list[float], list[float]] | list[tuple[float, float]],
) -> fx.GraphModule:
    """관절 물리 한계로 출력을 자른다. 항상 마지막에 적용한다."""
    if isinstance(limits, tuple) and len(limits) == 2 and isinstance(limits[0], (list, tuple)):
        lo_v, hi_v = list(limits[0]), list(limits[1])
    else:
        lo_v = [p[0] for p in limits]  # type: ignore[index]
        hi_v = [p[1] for p in limits]  # type: ignore[index]
    if len(lo_v) != len(hi_v):
        raise TeulTypeError("관절 한계 하한/상한 길이가 다릅니다")
    if any(l > h for l, h in zip(lo_v, hi_v)):
        raise TeulTypeError("관절 한계에 하한 > 상한인 항목이 있습니다")

    graph = gm.graph
    gm.register_buffer("_teul_lo", torch.tensor(lo_v, dtype=torch.float32))
    gm.register_buffer("_teul_hi", torch.tensor(hi_v, dtype=torch.float32))
    out = _output(graph)
    raw = out.args[0]
    with graph.inserting_before(out):
        lo = graph.get_attr("_teul_lo")
        hi = graph.get_attr("_teul_hi")
        clamped = graph.call_function(torch.clamp, (raw,), {"min": lo, "max": hi})
    clamped.meta.update(raw.meta if isinstance(raw, fx.Node) else {})
    out.args = (clamped,)
    graph.lint()
    gm.recompile()
    return gm


def count_clamps(gm: fx.GraphModule) -> int:
    return sum(1 for n in gm.graph.nodes if n.op == "call_function" and n.target is torch.clamp)
