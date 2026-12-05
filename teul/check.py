"""fx 그래프에 규격을 전파하고, 불일치를 거부하고, 마커를 실제 연산으로 내린다."""

from __future__ import annotations

import operator
from dataclasses import replace
from typing import Any

import torch
import torch.fx as fx

from . import ops as _ops
from .types import Joint, Pose, Scalar, Spec, TeulTypeError, conversion_factor

_ADD_LIKE = {operator.add, operator.sub, torch.add, torch.sub, operator.iadd, operator.isub}
_SCALE_LIKE = {operator.mul, operator.truediv, torch.mul, torch.div}

SPEC_KEY = "teul_spec"


def _spec_of(node: Any) -> Spec | None:
    if isinstance(node, fx.Node):
        return node.meta.get(SPEC_KEY)
    return None  # 상수(스칼라)는 규격 없음


def _is_const(a: Any) -> bool:
    return not isinstance(a, fx.Node)


def resolve_annotations(fn) -> tuple[dict[str, Spec], Spec | None]:
    """함수 주석에서 입력/출력 규격을 읽는다. 문자열 주석도 처리한다."""
    raw = dict(getattr(fn, "__annotations__", {}))
    out_spec = raw.pop("return", None)
    g = getattr(fn, "__globals__", {})

    def _ev(v):
        if isinstance(v, str):
            try:
                v = eval(v, g)  # noqa: S307 - 사용자 자신의 모듈 전역에서만 평가
            except Exception as e:  # pragma: no cover
                raise TeulTypeError(f"주석을 해석할 수 없습니다: {v!r} ({e})") from None
        if v is not None and not isinstance(v, Spec):
            raise TeulTypeError(f"규격(Spec) 인스턴스가 아닌 주석: {v!r}")
        return v

    return {k: _ev(v) for k, v in raw.items()}, _ev(out_spec)


def propagate_and_lower(
    gm: fx.GraphModule,
    in_specs: dict[str, Spec],
    out_spec: Spec | None,
) -> fx.GraphModule:
    graph = gm.graph
    todo: list[tuple[fx.Node, str, Any]] = []
    buf_count = 0

    for node in graph.nodes:
        if node.op == "placeholder":
            spec = in_specs.get(node.target)
            if spec is None:
                raise TeulTypeError(
                    f"입력 {node.target!r}에 규격 주석이 없습니다. "
                    f"예: {node.target}: Joint(12, 'rad', order='real')"
                )
            node.meta[SPEC_KEY] = spec

        elif node.op == "call_function" and node.target is _ops._convert_marker:
            x, unit = node.args
            src = _spec_of(x)
            if src is None:
                raise TeulTypeError("convert 대상의 규격을 알 수 없습니다 (@op 경계가 필요합니다)")
            factor = conversion_factor(getattr(src, "unit"), unit)
            node.meta[SPEC_KEY] = replace(src, unit=unit)
            todo.append((node, "convert", factor))

        elif node.op == "call_function" and node.target is _ops._reorder_marker:
            x, order = node.args
            src = _spec_of(x)
            if not isinstance(src, Joint):
                raise TeulTypeError(
                    f"reorder 는 Joint 규격에만 쓸 수 있습니다 (받은 규격: "
                    f"{src.describe() if src else '미지정'})"
                )
            if src.order == order:
                node.meta[SPEC_KEY] = src
                todo.append((node, "identity", None))
            else:
                perm = _ops.permutation_for(src.order, order)
                if len(perm) != src.n:
                    raise TeulTypeError(
                        f"치환 길이({len(perm)})와 관절 수({src.n})가 다릅니다"
                    )
                node.meta[SPEC_KEY] = replace(src, order=order)
                todo.append((node, "reorder", perm))

        elif node.op == "call_function" and node.target is _ops._reframe_marker:
            x, frame = node.args
            src = _spec_of(x)
            if not isinstance(src, Pose):
                raise TeulTypeError(
                    f"reframe 은 Pose 규격에만 쓸 수 있습니다 (받은 규격: "
                    f"{src.describe() if src else '미지정'}). "
                    f"관절 순서 변환은 reorder 를 쓰세요."
                )
            if src.frame == frame:
                node.meta[SPEC_KEY] = src
                todo.append((node, "identity", None))
            else:
                mat = _ops.transform_for(src.frame, frame)
                if mat.shape[0] != src.dim:
                    raise TeulTypeError(
                        f"변환 행렬 크기({mat.shape[0]})와 Pose.dim({src.dim})이 다릅니다"
                    )
                node.meta[SPEC_KEY] = replace(src, frame=frame)
                todo.append((node, "reframe", mat))

        elif node.op == "call_function" and hasattr(node.target, "_teul_out"):
            node.meta[SPEC_KEY] = node.target._teul_out

        elif node.op == "call_function" and node.target in _ADD_LIKE:
            a, b = node.args[0], node.args[1]
            sa, sb = _spec_of(a), _spec_of(b)
            if _is_const(a) or _is_const(b):
                node.meta[SPEC_KEY] = sa or sb
            elif sa is None or sb is None:
                node.meta[SPEC_KEY] = None
            elif sa != sb:
                raise TeulTypeError(_mismatch_msg(sa, sb))
            else:
                node.meta[SPEC_KEY] = sa

        elif node.op == "call_function" and node.target in _SCALE_LIKE:
            sa, sb = _spec_of(node.args[0]), _spec_of(node.args[1])
            node.meta[SPEC_KEY] = sa if sa is not None else sb

        elif node.op == "output":
            got = _spec_of(node.args[0])
            if out_spec is None:
                continue
            if got is None:
                raise TeulTypeError(
                    "출력 규격을 추적할 수 없습니다. 학습된 정책을 @op(out=...) 로 "
                    "감싸 경계 규격을 선언하세요."
                )
            if got != out_spec:
                raise TeulTypeError(_mismatch_msg(got, out_spec, where="반환"))

    for node, kind, payload in todo:
        with graph.inserting_before(node):
            x = node.args[0]
            if kind == "identity":
                new = x
            elif kind == "convert":
                new = x if payload == 1.0 else graph.call_function(operator.mul, (x, payload))
            elif kind == "reorder":
                name = f"_teul_perm_{buf_count}"
                buf_count += 1
                gm.register_buffer(name, torch.as_tensor(payload, dtype=torch.long))
                idx = graph.get_attr(name)
                new = graph.call_function(
                    torch.index_select, (x,), {"dim": -1, "index": idx}
                )
            elif kind == "reframe":
                name = f"_teul_tf_{buf_count}"
                buf_count += 1
                gm.register_buffer(name, payload.clone())
                mat = graph.get_attr(name)
                new = graph.call_function(torch.nn.functional.linear, (x, mat))
            else:  # pragma: no cover
                raise AssertionError(kind)
        if isinstance(new, fx.Node):
            new.meta[SPEC_KEY] = node.meta.get(SPEC_KEY)
        node.replace_all_uses_with(new)
        graph.erase_node(node)

    graph.lint()
    gm.recompile()
    return gm


def _mismatch_msg(a: Spec, b: Spec, where: str = "연산") -> str:
    if type(a) is not type(b):
        return f"{where} 규격 종류가 다름: {a.describe()} vs {b.describe()}"
    ua, ub = getattr(a, "unit", None), getattr(b, "unit", None)
    if ua != ub:
        return f"{where}에서 단위가 다름: {ua} vs {ub}"
    if isinstance(a, Joint) and isinstance(b, Joint):
        if a.order != b.order:
            return f"{where}에서 관절 순서가 다름: {a.order} vs {b.order}"
        if a.n != b.n:
            return f"{where}에서 관절 수가 다름: {a.n} vs {b.n}"
    if isinstance(a, Pose) and isinstance(b, Pose) and a.frame != b.frame:
        return f"{where}에서 좌표 프레임이 다름: {a.frame} vs {b.frame}"
    return f"{where} 규격이 다름: {a.describe()} vs {b.describe()}"
