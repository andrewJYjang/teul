"""규격을 바꾸는 유일한 경로.

fx 추적 중에는 마커 노드만 남기고, 실제 연산은 check 패스가 그래프에 상수로
내린다(lowering). torch.fx.Tracer(autowrap_functions=...)에 의존하지 않고
Proxy를 직접 감지하므로 fx 내부 구현 변화에 덜 민감하다.
"""

from __future__ import annotations

import functools
from typing import Any, Callable

import torch
import torch.fx as fx

from .types import Joint, Spec, TeulTypeError, conversion_factor

# --- 마커 함수 (그래프에 남는 target) --------------------------------------


def _convert_marker(x: torch.Tensor, unit: str) -> torch.Tensor:  # pragma: no cover
    raise RuntimeError("teul: lowering 되지 않은 convert 노드가 실행되었습니다")


def _reorder_marker(x: torch.Tensor, order: str) -> torch.Tensor:  # pragma: no cover
    raise RuntimeError("teul: lowering 되지 않은 reorder 노드가 실행되었습니다")


def _reframe_marker(x: torch.Tensor, frame: str) -> torch.Tensor:  # pragma: no cover
    raise RuntimeError("teul: lowering 되지 않은 reframe 노드가 실행되었습니다")


MARKERS = (_convert_marker, _reorder_marker, _reframe_marker)


def _proxy_call(x: Any, marker: Callable, arg: str):
    if isinstance(x, fx.Proxy):
        return x.tracer.create_proxy("call_function", marker, (x, arg), {})
    raise TeulTypeError(
        f"{marker.__name__}는 @controller 추적 중에만 쓸 수 있습니다 (받은 값: {type(x).__name__})"
    )


def convert(x, unit: str):
    """단위 변환. 환산 계수는 그래프에 상수로 내려간다."""
    return _proxy_call(x, _convert_marker, unit)


def reorder(x, order: str):
    """관절 순서 변환. 등록된 치환이 index_select 노드로 내려간다."""
    return _proxy_call(x, _reorder_marker, order)


def reframe(x, frame: str):
    """좌표 프레임 변환. 등록된 변환 행렬이 matmul 노드로 내려간다."""
    return _proxy_call(x, _reframe_marker, frame)


# --- 관절 순서 치환 등록 ---------------------------------------------------

_PERMUTATIONS: dict[tuple[str, str], list[int]] = {}


def register_joint_order(src: str, dst: str, indices: list[int]) -> None:
    """dst[i] = src[indices[i]] 가 되는 치환과 그 역변환을 등록한다."""
    n = len(indices)
    if sorted(indices) != list(range(n)):
        raise ValueError(f"치환이 아닙니다(0..{n - 1}의 순열이어야 함): {indices}")
    _PERMUTATIONS[(src, dst)] = list(indices)
    inv = [0] * n
    for dst_i, src_i in enumerate(indices):
        inv[src_i] = dst_i
    _PERMUTATIONS[(dst, src)] = inv


def permutation_for(src: str, dst: str) -> list[int]:
    if src == dst:
        raise ValueError("같은 순서끼리는 치환이 없습니다")
    try:
        return _PERMUTATIONS[(src, dst)]
    except KeyError:
        raise TeulTypeError(
            f"등록되지 않은 관절 순서 변환: {src!r} -> {dst!r} "
            f"(register_joint_order 로 먼저 등록하세요)"
        ) from None


def reorder_tensor(x: torch.Tensor, src: str, dst: str) -> torch.Tensor:
    """런타임(비추적) 경로용. 시뮬레이터 쪽 전처리에 쓴다."""
    if src == dst:
        return x
    idx = torch.as_tensor(permutation_for(src, dst), dtype=torch.long, device=x.device)
    return torch.index_select(x, dim=-1, index=idx)


# --- 좌표 프레임 변환 등록 -------------------------------------------------

_TRANSFORMS: dict[tuple[str, str], torch.Tensor] = {}


def register_frame_transform(src: str, dst: str, matrix: torch.Tensor) -> None:
    """dst_vec = matrix @ src_vec. 직교행렬이면 역변환도 자동 등록한다."""
    m = torch.as_tensor(matrix, dtype=torch.float32)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"정방행렬이어야 합니다: {tuple(m.shape)}")
    _TRANSFORMS[(src, dst)] = m
    inv = torch.linalg.inv(m)
    _TRANSFORMS[(dst, src)] = inv


def transform_for(src: str, dst: str) -> torch.Tensor:
    try:
        return _TRANSFORMS[(src, dst)]
    except KeyError:
        raise TeulTypeError(
            f"등록되지 않은 프레임 변환: {src!r} -> {dst!r} "
            f"(register_frame_transform 로 변환 행렬을 등록하세요. "
            f"표기만 바꾸는 reframe 은 허용하지 않습니다)"
        ) from None


# --- @op: 학습된 정책의 경계 ----------------------------------------------


def op(out: Spec, **in_specs: Spec):
    """학습된 정책 등 내부를 신뢰하지 않는 연산의 경계 규격을 선언한다."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            proxies = [a for a in (*args, *kwargs.values()) if isinstance(a, fx.Proxy)]
            if not proxies:
                return fn(*args, **kwargs)
            p = proxies[0].tracer.create_proxy("call_function", wrapper, args, kwargs)
            p.node.meta["teul_spec"] = out
            return p

        wrapper._teul_out = out
        wrapper._teul_in = in_specs
        wrapper._teul_impl = fn
        return wrapper

    return deco


def clear_registries() -> None:
    """테스트용."""
    _PERMUTATIONS.clear()
    _TRANSFORMS.clear()


__all__ = [
    "convert",
    "reorder",
    "reframe",
    "op",
    "register_joint_order",
    "register_frame_transform",
    "reorder_tensor",
    "permutation_for",
    "transform_for",
    "clear_registries",
    "Joint",
    "conversion_factor",
]
