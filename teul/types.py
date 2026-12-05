"""단위·좌표계·관절순서 규격.

설계 요점: 관절 순서(order)와 좌표 프레임(frame)을 하나의 키워드로 섞지 않는다.
관절 순서 불일치는 인덱스 치환(permutation)으로 풀리고,
좌표 프레임 불일치는 변환 행렬로 풀린다. 수학이 다르므로 타입도 분리한다.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


class TeulTypeError(TypeError):
    """규격 불일치. 로봇을 켜기 전에 던진다."""


class Spec:
    """모든 규격의 상위 타입."""

    def describe(self) -> str:
        return repr(self)


@dataclass(frozen=True)
class Joint(Spec):
    """관절 벡터. n개 관절, 단위, 관절 순서 규격."""

    n: int
    unit: str = "rad"
    order: str = "canonical"

    def describe(self) -> str:
        return f"Joint({self.n}, {self.unit!r}, order={self.order!r})"


@dataclass(frozen=True)
class Pose(Spec):
    """좌표 프레임에 붙은 위치/자세."""

    frame: str
    unit: str = "m"
    dim: int = 6

    def describe(self) -> str:
        return f"Pose(frame={self.frame!r}, {self.unit!r}, dim={self.dim})"


@dataclass(frozen=True)
class Scalar(Spec):
    unit: str

    def describe(self) -> str:
        return f"Scalar({self.unit!r})"


@dataclass(frozen=True)
class Image(Spec):
    h: int
    w: int
    c: int = 3
    layout: str = "HWC"

    def describe(self) -> str:
        return f"Image({self.h}x{self.w}x{self.c}, {self.layout})"


# --- 단위 환산 -------------------------------------------------------------
# 같은 물리량군(group) 안에서만 환산한다. 군이 다르면 환산이 아니라 오류다.
_UNIT_GROUPS: dict[str, dict[str, float]] = {
    "angle": {"rad": 1.0, "deg": 3.141592653589793 / 180.0, "mrad": 1e-3},
    "length": {"m": 1.0, "mm": 1e-3, "cm": 1e-2},
    "angular_velocity": {"rad/s": 1.0, "deg/s": 3.141592653589793 / 180.0},
    "velocity": {"m/s": 1.0, "mm/s": 1e-3},
    "torque": {"Nm": 1.0, "mNm": 1e-3},
}


def _group_of(unit: str) -> str | None:
    for g, table in _UNIT_GROUPS.items():
        if unit in table:
            return g
    return None


def conversion_factor(src: str, dst: str) -> float:
    """src 단위 값에 곱해 dst 단위로 만드는 상수."""
    if src == dst:
        return 1.0
    gs, gd = _group_of(src), _group_of(dst)
    if gs is None:
        raise TeulTypeError(f"모르는 단위: {src!r}")
    if gd is None:
        raise TeulTypeError(f"모르는 단위: {dst!r}")
    if gs != gd:
        raise TeulTypeError(f"환산 불가(물리량군이 다름): {src!r}({gs}) -> {dst!r}({gd})")
    return _UNIT_GROUPS[gs][src] / _UNIT_GROUPS[gd][dst]


def with_unit(spec: Spec, unit: str) -> Spec:
    if not hasattr(spec, "unit"):
        raise TeulTypeError(f"단위가 없는 규격: {spec.describe()}")
    return replace(spec, unit=unit)  # type: ignore[arg-type]
