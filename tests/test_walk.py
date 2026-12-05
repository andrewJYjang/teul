"""Sim2Real 보행 로봇 적용 경로 검증."""

import pytest
import torch

import teul
from teul import Joint, Pose, Scalar, controller, export_program, op, reframe, reorder
from teul.safety import count_clamps

PERM = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
Q_REAL = Joint(12, "rad", order="real")
Q_SIM = Joint(12, "rad", order="isaac")
IMU_W = Pose(frame="world", dim=6)
IMU_B = Pose(frame="base_link", dim=6)
CMD = Scalar("m/s")
LIMITS = ([-1.0] * 12, [1.0] * 12)


def _build(spike: float = 5.0, rate: float = 50, max_joint_vel: float = 7.5):
    teul.register_joint_order("real", "isaac", PERM)
    teul.register_frame_transform("world", "base_link", torch.eye(6))

    net = torch.nn.Linear(12, 12, bias=False)
    torch.nn.init.eye_(net.weight)

    @op(out=Q_SIM)
    def walk_policy(q: Q_SIM, imu: IMU_B, cmd: CMD):
        return net(q) + spike  # 학습 초기 발산 상황

    @controller(rate=rate, limits=LIMITS, max_joint_vel=max_joint_vel)
    def step_walk(
        q_meas: Q_REAL,
        q_default: Q_REAL,
        prev_q: Q_REAL,
        imu_world: IMU_W,
        cmd: CMD,
    ) -> Q_REAL:
        imu = reframe(imu_world, "base_link")
        q_sim = reorder(q_meas - q_default, "isaac")
        action = walk_policy(q_sim, imu, cmd)
        return reorder(action, "real") + q_default

    return step_walk


def _args(q=0.3):
    return (
        torch.full((12,), q),
        torch.zeros(12),
        torch.zeros(12),
        torch.zeros(6),
        torch.zeros(1),
    )


def test_joint_order_roundtrip():
    teul.register_joint_order("real", "isaac", PERM)
    q = torch.arange(12, dtype=torch.float32)
    q_sim = teul.reorder_tensor(q, "real", "isaac")
    assert torch.equal(q_sim, torch.tensor(PERM, dtype=torch.float32))
    assert torch.equal(teul.reorder_tensor(q_sim, "isaac", "real"), q)


def test_sim_and_real_order_cannot_be_added():
    teul.register_joint_order("real", "isaac", PERM)

    @op(out=Q_SIM)
    def pol(q):
        return q

    with pytest.raises(teul.TeulTypeError, match="관절 순서가 다름"):

        @controller(rate=50)
        def bad(q_meas: Q_REAL) -> Q_REAL:
            return pol(reorder(q_meas, "isaac")) + q_meas


def test_rate_clamp_limits_spike():
    ctrl = _build(spike=5.0)
    assert ctrl.step_delta == pytest.approx(0.15)
    out = ctrl(*_args())
    assert torch.allclose(out, torch.full((12,), 0.15), atol=1e-6)


def test_rate_clamp_scales_with_control_rate():
    """rate 를 바꾸면 스텝당 한계도 같이 바뀐다(안전 범위가 조용히 변하지 않는다)."""
    assert _build(rate=50, max_joint_vel=7.5).step_delta == pytest.approx(0.15)
    assert _build(rate=100, max_joint_vel=7.5).step_delta == pytest.approx(0.075)


def test_rate_clamp_requires_prev_q_input():
    teul.register_joint_order("real", "isaac", PERM)

    @op(out=Q_REAL)
    def pol(q):
        return q

    with pytest.raises(teul.TeulTypeError, match="prev_q"):

        @controller(rate=50, max_joint_vel=7.5)
        def no_prev(q_meas: Q_REAL) -> Q_REAL:
            return pol(q_meas)


def test_joint_limit_is_applied_after_rate_clamp():
    """물리 한계가 마지막에 적용된다."""
    ctrl = _build(spike=5.0, max_joint_vel=1000.0)  # 변화율은 사실상 무제한
    out = ctrl(*_args(q=50.0))
    assert torch.allclose(out, torch.ones(12), atol=1e-6)
    assert count_clamps(ctrl.graph_module) == 2


def test_export_preserves_both_clamps():
    ctrl = _build(spike=5.0)
    args = _args()
    ep = export_program(ctrl, args)
    n_clamp = sum(1 for n in ep.graph.nodes if "clamp" in str(n.target))
    assert n_clamp >= 2, f"내보낸 그래프에 제약이 남지 않았습니다: {n_clamp}"
    assert torch.allclose(ep.module()(*args), ctrl(*args), atol=1e-6)


def test_swapping_policy_weights_keeps_constraints():
    """정책 가중치를 바꿔도 제약은 그래프에 남는다."""
    for spike in (5.0, -5.0, 50.0):
        ctrl = _build(spike=spike)
        out = ctrl(*_args())
        assert out.abs().max().item() <= 0.15 + 1e-6
        teul.clear_registries()


def test_onnx_export_keeps_constraints():
    onnx = pytest.importorskip("onnx")
    import tempfile
    from pathlib import Path

    ctrl = _build(spike=5.0)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "walk.onnx"
        teul.export_onnx(ctrl, _args(), path)
        assert teul.count_onnx_clamps(path) >= 2, "ONNX 에 안전 제약이 남지 않았습니다"
        ops = [n.op_type for n in onnx.load(str(path)).graph.node]
        assert "Gather" in ops or "GatherElements" in ops, "관절 순서 치환이 사라졌습니다"
