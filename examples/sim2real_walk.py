"""Sim2Real Walking Robot Challenge 적용 예시 (12-DoF 4족).

관절 순서 치환 -> 정책 추론 -> 역치환 -> 변화율 제한 -> 관절 한계 -> torch.export
전 과정을 한 번에 확인한다.
"""

import torch

import teul
from teul import Joint, Pose, Scalar, controller, export_program, op, reframe, reorder

# 1) 규격 선언 — 관절 순서(order)와 좌표 프레임(frame)을 분리한다
Q_REAL = Joint(12, "rad", order="real")
Q_SIM = Joint(12, "rad", order="isaac")
IMU_WORLD = Pose(frame="world", dim=6)
IMU_BASE = Pose(frame="base_link", dim=6)
CMD_VEL = Scalar("m/s")

ROBOT_JOINT_LIMITS = ([-1.0] * 12, [1.0] * 12)
MAX_JOINT_VEL = 7.5  # rad/s — 스텝당 한계는 rate 로 나눠 자동 계산된다

# 2) 시뮬레이터 <-> 실기체 관절 순서, IMU 좌표계 등록
teul.register_joint_order("real", "isaac", [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])
teul.register_frame_transform(
    "world",
    "base_link",
    torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0, -1.0, -1.0])),  # 예: y,z 축 반전
)

_policy_net = torch.nn.Linear(12, 12, bias=False)
torch.nn.init.eye_(_policy_net.weight)


@op(out=Q_SIM)
def walk_policy(obs_q: Q_SIM, imu: IMU_BASE, cmd: CMD_VEL):
    """학습된 RL 정책. 학습 초기 발산을 흉내내 큰 값을 더한다."""
    return _policy_net(obs_q) + 5.0


@controller(
    rate=50,
    latency_budget_ms=15.0,
    limits=ROBOT_JOINT_LIMITS,
    max_joint_vel=MAX_JOINT_VEL,
)
def step_walk(
    q_meas: Q_REAL,
    q_default: Q_REAL,
    prev_q: Q_REAL,
    imu_world: IMU_WORLD,
    cmd: CMD_VEL,
) -> Q_REAL:
    imu = reframe(imu_world, "base_link")
    q_sim = reorder(q_meas - q_default, "isaac")
    action_sim = walk_policy(q_sim, imu, cmd)
    return reorder(action_sim, "real") + q_default


def main() -> None:
    print("컴파일된 제어 그래프:")
    print(step_walk.graph_module.code.strip())
    print(f"\n스텝당 변화율 한계: {step_walk.step_delta:.4f} rad/step "
          f"({MAX_JOINT_VEL} rad/s @ {step_walk.rate}Hz)")

    args = (
        torch.full((12,), 0.3),  # q_meas
        torch.zeros(12),         # q_default
        torch.zeros(12),         # prev_q — 첫 스텝에는 q_meas 를 넣어야 한다
        torch.zeros(6),          # imu_world
        torch.zeros(1),          # cmd_vel
    )
    print("\n제약 적용 결과:", step_walk(*args).tolist())
    print("지연:", {k: round(v, 3) for k, v in step_walk.measure(args, iters=100).items()})

    ep = export_program(step_walk, args)
    n_clamp = sum(1 for n in ep.graph.nodes if "clamp" in str(n.target))
    same = torch.allclose(ep.module()(*args), step_walk(*args), atol=1e-6)
    print(f"\ntorch.export: clamp 노드 {n_clamp}개 유지, 수치 동일 = {same}")


if __name__ == "__main__":
    main()
