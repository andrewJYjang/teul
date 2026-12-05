"""SO-101 6-DoF 팔: 단위 불일치를 로봇을 켜기 전에 잡는다."""

import torch

import teul
from teul import Image, Joint, controller, convert, op

IMG = Image(224, 224, 3)
J6 = Joint(6, "rad")
J6_DEG = Joint(6, "deg")
SO101_LIMITS = ([-2.1] * 6, [2.1] * 6)

_net = torch.nn.Linear(6, 6, bias=False)
torch.nn.init.eye_(_net.weight)


@op(out=J6)
def policy(image: IMG, state: J6):
    """학습된 정책. 내부는 신뢰하지 않고 경계 규격만 본다."""
    return _net(state)


def main() -> None:
    print("1) deg 를 rad 자리에 넣으면 컴파일이 거부한다")
    try:

        @controller(rate=30, latency_budget_ms=20.0, limits=SO101_LIMITS)
        def pick_bad(image: IMG, state: J6, prev_q: J6, offset: J6_DEG) -> J6:
            return policy(image, state) + offset

    except teul.TeulTypeError as e:
        print("   TeulTypeError:", e)

    print("\n2) convert 를 거치면 통과하고 환산 계수가 그래프 상수로 내려간다")

    @controller(
        rate=30, latency_budget_ms=20.0, limits=SO101_LIMITS, max_joint_vel=3.0
    )
    def pick(image: IMG, state: J6, prev_q: J6, offset: J6_DEG) -> J6:
        return policy(image, state) + convert(offset, "rad")

    print(pick.graph_module.code.strip())

    args = (torch.zeros(3, 224, 224), torch.zeros(6), torch.zeros(6), torch.full((6,), 90.0))
    print("\n3) 90deg 오프셋 요구 ->", pick(*args).tolist())
    print(f"   스텝당 변화율 한계 {pick.step_delta:.3f} rad/step 로 잘렸다")
    print("\n4) 지연:", {k: round(v, 3) for k, v in pick.measure(args, iters=50).items()})


if __name__ == "__main__":
    main()
