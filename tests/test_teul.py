import pytest
import torch

import teul
from teul import Joint, Pose, Scalar, TeulTypeError, controller, convert, op, reorder

J6 = Joint(6, "rad")
J6_DEG = Joint(6, "deg")


@op(out=J6)
def policy(state):
    return state * 2.0


def test_unit_mismatch_is_rejected_at_compile_time():
    with pytest.raises(TeulTypeError, match="단위가 다름"):

        @controller(rate=30)
        def pick(state: J6, offset: J6_DEG) -> J6:
            return policy(state) + offset


def test_convert_lowers_factor_into_graph():
    @controller(rate=30)
    def pick(state: J6, offset: J6_DEG) -> J6:
        return policy(state) + convert(offset, "rad")

    code = pick.graph_module.code
    assert "0.0174532" in code, "환산 계수가 그래프 상수로 내려가지 않았습니다"
    out = pick(torch.ones(6), torch.full((6,), 180.0))
    assert torch.allclose(out, torch.full((6,), 2.0 + torch.pi), atol=1e-5)


def test_cross_quantity_conversion_is_rejected():
    with pytest.raises(TeulTypeError, match="물리량군"):

        @controller(rate=30)
        def pick(state: J6, d: Joint(6, "m")) -> J6:
            return policy(state) + convert(d, "rad")


def test_missing_annotation_is_rejected():
    with pytest.raises(TeulTypeError, match="규격 주석이 없습니다"):

        @controller(rate=30)
        def pick(state) -> J6:
            return policy(state)


def test_return_spec_mismatch_is_rejected():
    with pytest.raises(TeulTypeError, match="반환"):

        @controller(rate=30)
        def pick(state: J6) -> J6_DEG:
            return policy(state)


def test_unwrapped_module_output_has_no_spec():
    """학습된 부분을 @op 로 감싸지 않으면 규격을 추적할 수 없으므로 거부한다."""
    net = torch.nn.Linear(6, 6)

    with pytest.raises(TeulTypeError, match="@op"):

        @controller(rate=30)
        def pick(state: J6) -> J6:
            return net(state)


def test_reorder_requires_registration():
    with pytest.raises(TeulTypeError, match="등록되지 않은 관절 순서"):

        @controller(rate=30)
        def pick(q: Joint(6, "rad", order="a")) -> Joint(6, "rad", order="b"):
            return reorder(q, "b")


def test_reframe_requires_a_real_transform():
    """표기만 바꾸는 reframe 은 허용하지 않는다."""
    with pytest.raises(TeulTypeError, match="등록되지 않은 프레임 변환"):

        @controller(rate=30)
        def pick(p: Pose(frame="world")) -> Pose(frame="base_link"):
            return teul.reframe(p, "base_link")


def test_reorder_is_a_real_permutation_in_the_graph():
    teul.register_joint_order("real", "isaac", [2, 0, 1])
    A = Joint(3, "rad", order="real")
    B = Joint(3, "rad", order="isaac")

    @op(out=B)
    def pol(q):
        return q

    @controller(rate=30)
    def f(q: A) -> B:
        return pol(reorder(q, "isaac"))

    assert "index_select" in f.graph_module.code
    assert torch.equal(f(torch.tensor([10.0, 20.0, 30.0])), torch.tensor([30.0, 10.0, 20.0]))


def test_invalid_permutation_is_rejected():
    with pytest.raises(ValueError, match="치환이 아닙니다"):
        teul.register_joint_order("a", "b", [0, 0, 1])


def test_specs_are_visible_for_inspection():
    @controller(rate=30)
    def pick(state: J6) -> J6:
        return policy(state)

    assert "Joint(6, 'rad'" in " ".join(pick.specs().values())


def test_latency_budget_is_enforced():
    @controller(rate=1000, latency_budget_ms=0.0)
    def pick(state: J6) -> J6:
        return policy(state)

    with pytest.raises(teul.LatencyBudgetError, match="지연 예산 초과"):
        pick.measure((torch.ones(6),), iters=20)
