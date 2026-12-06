# Teul (틀)

Physical AI 제어 프로그램을 위한 PyTorch 내장 언어 골격.
**"틀"** 은 좌표계의 *frame* 과 골격·거푸집을 동시에 뜻한다.

## 설계 명제

1. **단위와 좌표계는 값에 붙어 있다.** `rad` 자리에 `deg` 가, `base` 프레임 자리에 `camera` 프레임이 들어오면 로봇을 켜기 전에 컴파일이 거부한다.
2. **안전 제약은 런타임 감시가 아니라 그래프 안에 있다.** 내보낼 연산 그래프에 제약 노드를 심으므로, 정책 가중치를 교체해도 제약은 남는다.
3. **학습된 정책의 내부는 신뢰하지 않는다.** 정책은 말단 노드로 두고 경계 규격만 본다.

고전 로보틱스 DSL(URML, EzSkiROS, DeROS 등)은 ROS 2 와 고전 제어 스택 위에서 같은 일을 한다. Teul 의 자리는 **학습된 정책의 내보낸 그래프** 다.

## 빠른 시작

```bash
pip install -e ".[dev]"
python examples/demo.py
python examples/sim2real_walk.py
python -m pytest tests/ -q      # 21 passed
```

```python
import teul
from teul import Joint, Image, controller, convert, op

IMG, J6, J6_DEG = Image(224, 224, 3), Joint(6, "rad"), Joint(6, "deg")

@op(out=J6)                       # 학습된 정책은 말단 노드
def policy(image: IMG, state: J6): ...

@controller(rate=30, latency_budget_ms=20.0,
            limits=SO101_LIMITS, max_joint_vel=3.0)
def pick(image: IMG, state: J6, prev_q: J6, offset: J6_DEG) -> J6:
    return policy(image, state) + offset
# TeulTypeError: 연산에서 단위가 다름: rad vs deg
```

`convert(offset, "rad")` 을 거치면 통과하고, 환산 계수가 그래프에 상수로 내려간다.

## 구현된 것

| 모듈 | 역할 |
| --- | --- |
| `teul/types.py` | 규격(`Joint`, `Pose`, `Scalar`, `Image`)과 물리량군 단위 환산 |
| `teul/ops.py` | `convert` / `reorder` / `reframe` / `@op` — 규격을 바꾸는 유일한 경로 |
| `teul/check.py` | fx 그래프에 규격을 전파·검증하고 마커를 실제 연산으로 내리는(lowering) 패스 |
| `teul/safety.py` | 변화율 제약·관절 한계를 `clamp` 노드로 삽입 |
| `teul/controller.py` | `@controller` — 추적, 검사, lowering, 제약 삽입, 지연 측정 |
| `teul/export.py` | `torch.export` → ONNX / ExecuTorch 경로 |

구체적으로 다음이 **실행으로 확인된** 상태다.

- 단위 불일치, 물리량군 교차 환산(`rad`→`m`), 관절 순서 불일치, 좌표 프레임 불일치, 반환 규격 불일치, 주석 누락 — 모두 컴파일 시점 `TeulTypeError`
- `reorder` 가 표기만 바꾸지 않고 `index_select` + 상수 버퍼로 그래프에 내려간다
- `reframe` 은 등록된 변환 행렬이 있어야만 통과한다(표기만 바꾸는 reframe 은 거부)
- 변화율 제약 + 관절 한계가 `clamp` 노드로 박히고, `torch.export` 와 ONNX 를 모두 통과해 남는다
- 정책 가중치를 바꿔도 제약이 유지된다

## 설계상 주의점

- **`prev_q` 는 제어기 입력이다.** 내보낸 그래프는 상태를 가질 수 없으므로 이전 스텝 명령을 바깥에서 넣어야 한다. 첫 스텝의 `prev_q` 는 0 이 아니라 **측정값 `q_meas`** 로 초기화해야 한다. 0 으로 두면 변화율 제약이 모든 관절을 0 쪽으로 끌어당긴다.
- **변화율은 `max_joint_vel`(rad/s)로 준다.** 스텝당 한계를 직접 주면 `rate` 를 50→100Hz 로 바꿀 때 안전 범위가 조용히 두 배로 느슨해진다. Teul 은 `max_joint_vel / rate` 로 계산한다.
- **물리 한계 clamp 가 항상 마지막이다.** 변화율 → 물리 한계 순서가 그래프에 고정된다.
- **ONNX 에서 `clamp` 은 `Clip` 이 아니라 `Max`+`Min` 으로 내려간다.** `Clip` 노드를 세어 제약 생존을 확인하면 0 이 나온다. `teul.count_onnx_clamps()` 를 쓸 것.
- **지연 예산은 측정값이지 보증이 아니다.** `measure()` 는 이 머신에서의 p99 를 재며, 실기체 제어 주기 보증은 2단계 Rust 런타임의 몫이다.
- **학습된 부분은 반드시 `@op` 로 감싼다.** 제어기 안에서 `nn.Module` 을 직접 호출하면 fx 가 추적하지 못한다(Teul 이 그 이유를 알려주는 오류로 바꿔 던진다).

## 아직 안 된 것

- 작업공간·토크 제약 (관절 위치·변화율만 구현)
- FSM·스킬 합성 문법
- 다축 회전이 섞인 Pose 변환의 일반형(현재는 등록된 선형 변환 행렬)
- 지연 예산을 타입으로 보장하는 Rust 런타임 (2단계)
- ExecuTorch 경로는 코드만 있고 `executorch` 미설치 환경에서 미검증

### 알려진 문제
- numpy 미설치 환경에서 첫 import 시 torch의 NumPy 초기화 경고가 출력된다. 동작에는 영향이 없으며 0.2.1에서 정리 예정.

## 검증 환경

Python 3.13, PyTorch 2.15.0 (CPU), onnx / onnxscript. `tests/` 21개 통과.
CI 는 Python 3.11 / 3.12 / 3.13 에서 테스트와 두 예제를 모두 실행한다.

## 라이선스

Apache-2.0

## 노트북에서 확인

```powershell
# Windows
.\scripts\verify.ps1
```

```bash
# macOS / Linux
./scripts/verify.sh
```

가상환경을 만들어 설치하고 테스트와 두 예제를 차례로 실행한다.
`onnx` 가 없으면 ONNX 테스트 1건은 자동으로 skip 된다(설치하려면 `pip install -e ".[onnx]"`).
