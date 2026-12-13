# Teul (틀)

**A PyTorch-embedded language skeleton for Physical AI control programs.**

[![PyPI](https://img.shields.io/pypi/v/teul.svg)](https://pypi.org/project/teul/)
[![Python](https://img.shields.io/pypi/pyversions/teul.svg)](https://pypi.org/project/teul/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Classical robotics DSLs (URML, EzSkiROS, DeROS) do this job on top of ROS 2 and a
classical control stack. **Teul's place is the exported graph of a learned policy.**

*Teul* (틀) is Korean for both the *frame* of a coordinate system and a skeleton or
mold — the thing that gives something else its shape.

---

## Design propositions

**Units and coordinate frames are attached to the value.** Put degrees where radians
belong, or a camera-frame pose where a base-frame pose belongs, and compilation refuses
before the robot is ever switched on.

**Safety constraints live inside the graph, not in a runtime monitor.** Constraint nodes
are planted in the computation graph that gets exported, so the constraints remain even
when policy weights are swapped.

**The internals of a learned policy are not trusted.** The policy is left as a terminal
node and only its boundary specification is inspected.

## Quick start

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

@op(out=J6)                       # a learned policy is a terminal node
def policy(image: IMG, state: J6): ...

@controller(rate=30, latency_budget_ms=20.0,
            limits=SO101_LIMITS, max_joint_vel=3.0)
def pick(image: IMG, state: J6, prev_q: J6, offset: J6_DEG) -> J6:
    return policy(image, state) + offset
# TeulTypeError: 연산에서 단위가 다름: rad vs deg   (units differ: rad vs deg)
```

Route it through `convert(offset, "rad")` and it passes, with the conversion factor
lowered into the graph as a constant.

## What's implemented

| Module | Role |
| --- | --- |
| `teul/types.py` | Specifications (`Joint`, `Pose`, `Scalar`, `Image`) and unit conversion within a quantity group |
| `teul/ops.py` | `convert` / `reorder` / `reframe` / `@op` — the only path that changes a specification |
| `teul/check.py` | Pass that propagates and verifies specifications over the fx graph and lowers markers into real operations |
| `teul/safety.py` | Inserts rate-of-change constraints and joint limits as clamp nodes |
| `teul/controller.py` | `@controller` — tracing, checking, lowering, constraint insertion, latency measurement |
| `teul/export.py` | `torch.export` → ONNX / ExecuTorch path |

The following are confirmed by execution:

- Unit mismatch, cross-group conversion (rad→m), joint-order mismatch, coordinate-frame
  mismatch, return-specification mismatch, and missing annotations — all raise
  `TeulTypeError` at compile time.
- `reorder` does more than relabel: it lowers into the graph as `index_select` plus a
  constant buffer.
- `reframe` passes only when a registered transformation matrix exists; a `reframe` that
  merely relabels is rejected.
- Rate-of-change constraints and joint limits are driven in as clamp nodes and survive
  both `torch.export` and ONNX.
- Constraints are preserved when policy weights are replaced.

## Design notes

**`prev_q` is a controller input.** An exported graph cannot hold state, so the previous
step's command must be supplied from outside. On the first step, initialize `prev_q` from
the measured value `q_meas`, not from zero — at zero, the rate-of-change constraint drags
every joint toward zero.

**Rate of change is given as `max_joint_vel` (rad/s).** Give a per-step limit directly and
changing `rate` from 50 to 100 Hz silently doubles the safe range. Teul computes
`max_joint_vel / rate` instead.

**The physical-limit clamp is always last.** The order rate-of-change → physical limit is
fixed in the graph.

**In ONNX, `clamp` lowers to `Max`+`Min`, not `Clip`.** Count `Clip` nodes to check that
constraints survived and you will get zero. Use `teul.count_onnx_clamps()`.

**A latency budget is a measurement, not a guarantee.** `measure()` reports p99 on this
machine; guaranteeing the control period on real hardware is the job of the second-stage
Rust runtime.

**Learned parts must be wrapped in `@op`.** Calling an `nn.Module` directly inside a
controller leaves fx unable to trace it — Teul turns that into an error that explains why.

## Not yet implemented

- Workspace and torque constraints (only joint position and rate of change are implemented)
- FSM / skill composition syntax
- The general form of `Pose` transforms involving mixed multi-axis rotation (currently a
  registered linear transformation matrix)
- A Rust runtime that guarantees the latency budget as a type (second stage)
- The ExecuTorch path exists as code but is unverified in environments without
  `executorch` installed

## Known issues

In environments without numpy installed, torch's NumPy initialization warning is printed
on first import. It does not affect behavior and will be cleaned up in 0.2.1.

## Verified environment

Python 3.13, PyTorch 2.15.0 (CPU), onnx / onnxscript. 21 tests in `tests/` passing. CI runs
both the tests and the two examples on Python 3.11 / 3.12 / 3.13.

## Verify on your own machine

```powershell
.\scripts\verify.ps1    # Windows
```

```bash
./scripts/verify.sh     # macOS / Linux
```

These create a virtual environment, install, then run the tests and both examples in turn.
Without onnx, one ONNX test is skipped automatically (to install it:
`pip install -e ".[onnx]"`).

## License

Apache-2.0
