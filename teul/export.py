"""내보내기 경로. 제약이 박힌 그래프를 ATen/ONNX/ExecuTorch 로 내린다."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.fx as fx


def _as_gm(obj) -> fx.GraphModule:
    gm = getattr(obj, "graph_module", obj)
    if not isinstance(gm, fx.GraphModule):
        raise TypeError(f"fx.GraphModule 또는 TeulController 가 필요합니다: {type(obj).__name__}")
    return gm


def export_program(obj, example_inputs: tuple[torch.Tensor, ...]):
    """torch.export.ExportedProgram 으로 변환한다."""
    gm = _as_gm(obj).eval()
    with torch.inference_mode():
        return torch.export.export(gm, example_inputs)


def export_onnx(obj, example_inputs: tuple[torch.Tensor, ...], output_path: str | Path) -> Path:
    """Jetson/C++ 제어 루프용 ONNX. onnx, onnxscript 가 필요하다."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ep = export_program(obj, example_inputs)
    prog = torch.onnx.export(ep, example_inputs, dynamo=True)
    prog.save(str(out))
    return out


def export_executorch(obj, example_inputs: tuple[torch.Tensor, ...], output_path: str | Path) -> Path:
    try:
        from executorch.exir import to_edge
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("`pip install executorch` 가 필요합니다") from e
    ep = export_program(obj, example_inputs)
    et = to_edge(ep).to_executorch()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(et.buffer)
    return out


def count_onnx_clamps(path: str | Path) -> int:
    """ONNX 에 남은 제약 수. clamp 은 Clip 이 아니라 Max+Min 쌍으로 내려간다.

    'Clip' 노드를 세서 제약 생존을 확인하면 0이 나와 잘못된 결론에 이른다.
    """
    import onnx

    model = onnx.load(str(path))
    ops = [n.op_type for n in model.graph.node]
    return min(ops.count("Max"), ops.count("Min"))
