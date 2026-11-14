"""tiny プリセットの Encoder / Denoiser を ONNX と CoreML に書き出し、PyTorch と一致することを検査する。

書き出しの呼び出しは ane_export_research/tools/export.py と同じ（opset 18、dynamo 版を試し、
失敗したら legacy）。入力 id は int32（research と同じ）。
"""

import platform

import numpy as np
import onnx
import onnxruntime
import pytest
import torch

from lyridiff.config import CanvasConfig, preset
from lyridiff.model import Attention, LyriDiffModel, set_fused_attention

CANVAS = CanvasConfig(k_lines=2, slot_len=8)  # L = 16
SRC_NAME = "src_ids"
TGT_NAME = "tgt_ids"
MEM_NAME = "memory"
LOGITS_NAME = "logits"


@pytest.fixture
def parts():
    torch.manual_seed(0)
    cfg = preset("tiny", vocab=500, canvas=CANVAS)
    model = LyriDiffModel(cfg).eval()
    set_fused_attention(model, False)  # 書き出しは手書きの matmul + softmax の経路を使う
    L = cfg.canvas.length
    g = torch.Generator().manual_seed(1)
    src = torch.randint(0, cfg.vocab, (1, L), generator=g, dtype=torch.int64).to(torch.int32)
    tgt = torch.randint(0, cfg.vocab, (1, L), generator=g, dtype=torch.int64).to(torch.int32)
    with torch.no_grad():
        memory = model.encoder(src)
        logits = model.denoiser(tgt, memory)
    return model, src, tgt, memory, logits


def _export_onnx(module, args, input_names, output_names, path):
    with torch.no_grad():
        try:
            torch.onnx.export(
                module, args, str(path),
                input_names=input_names, output_names=output_names,
                opset_version=18, dynamo=True, external_data=True, fallback=False,
            )
        except Exception:  # noqa: BLE001 - dynamo 不可なら legacy へ
            torch.onnx.export(
                module, args, str(path),
                input_names=input_names, output_names=output_names,
                opset_version=18, dynamo=False,
            )
    onnx.checker.check_model(str(path), full_check=False)


def _ort_run(path, feeds):
    sess = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, feeds)[0]


def test_onnx_encoder_matches_pytorch(parts, tmp_path):
    model, src, _, memory, _ = parts
    path = tmp_path / "encoder.onnx"
    _export_onnx(model.encoder, (src,), [SRC_NAME], [MEM_NAME], path)
    got = _ort_run(path, {SRC_NAME: src.numpy()})
    assert np.abs(got - memory.numpy()).max() < 1e-4


def test_onnx_denoiser_matches_pytorch(parts, tmp_path):
    model, _, tgt, memory, logits = parts
    path = tmp_path / "denoiser.onnx"
    _export_onnx(model.denoiser, (tgt, memory), [TGT_NAME, MEM_NAME], [LOGITS_NAME], path)
    got = _ort_run(path, {TGT_NAME: tgt.numpy(), MEM_NAME: memory.numpy()})
    assert np.abs(got - logits.numpy()).max() < 1e-4


def test_onnx_denoiser_graph_uses_handwritten_attention(parts, tmp_path):
    import onnx

    model, _, tgt, memory, _ = parts
    path = tmp_path / "denoiser_ops.onnx"
    _export_onnx(model.denoiser, (tgt, memory), [TGT_NAME, MEM_NAME], [LOGITS_NAME], path)
    ops = {n.op_type for n in onnx.load(str(path), load_external_data=False).graph.node}
    assert {"MatMul", "Softmax"} <= ops
    assert not any("ttention" in op for op in ops)  # 融合された注意演算子が混入していないこと


def test_export_fixture_uses_handwritten_attention_everywhere(parts):
    model, _, _, _, _ = parts
    atts = [m for m in model.modules() if isinstance(m, Attention)]
    assert atts and not any(a.fused for a in atts)


def _coreml_available():
    if platform.system() != "Darwin":
        return False
    try:
        import coremltools  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


@pytest.mark.skipif(not _coreml_available(), reason="coremltools を使えない、または macOS ではない")
def test_coreml_matches_pytorch(parts, tmp_path):
    import coremltools as ct

    model, src, tgt, memory, logits = parts
    cfg_len = src.shape[1]
    d = memory.shape[-1]

    def convert(module, example, inputs, output_name, path):
        with torch.no_grad():
            traced = torch.jit.trace(module, example, check_trace=False)
        mlmodel = ct.convert(
            traced,
            inputs=inputs,
            outputs=[ct.TensorType(name=output_name)],
            convert_to="mlprogram",
            # FP16 だと Encoder の出力誤差が約 1.7e-2 になり、許容 1e-3 を超える。
            # ここでは書き出し経路の一致を見るため FP32 で変換する（配布用の FP16 は別途評価）。
            compute_precision=ct.precision.FLOAT32,
            minimum_deployment_target=ct.target.macOS15,
        )
        mlmodel.save(str(path))
        return ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)

    enc_ml = convert(
        model.encoder, (src,),
        [ct.TensorType(name=SRC_NAME, shape=(1, cfg_len), dtype=np.int32)],
        MEM_NAME, tmp_path / "encoder.mlpackage",
    )
    got_mem = np.asarray(enc_ml.predict({SRC_NAME: src.numpy()})[MEM_NAME])
    assert np.abs(got_mem.reshape(memory.shape) - memory.numpy()).max() < 1e-3

    dec_ml = convert(
        model.denoiser, (tgt, memory),
        [
            ct.TensorType(name=TGT_NAME, shape=(1, cfg_len), dtype=np.int32),
            ct.TensorType(name=MEM_NAME, shape=(1, cfg_len, d), dtype=np.float32),
        ],
        LOGITS_NAME, tmp_path / "denoiser.mlpackage",
    )
    got_logits = np.asarray(dec_ml.predict({TGT_NAME: tgt.numpy(), MEM_NAME: memory.numpy()})[LOGITS_NAME])
    assert np.abs(got_logits.reshape(logits.shape) - logits.numpy()).max() < 1e-3
