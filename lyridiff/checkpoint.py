"""学習チェックポイントからモデルを読み込む（markdown/model-spec.md, section 7）。

チェックポイントは torch.save の辞書で、"model"・"ema"（同じキーの state_dict）、"step"、
"model_config"（preset・vocab・k_lines・slot_len）を持つ。他のキーは無視する。
"""

from typing import Any

import torch

from lyridiff.config import CanvasConfig, preset
from lyridiff.model import LyriDiffModel

_MODEL_CONFIG_KEYS = ("preset", "vocab", "k_lines", "slot_len")


def _require(ckpt: dict, key: str) -> Any:
    if key not in ckpt:
        raise ValueError(f"checkpoint has no {key!r} entry")
    return ckpt[key]


def model_from_checkpoint(
    path: str, use_ema: bool = True, device: str = "cpu"
) -> tuple[LyriDiffModel, dict]:
    """Build a LyriDiffModel from a training checkpoint, load its weights and set eval mode.

    Returns (model, {"step": int, "model_config": dict}).
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError("checkpoint is not a dict")

    weights_key = "ema" if use_ema else "model"
    state = _require(ckpt, weights_key)
    step = _require(ckpt, "step")
    mc = _require(ckpt, "model_config")
    for key in _MODEL_CONFIG_KEYS:
        if key not in mc:
            raise ValueError(f"checkpoint model_config has no {key!r} entry")

    canvas = CanvasConfig(k_lines=int(mc["k_lines"]), slot_len=int(mc["slot_len"]))
    cfg = preset(mc["preset"], vocab=int(mc["vocab"]), canvas=canvas)
    model = LyriDiffModel(cfg)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, {"step": step, "model_config": dict(mc)}
