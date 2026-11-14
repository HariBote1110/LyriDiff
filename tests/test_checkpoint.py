"""lyridiff/checkpoint.py: モデルを学習チェックポイントから読み込む（markdown/model-spec.md, section 7）。

チェックポイントは手で組んだ辞書を torch.save して作る（学習ループには依存しない）。
"""

import pytest
import torch

from lyridiff.checkpoint import model_from_checkpoint
from lyridiff.config import CanvasConfig, preset
from lyridiff.model import LyriDiffModel

VOCAB = 50
CANVAS = CanvasConfig(k_lines=4, slot_len=8)
MODEL_CONFIG = {"preset": "tiny", "vocab": VOCAB, "k_lines": 4, "slot_len": 8}


def _make_state(seed: int) -> dict:
    torch.manual_seed(seed)
    cfg = preset("tiny", vocab=VOCAB, canvas=CANVAS)
    return {k: v.clone() for k, v in LyriDiffModel(cfg).state_dict().items()}


def _checkpoint(model_state: dict, ema_state: dict, **extra) -> dict:
    ckpt = {
        "model": model_state,
        "ema": ema_state,
        "step": 123,
        "model_config": dict(MODEL_CONFIG),
        "optimizer": {"state": {}},  # ignored by the loader
        "scheduler": {},
        "rng": {},
    }
    ckpt.update(extra)
    return ckpt


@pytest.fixture
def raw_state():
    return _make_state(1)


@pytest.fixture
def ema_state():
    return _make_state(2)


def test_round_trip_restores_weights_and_eval_mode(tmp_path, raw_state, ema_state):
    path = tmp_path / "step_00000123.pt"
    torch.save(_checkpoint(raw_state, ema_state), path)

    model, info = model_from_checkpoint(str(path), use_ema=False)

    assert isinstance(model, LyriDiffModel)
    assert not model.training
    loaded = model.state_dict()
    assert set(loaded) == set(raw_state)
    for key, value in raw_state.items():
        assert torch.equal(loaded[key], value), key
    assert info["step"] == 123
    assert info["model_config"] == MODEL_CONFIG
    assert model.cfg.canvas == CANVAS
    assert model.cfg.vocab == VOCAB


def test_use_ema_selects_ema_weights(tmp_path, raw_state, ema_state):
    path = tmp_path / "latest.pt"
    torch.save(_checkpoint(raw_state, ema_state), path)

    model, _ = model_from_checkpoint(str(path))  # use_ema defaults to True
    loaded = model.state_dict()
    for key, value in ema_state.items():
        assert torch.equal(loaded[key], value), key
    assert any(not torch.equal(loaded[k], raw_state[k]) for k in raw_state)


def test_raw_weights_when_use_ema_false(tmp_path, raw_state, ema_state):
    path = tmp_path / "latest.pt"
    torch.save(_checkpoint(raw_state, ema_state), path)

    model, _ = model_from_checkpoint(str(path), use_ema=False)
    loaded = model.state_dict()
    for key, value in raw_state.items():
        assert torch.equal(loaded[key], value), key


@pytest.mark.parametrize("missing", ["model", "ema", "step", "model_config"])
def test_missing_key_raises_value_error_naming_it(tmp_path, raw_state, ema_state, missing):
    ckpt = _checkpoint(raw_state, ema_state)
    del ckpt[missing]
    path = tmp_path / "broken.pt"
    torch.save(ckpt, path)

    with pytest.raises(ValueError, match=missing):
        model_from_checkpoint(str(path), use_ema=(missing != "model"))
