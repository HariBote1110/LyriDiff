"""Shared constants and configuration (see markdown/model-spec.md, sections 2 to 4)."""

from dataclasses import dataclass, field

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
MASK_ID = 4
SEP_ID = 5
VOCAB_SIZE = 32000

HEAD_DIM = 64
LN_EPS = 1e-5
INIT_STD = 0.02


@dataclass(frozen=True)
class CanvasConfig:
    """K lines of S tokens each; line k occupies positions [k * S, (k + 1) * S)."""

    k_lines: int = 8
    slot_len: int = 32

    @property
    def length(self) -> int:
        return self.k_lines * self.slot_len


@dataclass(frozen=True)
class ModelConfig:
    d: int
    enc_layers: int
    dec_layers: int
    vocab: int = VOCAB_SIZE
    canvas: CanvasConfig = field(default_factory=CanvasConfig)


_PRESETS = {
    "tiny": dict(d=128, enc_layers=1, dec_layers=2),
    "s130": dict(d=640, enc_layers=6, dec_layers=12),
    "s195": dict(d=768, enc_layers=8, dec_layers=12),
    "s400": dict(d=1024, enc_layers=8, dec_layers=16),
}

PRESET_NAMES = tuple(_PRESETS)


def preset(name: str, vocab: int = VOCAB_SIZE, canvas: CanvasConfig | None = None) -> ModelConfig:
    """Return the ModelConfig for a named preset."""
    if name not in _PRESETS:
        raise ValueError(f"unknown preset {name!r}")
    return ModelConfig(vocab=vocab, canvas=canvas or CanvasConfig(), **_PRESETS[name])
