"""lyridiff/translate.py: 1 曲を窓のスライドとサンプラで訳す（markdown/model-spec.md, section 5.3 と 5.4）。

- 実モデル（tiny・乱数初期化）と、SentencePiece の実トークナイザで、行数・空行・決定性・切り詰めを検査する。
- スタブモデル（エンコーダとデノイザの呼び出しを記録する）で、窓の数・文脈の中身・行の順序を検査する。
  スタブのデノイザは、マスクの位置ごとに「対応する原文トークンを 1 文字ずらした」トークンを返す。

歌詞の代わりに、テスト用に作った架空の文を使う。
"""

import math
import random

import numpy as np
import pytest
import torch

from lyridiff.canvas import pack_lines
from lyridiff.config import MASK_ID, PAD_ID, CanvasConfig, preset
from lyridiff.model import LyriDiffModel
from lyridiff.tokeniser import Tokeniser, train_tokeniser
from lyridiff.translate import translate_song, translate_songs

CANVAS = CanvasConfig(k_lines=4, slot_len=8)
K = CANVAS.k_lines
S = CANVAS.slot_len

EN_WORDS = [
    "love", "night", "river", "light", "dream", "heart", "fire", "home", "rain",
    "sky", "you", "the", "and", "walking", "falling", "singing", "morning",
]
JA_WORDS = ["愛", "夜", "心", "星", "雨", "歌", "私", "朝", "光", "空"]


# ---------------------------------------------------------------------------
# Real model and real tokeniser
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tokeniser(tmp_path_factory):
    rng = random.Random(0)
    sentences = []
    for _ in range(400):
        if rng.random() < 0.6:
            sentences.append(" ".join(rng.choice(EN_WORDS) for _ in range(rng.randint(3, 8))))
        else:
            sentences.append("".join(rng.choice(JA_WORDS) for _ in range(rng.randint(2, 6))) + "。")
    base = tmp_path_factory.mktemp("tok_translate")
    corpus = base / "train.txt"
    corpus.write_text("\n".join(sentences) + "\n", encoding="utf-8")
    prefix = str(base / "lyridiff")
    train_tokeniser([str(corpus)], prefix, vocab_size=200)
    return Tokeniser(prefix + ".model")


@pytest.fixture(scope="module")
def real_model(tokeniser):
    torch.manual_seed(0)
    cfg = preset("tiny", vocab=tokeniser.vocab_size, canvas=CANVAS)
    model = LyriDiffModel(cfg)
    model.eval()
    return model


def _song(n_lines: int) -> list[str]:
    rng = random.Random(n_lines)
    return [" ".join(rng.choice(EN_WORDS) for _ in range(rng.randint(2, 4))) for _ in range(n_lines)]


@pytest.mark.parametrize("n_lines", [1, K, K + 1, 3 * K + 2])
def test_real_model_returns_same_number_of_lines(real_model, tokeniser, n_lines):
    lines = _song(n_lines)
    result = translate_song(real_model, tokeniser, lines, steps=4, ctx=2)
    assert len(result["lines"]) == n_lines
    assert all(isinstance(x, str) for x in result["lines"])


def test_empty_and_whitespace_lines_are_not_given_to_the_model(real_model, tokeniser, monkeypatch):
    lines = ["", "   ", "love night", "\t", "river and the rain", ""]
    real = [tokeniser.encode(x.strip())[:S] for x in lines if x.strip()]
    expected_nonpad = sum(len(ids) for ids in real)

    seen_src = []
    original = real_model.encoder.forward

    def spy(src_ids):
        seen_src.append(src_ids.detach().clone())
        return original(src_ids)

    monkeypatch.setattr(real_model.encoder, "forward", spy)
    result = translate_song(real_model, tokeniser, lines, steps=4, ctx=2)

    assert result["lines"][0] == ""
    assert result["lines"][1] == ""
    assert result["lines"][5] == ""
    assert len(result["lines"]) == len(lines)
    seen_all = torch.cat([s.reshape(-1) for s in seen_src])
    assert int((seen_all != PAD_ID).sum()) == expected_nonpad


def test_translation_is_deterministic(real_model, tokeniser):
    lines = _song(K + 2)
    first = translate_song(real_model, tokeniser, lines, steps=4, ctx=2)
    second = translate_song(real_model, tokeniser, lines, steps=4, ctx=2)
    assert first == second


def test_over_long_source_line_is_reported_as_truncated(real_model, tokeniser):
    long_line = " ".join(EN_WORDS[:12]) * 2
    assert len(tokeniser.encode(long_line)) > S
    lines = ["love night", long_line, "river"]
    result = translate_song(real_model, tokeniser, lines, steps=4, ctx=2)
    assert result["truncated"] == [1]
    assert len(result["lines"]) == 3


def test_translate_songs_yields_one_result_per_song(real_model, tokeniser):
    songs = [
        {"id": "a", "lines": _song(2)},
        {"id": "b", "lines": []},
        {"id": "c", "lines": _song(K + 1)},
    ]
    results = list(translate_songs(real_model, tokeniser, iter(songs), steps=2, ctx=1))
    assert [r["id"] for r in results] == ["a", "b", "c"]
    assert [len(r["lines"]) for r in results] == [2, 0, K + 1]
    assert results[1]["truncated"] == []


# ---------------------------------------------------------------------------
# Stub model: windows, context and ordering
# ---------------------------------------------------------------------------

ALPHA = "abcdefghijklmnopqrstuvwxyz 0123456789"
VOCAB = 10 + len(ALPHA)


class FakeTokeniser:
    """Character-level stand-in: ids below 10 are reserved, letters start at 10."""

    def encode(self, text: str) -> list[int]:
        return [10 + ALPHA.index(c) for c in text]

    def decode(self, ids) -> str:
        return "".join(ALPHA[int(i) - 10] for i in ids if int(i) >= 10)


def _shift_table() -> torch.Tensor:
    """Token id -> the id of the next letter (cyclic). Ids below 10 map to themselves."""
    table = list(range(10)) + [10 + ((i + 1) % len(ALPHA)) for i in range(len(ALPHA))]
    return torch.tensor(table, dtype=torch.long)


TABLE = _shift_table()


class StubEncoder:
    def __init__(self):
        self.calls: list[torch.Tensor] = []

    def __call__(self, src_ids: torch.Tensor) -> torch.Tensor:
        self.calls.append(src_ids.detach().clone())
        return src_ids.float()  # memory carries the source ids


class StubDenoiser:
    def __init__(self):
        self.calls: list[torch.Tensor] = []

    def __call__(self, tgt_ids: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        self.calls.append(tgt_ids.detach().clone())
        pred = TABLE[memory.long()]  # (B, L)
        logits = torch.zeros(pred.shape[0], pred.shape[1], VOCAB)
        logits.scatter_(-1, pred.unsqueeze(-1), 1.0)
        return logits


class StubModel:
    def __init__(self):
        self.cfg = preset("tiny", vocab=VOCAB, canvas=CANVAS)
        self.encoder = StubEncoder()
        self.denoiser = StubDenoiser()

    def eval(self):
        return self


def _grid(lines_ids: list[list[int]]) -> np.ndarray:
    return pack_lines(lines_ids, CANVAS)


def _window_count(n_real: int, ctx: int) -> int:
    """Closed form: the first window takes K lines, each later one K - ctx new lines."""
    if n_real <= K:
        return 1 if n_real else 0
    return 1 + math.ceil((n_real - K) / (K - ctx))


def _expected_output(line: str) -> str:
    ids = FakeTokeniser().encode(line.strip())[:S]
    return FakeTokeniser().decode([int(TABLE[i]) for i in ids])


@pytest.mark.parametrize("ctx", [0, 1, 2])
@pytest.mark.parametrize("n_real", [1, K, K + 1, 10])
def test_windowing_context_and_order_with_stub(n_real, ctx):
    steps = 2
    lines = [f"ab{chr(ord('a') + (i % 26))} {i % 10}" for i in range(n_real)]  # all distinct-ish
    model = StubModel()
    tok = FakeTokeniser()

    result = translate_song(model, tok, lines, steps=steps, ctx=ctx)

    n_windows = _window_count(n_real, ctx)
    assert len(model.encoder.calls) == n_windows
    assert len(model.denoiser.calls) == n_windows * steps

    # Replay the plan independently: where each window starts, its context and its new lines.
    generated: dict[int, list[int]] = {}
    start = 0
    for w in range(n_windows):
        c = 0 if w == 0 else ctx
        n_new = min(K - c, n_real - start)
        ctx_idx = list(range(start - c, start))
        new_idx = list(range(start, start + n_new))
        window_idx = ctx_idx + new_idx

        src_ids = [tok.encode(lines[j].strip())[:S] for j in window_idx]
        np.testing.assert_array_equal(
            model.encoder.calls[w][0].numpy(), _grid(src_ids)
        )

        ctx_target_ids = [generated[j] for j in ctx_idx]
        expected_ctx_grid = _grid(ctx_target_ids)
        window_calls = model.denoiser.calls[w * steps:(w + 1) * steps]
        for x in window_calls:
            flat = x[0].numpy()
            np.testing.assert_array_equal(flat[: c * S], expected_ctx_grid[: c * S])
            assert not np.any(flat[: c * S] == MASK_ID)
        first = window_calls[0][0].numpy()
        assert np.all(first[c * S: (c + n_new) * S] == MASK_ID)
        assert np.all(first[(c + n_new) * S:] == PAD_ID)

        for j in new_idx:
            generated[j] = [int(TABLE[i]) for i in tok.encode(lines[j].strip())[:S]]
        start += n_new

    assert start == n_real
    assert result["lines"] == [_expected_output(x) for x in lines]
    assert len(result["lines"]) == n_real


def test_song_longer_than_two_windows_keeps_order_with_context(monkeypatch):
    ctx = 2
    n_real = 2 * K + 3  # 11 lines: windows of 4, 2, 2, 2, 1 new lines with ctx = 2
    lines = [f"love {i}" if i % 2 else f"night {i}" for i in range(n_real)]
    model = StubModel()
    result = translate_song(model, FakeTokeniser(), lines, steps=2, ctx=ctx)
    assert len(model.encoder.calls) == _window_count(n_real, ctx) == 5
    assert result["lines"] == [_expected_output(x) for x in lines]


def test_empty_source_lines_are_skipped_by_stub_model():
    model = StubModel()
    lines = ["", "hi there", "   ", "one two"]
    result = translate_song(model, FakeTokeniser(), lines, steps=2, ctx=0)
    assert result["lines"] == ["", _expected_output("hi there"), "", _expected_output("one two")]
    assert len(model.encoder.calls) == 1
    src = model.encoder.calls[0][0].numpy()
    expected = _grid([FakeTokeniser().encode("hi there"), FakeTokeniser().encode("one two")])
    np.testing.assert_array_equal(src, expected)


def test_stub_truncation_is_reported_and_cut_to_slot_length():
    model = StubModel()
    long_line = "abcdefghijklmnop"  # 16 characters, more than S = 8
    result = translate_song(model, FakeTokeniser(), ["hi", long_line], steps=2, ctx=0)
    assert result["truncated"] == [1]
    assert result["lines"][1] == _expected_output(long_line)
    assert len(result["lines"][1]) == S


@pytest.mark.parametrize("ctx", [K, K + 1, -1])
def test_invalid_ctx_raises(ctx):
    with pytest.raises(ValueError):
        translate_song(StubModel(), FakeTokeniser(), ["hi"], steps=2, ctx=ctx)


def test_strip_timestamps_removes_lrc_prefixes_including_colon():
    model = StubModel()
    tok = FakeTokeniser()
    lines = ["[00:13:67] hi there", "[01:02.345] [01:05.00] one two", "[00:20.00]"]
    result = translate_song(model, tok, lines, steps=2, ctx=0, strip_timestamps=True)
    assert result["lines"] == [
        _expected_output("hi there"),
        _expected_output("one two"),
        "",
    ]


def test_dedupe_lines_unifies_repeated_source_lines():
    """When the same source line appears twice, dedupe_lines picks the higher-confidence one."""
    class PositionAwareModel(StubModel):
        def __init__(self):
            super().__init__()
            self.denoiser = self._Denoise()

        class _Denoise:
            def __call__(self, tgt_ids: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
                logits = torch.full((tgt_ids.shape[0], tgt_ids.shape[1], VOCAB), -10.0)
                # Line 0 (pos 0..S-1): low confidence, predicts 'b' (id 11)
                logits[0, 0, 11] = 1.0
                logits[0, 0, 12] = 0.8
                logits[0, 1:S, PAD_ID] = 10.0
                # Line 1 (pos S..2S-1): high confidence, predicts 'c' (id 12)
                logits[0, S, 12] = 8.0
                logits[0, S + 1 : 2 * S, PAD_ID] = 10.0
                return logits

    model = PositionAwareModel()
    tok = FakeTokeniser()
    plain = translate_song(model, tok, ["a", "a"], steps=2, ctx=0, dedupe_lines=False)
    unified = translate_song(model, tok, ["a", "a"], steps=2, ctx=0, dedupe_lines=True)
    assert plain["lines"] == ["b", "c"]
    assert unified["lines"] == ["c", "c"]


def test_clean_doubled_punct_collapses_parallel_decoding_artifacts():
    from lyridiff.translate import clean_doubled_punct

    assert clean_doubled_punct("夜が明ける、、光が差す。。") == "夜が明ける、光が差す。"
    assert clean_doubled_punct("静かに、。眠る。、") == "静かに。眠る。"
    assert clean_doubled_punct("このまま…歩いていこう。") == "このまま…歩いていこう。"


def test_polish_lines_redecodes_bad_line_using_bidirectional_context():
    """Bidirectional line polishing keeps surrounding lines clean and fixes a stuttering line."""

    class PolishModel(StubModel):
        def __init__(self):
            super().__init__()
            self.denoiser = self._Denoise()

        class _Denoise:
            def __init__(self):
                self.saw_bidirectional_ctx = False

            def __call__(self, tgt_ids: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
                logits = torch.full((tgt_ids.shape[0], tgt_ids.shape[1], VOCAB), -10.0)
                # Line 0 (pos 0..S-1): confident "ab" (10, 11)
                logits[0, 0, 10] = 8.0
                logits[0, 1, 11] = 8.0
                logits[0, 2:S, PAD_ID] = 10.0
                # Line 2 (pos 2S..3S-1): confident "ef" (14, 15)
                logits[0, 2 * S, 14] = 8.0
                logits[0, 2 * S + 1, 15] = 8.0
                logits[0, 2 * S + 2 : 3 * S, PAD_ID] = 10.0

                # Line 1 (pos S..2S-1): when surrounded by clean line 0 AND clean line 2,
                # produce clean "cd" (12, 13); otherwise produce stuttering "cc" (12, 12).
                if int(tgt_ids[0, 0]) == 10 and int(tgt_ids[0, 2 * S]) == 14 and int(tgt_ids[0, S]) == MASK_ID:
                    self.saw_bidirectional_ctx = True
                    logits[0, S, 12] = 8.0
                    logits[0, S + 1, 13] = 8.0
                else:
                    logits[0, S, 12] = 1.0
                    logits[0, S + 1, 12] = 1.0
                logits[0, S + 2 : 2 * S, PAD_ID] = 10.0
                return logits

    model = PolishModel()
    tok = FakeTokeniser()
    plain = translate_song(model, tok, ["aa", "bb", "cc"], steps=1, ctx=0, polish_lines=0)
    assert plain["lines"] == ["ab", "cc", "ef"]

    model2 = PolishModel()
    polished = translate_song(
        model2, tok, ["aa", "bb", "cc"], steps=1, ctx=0, polish_lines=1, polish_steps=2
    )
    assert model2.denoiser.saw_bidirectional_ctx
    assert polished["lines"] == ["ab", "cd", "ef"]


def test_dedupe_lines_prefers_stutter_free_over_higher_confidence_stutter():
    """dedupe_lines should pick a stutter-free chorus copy even if a stuttering copy has higher conf."""

    class StutterChorusModel(StubModel):
        def __init__(self):
            super().__init__()
            self.denoiser = self._Denoise()

        class _Denoise:
            def __call__(self, tgt_ids: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
                logits = torch.full((tgt_ids.shape[0], tgt_ids.shape[1], VOCAB), -10.0)
                # Line 0: very high confidence stuttering "bb" (11, 11)
                logits[0, 0, 11] = 10.0
                logits[0, 1, 11] = 10.0
                logits[0, 2:S, PAD_ID] = 10.0
                # Line 1: moderate confidence clean "bc" (11, 12)
                logits[0, S, 11] = 2.0
                logits[0, S + 1, 12] = 2.0
                logits[0, S + 2 : 2 * S, PAD_ID] = 10.0
                return logits

    model = StutterChorusModel()
    tok = FakeTokeniser()
    unified = translate_song(model, tok, ["aa", "aa"], steps=1, ctx=0, dedupe_lines=True)
    assert unified["lines"] == ["bc", "bc"]


def test_evaluate_preset_quality_resolution_and_override():
    from lyridiff.cli.evaluate import _parser, resolve_decode_kwargs

    args = _parser().parse_args(
        ["--checkpoint", "c.pt", "--tokeniser", "t.model", "--songs", "s.jsonl", "--out", "o.jsonl", "--preset", "quality"]
    )
    cfg = resolve_decode_kwargs(args)
    assert cfg["steps"] == 64
    assert cfg["ctx"] == 16
    assert cfg["remask_steps"] == 8
    assert cfg["polish_lines"] == 6
    assert cfg["dedupe_lines"] is True

    args_override = _parser().parse_args(
        ["--checkpoint", "c.pt", "--tokeniser", "t.model", "--songs", "s.jsonl", "--out", "o.jsonl", "--preset", "quality", "--steps", "32"]
    )
    assert resolve_decode_kwargs(args_override)["steps"] == 32


