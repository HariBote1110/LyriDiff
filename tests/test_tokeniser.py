"""Tests for lyridiff.tokeniser and lyridiff.cli.train_tokeniser (see markdown/model-spec.md, sections 1 and 2)."""

import hashlib
import json
import random
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm

from lyridiff.cli.train_tokeniser import main
from lyridiff.config import BOS_ID, EOS_ID, MASK_ID, PAD_ID, SEP_ID, UNK_ID
from lyridiff.tokeniser import Tokeniser, train_tokeniser

REPO_ROOT = Path(__file__).resolve().parent.parent
SMALL_VOCAB = 300

EN_WORDS = [
    "love", "Love", "night", "Night", "river", "light", "dream", "heart",
    "fire", "home", "rain", "sky", "I", "you", "we", "the", "and", "is",
    "walking", "falling", "singing", "Tokyo", "morning",
]
JA_WORDS = [
    "愛", "夜", "心", "星", "今日は", "ありがとう", "こころ", "空", "雨",
    "歌", "私", "あなた", "東京", "さよなら", "朝", "光",
]
JA_PUNCT = ["。", "！", "、", "？", ""]


def _make_sentence(rng: random.Random) -> str:
    roll = rng.random()
    if roll < 0.4:
        return " ".join(rng.choice(EN_WORDS) for _ in range(rng.randint(3, 8)))
    if roll < 0.8:
        body = "".join(rng.choice(JA_WORDS) for _ in range(rng.randint(2, 6)))
        return body + rng.choice(JA_PUNCT)
    # Full-width Latin and a space, so that NFKC normalisation has work to do.
    return "ＬＯＶＥ " + " ".join(rng.choice(EN_WORDS) for _ in range(rng.randint(2, 5)))


def _sentences(n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return [_make_sentence(rng) for _ in range(n)]


def _normalised(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    sentences = _sentences(400)
    path = tmp_path_factory.mktemp("corpus") / "train.txt"
    path.write_text("\n".join(sentences) + "\n", encoding="utf-8")
    return path, sentences


@pytest.fixture(scope="module")
def model_prefix(corpus, tmp_path_factory):
    prefix = str(tmp_path_factory.mktemp("tok") / "lyridiff")
    train_tokeniser([str(corpus[0])], prefix, vocab_size=SMALL_VOCAB)
    return prefix


@pytest.fixture(scope="module")
def tokeniser(model_prefix):
    return Tokeniser(model_prefix + ".model")


def test_training_writes_model_and_vocab(model_prefix):
    assert Path(model_prefix + ".model").is_file()
    assert Path(model_prefix + ".vocab").is_file()


def test_special_ids_are_fixed(model_prefix):
    # Independent check with the raw SentencePiece API, not through Tokeniser.
    sp = spm.SentencePieceProcessor(model_file=model_prefix + ".model")
    assert sp.piece_to_id("<pad>") == PAD_ID == 0
    assert sp.piece_to_id("<unk>") == UNK_ID == 1
    assert sp.piece_to_id("<s>") == BOS_ID == 2
    assert sp.piece_to_id("</s>") == EOS_ID == 3
    assert sp.piece_to_id("<mask>") == MASK_ID == 4
    assert sp.piece_to_id("<sep>") == SEP_ID == 5


def test_vocab_size_matches_model(tokeniser, model_prefix):
    sp = spm.SentencePieceProcessor(model_file=model_prefix + ".model")
    assert tokeniser.vocab_size == sp.get_piece_size()
    assert 6 < tokeniser.vocab_size <= SMALL_VOCAB


def test_encode_adds_no_bos_eos(tokeniser, model_prefix, corpus):
    sp = spm.SentencePieceProcessor(model_file=model_prefix + ".model")
    for text in corpus[1][:50]:
        ids = tokeniser.encode(text)
        assert ids, text
        assert ids[0] != BOS_ID and ids[-1] != EOS_ID
        assert ids == sp.encode(text)


def test_round_trip_after_nfkc(tokeniser, corpus):
    for text in corpus[1][:100]:
        assert tokeniser.decode(tokeniser.encode(text)) == _normalised(text), text


def test_case_is_preserved(tokeniser):
    assert tokeniser.encode("Love") != tokeniser.encode("love")
    assert tokeniser.decode(tokeniser.encode("Love")) == "Love"
    assert tokeniser.decode(tokeniser.encode("love")) == "love"


def test_decode_drops_pad_and_mask(tokeniser, corpus):
    ids = tokeniser.encode(corpus[1][0])
    padded = [PAD_ID] + ids[:2] + [MASK_ID] + ids[2:] + [PAD_ID, MASK_ID]
    assert tokeniser.decode(padded) == tokeniser.decode(ids)


def test_decode_accepts_numpy_array(tokeniser, corpus):
    ids = tokeniser.encode(corpus[1][1])
    arr = np.array([PAD_ID] + ids + [MASK_ID], dtype=np.int64)
    assert tokeniser.decode(arr) == tokeniser.decode(ids)


def test_encode_batch_matches_per_item_encode(tokeniser, corpus):
    texts = corpus[1][:20]
    assert tokeniser.encode_batch(texts) == [tokeniser.encode(t) for t in texts]
    assert tokeniser.encode_batch([]) == []


def test_sha256_matches_file_bytes(tokeniser, model_prefix):
    expected = hashlib.sha256(Path(model_prefix + ".model").read_bytes()).hexdigest()
    assert tokeniser.sha256() == expected


def test_training_with_sentence_sampling(corpus, tmp_path):
    prefix = str(tmp_path / "sampled")
    train_tokeniser([str(corpus[0])], prefix, vocab_size=SMALL_VOCAB, input_sentence_size=150)
    assert Tokeniser(prefix + ".model").vocab_size > 6


def test_training_raises_when_special_ids_drift(corpus, tmp_path, monkeypatch):
    # Simulate a trainer that omits the user-defined symbols; the post-training check must fire.
    real_train = spm.SentencePieceTrainer.train

    def train_without_user_symbols(**kwargs):
        kwargs.pop("user_defined_symbols")
        real_train(**kwargs)

    monkeypatch.setattr(spm.SentencePieceTrainer, "train", staticmethod(train_without_user_symbols))
    with pytest.raises(RuntimeError):
        train_tokeniser([str(corpus[0])], str(tmp_path / "drift"), vocab_size=SMALL_VOCAB)


@pytest.mark.parametrize("bad_size", [1, 50, 100])
def test_sentence_sampling_rejects_sizes_sentencepiece_refuses(corpus, tmp_path, bad_size):
    # SentencePiece 0.2.3 refuses 1..100 with an internal error; fail early with a clear message.
    with pytest.raises(ValueError):
        train_tokeniser([str(corpus[0])], str(tmp_path / "bad"), vocab_size=SMALL_VOCAB,
                        input_sentence_size=bad_size)


def test_rejects_model_without_user_defined_symbols(corpus, tmp_path):
    prefix = str(tmp_path / "no_user_symbols")
    spm.SentencePieceTrainer.train(
        input=str(corpus[0]),
        model_prefix=prefix,
        vocab_size=SMALL_VOCAB,
        model_type="unigram",
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        hard_vocab_limit=False,
        minloglevel=2,
    )
    with pytest.raises(ValueError):
        Tokeniser(prefix + ".model")


def test_cli_writes_model_and_prints_only_json(corpus, tmp_path, capsys):
    path, sentences = corpus
    prefix = str(tmp_path / "cli_model")
    rc = main(["--input", str(path), "--model-prefix", prefix, "--vocab-size", str(SMALL_VOCAB)])
    assert rc == 0
    assert Path(prefix + ".model").is_file()

    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert len(lines) == 1
    data = json.loads(lines[0])
    assert set(data) == {"model", "vocab_size", "sha256"}
    assert data["model"] == prefix + ".model"
    assert data["vocab_size"] == Tokeniser(prefix + ".model").vocab_size
    assert data["sha256"] == hashlib.sha256(Path(prefix + ".model").read_bytes()).hexdigest()

    # Training text must never reach stdout.
    for sentence in [s for s in sentences[:20] if len(s) >= 12]:
        assert sentence not in out


def test_cli_requires_input_and_prefix(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--model-prefix", "unused"])
    assert excinfo.value.code == 2


def test_cli_runs_as_module():
    result = subprocess.run(
        [sys.executable, "-m", "lyridiff.cli.train_tokeniser", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--model-prefix" in result.stdout


# --- byte_fallback (v4 tokeniser: unseen characters become byte pieces instead of <unk>) ---

BYTE_VOCAB = 600
# Characters and script absent from the training fixtures above.
UNSEEN_TEXT = "Ωmega ξ 🎵 鬱 ǅ"


@pytest.fixture(scope="module")
def byte_fallback_model(corpus, tmp_path_factory):
    prefix = str(tmp_path_factory.mktemp("tok_bf") / "lyridiff")
    train_tokeniser([str(corpus[0])], prefix, vocab_size=BYTE_VOCAB, byte_fallback=True)
    return prefix


def test_default_training_has_no_byte_pieces(model_prefix):
    # Without byte_fallback, a byte piece is not in the vocabulary and maps to <unk>.
    sp = spm.SentencePieceProcessor(model_file=model_prefix + ".model")
    assert sp.piece_to_id("<0x00>") == UNK_ID
    assert sp.piece_to_id("<0xE3>") == UNK_ID


def test_byte_fallback_model_has_byte_pieces(byte_fallback_model):
    sp = spm.SentencePieceProcessor(model_file=byte_fallback_model + ".model")
    assert sp.piece_to_id("<0x00>") != UNK_ID
    assert sp.piece_to_id("<0xFF>") != UNK_ID


def test_byte_fallback_encodes_unseen_characters_without_unk(byte_fallback_model):
    tok = Tokeniser(byte_fallback_model + ".model")
    for text in [UNSEEN_TEXT, "zebra quartz ジャズ"]:
        ids = tok.encode(text)
        assert ids
        assert UNK_ID not in ids, text
        assert tok.decode(ids) == _normalised(text), text


def test_without_byte_fallback_unseen_characters_become_unk(model_prefix):
    tok = Tokeniser(model_prefix + ".model")
    assert UNK_ID in tok.encode(UNSEEN_TEXT)


def test_special_ids_are_fixed_with_byte_fallback(byte_fallback_model):
    # Tokeniser's constructor raises if any special piece drifts from its fixed id.
    tok = Tokeniser(byte_fallback_model + ".model")
    assert tok.vocab_size <= BYTE_VOCAB
    sp = spm.SentencePieceProcessor(model_file=byte_fallback_model + ".model")
    assert sp.piece_to_id("<pad>") == PAD_ID
    assert sp.piece_to_id("<unk>") == UNK_ID
    assert sp.piece_to_id("<mask>") == MASK_ID
    assert sp.piece_to_id("<sep>") == SEP_ID


def test_cli_byte_fallback_flag(corpus, tmp_path, capsys):
    path, _ = corpus
    prefix = str(tmp_path / "cli_bf")
    rc = main(["--input", str(path), "--model-prefix", prefix, "--vocab-size", str(BYTE_VOCAB),
               "--byte-fallback"])
    assert rc == 0
    sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
    assert sp.piece_to_id("<0x00>") != UNK_ID


def test_cli_byte_fallback_defaults_to_off(corpus, tmp_path, capsys):
    path, _ = corpus
    prefix = str(tmp_path / "cli_no_bf")
    rc = main(["--input", str(path), "--model-prefix", prefix, "--vocab-size", str(BYTE_VOCAB)])
    assert rc == 0
    sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
    assert sp.piece_to_id("<0x00>") == UNK_ID
