"""SentencePiece wrapper and training function (see markdown/model-spec.md, section 2)."""

import hashlib
from collections.abc import Iterable

import sentencepiece as spm

from lyridiff.config import BOS_ID, EOS_ID, MASK_ID, PAD_ID, SEP_ID, UNK_ID, VOCAB_SIZE

_SPECIAL_PIECES = {
    "<pad>": PAD_ID,
    "<unk>": UNK_ID,
    "<s>": BOS_ID,
    "</s>": EOS_ID,
    "<mask>": MASK_ID,
    "<sep>": SEP_ID,
}

_HARD_LIMIT_THRESHOLD = 1000
_MIN_SAMPLE_SIZE = 100


def train_tokeniser(input_files: list[str], model_prefix: str, vocab_size: int = VOCAB_SIZE,
                    character_coverage: float = 0.9995, input_sentence_size: int = 0,
                    num_threads: int = 4, byte_fallback: bool = False) -> None:
    """Train a unigram SentencePiece model and write `<model_prefix>.model` and `.vocab`.

    With `byte_fallback`, characters missing from the vocabulary are encoded as byte pieces
    (`<0x00>`..`<0xFF>`) instead of `<unk>`.
    """
    if 0 < input_sentence_size <= _MIN_SAMPLE_SIZE:
        raise ValueError(
            f"input_sentence_size must be 0 or greater than {_MIN_SAMPLE_SIZE} (SentencePiece limit)"
        )
    kwargs = dict(
        input=",".join(input_files),
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=character_coverage,
        normalization_rule_name="nmt_nfkc",
        pad_id=PAD_ID,
        unk_id=UNK_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        user_defined_symbols=["<mask>", "<sep>"],
        input_sentence_size=input_sentence_size,
        shuffle_input_sentence=input_sentence_size > 0,
        hard_vocab_limit=vocab_size >= _HARD_LIMIT_THRESHOLD,
        byte_fallback=byte_fallback,
        num_threads=num_threads,
        minloglevel=2,
    )
    spm.SentencePieceTrainer.train(**kwargs)

    sp = spm.SentencePieceProcessor(model_file=model_prefix + ".model")
    for piece, expected in _SPECIAL_PIECES.items():
        actual = sp.piece_to_id(piece)
        if actual != expected:
            raise RuntimeError(f"special piece {piece!r} has id {actual}, expected {expected}")


class Tokeniser:
    """Thin wrapper around a trained SentencePiece model with the fixed special ids."""

    def __init__(self, model_path: str) -> None:
        self._model_path = model_path
        self._sp = spm.SentencePieceProcessor(model_file=model_path)
        for piece, expected in _SPECIAL_PIECES.items():
            if self._sp.piece_to_id(piece) != expected:
                raise ValueError(
                    f"model {model_path!r} does not map {piece!r} to id {expected}"
                )

    @property
    def vocab_size(self) -> int:
        return self._sp.get_piece_size()

    def encode(self, text: str) -> list[int]:
        """Encode without BOS / EOS."""
        return self._sp.encode(text)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [self.encode(t) for t in texts]

    def decode(self, ids: Iterable[int]) -> str:
        """Drop PAD and MASK ids, then decode."""
        kept = [int(i) for i in ids if int(i) not in (PAD_ID, MASK_ID)]
        return self._sp.decode(kept)

    def bracket_token_ids(self, brackets: str = "()（）[]「」『』【】") -> list[int]:
        """Return token ids whose piece text contains any bracket character."""
        bset = set(brackets)
        ids: list[int] = []
        for idx in range(self.vocab_size):
            if idx in (PAD_ID, UNK_ID, BOS_ID, EOS_ID, MASK_ID, SEP_ID):
                continue
            piece = self._sp.id_to_piece(idx)
            if any(ch in bset for ch in piece):
                ids.append(idx)
        return ids

    def sha256(self) -> str:
        with open(self._model_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
