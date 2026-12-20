"""Build a pruned 32,768-token Unigram tokenizer from sbintuitions/modernbert-ja-130m.

Preserves:
  - Special tokens [0..9] at their exact original IDs (unk=0, bos=1, eos=2, pad=3, sep=4, mask=5, cls=6)
  - All 256 byte-fallback tokens (<0x00>..<0xFF>) -> guarantees 0.0% <unk>
  - All single-character tokens (hiragana, katakana, ASCII, punctuation, common kanji)
  - Highest-frequency multi-character tokens from the Japanese training corpus
    (backfilled by original Unigram score if needed) up to target_vocab_size (default 32,768).

Outputs into --out-dir:
  - tokenizer.json   (standalone HuggingFace tokenizers.Tokenizer)
  - vocab_map.json   ({"orig_model": ..., "vocab_size": 32768, "new_to_old": [...], "special_ids": {...}})
  - summary.json     (numeric coverage and length stats; never contains lyrics text)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from lyridiff.pairs_io import iter_song_segments, iter_tsv_pairs

ORIG_JA_MODEL = "sbintuitions/modernbert-ja-130m"
ORIG_EN_MODEL = "answerdotai/ModernBERT-base"

JA_UNK_ID = 0
JA_BOS_ID = 1
JA_EOS_ID = 2
JA_PAD_ID = 3
JA_SEP_ID = 4
JA_MASK_ID = 5
JA_CLS_ID = 6

EN_UNK_ID = 50280
EN_CLS_ID = 50281
EN_SEP_ID = 50282
EN_PAD_ID = 50283
EN_MASK_ID = 50284
EN_NL_ID = 187


def _iter_ja_lines(songs_jsonl: list[str], tsv_files: list[str], batch_size: int = 10000):
    buf: list[str] = []
    for p in songs_jsonl:
        for _, tgt_lines in iter_song_segments(p):
            buf.extend(tgt_lines)
            if len(buf) >= batch_size:
                yield buf
                buf = []
    for p in tsv_files:
        for _, ja in iter_tsv_pairs(p):
            buf.append(ja)
            if len(buf) >= batch_size:
                yield buf
                buf = []
    if buf:
        yield buf


def build_pruned_ja_tokenizer(
    songs_jsonl: list[str],
    out_dir: str | Path,
    tsv_files: list[str] | None = None,
    val_jsonl: str | None = None,
    target_vocab: int = 32768,
    orig_model: str = ORIG_JA_MODEL,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tsv_files = tsv_files or []

    hf_tok = AutoTokenizer.from_pretrained(orig_model)
    raw_json = json.loads(hf_tok.backend_tokenizer.to_str())
    assert raw_json["model"]["type"] == "Unigram", f"Expected Unigram, got {raw_json['model']['type']}"
    orig_vocab: list[list] = raw_json["model"]["vocab"]
    orig_size = len(orig_vocab)

    # Identify mandatory tokens to preserve
    added_ids = {int(t["id"]) for t in raw_json.get("added_tokens", [])}
    mandatory_special = sorted(added_ids | set(range(10)))
    byte_ids = [
        i for i, (piece, _) in enumerate(orig_vocab)
        if i not in mandatory_special and piece.startswith("<0x") and piece.endswith(">")
    ]
    single_char_ids = [
        i for i, (piece, _) in enumerate(orig_vocab)
        if i not in mandatory_special
        and i not in byte_ids
        and (len(piece) == 1 or (len(piece) == 2 and piece.startswith("\u2581")))
    ]

    # Count frequencies on training corpus using original fast tokenizer
    counts: Counter[int] = Counter()
    total_lines = 0
    total_tokens = 0
    backend = hf_tok.backend_tokenizer
    for batch in _iter_ja_lines(songs_jsonl, tsv_files):
        encs = backend.encode_batch(batch, add_special_tokens=False)
        for e in encs:
            ids = e.ids
            counts.update(ids)
            total_tokens += len(ids)
        total_lines += len(batch)

    mandatory_set = set(mandatory_special) | set(byte_ids) | set(single_char_ids)
    remaining_slots = target_vocab - len(mandatory_set)
    if remaining_slots < 0:
        raise ValueError(
            f"Mandatory tokens ({len(mandatory_set)}) exceed target_vocab ({target_vocab})"
        )

    # Rank non-mandatory tokens by (corpus_freq, original_unigram_score)
    candidates = [
        (counts.get(i, 0), float(orig_vocab[i][1]), i)
        for i in range(orig_size)
        if i not in mandatory_set
    ]
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    selected_extra = [i for _, _, i in candidates[:remaining_slots]]

    # Build new_to_old keeping core special tokens [0..9] at their exact original IDs
    fixed_special = [i for i in mandatory_special if i < 10]
    other_special = [i for i in mandatory_special if i >= 10]
    new_to_old: list[int | None] = [None] * target_vocab
    used_old: set[int] = set()
    for idx in fixed_special:
        new_to_old[idx] = idx
        used_old.add(idx)

    fill_list = [
        i for i in other_special + byte_ids + single_char_ids + selected_extra
        if i not in used_old
    ]
    # Keep deterministic ascending order by original ID for non-special tokens
    fill_list.sort()
    pos = 0
    for old_id in fill_list:
        while pos < target_vocab and new_to_old[pos] is not None:
            pos += 1
        if pos >= target_vocab:
            break
        new_to_old[pos] = old_id
        used_old.add(old_id)

    assert all(x is not None for x in new_to_old), (
        f"Failed to fill target_vocab: {sum(x is None for x in new_to_old)} empty slots"
    )
    new_to_old_int: list[int] = [int(x) for x in new_to_old]
    old_to_new = {old: new for new, old in enumerate(new_to_old_int)}

    # Rewrite tokenizer JSON
    new_vocab = [orig_vocab[old] for old in new_to_old_int]
    new_json = dict(raw_json)
    new_json["model"] = dict(raw_json["model"])
    new_json["model"]["vocab"] = new_vocab
    new_json["model"]["unk_id"] = old_to_new[JA_UNK_ID]

    new_added = []
    for t in raw_json.get("added_tokens", []):
        old_id = int(t["id"])
        if old_id in old_to_new:
            nt = dict(t)
            nt["id"] = old_to_new[old_id]
            new_added.append(nt)
    new_json["added_tokens"] = new_added

    tok_path = out / "tokenizer.json"
    tok_path.write_text(json.dumps(new_json, ensure_ascii=False), encoding="utf-8")

    # Reload and verify
    pruned_tok = Tokenizer.from_file(str(tok_path))
    assert pruned_tok.get_vocab_size() == target_vocab

    # Compute corpus token coverage (direct hit rate before subword re-split)
    kept_set = set(new_to_old_int)
    covered_tokens = sum(c for tid, c in counts.items() if tid in kept_set)
    direct_coverage = covered_tokens / max(total_tokens, 1)

    val_stats = {}
    if val_jsonl:
        val_lines = [line for _, tgt in iter_song_segments(val_jsonl) for line in tgt]
        encs = pruned_tok.encode_batch(val_lines, add_special_tokens=False)
        lens = np.array([len(e.ids) for e in encs], dtype=np.int64)
        unks = sum(e.ids.count(JA_UNK_ID) for e in encs)
        val_stats = {
            "n_lines": len(val_lines),
            "total_tokens": int(lens.sum()),
            "unk_tokens": int(unks),
            "mean_len": float(lens.mean()),
            "p90_len": float(np.percentile(lens, 90)),
            "p99_len": float(np.percentile(lens, 99)),
            "max_len": int(lens.max()),
            "over_32_ratio": float(np.mean(lens > 32)),
        }

    vocab_map = {
        "orig_model": orig_model,
        "orig_vocab_size": orig_size,
        "vocab_size": target_vocab,
        "special_ids": {
            "unk": JA_UNK_ID,
            "bos": JA_BOS_ID,
            "eos": JA_EOS_ID,
            "pad": JA_PAD_ID,
            "sep": JA_SEP_ID,
            "mask": JA_MASK_ID,
            "cls": JA_CLS_ID,
        },
        "new_to_old": new_to_old_int,
    }
    (out / "vocab_map.json").write_text(json.dumps(vocab_map), encoding="utf-8")

    summary = {
        "orig_model": orig_model,
        "orig_vocab_size": orig_size,
        "pruned_vocab_size": target_vocab,
        "n_special": len(mandatory_special),
        "n_byte": len(byte_ids),
        "n_single_char": len(single_char_ids),
        "n_freq_selected": len(selected_extra),
        "train_lines_counted": total_lines,
        "train_tokens_counted": total_tokens,
        "direct_token_coverage": direct_coverage,
        "val_stats": val_stats,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Prune modernbert-ja-130m Unigram vocab to 32,768.")
    ap.add_argument("--songs-jsonl", nargs="+", required=True)
    ap.add_argument("--tsv", nargs="*", default=[])
    ap.add_argument("--val-jsonl", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-vocab", type=int, default=32768)
    args = ap.parse_args()
    summary = build_pruned_ja_tokenizer(
        songs_jsonl=args.songs_jsonl,
        tsv_files=args.tsv,
        val_jsonl=args.val_jsonl,
        out_dir=args.out_dir,
        target_vocab=args.target_vocab,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
