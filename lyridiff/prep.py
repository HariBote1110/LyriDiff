"""テキスト整形の規則と、対訳コーパス・教師応答の読み取り。

整形規則は一般対訳（prep_general）と歌詞の教師訳（prep_lyrics）で共有する。
報告は規則ごとの件数だけで、本文は出さない。
"""

import collections
import hashlib
import io
import json
import re
import sys
import tarfile
import unicodedata
import zipfile
from pathlib import Path
from typing import Iterator

from lyridiff.filter import split_song

_TOOLS = Path(__file__).resolve().parents[1] / "corpus_research" / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
from align import extract_lines  # noqa: E402

SPECIAL_STRINGS = ("<pad>", "<unk>", "<s>", "</s>", "<mask>", "<sep>")
GENERAL_REASONS = ("empty", "special", "too_long", "no_japanese", "no_latin", "length_ratio", "identical")

_WHITESPACE = re.compile(r"\s+")
_ASCII_LETTER = re.compile(r"[a-zA-Z]")
_JAPANESE = re.compile(
    "[ぁ-ゟ"  # hiragana
    "゠-ヿ"  # katakana
    "ｦ-ﾟ"  # half-width katakana
    "一-鿿"  # CJK unified ideographs
    "㐀-䶿"  # CJK unified ideographs extension A
    "々]"  # iteration mark 々
)


def has_special(text: str) -> bool:
    return any(token in text for token in SPECIAL_STRINGS)


def normalise_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return _WHITESPACE.sub(" ", text).strip()


def general_drop_reason(en: str, ja: str, max_chars: int = 200) -> str | None:
    en = normalise_text(en)
    ja = normalise_text(ja)
    if not en or not ja:
        return "empty"
    if has_special(en) or has_special(ja):
        return "special"
    if len(en) > max_chars or len(ja) > max_chars:
        return "too_long"
    if _JAPANESE.search(ja) is None:
        return "no_japanese"
    if _ASCII_LETTER.search(en) is None:
        return "no_latin"
    if en == ja:
        return "identical"
    if len(en) >= 10 and (len(ja) > 3 * len(en) or 10 * len(ja) < len(en)):
        return "length_ratio"
    return None


def pair_key(en: str, ja: str) -> bytes:
    joined = normalise_text(en) + "\t" + normalise_text(ja)
    return hashlib.blake2b(joined.encode("utf-8"), digest_size=16).digest()


def is_val_pair(key: bytes, modulo: int = 1000) -> bool:
    return int.from_bytes(key[:8], "big") % modulo == 0


def read_moses_zip(path) -> Iterator[tuple[str, str]]:
    with zipfile.ZipFile(path) as zf:
        en_names = [n for n in zf.namelist() if n.endswith(".en")]
        ja_names = [n for n in zf.namelist() if n.endswith(".ja")]
        if len(en_names) != 1 or len(ja_names) != 1:
            raise ValueError(f"expected one .en and one .ja member in {Path(path).name}")
        with zf.open(en_names[0]) as fe, zf.open(ja_names[0]) as fj:
            en_lines = io.TextIOWrapper(fe, encoding="utf-8", errors="replace", newline="\n")
            ja_lines = io.TextIOWrapper(fj, encoding="utf-8", errors="replace", newline="\n")
            while True:
                en = next(en_lines, None)
                ja = next(ja_lines, None)
                if en is None and ja is None:
                    return
                if en is None or ja is None:
                    raise ValueError(f"line count differs in {Path(path).name}")
                yield en.rstrip("\r\n"), ja.rstrip("\r\n")


def read_tsv_tar(path, members: list[str], en_col: int, ja_col: int) -> Iterator[tuple[str, str]]:
    need = max(en_col, ja_col) + 1
    with tarfile.open(path, "r:gz") as tf:
        for name in members:
            fobj = tf.extractfile(tf.getmember(name))
            lines = io.TextIOWrapper(fobj, encoding="utf-8", errors="replace", newline="\n")
            for line in lines:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < need:
                    continue
                yield parts[en_col], parts[ja_col]


def best_results(result_paths: list[str]) -> dict[int, dict]:
    first_ok: dict[int, dict] = {}
    last: dict[int, dict] = {}
    for path in result_paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                rid = record["id"]
                last[rid] = record
                if record.get("error") is None and record.get("finish_reason") == "stop":
                    first_ok.setdefault(rid, record)
    return {rid: first_ok.get(rid, record) for rid, record in last.items()}


def lyric_pairs(song: dict, result: dict | None) -> tuple[list[tuple[list[str], list[str]]], collections.Counter]:
    counter = collections.Counter()
    if result is None:
        counter["no_result"] += 1
        return [], counter
    if result.get("error") is not None:
        counter["http_error"] += 1
        return [], counter
    if result.get("finish_reason") != "stop":
        counter["blocked"] += 1
        return [], counter
    extracted = extract_lines(result.get("raw_response"), len(song["lines"]))
    if extracted["lines"] is None:
        counter["unaligned"] += 1
        return [], counter

    src_lines = song["lines"]
    tgt_lines = extracted["lines"]

    segments: list[tuple[list[str], list[str]]] = []
    run_src: list[str] = []
    run_tgt: list[str] = []
    for src, tgt in zip(src_lines, tgt_lines):
        if has_special(src) or has_special(tgt):
            counter["lines_in"] += 1
            counter["special"] += 1
            if run_src:
                segs, sub = split_song(run_src, run_tgt)
                segments.extend(segs)
                counter.update(sub)
                run_src, run_tgt = [], []
            continue
        run_src.append(src)
        run_tgt.append(tgt)
    if run_src:
        segs, sub = split_song(run_src, run_tgt)
        segments.extend(segs)
        counter.update(sub)
    return segments, counter
