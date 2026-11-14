"""一般の英日対訳コーパスを整形し、重複を除いて TSV に書き出す。

出力は `<out-dir>/<corpus>.train.tsv` と `<corpus>.val.tsv`（1 行 = 正規化した原文 TAB 正規化した訳文）。
JESC は公式の train 分割だけを使う（dev・test は使わない）。
サマリ JSON には件数・アーカイブの SHA-256・所要秒だけを書き、本文は書かない。
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from lyridiff import prep

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = "/Volumes/ExtendSSD-W/LyriDiff/data/general/raw"
DEFAULT_OUT_DIR = "/Volumes/ExtendSSD-W/LyriDiff/data/general/clean"
DEFAULT_SUMMARY = REPO_ROOT / "corpus_research" / "notes" / "raw" / "general_prep.json"
DEFAULT_CORPORA = ("jesc", "tatoeba", "kftt", "wikimatrix")

ARCHIVES = {
    "jesc": "jesc_split.tar.gz",
    "tatoeba": "tatoeba.zip",
    "kftt": "kftt.zip",
    "wikimatrix": "wikimatrix.zip",
}
JESC_MEMBERS = ["split/train"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pairs(corpus: str, path: Path):
    if corpus == "jesc":
        return prep.read_tsv_tar(path, JESC_MEMBERS, 0, 1)
    return prep.read_moses_zip(path)


def _new_stats(archive: str, sha256: str) -> dict:
    return {
        "archive": archive,
        "sha256": sha256,
        "read": 0,
        "kept_train": 0,
        "kept_val": 0,
        "dropped": {reason: 0 for reason in prep.GENERAL_REASONS},
        "duplicates": 0,
        "wall_seconds": 0.0,
    }


def _process(corpus, raw_dir, out_dir, max_chars, seen):
    archive = ARCHIVES[corpus]
    path = raw_dir / archive
    started = time.monotonic()
    stats = _new_stats(archive, _sha256(path))
    train_path = out_dir / f"{corpus}.train.tsv"
    val_path = out_dir / f"{corpus}.val.tsv"
    with open(train_path, "w", encoding="utf-8", newline="\n") as train_f, \
            open(val_path, "w", encoding="utf-8", newline="\n") as val_f:
        for en, ja in _pairs(corpus, path):
            stats["read"] += 1
            en = prep.normalise_text(en)
            ja = prep.normalise_text(ja)
            reason = prep.general_drop_reason(en, ja, max_chars)
            if reason is not None:
                stats["dropped"][reason] += 1
                continue
            key = prep.pair_key(en, ja)
            if key in seen:
                stats["duplicates"] += 1
                continue
            seen.add(key)
            if prep.is_val_pair(key):
                val_f.write(f"{en}\t{ja}\n")
                stats["kept_val"] += 1
            else:
                train_f.write(f"{en}\t{ja}\n")
                stats["kept_train"] += 1
    stats["wall_seconds"] = round(time.monotonic() - started, 1)
    return stats


def _totals(corpora: dict) -> dict:
    totals = {
        "read": 0,
        "kept_train": 0,
        "kept_val": 0,
        "dropped": {reason: 0 for reason in prep.GENERAL_REASONS},
        "duplicates": 0,
    }
    for stats in corpora.values():
        for key in ("read", "kept_train", "kept_val", "duplicates"):
            totals[key] += stats[key]
        for reason, count in stats["dropped"].items():
            totals["dropped"][reason] += count
    return totals


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--corpora", nargs="+", default=list(DEFAULT_CORPORA), choices=sorted(ARCHIVES))
    parser.add_argument("--max-chars", type=int, default=200)
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    args = parser.parse_args(argv)

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    summary_path = Path(args.summary)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    seen: set[bytes] = set()
    corpora = {}
    for corpus in args.corpora:
        corpora[corpus] = _process(corpus, raw_dir, out_dir, args.max_chars, seen)

    totals = _totals(corpora)
    summary = {
        "max_chars": args.max_chars,
        "corpora": corpora,
        "totals": totals,
        "wall_seconds": round(time.monotonic() - started, 1),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(totals, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
