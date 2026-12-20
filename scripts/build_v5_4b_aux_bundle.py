"""Build unified auxiliary bundle `data/v5/bundles/v5_4b_aux` for LyriDiff v5.4-B.

Combines:
  1. Clean 8,000-song hard-mined real bundle (`data/v5/bundles/v5_4_hard_real`)
  2. 1,200 100%-original synthetic contrastive songs targeting v5.4-A residual High defects:
     - Polarity & double-negation / subordinate-clause negation minimal pairs
     - OOV Katakana loanwords, proper nouns & non-lexical interjections (case-varied)
     - Time units, numbers & parenthesized countdowns
     - Low-frequency colors & mineral shades
     - Omission/truncation & Japanese sokuon/inflection preservation
     - Voice, causative & cooperative verb contrast

Strictly verifies zero line overlap with `data/eval/user39_in.jsonl` and never logs lyric text.

Usage:
  PYTHONPATH=. .venv/bin/python scripts/build_v5_4b_aux_bundle.py
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from lyridiff.shards import Bundle, write_bundle
from scripts.build_v5_3_hardfix_bundle import (
    ANTI_COLLAPSE_BLOCKS,
    COLOR_MINERAL_LINES,
    IDIOM_MULTICLAUSE_LINES,
    OMISSION_COMPLETION_LINES,
    OOV_LOANWORD_LINES,
    POLARITY_PAIRS,
    TIME_NUM_LINES,
    VOICE_ROLE_PAIRS,
    _apply_case,
)

# Extra 100% original minimal pairs directly targeting v5.4-A High defects
EXTRA_POLARITY_PAIRS: list[tuple[tuple[str, str], tuple[str, str]]] = [
    # Double negation / "nothing holding me back" class (never flip to "nothing can't stop me")
    (("There is nothing holding me back tonight", "今夜、僕を引き止めるものは何もない"),
     ("Everything is holding me back tonight", "今夜、すべてのものが僕を引き止めている")),
    (("Nothing can stop us from crossing the bridge", "僕らが橋を渡るのを止められるものは何もない"),
     ("Everything stops us from crossing the bridge", "すべてのものが僕らが橋を渡るのを止めている")),
    (("Nothing stands in the way of our journey", "僕らの旅路を阻むものは何もない"),
     ("Something stands in the way of our journey", "何かが僕らの旅路を阻んでいる")),
    (("Nobody can keep me from reaching the shore", "僕が岸に辿り着くのを阻める人は誰もいない"),
     ("Someone keeps me from reaching the shore", "誰かが僕が岸に辿り着くのを阻んでいる")),
    (("There is no wall left to hold us down", "僕らを抑えつける壁はもう残っていない"),
     ("There is still a wall that holds us down", "僕らを抑えつける壁がまだ残っている")),
    # Temporal/subordinate negation ("until the day X don't Y")
    (("Until the day the waves don't crash anymore", "波がもう砕けなくなるその日まで"),
     ("Until the day the waves crash on the shore", "波が岸に砕け散るその日まで")),
    (("Until the night the lanterns don't flicker", "ランタンが揺らめかなくなるその夜まで"),
     ("Until the night the lanterns flicker bright", "ランタンが明るく揺らめくその夜まで")),
    (("Wait until the wind doesn't howl outside", "外で風が唸らなくなるまで待っていて"),
     ("Wait until the wind howls through the pines", "松林を風が吹き抜けるまで待っていて")),
    (("Keep walking till the shadows don't follow", "影が追ってこなくなるまで歩き続けろ"),
     ("Keep walking while the shadows still follow", "影がまだ追ってくるあいだ歩き続けろ")),
    # Negative prefix adjectives & prepositional antonyms
    (("As if the whole memory were unreal", "まるでその記憶すべてが非現実であるかのように"),
     ("As if the whole memory were completely real", "まるでその記憶すべてが完全に現実であるかのように")),
    (("Unheard voices drifting across the harbor", "港の向こうへ漂う誰にも聞こえない声"),
     ("Clear voices drifting across the harbor", "港の向こうへ漂う澄んだ声")),
    (("Staying outside the gate in the quiet snow", "静かな雪の中で門の外側に留まっている"),
     ("Staying inside the gate out of the snow", "雪を避けて門の内側に留まっている")),
    (("Accepted being outside the bright circle", "明るい輪の外側にいることを受け入れた"),
     ("Accepted being inside the bright circle", "明るい輪の内側にいることを受け入れた")),
    (("Down to the quiet seabed below the reef", "サンゴ礁の下の静かな海底へと"),
    ("Up to the sunlit surface above the reef", "サンゴ礁の上の陽が差す海面へと")),
]

EXTRA_OOV_INTERJECTION_LINES: list[tuple[str, str]] = [
    # Scientific / photographic / artistic / mineral loanwords
    ("Photogram", "フォトグラム"),
    ("photogram", "フォトグラム"),
    ("Stereoscope", "ステレオスコープ"),
    ("stereoscope", "ステレオスコープ"),
    ("Spectrogram", "スペクトログラム"),
    ("spectrogram", "スペクトログラム"),
    ("Hologram", "ホログラム"),
    ("hologram", "ホログラム"),
    ("Tourmaline", "トルマリン"),
    ("tourmaline", "トルマリン"),
    ("Chalcedony", "カルセドニー"),
    ("chalcedony", "カルセドニー"),
    ("Chrysocolla", "クリソコラ"),
    ("Malachite", "マラカイト"),
    ("Lapis lazuli", "ラピスラズリ"),
    ("Periwinkle", "ペリウィンクル"),
    ("Brocade", "ブロケード"),
    ("Filigree", "フィリグリー"),
    ("Vignette", "ヴィネット"),
    ("Silhouette", "シルエット"),
    ("A pale tourmaline glowing beneath the water", "水面の下で淡く光るトルマリン"),
    ("Reflected through a clear stereoscope lens", "澄んだステレオスコープのレンズに映されて"),
    ("Printed like a faded silver photogram", "色褪せた銀色のフォトグラムのように焼き付けられて"),
    # Proper nouns (preserve leading and trailing syllables faithfully)
    ("Hannah waited quietly beside the train platform", "ハンナは駅のホームのそばで静かに待っていた"),
    ("Mona smiled softly under the streetlamp", "モナは街灯の下でそっと微笑んだ"),
    ("Laura carried a paper parcel through the mist", "ローラは霧の中を紙包みを抱えて歩いた"),
    ("Sonia listened closely to the harbor bells", "ソニアは港の鐘の音にじっと耳を澄ませた"),
    ("The porter spoke softly but I missed every word", "ポーターは静かに話したが一言も聞き取れなかった"),
    ("The usher guided us toward the balcony seats", "案内係は僕らをバルコニー席へと導いた"),
    # Non-lexical interjections (preserve sigh vs laugh vs vocalization)
    ("(Sighhh)", "（はぁ…）"),
    ("(Aahhhh)", "（あぁ…）"),
    ("(Oohhhh)", "（うぅ…）"),
    ("(Mmmhhh)", "（んぅ…）"),
    ("Whoa~", "ウォー…"),
    ("Ooh, ooh, ooh-ooh", "ウー、ウー、ウウー"),
    ("La, la, la-la-la", "ラ、ラ、ラララ"),
    ("Hehe", "へへ"),
    ("Haha", "ハハ"),
]

# Extra Japanese inflection / sokuon / particle integrity pairs (no broken endings)
EXTRA_MORPH_INTEGRITY_LINES: list[tuple[str, str]] = [
    ("Her gentle eyes held a quiet spark", "彼女の優しい瞳には静かな輝きが宿っていた"),
    ("My old lantern held a steady flame", "古いランタンには確かな炎が宿っていた"),
    ("Stay along these quiet coastal roads", "この静かな海辺の道にとどまってくれ"),
    ("The distant echo fades away again", "遠い残響がまた遠ざかっていく"),
    ("I keep stumbling forward through the mist", "霧の中をつまずきながら前へ進んでいく"),
    ("I'll never leave you all alone tonight", "今夜、決して君を一人きりにしたりしない"),
    ("Just knowing you are beside me is enough", "君がそばにいると知るだけで十分だ"),
    ("Since we said our quiet goodbyes at dusk", "黄昏に静かな別れを告げてから"),
    ("Each step I take lights up the stone path", "一歩踏み出すごとに石畳の道が照らされる"),
    ("Fly high above the silver crescent moon", "銀色の三日月を越えて高く飛ぼう"),
    ("Follow the narrow path toward the harbor", "港へと続く細い道を辿って"),
    ("Searching for something I could never see", "決して目に見えない何かを探し求めて"),
    ("Until the frost melts away in spring", "春に霜が溶け去るその日まで"),
    ("This old harbor town brings my spirits down", "この古い港町は僕を落ち込ませる"),
    ("Look back and notice how far we have come", "振り返って僕らがどれだけ遠くまで来たか気づく"),
    ("Where did the paper lantern drift tonight?", "今夜、紙のランタンはどこへ漂っていったの？"),
]

RE_NORM = re.compile(r"[^a-z0-9]+")


def norm_line(s: str) -> str:
    return RE_NORM.sub(" ", s.lower()).strip()


def load_eval_fps(eval_jsonl: Path) -> set[str]:
    fps: set[str] = set()
    if not eval_jsonl.exists():
        return fps
    with open(eval_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            for s in obj.get("src", []):
                nl = norm_line(s)
                if len(nl) >= 12:
                    fps.add(nl)
    return fps


def generate_contrast_songs(seed: int = 5402) -> list[dict]:
    rng = random.Random(seed)
    songs: list[dict] = []
    all_pol = POLARITY_PAIRS + EXTRA_POLARITY_PAIRS
    all_oov = OOV_LOANWORD_LINES + EXTRA_OOV_INTERJECTION_LINES

    # 1. Polarity & double-negation contrastive (300 songs, 24 lines)
    for i in range(300):
        chosen = rng.sample(all_pol, 12)
        mode = ["orig", "lower", "orig", "sentence", "upper"][i % 5]
        src, tgt = [], []
        for p1, p2 in chosen:
            order = (p1, p2) if rng.random() < 0.5 else (p2, p1)
            for en, ja in order:
                src.append(_apply_case(en, mode))
                tgt.append(ja)
        songs.append({"src": src, "tgt": tgt})

    # 2. OOV Katakana, Proper Nouns & Interjections (220 songs, 24 lines)
    for i in range(220):
        chosen = rng.sample(all_oov, 24)
        mode = ["orig", "lower", "orig", "sentence", "upper"][i % 5]
        songs.append({
            "src": [_apply_case(en, mode) for en, _ in chosen],
            "tgt": [ja for _, ja in chosen],
        })

    # 3. Japanese Morph/Sokuon/Particle Integrity + Omission Prevention (200 songs, 24 lines)
    morph_pool = OMISSION_COMPLETION_LINES + EXTRA_MORPH_INTEGRITY_LINES
    for i in range(200):
        chosen = rng.sample(morph_pool, 24)
        mode = ["orig", "lower", "orig", "sentence"][i % 4]
        songs.append({
            "src": [_apply_case(en, mode) for en, _ in chosen],
            "tgt": [ja for _, ja in chosen],
        })

    # 4. Voice, Causative & Cooperative Contrast (160 songs, 24 lines)
    for i in range(160):
        chosen = rng.sample(VOICE_ROLE_PAIRS, 12)
        mode = ["orig", "lower", "orig", "sentence"][i % 4]
        src, tgt = [], []
        for p1, p2 in chosen:
            order = (p1, p2) if rng.random() < 0.5 else (p2, p1)
            for en, ja in order:
                src.append(_apply_case(en, mode))
                tgt.append(ja)
        songs.append({"src": src, "tgt": tgt})

    # 5. Time Units, Numbers & Countdowns (120 songs, 24 lines)
    for i in range(120):
        chosen = rng.sample(TIME_NUM_LINES, 24)
        mode = ["orig", "lower", "sentence", "upper", "orig"][i % 5]
        songs.append({
            "src": [_apply_case(en, mode) for en, _ in chosen],
            "tgt": [ja for _, ja in chosen],
        })

    # 6. Colors & Mineral Shades (100 songs, 24 lines)
    for i in range(100):
        chosen = rng.sample(COLOR_MINERAL_LINES, 24)
        mode = ["orig", "lower", "sentence", "orig"][i % 4]
        songs.append({
            "src": [_apply_case(en, mode) for en, _ in chosen],
            "tgt": [ja for _, ja in chosen],
        })

    # 7. Anti-Collapse + Idioms (100 songs, 24 lines)
    for i in range(100):
        if i % 2 == 0:
            b1 = ANTI_COLLAPSE_BLOCKS[i % len(ANTI_COLLAPSE_BLOCKS)]
            b2 = ANTI_COLLAPSE_BLOCKS[(i + 1) % len(ANTI_COLLAPSE_BLOCKS)]
            om = rng.sample(EXTRA_MORPH_INTEGRITY_LINES, 8)
            chosen = b1 + om + b2
        else:
            chosen = rng.sample(IDIOM_MULTICLAUSE_LINES, 24)
        mode = ["orig", "lower", "orig", "sentence"][i % 4]
        songs.append({
            "src": [_apply_case(en, mode) for en, _ in chosen],
            "tgt": [ja for _, ja in chosen],
        })

    return songs


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    real_bundle_path = root / "data/v5/bundles/v5_4_hard_real"
    out_bundle_path = root / "data/v5/bundles/v5_4b_aux"
    en_tok = Tokenizer.from_file(str(root / "data/v5/en_tok/tokenizer.json"))
    ja_tok = Tokenizer.from_file(str(root / "data/v5/ja_tok_32k/tokenizer.json"))
    eval_fps = load_eval_fps(root / "data/eval/user39_in.jsonl")

    real_b = Bundle(real_bundle_path)
    synth_songs = generate_contrast_songs(seed=5402)

    # Verify zero overlap between synthetic lines and user39_in.jsonl
    overlap_lines = 0
    for s in synth_songs:
        for line in s["src"]:
            nl = norm_line(line)
            if len(nl) >= 12 and nl in eval_fps:
                overlap_lines += 1
    assert overlap_lines == 0, f"Synthetic overlap detected: {overlap_lines}"

    # Tokenize synthetic songs
    synth_encoded: list[tuple[list[np.ndarray], list[np.ndarray]]] = []
    for s in synth_songs:
        src_encs = en_tok.encode_batch(s["src"])
        tgt_encs = ja_tok.encode_batch(s["tgt"])
        src_arrs = [np.asarray(e.ids, dtype=np.int32) for e in src_encs]
        tgt_arrs = [np.asarray(e.ids, dtype=np.int32) for e in tgt_encs]
        synth_encoded.append((src_arrs, tgt_arrs))

    # Deterministic interleaved order of 8,000 real + 1,200 synthetic songs
    rng = np.random.default_rng(5402)
    index_tags = [("real", j) for j in range(real_b.n_songs)] + [("synth", j) for j in range(len(synth_encoded))]
    perm = rng.permutation(len(index_tags))

    def song_iter():
        for idx in perm:
            kind, j = index_tags[int(idx)]
            if kind == "real":
                a, e = real_b.song_slice(j)
                yield ([real_b.src_line(k) for k in range(a, e)], [real_b.tgt_line(k) for k in range(a, e)])
            else:
                yield synth_encoded[j]

    meta = {
        "format": real_b.meta.get("format", "v5_dual_modernbert"),
        "en_model": real_b.meta.get("en_model", "answerdotai/ModernBERT-base"),
        "en_vocab_size": real_b.meta.get("en_vocab_size", 50368),
        "ja_tok_sha256": real_b.meta.get("ja_tok_sha256", ""),
        "ja_vocab_size": real_b.meta.get("ja_vocab_size", 32768),
        "selection": "v5_4b_aux_8000real_1200contrast",
        "real_songs": real_b.n_songs,
        "synth_songs": len(synth_encoded),
        "seed": 5402,
    }
    out_meta = write_bundle(out_bundle_path, song_iter(), meta=meta)
    dt = time.perf_counter() - t0
    print(json.dumps({
        "elapsed_sec": round(dt, 1),
        "real_songs": real_b.n_songs,
        "synth_songs": len(synth_encoded),
        "synth_overlap_lines": overlap_lines,
        "out_bundle": str(out_bundle_path),
        "bundle_meta": {
            "n_songs": out_meta["n_songs"],
            "n_lines": out_meta["n_lines"],
            "n_src_tokens": out_meta["n_src_tokens"],
            "n_tgt_tokens": out_meta["n_tgt_tokens"],
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
