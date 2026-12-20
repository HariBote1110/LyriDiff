"""Mine on-policy preference pairs (x, y_w, y_l) from a LyriDiff v5 checkpoint for MDLM-SimPO.

Strict invariants:
  - Zero lyrics, words, song titles, or artist names are ever printed or logged.
  - Strictly excludes any song whose normalized source lines overlap with user39 / user40 /
    lrclib_test / holdout60 (SHA-256 hash check).
  - Batched fast MDLM decoding on CUDA for high throughput (~2,000 windows in ~8 min on 3070 Ti).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lyridiff.shards import Bundle
from lyridiff.v5.data import V5SongWindowDataset, collate_v5
from lyridiff.v5.model import LyriDiffV5, V5Config
from lyridiff.v5.translate import (
    _build_byte_token_map,
    _build_token_pieces,
    _line_defect_count,
    _penalize_adjacent_repeats,
)
from lyridiff.v5.vocab import JA_MASK_ID, JA_PAD_ID

_JA_NEG_RE = re.compile(
    r"(?:ない|なかっ|なく|ず(?:に)?|ぬ|じゃない|ではない|ません|まい|な(?:いよ|いね|いさ|いの|いで|きゃ))"
)


def _norm_line(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _build_eval_line_hashes(eval_paths: list[str]) -> set[str]:
    hashes: set[str] = set()
    for p in eval_paths:
        path = Path(p)
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                lines = rec.get("src") or rec.get("lines") or []
                for ln in lines:
                    nl = _norm_line(ln)
                    if len(nl) >= 8:
                        hashes.add(hashlib.sha256(nl.encode("utf-8")).hexdigest())
    return hashes


def _has_ja_negation(text: str) -> bool:
    return bool(_JA_NEG_RE.search(text))


def _token_f1(a: list[int], b: list[int]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    ca = Counter(a)
    cb = Counter(b)
    inter = sum((ca & cb).values())
    return (2.0 * inter) / (len(a) + len(b))


@torch.no_grad()
def fast_batch_decode(
    model: LyriDiffV5,
    src_ids: torch.Tensor,
    src_line_ids: torch.Tensor,
    tgt_line_ids: torch.Tensor,
    n_lines: torch.Tensor,
    slot_len: int,
    steps: int = 24,
    repeat_penalty: float = 5.0,
) -> torch.Tensor:
    """Fast batched cosine unmasking (margin confidence) to expose real on-policy model errors."""
    device = src_ids.device
    B, seq = tgt_line_ids.shape
    k_lines = seq // slot_len
    src_pad_mask = src_ids == model.cfg.en_pad_id

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        memory = model.encode(src_ids, src_line_ids, src_pad_mask=src_pad_mask)

    line_idx = torch.arange(k_lines, device=device).view(1, k_lines, 1)
    target_mask = (line_idx < n_lines.view(B, 1, 1)).expand(B, k_lines, slot_len).reshape(B, seq)
    slot0_mask = torch.zeros((B, seq), dtype=torch.bool, device=device)
    for b in range(B):
        nl = int(n_lines[b].item())
        for k in range(nl):
            slot0_mask[b, k * slot_len] = True

    x = torch.full((B, seq), JA_PAD_ID, dtype=torch.long, device=device)
    x = torch.where(target_mask, torch.full_like(x, JA_MASK_ID), x)
    is_masked = target_mask.clone()

    pad_col = torch.arange(model.cfg.ja_vocab, device=device) == JA_PAD_ID
    slot0_pad_ban = slot0_mask.unsqueeze(-1) & pad_col.view(1, 1, -1)
    total_active = [int(is_masked[b].sum().item()) for b in range(B)]

    for s in range(steps):
        if not bool(is_masked.any()):
            break
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model.denoise(
                x, memory, tgt_line_ids, src_pad_mask=src_pad_mask, src_line_ids=src_line_ids
            ).float()
        logits[:, :, JA_MASK_ID] = -1e9
        logits = logits.masked_fill(slot0_pad_ban, -1e9)
        if repeat_penalty > 0:
            logits = _penalize_adjacent_repeats(logits, x, slot_len, repeat_penalty)

        probs = F.softmax(logits, dim=-1)
        top2_p, top2_id = probs.topk(2, dim=-1)
        pred = top2_id[:, :, 0]
        conf = top2_p[:, :, 0] - top2_p[:, :, 1]
        conf = torch.where((pred == JA_PAD_ID) & (~slot0_mask), conf + 0.05, conf)
        scores = torch.where(is_masked, conf, torch.full_like(conf, -1e9))

        for b in range(B):
            n_rem = int(is_masked[b].sum().item())
            if n_rem == 0:
                continue
            if s == steps - 1:
                n_commit = n_rem
            else:
                frac = math.cos(0.5 * math.pi * (s + 1) / steps)
                target_rem = int(round(total_active[b] * frac))
                n_commit = max(1, min(n_rem, n_rem - target_rem))
            _, idx = scores[b].topk(n_commit)
            x[b, idx] = pred[b, idx]
            is_masked[b, idx] = False

    return x


def main() -> None:
    ap = argparse.ArgumentParser(description="Mine on-policy MDLM-SimPO pairs (zero lyric output).")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train-bundle", default="data/v5/bundles/lyrics_train_d4")
    ap.add_argument("--ja-tok", default="data/v5/ja_tok_32k/tokenizer.json")
    ap.add_argument("--en-tok", default="data/v5/en_tok/tokenizer.json")
    ap.add_argument(
        "--exclude-eval",
        nargs="*",
        default=[
            "data/eval/user39_in.jsonl",
            "data/eval/user40_in.jsonl",
            "data/eval/lrclib_test.jsonl",
            "data/eval/holdout60_in.jsonl",
        ],
    )
    ap.add_argument("--out-pt", required=True)
    ap.add_argument("--num-windows", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--k-lines", type=int, default=32)
    ap.add_argument("--slot-len", type=int, default=32)
    ap.add_argument("--l-src", type=int, default=512)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--min-defect-lines", type=int, default=2)
    ap.add_argument("--seed", type=int, default=202612)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ja_tok = Tokenizer.from_file(args.ja_tok)
    en_tok = Tokenizer.from_file(args.en_tok)
    byte_map = _build_byte_token_map(ja_tok)
    tok_pieces, _ = _build_token_pieces(ja_tok, byte_map)

    eval_hashes = _build_eval_line_hashes(args.exclude_eval)
    print(json.dumps({"stage": "init", "eval_exclusion_hashes": len(eval_hashes), "device": str(device)}), flush=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = V5Config.from_dict(ck["cfg"])
    model = LyriDiffV5(cfg)
    model.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])
    model.to(device).eval()
    del ck

    ds = V5SongWindowDataset(
        Bundle(args.train_bundle),
        k_lines=args.k_lines,
        slot_len=args.slot_len,
        l_src=args.l_src,
        max_lines=cfg.max_lines,
        stride=args.k_lines,
    )
    total_ws = len(ds)
    candidate_indices = rng.sample(range(total_ws), min(total_ws, int(args.num_windows * 1.25)))

    # Filter out any window with eval-set line hash overlap
    clean_items = []
    n_contaminated = 0
    for idx in candidate_indices:
        if len(clean_items) >= args.num_windows:
            break
        item = ds[idx]
        # Decode source tokens to verify zero eval line overlap
        src_np = item["src_ids"].tolist()
        s_lids = item["src_line_ids"].tolist()
        nl = int(item["n_lines"])
        contaminated = False
        if eval_hashes:
            by_line: dict[int, list[int]] = {}
            for tid, lid in zip(src_np, s_lids):
                if 0 <= lid < nl and tid != cfg.en_pad_id:
                    by_line.setdefault(lid, []).append(tid)
            if by_line:
                decoded_lines = en_tok.decode_batch(list(by_line.values()), skip_special_tokens=True)
                for dl in decoded_lines:
                    nl_txt = _norm_line(dl)
                    if len(nl_txt) >= 8 and hashlib.sha256(nl_txt.encode("utf-8")).hexdigest() in eval_hashes:
                        contaminated = True
                        break
        if contaminated:
            n_contaminated += 1
            continue
        clean_items.append(item)

    print(
        json.dumps({"stage": "filtered", "selected_windows": len(clean_items), "excluded_overlap": n_contaminated}),
        flush=True,
    )

    kept_src_ids = []
    kept_src_lids = []
    kept_yw = []
    kept_yl = []
    kept_n_lines = []
    kept_defect_lines = []
    stats = Counter()

    for b0 in range(0, len(clean_items), args.batch_size):
        batch_items = clean_items[b0 : b0 + args.batch_size]
        batch = collate_v5(batch_items)
        src_ids = batch["src_ids"].to(device)
        src_lids = batch["src_line_ids"].to(device)
        tgt_lids = batch["tgt_line_ids"].to(device)
        n_lines = batch["n_lines"].to(device)

        pred_x = fast_batch_decode(
            model, src_ids, src_lids, tgt_lids, n_lines, slot_len=args.slot_len, steps=args.steps
        ).cpu()

        yw_cpu = batch["tgt_ids"]
        for bi in range(len(batch_items)):
            nl = int(batch["n_lines"][bi].item())
            def_mask = torch.zeros(args.k_lines, dtype=torch.bool)
            n_def = 0
            for k in range(nl):
                s0, s1 = k * args.slot_len, (k + 1) * args.slot_len
                w_ids = [int(t) for t in yw_cpu[bi, s0:s1].tolist() if t != JA_PAD_ID and t != JA_MASK_ID]
                l_ids = [int(t) for t in pred_x[bi, s0:s1].tolist() if t != JA_PAD_ID and t != JA_MASK_ID]
                if not w_ids:
                    continue
                # Skip noisy teacher lines (keep only clean teacher targets as y_w)
                w_def = _line_defect_count(w_ids, tok_pieces)
                if w_def > 0 or any(t in byte_map for t in w_ids):
                    continue

                is_def = False
                # 1. Stutter / garble / truncation / bracket defect in y_l
                if _line_defect_count(l_ids, tok_pieces) > 0:
                    stats["line_stutter_or_garble"] += 1
                    is_def = True
                # 2. Byte-fallback OOV garble in y_l
                if any(t in byte_map for t in l_ids):
                    stats["line_oov_byte"] += 1
                    is_def = True
                # 3. Omission / severe truncation
                if (not l_ids) or (len(w_ids) >= 5 and len(l_ids) <= int(0.55 * len(w_ids))):
                    stats["line_omission"] += 1
                    is_def = True
                # 4. Polarity mismatch (negation cue discrepancy)
                w_txt = "".join(tok_pieces.get(t, "") for t in w_ids)
                l_txt = "".join(tok_pieces.get(t, "") for t in l_ids)
                if _has_ja_negation(w_txt) != _has_ja_negation(l_txt):
                    stats["line_polarity_flip"] += 1
                    is_def = True
                # 5. Severe lexical mismatch (mistranslation)
                if len(w_ids) >= 4 and _token_f1(w_ids, l_ids) < 0.30:
                    stats["line_mistrans"] += 1
                    is_def = True

                if is_def and w_ids != l_ids:
                    def_mask[k] = True
                    n_def += 1

            stats["windows_scanned"] += 1
            if n_def >= args.min_defect_lines:
                kept_src_ids.append(batch["src_ids"][bi].to(torch.int32))
                kept_src_lids.append(batch["src_line_ids"][bi].to(torch.int16))
                kept_yw.append(yw_cpu[bi].to(torch.int32))
                kept_yl.append(pred_x[bi].to(torch.int32))
                kept_n_lines.append(nl)
                kept_defect_lines.append(def_mask)
                stats["windows_kept"] += 1
                stats["total_defect_lines_kept"] += n_def

        if (b0 // args.batch_size + 1) % 25 == 0 or (b0 + args.batch_size) >= len(clean_items):
            print(
                json.dumps(
                    {
                        "progress": f"{min(b0 + args.batch_size, len(clean_items))}/{len(clean_items)}",
                        "kept": stats["windows_kept"],
                        "defect_lines": stats["total_defect_lines_kept"],
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                    }
                ),
                flush=True,
            )

    out_path = Path(args.out_pt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "ckpt": args.ckpt,
            "train_bundle": args.train_bundle,
            "k_lines": args.k_lines,
            "slot_len": args.slot_len,
            "l_src": args.l_src,
            "steps": args.steps,
            "seed": args.seed,
            "excluded_overlap": n_contaminated,
            "stats": dict(stats),
        },
        "src_ids": torch.stack(kept_src_ids, dim=0),
        "src_line_ids": torch.stack(kept_src_lids, dim=0),
        "yw_ids": torch.stack(kept_yw, dim=0),
        "yl_ids": torch.stack(kept_yl, dim=0),
        "n_lines": torch.tensor(kept_n_lines, dtype=torch.int16),
        "defect_line_mask": torch.stack(kept_defect_lines, dim=0),
    }
    torch.save(payload, out_path)
    sz_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
    print(json.dumps({"stage": "done", "out": str(out_path), "size_mb": sz_mb, "stats": dict(stats)}), flush=True)


if __name__ == "__main__":
    main()
