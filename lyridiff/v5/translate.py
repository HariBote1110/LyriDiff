"""MDLM inference / translation script for LyriDiff v5 (Dual-ModernBERT).

Supports:
  - Fixed-canvas iterative unmasking (margin / prob confidence, pad_first, two-sided repeat penalty)
  - Gibbs-style non-adjacent text-only remasking with adjacent-duplicate prioritization
  - Line-level polishing of empty / stuttering / low-confidence lines
  - Sliding-window context conditioning (`--ctx`) or balanced chunking (`--balanced-chunks`)
  - Song-wide repeated-line deduplication, LRC timestamp stripping, and doubled-punctuation cleanup
  - JSONL input/output compatible with existing LyriDiff eval / review tools (never prints lyrics to stdout)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from lyridiff.v5.data import pack_v5_source
from lyridiff.v5.model import LyriDiffV5, V5Config
from lyridiff.v5.vocab import JA_MASK_ID, JA_PAD_ID, ORIG_EN_MODEL

_TIMESTAMP_RE = re.compile(r"^(?:\s*\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]\s*)+")
_DOUBLED_PUNCT_RE = re.compile(r"[、。]{2,}")
_BYTE_TOK_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
_PARTICLE_BOUNDARY_CHARS = frozenset("のをにはがでとへもだ")
_DBL_FN_EXACT = frozenset(
    {"の", "を", "に", "は", "が", "で", "と", "へ", "も", "て", "た", "だ", "な", "る", "する", "いる", "ある"}
)
_STRICT_CASE_PARTICLES = frozenset({"が", "を", "に", "で", "へ", "と", "は", "も", "の"})
_ILLEGAL_PARTICLE_PAIRS = frozenset(
    {
        ("が", "に"),
        ("が", "を"),
        ("が", "で"),
        ("が", "へ"),
        ("を", "に"),
        ("を", "が"),
        ("を", "は"),
        ("を", "で"),
        ("を", "と"),
        ("を", "へ"),
        ("に", "を"),
        ("に", "が"),
        ("は", "を"),
        ("は", "の"),
        ("が", "の"),
        ("を", "の"),
        ("で", "から"),
    }
)
_ILLEGAL_SUFFIX_PARTICLE_PAIRS = frozenset(
    {
        ("は", "の"),
        ("が", "の"),
        ("を", "の"),
        ("が", "に"),
        ("が", "を"),
        ("を", "に"),
        ("を", "が"),
        ("を", "は"),
        ("を", "で"),
        ("を", "と"),
        ("を", "へ"),
        ("は", "を"),
    }
)
_STUTTER_AUX_EXACT = frozenset(
    {
        "ていた", "ている", "てる", "てた", "ない", "なかった",
        "から", "けど", "のに", "ので", "して", "した",
        "れる", "られる", "かもしれない", "だろう", "ように",
    }
)
_INCOMPLETE_END_RE = re.compile(
    r"(?:[っゃゅょぁぃぅぇぉ、,]|てい|でい|なかっ|しまっ|かもしれ|だろうと|ようにと|[はがを]の|だっ|てしま|なけれ)$"
)
_SUBSTR_STUTTER_RE = re.compile(
    r"(?:るする|れれる|れられ|られられ|させさせ|てるる|れたた|てたた|だったた|たかったた|ないない|れるれる|ていいる|ていてい|ているいる|するする|のの|をを|にに|がが|でで|とと|もも|てて|たた|だだ|なな|るる|れれ)"
)
_MULTI_CHAR_DUP_RE = re.compile(r"([\u4e00-\u9fff][\u3040-\u309f\u4e00-\u9fff]{1,5})\1")
_TRIPLE_CHUNK_RE = re.compile(r"(.{2,6})\1{2,}")
_DBL_KANJI_RE = re.compile(r"([\u4e00-\u9fff])\1")
_BRACKET_PAIRS: tuple[tuple[str, str], ...] = (("[", "]"), ("(", ")"), ("（", "）"))


def _build_byte_token_map(ja_tok: Tokenizer) -> dict[int, int]:
    """Map SentencePiece/Unigram <0xXX> byte-fallback token IDs to byte values (0..255)."""
    out: dict[int, int] = {}
    for tok, tid in ja_tok.get_vocab().items():
        m = _BYTE_TOK_RE.match(tok)
        if m:
            out[int(tid)] = int(m.group(1), 16)
    return out


def _invalid_utf8_positions(
    x_row: list[int],
    target_mask_row: list[bool],
    slot_len: int,
    byte_map: dict[int, int],
) -> list[int]:
    """Return grid positions belonging to invalid UTF-8 <0xXX> byte runs (which decode to U+FFFD)."""
    if not byte_map:
        return []
    bad: list[int] = []
    n_slots = len(x_row) // slot_len
    for k in range(n_slots):
        base = k * slot_len
        run_pos: list[int] = []
        run_bytes: list[int] = []
        for off in range(slot_len):
            p = base + off
            tid = x_row[p]
            if target_mask_row[p] and tid in byte_map:
                run_pos.append(p)
                run_bytes.append(byte_map[tid])
            elif run_pos:
                try:
                    bytes(run_bytes).decode("utf-8")
                except UnicodeDecodeError:
                    bad.extend(run_pos)
                run_pos.clear()
                run_bytes.clear()
        if run_pos:
            try:
                bytes(run_bytes).decode("utf-8")
            except UnicodeDecodeError:
                bad.extend(run_pos)
    return bad


def _build_token_pieces(ja_tok: Tokenizer, byte_map: dict[int, int]) -> tuple[dict[int, str], dict[str, int]]:
    """Build tid->decoded piece map (excluding byte/special tokens) and closing-bracket token IDs."""
    pieces: dict[int, str] = {}
    close_ids: dict[str, int] = {}
    special = {JA_PAD_ID, JA_MASK_ID}
    vocab = ja_tok.get_vocab()
    for tok, tid in vocab.items():
        tid_i = int(tid)
        if tid_i in special or tid_i in byte_map:
            continue
        if tok.startswith("<") and tok.endswith(">"):
            continue
        s = tok.replace("▁", "")
        if s:
            pieces[tid_i] = s
            for _, cl in _BRACKET_PAIRS:
                if s == cl and cl not in close_ids:
                    close_ids[cl] = tid_i
    return pieces, close_ids


def _is_token_pair_defect(sa: str, sb: str) -> bool:
    """Return True when adjacent token pieces form a particle collision, function-word dup, or morph stutter."""
    if not sa or not sb:
        return False
    if sa[-1] == sb[0] and sa[-1] in _PARTICLE_BOUNDARY_CHARS:
        return True
    if sa == sb and (sa in _DBL_FN_EXACT or sa in _STUTTER_AUX_EXACT):
        return True
    if sa == sb and (len(sa) >= 3 or (len(sa) >= 2 and any("\u4e00" <= ch <= "\u9fff" for ch in sa))):
        return True
    if (sa, sb) in _ILLEGAL_PARTICLE_PAIRS:
        return True
    if len(sb) == 1 and (sa[-1], sb) in _ILLEGAL_SUFFIX_PARTICLE_PAIRS:
        return True
    if sa.endswith("る") and sb in {"する", "した", "して", "される", "された"}:
        return True
    if sa.endswith(("れ", "られ")) and sb.startswith(("れ", "られ")):
        return True
    if sa.endswith("させ") and sb.startswith("させ"):
        return True
    if sa.endswith("いる") and sb in {"いる", "いた", "いて"}:
        return True
    if sa.endswith("ない") and sb in {"ない", "なかった"}:
        return True
    if sa.endswith("た") and sb in {"た", "たら", "たり"}:
        return True
    if sa.endswith("て") and sb in {"ている", "てる", "てた"}:
        return True
    if sa.endswith("な") and sb == "な":
        return True
    if sa[-1] == sb[0] and "\u4e00" <= sa[-1] <= "\u9fff":
        return True
    return False


def _dbl_fn_repair_positions(
    x_row: list[int],
    target_mask_row: list[bool],
    slot_len: int,
    tok_pieces: dict[int, str],
) -> list[tuple[int, int]]:
    """Find (grid_pos, banned_tid) for cross-token duplicated particles, collisions, and morph stutters."""
    repairs: list[tuple[int, int]] = []
    n_slots = len(x_row) // slot_len
    for k in range(n_slots):
        base = k * slot_len
        items: list[tuple[int, int, str]] = []
        for off in range(slot_len):
            p = base + off
            tid = x_row[p]
            if tid == JA_PAD_ID or tid == JA_MASK_ID:
                continue
            s = tok_pieces.get(tid, "")
            if s:
                items.append((p, tid, s))
        for i in range(len(items) - 1):
            _, _, sa = items[i]
            pb, tid_b, sb = items[i + 1]
            if not target_mask_row[pb]:
                continue
            if _is_token_pair_defect(sa, sb):
                repairs.append((pb, tid_b))
    return repairs


def _truncation_end_repairs(
    x_row: list[int],
    target_mask_row: list[bool],
    slot_len: int,
    tok_pieces: dict[int, str],
) -> list[tuple[int, int, int | None]]:
    """Find (last_pos, last_tid, next_pad_pos_or_none) for lines ending on incomplete stems/small-kana/comma."""
    repairs: list[tuple[int, int, int | None]] = []
    n_slots = len(x_row) // slot_len
    for k in range(n_slots):
        base = k * slot_len
        end = base + slot_len
        items: list[tuple[int, int, str]] = []
        for p in range(base, end):
            tid = x_row[p]
            if tid == JA_PAD_ID or tid == JA_MASK_ID:
                continue
            s = tok_pieces.get(tid, "")
            if s:
                items.append((p, tid, s))
        if not items:
            continue
        text = "".join(s for _, _, s in items)
        if _INCOMPLETE_END_RE.search(text):
            last_pos, last_tid, _ = items[-1]
            if not target_mask_row[last_pos]:
                continue
            next_pos = last_pos + 1
            pad_pos = next_pos if (next_pos < end and target_mask_row[next_pos] and x_row[next_pos] == JA_PAD_ID) else None
            repairs.append((last_pos, last_tid, pad_pos))
    return repairs


def _unclosed_bracket_repairs(
    x_row: list[int],
    target_mask_row: list[bool],
    slot_len: int,
    tok_pieces: dict[int, str],
) -> tuple[list[tuple[int, int]], list[tuple[int, str]]]:
    """Return (orphan_open_remasks[(pos, ban_tid)], missing_close_remasks[(pad_pos, close_char)])."""
    orphan_remasks: list[tuple[int, int]] = []
    close_remasks: list[tuple[int, str]] = []
    n_slots = len(x_row) // slot_len
    for k in range(n_slots):
        base = k * slot_len
        end = base + slot_len
        items: list[tuple[int, int, str]] = []
        for p in range(base, end):
            tid = x_row[p]
            if tid == JA_PAD_ID or tid == JA_MASK_ID:
                continue
            items.append((p, tid, tok_pieces.get(tid, "")))
        if not items:
            continue
        text = "".join(s for _, _, s in items)
        last_pos, last_tid, last_s = items[-1]
        for op, cl in _BRACKET_PAIRS:
            if text.count(op) > text.count(cl):
                if last_s == op and target_mask_row[last_pos]:
                    orphan_remasks.append((last_pos, last_tid))
                else:
                    next_pos = last_pos + 1
                    if next_pos < end and target_mask_row[next_pos] and x_row[next_pos] == JA_PAD_ID:
                        close_remasks.append((next_pos, cl))
                break
    return orphan_remasks, close_remasks


def strip_line_timestamp(line: str) -> str:
    """Remove leading LRC timestamps (including colon-separated [mm:ss:xx]) and strip."""
    return _TIMESTAMP_RE.sub("", line).strip()


def clean_doubled_punct(line: str) -> str:
    """Collapse accidental doubled Japanese punctuation (、、, 。。, 、。, 。、) from parallel decoding."""
    return _DOUBLED_PUNCT_RE.sub(lambda m: "。" if "。" in m.group(0) else "、", line)


def _penalize_adjacent_repeats(
    logits: torch.Tensor,
    x: torch.Tensor,
    slot_len: int,
    penalty: float,
    dist2_penalty: float = 0.0,
) -> torch.Tensor:
    """Subtract penalty from logits matching already-committed neighbor non-PAD tokens within the same line."""
    if (penalty <= 0 and dist2_penalty <= 0) or logits.shape[1] < 2:
        return logits
    out = logits.clone()
    seq = logits.shape[1]
    pos = torch.arange(seq, device=logits.device)
    if penalty > 0:
        # Left neighbor: valid when dst pos % slot_len != 0
        same_line_left = (pos[1:] % slot_len) != 0
        nbr_l = x[:, :-1]
        valid_l = (nbr_l != JA_MASK_ID) & (nbr_l != JA_PAD_ID) & same_line_left.unsqueeze(0)
        if valid_l.any():
            b_idx, l_idx = valid_l.nonzero(as_tuple=True)
            tok_idx = nbr_l[b_idx, l_idx]
            out[b_idx, l_idx + 1, tok_idx] -= penalty
        # Right neighbor: valid when (dst pos + 1) % slot_len != 0
        same_line_right = ((pos[:-1] + 1) % slot_len) != 0
        nbr_r = x[:, 1:]
        valid_r = (nbr_r != JA_MASK_ID) & (nbr_r != JA_PAD_ID) & same_line_right.unsqueeze(0)
        if valid_r.any():
            b_idx, l_idx = valid_r.nonzero(as_tuple=True)
            tok_idx = nbr_r[b_idx, l_idx]
            out[b_idx, l_idx, tok_idx] -= penalty
    if dist2_penalty > 0 and seq >= 3:
        same_line_l2 = (pos[2:] % slot_len) >= 2
        nbr_l2 = x[:, :-2]
        valid_l2 = (nbr_l2 != JA_MASK_ID) & (nbr_l2 != JA_PAD_ID) & same_line_l2.unsqueeze(0)
        if valid_l2.any():
            b_idx, l_idx = valid_l2.nonzero(as_tuple=True)
            tok_idx = nbr_l2[b_idx, l_idx]
            out[b_idx, l_idx + 2, tok_idx] -= dist2_penalty
        same_line_r2 = ((pos[:-2] + 2) % slot_len) >= 2
        nbr_r2 = x[:, 2:]
        valid_r2 = (nbr_r2 != JA_MASK_ID) & (nbr_r2 != JA_PAD_ID) & same_line_r2.unsqueeze(0)
        if valid_r2.any():
            b_idx, l_idx = valid_r2.nonzero(as_tuple=True)
            tok_idx = nbr_r2[b_idx, l_idx]
            out[b_idx, l_idx, tok_idx] -= dist2_penalty
    return out


def _line_tokens(grid_row: list[int]) -> list[int]:
    return [int(t) for t in grid_row if t != JA_PAD_ID and t != JA_MASK_ID]


def _line_mean_conf(grid_row: list[int], conf_row: list[float]) -> float:
    vals = [c for t, c in zip(grid_row, conf_row) if t != JA_PAD_ID and t != JA_MASK_ID]
    return (sum(vals) / len(vals)) if vals else -1.0


def _line_mean_log_conf(grid_row: list[int], conf_row: list[float]) -> float:
    vals = [math.log(max(c, 1e-4)) for t, c in zip(grid_row, conf_row) if t != JA_PAD_ID and t != JA_MASK_ID]
    return (sum(vals) / len(vals)) if vals else -10.0


def _line_min_conf(grid_row: list[int], conf_row: list[float]) -> float:
    vals = [c for t, c in zip(grid_row, conf_row) if t != JA_PAD_ID and t != JA_MASK_ID]
    return min(vals) if vals else -1.0


def _line_boundary_pad_conf(grid_row: list[int], conf_row: list[float]) -> float:
    """Return confidence of the first PAD token immediately after the last non-PAD token (1.0 if full)."""
    last_txt = -1
    for i, t in enumerate(grid_row):
        if t != JA_PAD_ID and t != JA_MASK_ID:
            last_txt = i
    bp = last_txt + 1
    if last_txt >= 0 and bp < len(grid_row) and grid_row[bp] == JA_PAD_ID:
        return float(conf_row[bp])
    return 1.0


def _line_quality_score(
    grid_row: list[int],
    conf_row: list[float],
    defects: int,
) -> float:
    """Composite line score combining defect count, token log-prob, and boundary-PAD confidence."""
    ids = _line_tokens(grid_row)
    if not ids:
        return -1e6
    mean_lp = _line_mean_log_conf(grid_row, conf_row)
    min_c = _line_min_conf(grid_row, conf_row)
    min_lp = math.log(max(min_c, 1e-4))
    bp_c = _line_boundary_pad_conf(grid_row, conf_row)
    bp_lp = math.log(max(bp_c, 1e-4))
    return -2.0 * defects + mean_lp + 0.15 * min_lp + 0.35 * bp_lp


def _is_shortened_truncation(
    old_ids: list[int],
    new_ids: list[int],
    tok_pieces: dict[int, str] | None = None,
) -> bool:
    """Guard against Best-of-N / Pass-2 accepting a truncated shorter candidate for a defect-free line."""
    if not old_ids or not new_ids:
        return False
    if len(new_ids) <= len(old_ids) - 2:
        return True
    if tok_pieces:
        old_chars = sum(len(tok_pieces.get(tid, "")) for tid in old_ids)
        new_chars = sum(len(tok_pieces.get(tid, "")) for tid in new_ids)
        if old_chars >= 5 and new_chars < int(math.ceil(0.85 * old_chars)):
            return True
    return False


def _norm_dedupe_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _has_adjacent_dup(ids: list[int]) -> bool:
    return any(ids[i] == ids[i + 1] for i in range(len(ids) - 1))


def _is_collapsed_text(text: str, src_token_len: int = 0) -> bool:
    """Detect degenerate repetition or severe collapse relative to source length."""
    if not text:
        return True
    if len(text) >= 6 and (len(set(text)) / len(text)) <= 0.42:
        return True
    if _TRIPLE_CHUNK_RE.search(text):
        return True
    if src_token_len >= 7 and len(text) <= 4:
        return True
    return False


def _line_defect_count(
    ids: list[int],
    tok_pieces: dict[int, str] | None = None,
    src_token_len: int = 0,
) -> int:
    """Count structural defects (stutters, particle collisions, collapse, truncation, unbalanced brackets) in a line."""
    if not ids:
        return 1
    defects = 1 if _has_adjacent_dup(ids) else 0
    if not tok_pieces:
        return defects
    pieces = [tok_pieces.get(tid, "") for tid in ids]
    pieces = [p for p in pieces if p]
    if not pieces:
        return defects
    if any(_is_token_pair_defect(pieces[i], pieces[i + 1]) for i in range(len(pieces) - 1)):
        defects += 1
    text = "".join(pieces)
    if _SUBSTR_STUTTER_RE.search(text) or _DBL_KANJI_RE.search(text) or _MULTI_CHAR_DUP_RE.search(text):
        defects += 1
    if _INCOMPLETE_END_RE.search(text):
        defects += 1
    if _is_collapsed_text(text, src_token_len):
        defects += 2
    for op, cl in _BRACKET_PAIRS:
        if text.count(op) != text.count(cl):
            defects += 1
            break
    return defects


def _dedupe_rank(
    ids: list[int],
    conf: float,
    tok_pieces: dict[int, str] | None = None,
    src_token_len: int = 0,
) -> tuple[int, int, float]:
    """Rank repeated source lines: non-empty > empty, fewer structural defects, higher conf."""
    if not ids:
        return (0, 0, -1.0)
    defects = _line_defect_count(ids, tok_pieces, src_token_len)
    return (1, -defects, conf)


def _run_diffusion_pass(
    model: LyriDiffV5,
    memory: torch.Tensor,
    src_line_ids: torch.Tensor,
    src_pad_mask: torch.Tensor,
    tgt_line_ids: torch.Tensor,
    init_x: torch.Tensor,
    target_mask: torch.Tensor,
    slot0_mask: torch.Tensor,
    slot_len: int,
    steps: int,
    remask_steps: int,
    remask_ratio: float,
    remask_threshold: float,
    remask_non_adjacent: bool,
    remask_text_only: bool,
    confidence: str,
    pad_first: bool,
    no_repeat_adjacent: bool,
    repeat_penalty: float,
    byte_map: dict[int, int] | None = None,
    byte_id_tensor: torch.Tensor | None = None,
    tok_pieces: dict[int, str] | None = None,
    close_bracket_ids: dict[str, int] | None = None,
    local_repair: bool = False,
    pad_bias: float | None = None,
    unmask_non_adjacent: bool = False,
    remask_boundary_pad: bool = False,
    boundary_trunc_repair: bool = False,
    repeat_penalty_dist2: float = 0.0,
    temperatures: list[float] | None = None,
    rng_seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run batched cosine unmasking + Gibbs-style remasking + UTF-8/local repair on target_mask."""
    device = init_x.device
    B, seq = init_x.shape
    eff_pad_bias = (0.05 if pad_first else 0.0) if pad_bias is None else float(pad_bias)
    temps = temperatures if temperatures is not None else [0.0] * B
    assert len(temps) == B
    has_stochastic = any(t > 0.0 for t in temps)
    gen = torch.Generator(device=device)
    if has_stochastic:
        gen.manual_seed(rng_seed)

    mem_b = memory.expand(B, -1, -1) if memory.shape[0] == 1 and B > 1 else memory
    src_lid_b = src_line_ids.expand(B, -1) if src_line_ids.shape[0] == 1 and B > 1 else src_line_ids
    src_pm_b = src_pad_mask.expand(B, -1) if src_pad_mask.shape[0] == 1 and B > 1 else src_pad_mask
    tgt_lid_b = tgt_line_ids.expand(B, -1) if tgt_line_ids.shape[0] == 1 and B > 1 else tgt_line_ids
    slot0_b = slot0_mask.expand(B, -1) if slot0_mask.shape[0] == 1 and B > 1 else slot0_mask
    tmask_b = target_mask.expand(B, -1) if target_mask.shape[0] == 1 and B > 1 else target_mask

    x = torch.where(tmask_b, torch.full_like(init_x, JA_MASK_ID), init_x)
    is_masked = tmask_b.clone()
    token_conf = torch.ones((B, seq), dtype=torch.float32, device=device)
    token_conf = torch.where(tmask_b, torch.zeros_like(token_conf), token_conf)
    pad_col = torch.arange(model.cfg.ja_vocab, device=device) == JA_PAD_ID
    slot0_pad_ban = slot0_b.unsqueeze(-1) & pad_col.view(1, 1, -1)

    def _denoise_logits(curr_x: torch.Tensor, apply_rep_pen: bool) -> torch.Tensor:
        logits = model.denoise(
            curr_x, mem_b, tgt_lid_b, src_pad_mask=src_pm_b, src_line_ids=src_lid_b
        ).float()
        logits[:, :, JA_MASK_ID] = -1e9
        logits = logits.masked_fill(slot0_pad_ban, -1e9)
        if apply_rep_pen and no_repeat_adjacent and (repeat_penalty > 0 or repeat_penalty_dist2 > 0):
            logits = _penalize_adjacent_repeats(
                logits, curr_x, slot_len, repeat_penalty, dist2_penalty=repeat_penalty_dist2
            )
        return logits

    total_active_per_b = [int(is_masked[b].sum().item()) for b in range(B)]
    if max(total_active_per_b) == 0:
        return x, token_conf

    # Main cosine unmasking schedule
    for s in range(steps):
        if not bool(is_masked.any()):
            break
        logits = _denoise_logits(x, apply_rep_pen=True)
        probs = F.softmax(logits, dim=-1)
        top2_p, top2_id = probs.topk(2, dim=-1)
        pred = top2_id[:, :, 0].clone()

        if has_stochastic:
            for b, tau in enumerate(temps):
                if tau > 0.0:
                    # Gumbel-Max sampling for candidate diversity (true model prob still recorded in token_conf)
                    u = torch.empty_like(logits[b]).uniform_(1e-6, 1.0 - 1e-6, generator=gen)
                    g = -torch.log(-torch.log(u))
                    pred[b] = (logits[b] + tau * g).argmax(dim=-1)

        if confidence == "margin":
            conf = top2_p[:, :, 0] - top2_p[:, :, 1]
        elif confidence == "entropy":
            conf = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1)
        else:
            conf = top2_p[:, :, 0]

        if has_stochastic:
            for b, tau in enumerate(temps):
                if tau > 0.0:
                    noise = torch.empty((seq,), dtype=conf.dtype, device=device).uniform_(
                        1e-6, 1.0 - 1e-6, generator=gen
                    )
                    conf[b] = conf[b] + (0.04 * tau) * (-torch.log(-torch.log(noise)))

        if eff_pad_bias != 0.0:
            conf = torch.where((pred == JA_PAD_ID) & (~slot0_b), conf + eff_pad_bias, conf)

        scores = torch.where(is_masked, conf, torch.full_like(conf, -1e9))

        for b in range(B):
            n_rem = int(is_masked[b].sum().item())
            if n_rem == 0:
                continue
            if s == steps - 1:
                n_commit = n_rem
            else:
                frac = math.cos(0.5 * math.pi * (s + 1) / steps)
                target_rem = int(round(total_active_per_b[b] * frac))
                n_commit = max(1, min(n_rem, n_rem - target_rem))

            if unmask_non_adjacent and s < steps - 1 and n_commit > 1:
                masked_pos = is_masked[b].nonzero(as_tuple=True)[0]
                order = torch.sort(scores[b, masked_pos], descending=True, stable=True).indices
                ordered_pos = masked_pos[order].tolist()
                pred_row = pred[b].tolist()
                picked: list[int] = []
                deferred: list[int] = []
                blocked: set[int] = set()
                for p in ordered_pos:
                    is_pad_pred = pred_row[p] == JA_PAD_ID
                    if (not is_pad_pred) and (p in blocked):
                        deferred.append(p)
                        continue
                    picked.append(p)
                    if not is_pad_pred:
                        blocked.add(p)
                        if p % slot_len != 0:
                            blocked.add(p - 1)
                        if (p + 1) % slot_len != 0:
                            blocked.add(p + 1)
                    if len(picked) >= n_commit:
                        break
                if len(picked) < n_commit and deferred:
                    picked.extend(deferred[: n_commit - len(picked)])
                idx = torch.tensor(picked, dtype=torch.long, device=device)
            else:
                _, idx = scores[b].topk(n_commit)

            chosen_pred = pred[b, idx]
            x[b, idx] = chosen_pred
            token_conf[b, idx] = probs[b, idx, chosen_pred]
            is_masked[b, idx] = False

    target_mask_lists = [tmask_b[b].tolist() for b in range(B)] if (byte_map or local_repair) else []

    # Optional remasking refinement (batched across B)
    for r in range(remask_steps):
        eval_logits = _denoise_logits(x, apply_rep_pen=False)
        eval_probs = F.softmax(eval_logits, dim=-1)
        current_probs = eval_probs.gather(-1, x.unsqueeze(-1)).squeeze(-1)

        remask_mask = torch.zeros_like(tmask_b)
        bad_utf8_per_b: list[list[int]] = [[] for _ in range(B)]
        frac = remask_ratio * (1.0 - r / max(remask_steps, 1))

        for b in range(B):
            eligible = tmask_b[b].clone()
            if remask_text_only:
                if remask_threshold < 1.0:
                    eligible = eligible & ((x[b] != JA_PAD_ID) | (current_probs[b] < remask_threshold))
                else:
                    eligible = eligible & (x[b] != JA_PAD_ID)
            if remask_threshold < 1.0:
                eligible = eligible & (current_probs[b] < remask_threshold)

            if remask_boundary_pad and remask_text_only:
                x_row = x[b].tolist()
                cp_row = current_probs[b].tolist()
                n_slots = seq // slot_len
                for k in range(n_slots):
                    base = k * slot_len
                    end = base + slot_len
                    last_txt = -1
                    for p in range(base, end):
                        if x_row[p] != JA_PAD_ID and x_row[p] != JA_MASK_ID:
                            last_txt = p
                    bp = last_txt + 1
                    if last_txt >= base and bp < end and bool(tmask_b[b, bp]) and x_row[bp] == JA_PAD_ID:
                        if cp_row[bp] < 0.85:
                            eligible[bp] = True

            bad_utf8 = _invalid_utf8_positions(x[b].tolist(), target_mask_lists[b], slot_len, byte_map) if byte_map else []
            bad_utf8_per_b[b] = bad_utf8
            if bad_utf8:
                eligible[bad_utf8] = True

            tgt_idx = eligible.nonzero(as_tuple=True)[0]
            m_cnt = int(tgt_idx.numel())
            if m_cnt == 0:
                continue

            rank_score = current_probs[b].clone()
            if remask_non_adjacent and seq >= 2:
                pos = torch.arange(seq, device=device)
                same_line = (pos[1:] % slot_len) != 0
                is_dup = (
                    (x[b, 1:] == x[b, :-1])
                    & (x[b, 1:] != JA_PAD_ID)
                    & (x[b, 1:] != JA_MASK_ID)
                    & same_line
                )
                rank_score[1:] = torch.where(is_dup, rank_score[1:] * 0.25, rank_score[1:])
            if bad_utf8:
                rank_score[bad_utf8] = -1.0

            if remask_text_only:
                text_cnt = int(((x[b] != JA_PAD_ID) & tmask_b[b]).sum().item())
                base_cnt = text_cnt if text_cnt > 0 else m_cnt
            else:
                base_cnt = total_active_per_b[b] if remask_threshold < 1.0 else m_cnt
            k_remask = max(1, min(m_cnt, round(base_cnt * frac)))

            order = torch.sort(rank_score[tgt_idx], descending=False, stable=True).indices
            if remask_non_adjacent:
                picked = []
                blocked = set()
                for p in tgt_idx[order].tolist():
                    if p in blocked:
                        continue
                    picked.append(p)
                    blocked.add(p)
                    if p % slot_len != 0:
                        blocked.add(p - 1)
                    if (p + 1) % slot_len != 0:
                        blocked.add(p + 1)
                    if len(picked) >= k_remask:
                        break
                if picked:
                    remask_mask[b, picked] = True
            else:
                remask_mask[b, tgt_idx[order[:k_remask]]] = True

            if bad_utf8:
                remask_mask[b, bad_utf8] = True

        if not bool(remask_mask.any()):
            break

        x_rem = torch.where(remask_mask, torch.full_like(x, JA_MASK_ID), x)
        ref_logits = _denoise_logits(x_rem, apply_rep_pen=True)
        if byte_id_tensor is not None:
            for b in range(B):
                for bp in bad_utf8_per_b[b]:
                    ref_logits[b, bp, byte_id_tensor] = -1e9
        ref_probs = F.softmax(ref_logits, dim=-1)
        ref_pred = ref_probs.argmax(dim=-1)
        x = torch.where(remask_mask, ref_pred, x)
        new_conf = ref_probs.gather(-1, x.unsqueeze(-1)).squeeze(-1)
        token_conf = torch.where(remask_mask, new_conf, token_conf)

    # Dedicated final UTF-8 byte-span repair (guarantees zero U+FFFD replacement chars)
    if byte_map and byte_id_tensor is not None:
        for _ in range(2):
            remask_mask = torch.zeros_like(tmask_b)
            bad_per_b: list[list[int]] = []
            for b in range(B):
                bad_utf8 = _invalid_utf8_positions(x[b].tolist(), target_mask_lists[b], slot_len, byte_map)
                bad_per_b.append(bad_utf8)
                if bad_utf8:
                    remask_mask[b, bad_utf8] = True
            if not bool(remask_mask.any()):
                break
            x_rem = torch.where(remask_mask, torch.full_like(x, JA_MASK_ID), x)
            ref_logits = _denoise_logits(x_rem, apply_rep_pen=True)
            for b in range(B):
                for bp in bad_per_b[b]:
                    ref_logits[b, bp, byte_id_tensor] = -1e9
            ref_probs = F.softmax(ref_logits, dim=-1)
            ref_pred = ref_probs.argmax(dim=-1)
            x = torch.where(remask_mask, ref_pred, x)
            new_conf = ref_probs.gather(-1, x.unsqueeze(-1)).squeeze(-1)
            token_conf = torch.where(remask_mask, new_conf, token_conf)

    # Model-native boundary PAD truncation repair: if first PAD after text has low P(PAD), allow tail completion
    if boundary_trunc_repair:
        eval_logits = _denoise_logits(x, apply_rep_pen=False)
        eval_probs = F.softmax(eval_logits, dim=-1)
        step1_mask = torch.zeros_like(tmask_b)
        step2_pairs: list[tuple[int, int]] = []
        n_slots = seq // slot_len
        for b in range(B):
            x_row = x[b].tolist()
            for k in range(n_slots):
                base = k * slot_len
                end = base + slot_len
                last_txt = -1
                for p in range(base, end):
                    if x_row[p] != JA_PAD_ID and x_row[p] != JA_MASK_ID:
                        last_txt = p
                bp = last_txt + 1
                if last_txt >= base and bp < end and bool(tmask_b[b, bp]) and x_row[bp] == JA_PAD_ID:
                    if float(eval_probs[b, bp, JA_PAD_ID].item()) < 0.65:
                        step1_mask[b, bp] = True
                        if bp + 1 < end and bool(tmask_b[b, bp + 1]) and x_row[bp + 1] == JA_PAD_ID:
                            step2_pairs.append((b, bp + 1))
        if bool(step1_mask.any()):
            x_rem = torch.where(step1_mask, torch.full_like(x, JA_MASK_ID), x)
            ref_logits = _denoise_logits(x_rem, apply_rep_pen=True)
            if byte_id_tensor is not None:
                for b in range(B):
                    for pos_i in step1_mask[b].nonzero(as_tuple=True)[0].tolist():
                        ref_logits[b, pos_i, byte_id_tensor] = -1e9
            ref_probs = F.softmax(ref_logits, dim=-1)
            ref_pred = ref_probs.argmax(dim=-1)
            x = torch.where(step1_mask, ref_pred, x)
            new_conf = ref_probs.gather(-1, x.unsqueeze(-1)).squeeze(-1)
            token_conf = torch.where(step1_mask, new_conf, token_conf)
            step2_mask = torch.zeros_like(tmask_b)
            for b, bp1 in step2_pairs:
                if int(x[b, bp1 - 1].item()) != JA_PAD_ID:
                    step2_mask[b, bp1] = True
            if bool(step2_mask.any()):
                x_rem2 = torch.where(step2_mask, torch.full_like(x, JA_MASK_ID), x)
                ref_logits2 = _denoise_logits(x_rem2, apply_rep_pen=True)
                if byte_id_tensor is not None:
                    for b in range(B):
                        for pos_i in step2_mask[b].nonzero(as_tuple=True)[0].tolist():
                            ref_logits2[b, pos_i, byte_id_tensor] = -1e9
                ref_probs2 = F.softmax(ref_logits2, dim=-1)
                ref_pred2 = ref_probs2.argmax(dim=-1)
                x = torch.where(step2_mask, ref_pred2, x)
                new_conf2 = ref_probs2.gather(-1, x.unsqueeze(-1)).squeeze(-1)
                token_conf = torch.where(step2_mask, new_conf2, token_conf)

    # Optional local repair for cross-token stutters/collisions, truncated endings, and unclosed brackets
    if local_repair and tok_pieces:
        for repair_pass in range(3):
            remask_mask = torch.zeros_like(tmask_b)
            rep_data = []
            for b in range(B):
                x_list = x[b].tolist()
                dbl_repairs = _dbl_fn_repair_positions(x_list, target_mask_lists[b], slot_len, tok_pieces)
                orphan_brk, close_brk = _unclosed_bracket_repairs(x_list, target_mask_lists[b], slot_len, tok_pieces)
                trunc_repairs = _truncation_end_repairs(x_list, target_mask_lists[b], slot_len, tok_pieces)
                rep_data.append((dbl_repairs, orphan_brk, close_brk, trunc_repairs))
                for pos_i, _ in dbl_repairs:
                    remask_mask[b, pos_i] = True
                for pos_i, _ in orphan_brk:
                    remask_mask[b, pos_i] = True
                for pos_i, _ in close_brk:
                    remask_mask[b, pos_i] = True
                for pos_i, _, pad_pos in trunc_repairs:
                    remask_mask[b, pos_i] = True
                    if pad_pos is not None:
                        remask_mask[b, pad_pos] = True
            if not bool(remask_mask.any()):
                break
            x_rem = torch.where(remask_mask, torch.full_like(x, JA_MASK_ID), x)
            ref_logits = _denoise_logits(x_rem, apply_rep_pen=True)
            for b, (dbl_repairs, orphan_brk, close_brk, trunc_repairs) in enumerate(rep_data):
                for pos_i, ban_tid in dbl_repairs:
                    ref_logits[b, pos_i, ban_tid] = -1e9
                for pos_i, ban_tid in orphan_brk:
                    ref_logits[b, pos_i, ban_tid] = -1e9
                for pos_i, ban_tid, _ in trunc_repairs:
                    ref_logits[b, pos_i, ban_tid] = -1e9
                    ref_logits[b, pos_i, JA_PAD_ID] = -1e9
                for pos_i, cl_ch in close_brk:
                    if repair_pass == 0:
                        ref_logits[b, pos_i, JA_PAD_ID] = -1e9
                    elif close_bracket_ids and cl_ch in close_bracket_ids:
                        cl_tid = close_bracket_ids[cl_ch]
                        ref_logits[b, pos_i, :] = -1e9
                        ref_logits[b, pos_i, cl_tid] = 0.0
                if byte_id_tensor is not None:
                    for pos_i in remask_mask[b].nonzero(as_tuple=True)[0].tolist():
                        ref_logits[b, pos_i, byte_id_tensor] = -1e9
            ref_probs = F.softmax(ref_logits, dim=-1)
            ref_pred = ref_probs.argmax(dim=-1)
            x = torch.where(remask_mask, ref_pred, x)
            new_conf = ref_probs.gather(-1, x.unsqueeze(-1)).squeeze(-1)
            token_conf = torch.where(remask_mask, new_conf, token_conf)

    return x, token_conf


@torch.no_grad()
def sample_window(
    model: LyriDiffV5,
    src_lines_ids: list[list[int]],
    device: torch.device,
    k_lines: int = 8,
    slot_len: int = 32,
    l_src: int = 256,
    steps: int = 32,
    remask_steps: int = 0,
    remask_ratio: float = 0.15,
    remask_threshold: float = 1.0,
    remask_non_adjacent: bool = False,
    remask_text_only: bool = False,
    confidence: str = "margin",
    pad_first: bool = True,
    no_repeat_adjacent: bool = True,
    repeat_penalty: float = 5.0,
    ctx_tgt_ids: list[list[int]] | None = None,
    polish_lines: int = 0,
    polish_steps: int = 16,
    polish_threshold: float = 0.75,
    byte_map: dict[int, int] | None = None,
    byte_id_tensor: torch.Tensor | None = None,
    tok_pieces: dict[int, str] | None = None,
    close_bracket_ids: dict[str, int] | None = None,
    local_repair: bool = False,
    pad_bias: float | None = None,
    unmask_non_adjacent: bool = False,
    remask_boundary_pad: bool = False,
    boundary_trunc_repair: bool = False,
    repeat_penalty_dist2: float = 0.0,
    polish_candidates: int = 1,
    polish_temp: float = 0.35,
    polish_use_log_score: bool = False,
    rng_seed: int = 42,
) -> tuple[list[list[int]], list[float]]:
    n_lines = len(src_lines_ids)
    assert 1 <= n_lines <= k_lines
    c = len(ctx_tgt_ids) if ctx_tgt_ids else 0
    assert 0 <= c < n_lines

    src_ids_np, src_line_ids_np = pack_v5_source(src_lines_ids, l_src, model.cfg.max_lines)
    src_ids = torch.from_numpy(src_ids_np).unsqueeze(0).to(device)
    src_line_ids = torch.from_numpy(src_line_ids_np).unsqueeze(0).to(device)
    src_pad_mask = src_ids == model.cfg.en_pad_id

    memory = model.encode(src_ids, src_line_ids, src_pad_mask=src_pad_mask)

    seq = k_lines * slot_len
    tgt_line_ids = torch.repeat_interleave(
        torch.arange(k_lines, device=device, dtype=torch.long), slot_len
    ).unsqueeze(0)

    # Pre-fill context lines [0..c-1] if provided; target lines [c..n_lines-1] will be masked
    init_x = torch.full((1, seq), JA_PAD_ID, dtype=torch.long, device=device)
    if ctx_tgt_ids:
        for k, ids in enumerate(ctx_tgt_ids):
            trimmed = ids[:slot_len]
            if trimmed:
                init_x[0, k * slot_len : k * slot_len + len(trimmed)] = torch.tensor(
                    trimmed, dtype=torch.long, device=device
                )

    target_mask = torch.zeros((1, seq), dtype=torch.bool, device=device)
    target_mask[0, c * slot_len : n_lines * slot_len] = True

    slot0_mask = torch.zeros((1, seq), dtype=torch.bool, device=device)
    for k in range(c, n_lines):
        if len(src_lines_ids[k]) > 0:
            slot0_mask[0, k * slot_len] = True

    x, token_conf = _run_diffusion_pass(
        model=model,
        memory=memory,
        src_line_ids=src_line_ids,
        src_pad_mask=src_pad_mask,
        tgt_line_ids=tgt_line_ids,
        init_x=init_x,
        target_mask=target_mask,
        slot0_mask=slot0_mask,
        slot_len=slot_len,
        steps=steps,
        remask_steps=remask_steps,
        remask_ratio=remask_ratio,
        remask_threshold=remask_threshold,
        remask_non_adjacent=remask_non_adjacent,
        remask_text_only=remask_text_only,
        confidence=confidence,
        pad_first=pad_first,
        no_repeat_adjacent=no_repeat_adjacent,
        repeat_penalty=repeat_penalty,
        byte_map=byte_map,
        byte_id_tensor=byte_id_tensor,
        tok_pieces=tok_pieces,
        close_bracket_ids=close_bracket_ids,
        local_repair=local_repair,
        pad_bias=pad_bias,
        unmask_non_adjacent=unmask_non_adjacent,
        remask_boundary_pad=remask_boundary_pad,
        boundary_trunc_repair=boundary_trunc_repair,
        repeat_penalty_dist2=repeat_penalty_dist2,
    )

    grid = x[0].cpu().tolist()
    conf_list = token_conf[0].cpu().tolist()

    # Optional line-level polishing (defect-aware prioritization, optional batched Best-of-N, monotonic acceptance)
    n_new = n_lines - c
    if polish_lines > 0 and n_new > 1:
        pol_pieces = tok_pieces if local_repair else None
        candidates: list[tuple[float, int, list[int], int, float, float]] = []
        for k in range(c, n_lines):
            row = grid[k * slot_len : (k + 1) * slot_len]
            crow = conf_list[k * slot_len : (k + 1) * slot_len]
            line_ids = _line_tokens(row)
            mean_c = _line_mean_conf(row, crow)
            min_c = _line_min_conf(row, crow)
            defects = _line_defect_count(line_ids, pol_pieces, len(src_lines_ids[k]))
            qscore = _line_quality_score(row, crow, defects)
            low_min = local_repair and (min_c < 0.25)
            if (not line_ids) or (defects > 0) or (mean_c < polish_threshold) or low_min:
                priority = (
                    -2.0
                    if not line_ids
                    else (mean_c - 0.6 * defects - (0.2 if low_min else 0.0))
                )
                candidates.append((priority, k, line_ids, defects, mean_c, qscore))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            chosen = candidates[:polish_lines]
            pol_target = torch.zeros((1, seq), dtype=torch.bool, device=device)
            for _, k, _, _, _, _ in chosen:
                pol_target[0, k * slot_len : (k + 1) * slot_len] = True

            n_cand = max(1, int(polish_candidates))
            if n_cand == 1:
                pol_init = x
                cand_temps = [0.0]
            else:
                pol_init = x.expand(n_cand, -1).clone()
                cand_temps = [0.0] + [
                    polish_temp * (0.6 + 0.4 * i / max(1, n_cand - 2)) if n_cand > 2 else polish_temp
                    for i in range(n_cand - 1)
                ]

            pol_x, pol_conf = _run_diffusion_pass(
                model=model,
                memory=memory,
                src_line_ids=src_line_ids,
                src_pad_mask=src_pad_mask,
                tgt_line_ids=tgt_line_ids,
                init_x=pol_init,
                target_mask=pol_target,
                slot0_mask=slot0_mask,
                slot_len=slot_len,
                steps=polish_steps,
                remask_steps=min(2, remask_steps),
                remask_ratio=min(0.15, remask_ratio),
                remask_threshold=min(0.75, remask_threshold),
                remask_non_adjacent=remask_non_adjacent,
                remask_text_only=remask_text_only,
                confidence=confidence,
                pad_first=pad_first,
                no_repeat_adjacent=no_repeat_adjacent,
                repeat_penalty=repeat_penalty,
                byte_map=byte_map,
                byte_id_tensor=byte_id_tensor,
                tok_pieces=tok_pieces,
                close_bracket_ids=close_bracket_ids,
                local_repair=local_repair,
                pad_bias=pad_bias,
                unmask_non_adjacent=unmask_non_adjacent,
                remask_boundary_pad=remask_boundary_pad,
                boundary_trunc_repair=boundary_trunc_repair,
                repeat_penalty_dist2=repeat_penalty_dist2,
                temperatures=cand_temps,
                rng_seed=rng_seed,
            )
            pol_grids = pol_x.cpu().tolist()
            pol_confs = pol_conf.cpu().tolist()
            for _, k, old_ids, old_defects, old_conf, old_qscore in chosen:
                s0, s1 = k * slot_len, (k + 1) * slot_len
                best_row = None
                best_crow = None
                best_def = old_defects
                best_conf = old_conf
                best_q = old_qscore
                for b in range(n_cand):
                    cand_row = pol_grids[b][s0:s1]
                    cand_crow = pol_confs[b][s0:s1]
                    new_ids = _line_tokens(cand_row)
                    if not new_ids:
                        continue
                    new_def = _line_defect_count(new_ids, pol_pieces, len(src_lines_ids[k]))
                    if old_ids and old_defects == 0 and new_def >= old_defects:
                        if _is_shortened_truncation(old_ids, new_ids, pol_pieces):
                            continue
                    new_conf = _line_mean_conf(cand_row, cand_crow)
                    new_q = _line_quality_score(cand_row, cand_crow, new_def)
                    if polish_use_log_score or n_cand > 1:
                        better = (not old_ids and best_row is None) or (new_q > best_q)
                    else:
                        better = (
                            (not old_ids and best_row is None)
                            or (new_def < best_def)
                            or (new_def == best_def and new_conf >= best_conf)
                        )
                    if better:
                        best_row = cand_row
                        best_crow = cand_crow
                        best_def = new_def
                        best_conf = new_conf
                        best_q = new_q
                if best_row is not None and best_crow is not None:
                    grid[s0:s1] = best_row
                    conf_list[s0:s1] = best_crow

    out_ids: list[list[int]] = []
    out_confs: list[float] = []
    for k in range(c, n_lines):
        row = grid[k * slot_len : (k + 1) * slot_len]
        crow = conf_list[k * slot_len : (k + 1) * slot_len]
        out_ids.append(_line_tokens(row))
        out_confs.append(_line_mean_conf(row, crow))
    return out_ids, out_confs


@torch.no_grad()
def _refine_window_bidirectional(
    model: LyriDiffV5,
    src_lines_ids: list[list[int]],
    cur_tgt_ids: list[list[int]],
    cur_confs: list[float],
    device: torch.device,
    k_lines: int,
    slot_len: int,
    l_src: int,
    polish_lines: int,
    polish_steps: int,
    polish_threshold: float,
    remask_steps: int,
    remask_ratio: float,
    remask_threshold: float,
    remask_non_adjacent: bool,
    remask_text_only: bool,
    confidence: str,
    pad_first: bool,
    no_repeat_adjacent: bool,
    repeat_penalty: float,
    byte_map: dict[int, int] | None,
    byte_id_tensor: torch.Tensor | None,
    tok_pieces: dict[int, str] | None,
    close_bracket_ids: dict[str, int] | None,
    local_repair: bool,
    pad_bias: float | None,
    unmask_non_adjacent: bool,
    remask_boundary_pad: bool,
    boundary_trunc_repair: bool,
    repeat_penalty_dist2: float,
    polish_candidates: int,
    polish_temp: float,
    rng_seed: int,
) -> tuple[list[list[int]], list[float]]:
    """Pass-2 bidirectional refinement: re-decode worst lines conditioned on BOTH left and right JA lines."""
    n_lines = len(src_lines_ids)
    pol_pieces = tok_pieces if local_repair else None
    candidates: list[tuple[float, int, list[int], int, float]] = []
    for k in range(n_lines):
        ids = cur_tgt_ids[k]
        cf = cur_confs[k]
        defects = _line_defect_count(ids, pol_pieces, len(src_lines_ids[k]))
        if (not ids) or (defects > 0) or (cf < polish_threshold):
            prio = -2.0 if not ids else (cf - 0.6 * defects)
            candidates.append((prio, k, ids, defects, cf))
    if not candidates:
        return cur_tgt_ids, cur_confs

    candidates.sort(key=lambda item: item[0])
    chosen = candidates[: max(1, polish_lines)]

    src_ids_np, src_line_ids_np = pack_v5_source(src_lines_ids, l_src, model.cfg.max_lines)
    src_ids = torch.from_numpy(src_ids_np).unsqueeze(0).to(device)
    src_line_ids = torch.from_numpy(src_line_ids_np).unsqueeze(0).to(device)
    src_pad_mask = src_ids == model.cfg.en_pad_id
    memory = model.encode(src_ids, src_line_ids, src_pad_mask=src_pad_mask)

    seq = k_lines * slot_len
    tgt_line_ids = torch.repeat_interleave(
        torch.arange(k_lines, device=device, dtype=torch.long), slot_len
    ).unsqueeze(0)

    init_x = torch.full((1, seq), JA_PAD_ID, dtype=torch.long, device=device)
    for k, ids in enumerate(cur_tgt_ids):
        trimmed = ids[:slot_len]
        if trimmed:
            init_x[0, k * slot_len : k * slot_len + len(trimmed)] = torch.tensor(
                trimmed, dtype=torch.long, device=device
            )

    pol_target = torch.zeros((1, seq), dtype=torch.bool, device=device)
    slot0_mask = torch.zeros((1, seq), dtype=torch.bool, device=device)
    for _, k, _, _, _ in chosen:
        pol_target[0, k * slot_len : (k + 1) * slot_len] = True
        if len(src_lines_ids[k]) > 0:
            slot0_mask[0, k * slot_len] = True

    n_cand = max(1, int(polish_candidates))
    if n_cand == 1:
        pol_init = init_x
        cand_temps = [0.0]
    else:
        pol_init = init_x.expand(n_cand, -1).clone()
        cand_temps = [0.0] + [
            polish_temp * (0.6 + 0.4 * i / max(1, n_cand - 2)) if n_cand > 2 else polish_temp
            for i in range(n_cand - 1)
        ]

    pol_x, pol_conf = _run_diffusion_pass(
        model=model,
        memory=memory,
        src_line_ids=src_line_ids,
        src_pad_mask=src_pad_mask,
        tgt_line_ids=tgt_line_ids,
        init_x=pol_init,
        target_mask=pol_target,
        slot0_mask=slot0_mask,
        slot_len=slot_len,
        steps=polish_steps,
        remask_steps=min(2, remask_steps),
        remask_ratio=min(0.15, remask_ratio),
        remask_threshold=min(0.75, remask_threshold),
        remask_non_adjacent=remask_non_adjacent,
        remask_text_only=remask_text_only,
        confidence=confidence,
        pad_first=pad_first,
        no_repeat_adjacent=no_repeat_adjacent,
        repeat_penalty=repeat_penalty,
        byte_map=byte_map,
        byte_id_tensor=byte_id_tensor,
        tok_pieces=tok_pieces,
        close_bracket_ids=close_bracket_ids,
        local_repair=local_repair,
        pad_bias=pad_bias,
        unmask_non_adjacent=unmask_non_adjacent,
        remask_boundary_pad=remask_boundary_pad,
        boundary_trunc_repair=boundary_trunc_repair,
        repeat_penalty_dist2=repeat_penalty_dist2,
        temperatures=cand_temps,
        rng_seed=rng_seed,
    )

    pol_grids = pol_x.cpu().tolist()
    pol_confs = pol_conf.cpu().tolist()
    out_ids = list(cur_tgt_ids)
    out_confs = list(cur_confs)
    for _, k, old_ids, old_def, old_cf in chosen:
        s0, s1 = k * slot_len, (k + 1) * slot_len
        best_ids = old_ids
        best_def = old_def
        best_cf = old_cf
        for b in range(n_cand):
            row = pol_grids[b][s0:s1]
            crow = pol_confs[b][s0:s1]
            new_ids = _line_tokens(row)
            if not new_ids:
                continue
            new_def = _line_defect_count(new_ids, pol_pieces, len(src_lines_ids[k]))
            if old_ids and old_def == 0 and new_def >= old_def:
                if _is_shortened_truncation(old_ids, new_ids, pol_pieces):
                    continue
            new_cf = _line_mean_conf(row, crow)
            bp_c = _line_boundary_pad_conf(row, crow)
            eff_new_cf = new_cf * (0.85 if bp_c < 0.65 else 1.0)
            if (not best_ids) or (new_def < best_def) or (new_def == best_def and eff_new_cf > best_cf):
                best_ids = new_ids
                best_def = new_def
                best_cf = eff_new_cf
        out_ids[k] = best_ids
        out_confs[k] = best_cf
    return out_ids, out_confs


def translate_lines(
    model: LyriDiffV5,
    en_backend: Tokenizer,
    ja_tok: Tokenizer,
    src_lines: list[str],
    device: torch.device,
    k_lines: int = 8,
    slot_len: int = 32,
    l_src: int = 256,
    steps: int = 32,
    remask_steps: int = 4,
    remask_ratio: float = 0.15,
    remask_threshold: float = 1.0,
    remask_non_adjacent: bool = False,
    remask_text_only: bool = False,
    confidence: str = "margin",
    pad_first: bool = True,
    no_repeat_adjacent: bool = True,
    repeat_penalty: float = 5.0,
    ctx: int = 0,
    balanced_chunks: bool = False,
    polish_lines: int = 0,
    polish_steps: int = 16,
    polish_threshold: float = 0.75,
    dedupe_lines: bool = False,
    strip_timestamps: bool = False,
    clean_punct: bool = False,
    local_repair: bool = False,
    pad_bias: float | None = None,
    unmask_non_adjacent: bool = False,
    remask_boundary_pad: bool = False,
    boundary_trunc_repair: bool = False,
    repeat_penalty_dist2: float = 0.0,
    polish_candidates: int = 1,
    polish_temp: float = 0.35,
    polish_use_log_score: bool = False,
    two_pass: bool = False,
    norm_dedupe: bool = False,
) -> list[str]:
    if not (0 <= ctx < k_lines):
        raise ValueError(f"ctx must satisfy 0 <= ctx < k_lines={k_lines}, got {ctx}")

    real_idx: list[int] = []
    real_texts: list[str] = []
    for i, line in enumerate(src_lines):
        text = strip_line_timestamp(line) if strip_timestamps else line.strip()
        if not text:
            continue
        real_idx.append(i)
        real_texts.append(text)

    out_lines = [""] * len(src_lines)
    if not real_texts:
        return out_lines

    encs = en_backend.encode_batch(real_texts, add_special_tokens=False)
    all_src_ids = [e.ids for e in encs]
    n_real = len(all_src_ids)

    dedupe_keys = [_norm_dedupe_key(t) if norm_dedupe else t for t in real_texts]
    generated: list[list[int]] = [[] for _ in range(n_real)]
    gen_confs: list[float] = [-1.0] * n_real
    best_by_key: dict[str, tuple[tuple[int, int, float], list[int]]] = {}
    byte_map = _build_byte_token_map(ja_tok)
    byte_id_tensor = (
        torch.tensor(sorted(byte_map.keys()), dtype=torch.long, device=device)
        if byte_map
        else None
    )
    tok_pieces, close_bracket_ids = _build_token_pieces(ja_tok, byte_map) if local_repair else ({}, {})

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.no_grad()
    )

    with torch.no_grad(), amp_ctx:
        if ctx == 0 and balanced_chunks and n_real > k_lines:
            n_chunks = math.ceil(n_real / k_lines)
            base_sz, rem = divmod(n_real, n_chunks)
            bounds: list[tuple[int, int]] = []
            cur = 0
            for ci in range(n_chunks):
                sz = base_sz + (1 if ci < rem else 0)
                bounds.append((cur, cur + sz))
                cur += sz
            for wi, (s0, s1) in enumerate(bounds):
                tgt_ids_list, confs = sample_window(
                    model,
                    all_src_ids[s0:s1],
                    device=device,
                    k_lines=k_lines,
                    slot_len=slot_len,
                    l_src=l_src,
                    steps=steps,
                    remask_steps=remask_steps,
                    remask_ratio=remask_ratio,
                    remask_threshold=remask_threshold,
                    remask_non_adjacent=remask_non_adjacent,
                    remask_text_only=remask_text_only,
                    confidence=confidence,
                    pad_first=pad_first,
                    no_repeat_adjacent=no_repeat_adjacent,
                    repeat_penalty=repeat_penalty,
                    ctx_tgt_ids=None,
                    polish_lines=polish_lines,
                    polish_steps=polish_steps,
                    polish_threshold=polish_threshold,
                    byte_map=byte_map,
                    byte_id_tensor=byte_id_tensor,
                    tok_pieces=tok_pieces,
                    close_bracket_ids=close_bracket_ids,
                    local_repair=local_repair,
                    pad_bias=pad_bias,
                    unmask_non_adjacent=unmask_non_adjacent,
                    remask_boundary_pad=remask_boundary_pad,
                    boundary_trunc_repair=boundary_trunc_repair,
                    repeat_penalty_dist2=repeat_penalty_dist2,
                    polish_candidates=polish_candidates,
                    polish_temp=polish_temp,
                    polish_use_log_score=polish_use_log_score,
                    rng_seed=42 + wi * 131,
                )
                for k, (ids, cf) in enumerate(zip(tgt_ids_list, confs)):
                    idx = s0 + k
                    generated[idx] = ids
                    gen_confs[idx] = cf
                    if dedupe_lines:
                        key = dedupe_keys[idx]
                        rank = _dedupe_rank(ids, cf, tok_pieces if local_repair else None, len(all_src_ids[idx]))
                        prev = best_by_key.get(key)
                        if prev is None or rank > prev[0]:
                            best_by_key[key] = (rank, ids)
        else:
            start = 0
            wi = 0
            while start < n_real:
                c = 0 if start == 0 else min(ctx, start)
                n_new = min(k_lines - c, n_real - start)
                chunk_src = all_src_ids[start - c : start + n_new]
                if c > 0:
                    if dedupe_lines:
                        ctx_ids = [
                            best_by_key[dedupe_keys[j]][1]
                            if dedupe_keys[j] in best_by_key
                            else generated[j]
                            for j in range(start - c, start)
                        ]
                    else:
                        ctx_ids = [generated[j] for j in range(start - c, start)]
                else:
                    ctx_ids = None
                tgt_ids_list, confs = sample_window(
                    model,
                    chunk_src,
                    device=device,
                    k_lines=k_lines,
                    slot_len=slot_len,
                    l_src=l_src,
                    steps=steps,
                    remask_steps=remask_steps,
                    remask_ratio=remask_ratio,
                    remask_threshold=remask_threshold,
                    remask_non_adjacent=remask_non_adjacent,
                    remask_text_only=remask_text_only,
                    confidence=confidence,
                    pad_first=pad_first,
                    no_repeat_adjacent=no_repeat_adjacent,
                    repeat_penalty=repeat_penalty,
                    ctx_tgt_ids=ctx_ids,
                    polish_lines=polish_lines,
                    polish_steps=polish_steps,
                    polish_threshold=polish_threshold,
                    byte_map=byte_map,
                    byte_id_tensor=byte_id_tensor,
                    tok_pieces=tok_pieces,
                    close_bracket_ids=close_bracket_ids,
                    local_repair=local_repair,
                    pad_bias=pad_bias,
                    unmask_non_adjacent=unmask_non_adjacent,
                    remask_boundary_pad=remask_boundary_pad,
                    boundary_trunc_repair=boundary_trunc_repair,
                    repeat_penalty_dist2=repeat_penalty_dist2,
                    polish_candidates=polish_candidates,
                    polish_temp=polish_temp,
                    polish_use_log_score=polish_use_log_score,
                    rng_seed=42 + wi * 131,
                )
                for k, (ids, cf) in enumerate(zip(tgt_ids_list, confs)):
                    idx = start + k
                    generated[idx] = ids
                    gen_confs[idx] = cf
                    if dedupe_lines:
                        key = dedupe_keys[idx]
                        rank = _dedupe_rank(ids, cf, tok_pieces if local_repair else None, len(all_src_ids[idx]))
                        prev = best_by_key.get(key)
                        if prev is None or rank > prev[0]:
                            best_by_key[key] = (rank, ids)
                start += n_new
                wi += 1

        # Optional Pass-2 bidirectional refinement across the whole song
        if two_pass and n_real > 1 and polish_lines > 0:
            if dedupe_lines:
                for j in range(n_real):
                    if dedupe_keys[j] in best_by_key:
                        generated[j] = best_by_key[dedupe_keys[j]][1]
            step_sz = max(1, k_lines // 2)
            pos_starts = list(range(0, max(1, n_real - k_lines + 1), step_sz))
            if pos_starts[-1] + k_lines < n_real:
                pos_starts.append(max(0, n_real - k_lines))
            for pi, s0 in enumerate(pos_starts):
                s1 = min(n_real, s0 + k_lines)
                ref_ids, ref_confs = _refine_window_bidirectional(
                    model=model,
                    src_lines_ids=all_src_ids[s0:s1],
                    cur_tgt_ids=generated[s0:s1],
                    cur_confs=gen_confs[s0:s1],
                    device=device,
                    k_lines=k_lines,
                    slot_len=slot_len,
                    l_src=l_src,
                    polish_lines=polish_lines,
                    polish_steps=polish_steps,
                    polish_threshold=polish_threshold,
                    remask_steps=remask_steps,
                    remask_ratio=remask_ratio,
                    remask_threshold=remask_threshold,
                    remask_non_adjacent=remask_non_adjacent,
                    remask_text_only=remask_text_only,
                    confidence=confidence,
                    pad_first=pad_first,
                    no_repeat_adjacent=no_repeat_adjacent,
                    repeat_penalty=repeat_penalty,
                    byte_map=byte_map,
                    byte_id_tensor=byte_id_tensor,
                    tok_pieces=tok_pieces,
                    close_bracket_ids=close_bracket_ids,
                    local_repair=local_repair,
                    pad_bias=pad_bias,
                    unmask_non_adjacent=unmask_non_adjacent,
                    remask_boundary_pad=remask_boundary_pad,
                    boundary_trunc_repair=boundary_trunc_repair,
                    repeat_penalty_dist2=repeat_penalty_dist2,
                    polish_candidates=polish_candidates,
                    polish_temp=polish_temp,
                    rng_seed=9001 + pi * 137,
                )
                for k, (ids, cf) in enumerate(zip(ref_ids, ref_confs)):
                    idx = s0 + k
                    generated[idx] = ids
                    gen_confs[idx] = cf
                    if dedupe_lines:
                        key = dedupe_keys[idx]
                        rank = _dedupe_rank(ids, cf, tok_pieces if local_repair else None, len(all_src_ids[idx]))
                        prev = best_by_key.get(key)
                        if prev is None or rank > prev[0]:
                            best_by_key[key] = (rank, ids)

    final_ids = [
        best_by_key[dedupe_keys[j]][1] if dedupe_lines else generated[j]
        for j in range(n_real)
    ]
    decoded = ja_tok.decode_batch(final_ids, skip_special_tokens=True)
    for idx, text in zip(real_idx, decoded):
        out_lines[idx] = clean_doubled_punct(text) if clean_punct else text
    return out_lines


def main() -> None:
    ap = argparse.ArgumentParser(description="Translate songs JSONL with LyriDiff v5.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ja-tok", required=True)
    ap.add_argument("--en-tok", default=None, help="Optional local EN tokenizer.json path")
    ap.add_argument("--in-jsonl", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--use-ema", action="store_true")
    ap.add_argument("--preset", choices=["default", "quality", "quality_v2"], default="default")
    ap.add_argument("--k-lines", type=int, default=8)
    ap.add_argument("--l-src", type=int, default=256)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--remask-steps", type=int, default=None)
    ap.add_argument("--remask-ratio", type=float, default=None)
    ap.add_argument("--remask-threshold", type=float, default=None)
    ap.add_argument("--remask-non-adjacent", action="store_true", default=None)
    ap.add_argument("--remask-text-only", action="store_true", default=None)
    ap.add_argument("--confidence", choices=["margin", "prob", "entropy"], default=None)
    ap.add_argument("--repeat-penalty", type=float, default=None)
    ap.add_argument("--repeat-penalty-dist2", type=float, default=None)
    ap.add_argument("--pad-bias", type=float, default=None)
    ap.add_argument("--unmask-non-adjacent", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--remask-boundary-pad", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--boundary-trunc-repair", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--balanced-chunks", action="store_true", default=None)
    ap.add_argument("--polish-lines", type=int, default=None)
    ap.add_argument("--polish-steps", type=int, default=None)
    ap.add_argument("--polish-threshold", type=float, default=None)
    ap.add_argument("--polish-candidates", type=int, default=None)
    ap.add_argument("--polish-temp", type=float, default=None)
    ap.add_argument("--polish-use-log-score", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--two-pass", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--dedupe-lines", action="store_true", default=None)
    ap.add_argument("--norm-dedupe", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--strip-timestamps", action="store_true", default=None)
    ap.add_argument("--clean-punct", action="store_true", default=None)
    ap.add_argument("--local-repair", action=argparse.BooleanOptionalAction, default=None)
    args = ap.parse_args()

    if args.preset == "quality_v2":
        cfg_dec = {
            "steps": 64,
            "remask_steps": 8,
            "remask_ratio": 0.10,
            "remask_threshold": 1.0,
            "remask_non_adjacent": True,
            "remask_text_only": True,
            "confidence": "margin",
            "repeat_penalty": 5.0,
            "repeat_penalty_dist2": 0.0,
            "pad_bias": None,
            "unmask_non_adjacent": False,
            "remask_boundary_pad": False,
            "boundary_trunc_repair": True,
            "ctx": min(16, args.k_lines // 2),
            "balanced_chunks": False,
            "polish_lines": 10,
            "polish_steps": 24,
            "polish_threshold": 0.75,
            "polish_candidates": 2,
            "polish_temp": 0.30,
            "polish_use_log_score": True,
            "two_pass": True,
            "dedupe_lines": True,
            "norm_dedupe": True,
            "strip_timestamps": True,
            "clean_punct": True,
            "local_repair": True,
        }
    elif args.preset == "quality":
        cfg_dec = {
            "steps": 64,
            "remask_steps": 8,
            "remask_ratio": 0.10,
            "remask_threshold": 1.0,
            "remask_non_adjacent": True,
            "remask_text_only": True,
            "confidence": "margin",
            "repeat_penalty": 5.0,
            "repeat_penalty_dist2": 0.0,
            "pad_bias": None,
            "unmask_non_adjacent": False,
            "remask_boundary_pad": False,
            "boundary_trunc_repair": False,
            "ctx": min(16, args.k_lines // 2),
            "balanced_chunks": False,
            "polish_lines": 6,
            "polish_steps": 16,
            "polish_threshold": 0.75,
            "polish_candidates": 1,
            "polish_temp": 0.35,
            "polish_use_log_score": False,
            "two_pass": False,
            "dedupe_lines": True,
            "norm_dedupe": False,
            "strip_timestamps": True,
            "clean_punct": True,
            "local_repair": True,
        }
    else:
        cfg_dec = {
            "steps": 32,
            "remask_steps": 4,
            "remask_ratio": 0.15,
            "remask_threshold": 1.0,
            "remask_non_adjacent": False,
            "remask_text_only": False,
            "confidence": "margin",
            "repeat_penalty": 5.0,
            "repeat_penalty_dist2": 0.0,
            "pad_bias": None,
            "unmask_non_adjacent": False,
            "remask_boundary_pad": False,
            "boundary_trunc_repair": False,
            "ctx": 0,
            "balanced_chunks": False,
            "polish_lines": 0,
            "polish_steps": 16,
            "polish_threshold": 0.75,
            "polish_candidates": 1,
            "polish_temp": 0.35,
            "polish_use_log_score": False,
            "two_pass": False,
            "dedupe_lines": False,
            "norm_dedupe": False,
            "strip_timestamps": False,
            "clean_punct": False,
            "local_repair": False,
        }

    for k in list(cfg_dec.keys()):
        v = getattr(args, k, None)
        if v is not None:
            cfg_dec[k] = v

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = V5Config.from_dict(ck["cfg"])
    model = LyriDiffV5(cfg)
    key = "ema" if (args.use_ema and "ema" in ck) else "model"
    model.load_state_dict(ck[key])
    model.to(device).eval()

    if args.en_tok:
        en_backend = Tokenizer.from_file(args.en_tok)
    else:
        en_backend = AutoTokenizer.from_pretrained(ORIG_EN_MODEL).backend_tokenizer
    ja_tok = Tokenizer.from_file(args.ja_tok)

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_songs = 0
    t0 = time.perf_counter()
    with open(args.in_jsonl, encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            src = rec["src"] if "src" in rec else rec["lines"]
            pred = translate_lines(
                model,
                en_backend,
                ja_tok,
                src,
                device=device,
                k_lines=args.k_lines,
                slot_len=cfg.slot_len,
                l_src=args.l_src,
                **cfg_dec,
            )
            out_rec = dict(rec)
            out_rec["src"] = src
            out_rec["pred"] = pred
            out_rec["ja"] = pred
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            n_songs += 1
    dt = time.perf_counter() - t0
    print(json.dumps({"translated_songs": n_songs, "elapsed_sec": round(dt, 1), "out": str(out_path), "dec": cfg_dec}))


if __name__ == "__main__":
    main()
