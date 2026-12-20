"""1 曲を訳す: 行を K 行の窓で先頭から処理する（markdown/model-spec.md, section 5.4）。

- 空の行（strip 後に空）と、トークン化して 0 トークンになる行はモデルに渡さず、出力は ""。
- S トークンを超える行は先頭 S トークンに切り詰め、入力の添字を truncated に入れる。
- 最初の窓は文脈 0 行。以降の窓は直前に訳した ctx 行（原文と生成済みの訳のトークン）を
  先頭に置き、新しい行を K - ctx 行訳す。
- 決定的（温度なし）。torch.no_grad() の下で、モデルを eval モードにして動かす。
"""

import re
from collections.abc import Iterable, Iterator

import torch

from lyridiff.canvas import pack_lines, unpack_lines
from lyridiff.config import PAD_ID
from lyridiff.diffusion import line_positions, sample

_TIMESTAMP_RE = re.compile(r"^(?:\s*\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]\s*)+")
_DOUBLED_PUNCT_RE = re.compile(r"[、。]{2,}")


def strip_line_timestamp(line: str) -> str:
    """Remove leading LRC timestamps (including colon-separated [mm:ss:xx]) and strip."""
    return _TIMESTAMP_RE.sub("", line).strip()


def clean_doubled_punct(line: str) -> str:
    """Collapse accidental doubled Japanese punctuation (、、, 。。, 、。, 。、) from parallel decoding."""
    return _DOUBLED_PUNCT_RE.sub(lambda m: "。" if "。" in m.group(0) else "、", line)


def _line_confidence(
    raw_tokens: list[int], conf_row: list[float], line_idx: int, slot_len: int
) -> float:
    start = line_idx * slot_len
    n_nonpad = 0
    for t in raw_tokens[start : start + slot_len]:
        if t == PAD_ID:
            break
        n_nonpad += 1
    if n_nonpad == 0:
        return -1.0
    return sum(conf_row[start : start + n_nonpad]) / n_nonpad


def _line_tokens(raw_tokens: list[int], line_idx: int, slot_len: int) -> list[int]:
    start = line_idx * slot_len
    out: list[int] = []
    for t in raw_tokens[start : start + slot_len]:
        if t == PAD_ID:
            break
        out.append(t)
    return out


def _has_adjacent_dup(ids: list[int]) -> bool:
    return any(ids[i] == ids[i + 1] for i in range(len(ids) - 1))


def _dedupe_rank(ids: list[int], conf: float) -> tuple[int, int, float]:
    """Rank repeated source lines: non-empty > empty, stutter-free > stuttering, higher conf."""
    if not ids:
        return (0, 0, -1.0)
    return (1, 0 if _has_adjacent_dup(ids) else 1, conf)


DECODING_PRESETS: dict[str, dict] = {
    "quality": {
        "steps": 64,
        "ctx": 16,
        "confidence": "margin",
        "remask_steps": 8,
        "remask_ratio": 0.10,
        "protect_brackets": True,
        "clean_punct": True,
        "polish_lines": 6,
        "polish_steps": 16,
        "polish_threshold": 0.75,
        "dedupe_lines": True,
        "strip_timestamps": True,
    },
    "fast": {
        "steps": 16,
        "ctx": 4,
        "confidence": "margin",
        "protect_brackets": True,
        "clean_punct": True,
    },
}


def translate_song(
    model,
    tokeniser,
    lines: list[str],
    steps: int = 16,
    ctx: int = 4,
    device: str = "cpu",
    *,
    confidence: str = "prob",
    pad_first: bool = False,
    remask_steps: int = 0,
    remask_ratio: float = 0.25,
    remask_threshold: float = 1.0,
    remask_non_adjacent: bool = False,
    remask_text_only: bool = False,
    no_repeat_adjacent: bool = False,
    protect_brackets: bool = False,
    strip_timestamps: bool = False,
    dedupe_lines: bool = False,
    clean_punct: bool = False,
    polish_lines: int = 0,
    polish_steps: int = 16,
    polish_threshold: float = 0.75,
) -> dict:
    """Translate one song. Returns {"lines": list[str], "truncated": list[int]}.

    The output has the same length as `lines`. Lines the model does not see get "".
    """
    canvas = model.cfg.canvas
    K, S = canvas.k_lines, canvas.slot_len
    if not (0 <= ctx < K):
        raise ValueError(f"ctx must satisfy 0 <= ctx < k_lines={K}, got {ctx}")

    out_lines = [""] * len(lines)
    truncated: list[int] = []
    real_idx: list[int] = []  # input index of each real line
    real_src: list[list[int]] = []  # source token ids, cut to S
    real_keys: list[str] = []  # normalised text key for dedupe_lines
    for i, line in enumerate(lines):
        text = strip_line_timestamp(line) if strip_timestamps else line.strip()
        if not text:
            continue
        ids = tokeniser.encode(text)
        if not ids:
            continue
        if len(ids) > S:
            ids = ids[:S]
            truncated.append(i)
        real_idx.append(i)
        real_src.append(ids)
        real_keys.append(text)

    n_real = len(real_idx)
    generated: list[list[int]] = [[] for _ in range(n_real)]
    best_by_key: dict[str, tuple[tuple[int, int, float], list[int]]] = {}

    sampler_kwargs: dict = {}
    if confidence != "prob":
        sampler_kwargs["confidence"] = confidence
    if pad_first:
        sampler_kwargs["pad_first"] = True
    if remask_steps > 0:
        sampler_kwargs["remask_steps"] = remask_steps
        sampler_kwargs["remask_ratio"] = remask_ratio
        if remask_threshold < 1.0:
            sampler_kwargs["remask_threshold"] = remask_threshold
        if remask_non_adjacent:
            sampler_kwargs["remask_non_adjacent"] = True
        if remask_text_only:
            sampler_kwargs["remask_text_only"] = True
        if protect_brackets:
            get_brackets = getattr(tokeniser, "bracket_token_ids", None)
            if callable(get_brackets):
                bracket_ids = get_brackets()
                if bracket_ids:
                    sampler_kwargs["protected_ids"] = bracket_ids
    if no_repeat_adjacent:
        sampler_kwargs["no_repeat_adjacent"] = True
    need_conf = dedupe_lines or polish_lines > 0
    if need_conf:
        sampler_kwargs["return_confidence"] = True

    model.eval()
    dev_type = torch.device(device).type
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if dev_type == "cuda"
        else torch.no_grad()
    )
    with torch.no_grad(), amp_ctx:
        start = 0
        while start < n_real:
            c = 0 if start == 0 else ctx
            n_new = min(K - c, n_real - start)
            n_window = c + n_new
            window = range(start - c, start + n_new)

            src = pack_lines([real_src[j] for j in window], canvas)
            src_t = torch.as_tensor(src, dtype=torch.long, device=device)[None]
            memory = model.encoder(src_t)

            if dedupe_lines:
                ctx_ids = [
                    best_by_key[real_keys[j]][1]
                    if real_keys[j] in best_by_key
                    else generated[j]
                    for j in range(start - c, start)
                ]
            else:
                ctx_ids = [generated[j] for j in range(start - c, start)]
            init = torch.as_tensor(pack_lines(ctx_ids, canvas), dtype=torch.long, device=device)[None]
            _, target_pos = line_positions(
                torch.tensor([n_window], device=device),
                torch.tensor([c], device=device),
                canvas,
            )

            sampled = sample(lambda x: model.denoiser(x, memory), init, target_pos, steps, **sampler_kwargs)
            if need_conf:
                out, conf_t = sampled
                conf_row = conf_t[0].tolist()
            else:
                out = sampled
                conf_row = []

            raw_out = out[0].tolist()

            if polish_lines > 0 and n_new > 1:
                candidates: list[tuple[float, int, list[int], bool, float]] = []
                for k in range(c, n_window):
                    line_ids = _line_tokens(raw_out, k, S)
                    mean_c = _line_confidence(raw_out, conf_row, k, S)
                    dup = _has_adjacent_dup(line_ids)
                    if (not line_ids) or dup or (mean_c < polish_threshold):
                        priority = -2.0 if not line_ids else (mean_c - 0.5 if dup else mean_c)
                        candidates.append((priority, k, line_ids, dup, mean_c))
                if candidates:
                    candidates.sort(key=lambda item: item[0])
                    chosen_lines = candidates[:polish_lines]
                    polish_target = torch.zeros_like(target_pos)
                    for _, k, _, _, _ in chosen_lines:
                        polish_target[0, k * S : (k + 1) * S] = True
                    polish_kwargs = dict(sampler_kwargs)
                    polish_kwargs["return_confidence"] = True
                    if remask_steps > 0:
                        polish_kwargs["remask_steps"] = min(2, remask_steps)
                        polish_kwargs["remask_ratio"] = min(0.15, remask_ratio)
                        polish_kwargs["remask_threshold"] = min(0.75, remask_threshold)
                    pol_out, pol_conf = sample(
                        lambda x: model.denoiser(x, memory),
                        out,
                        polish_target,
                        polish_steps,
                        **polish_kwargs,
                    )
                    pol_raw = pol_out[0].tolist()
                    pol_conf_row = pol_conf[0].tolist()
                    for _, k, old_ids, old_dup, old_conf in chosen_lines:
                        new_line_ids = _line_tokens(pol_raw, k, S)
                        if not new_line_ids:
                            continue
                        new_dup = _has_adjacent_dup(new_line_ids)
                        new_conf = _line_confidence(pol_raw, pol_conf_row, k, S)
                        accept = (
                            (not old_ids)
                            or (old_dup and not new_dup)
                            or ((not new_dup) and new_conf >= old_conf)
                        )
                        if accept:
                            raw_out[k * S : (k + 1) * S] = pol_raw[k * S : (k + 1) * S]
                            conf_row[k * S : (k + 1) * S] = pol_conf_row[k * S : (k + 1) * S]

            new_ids = unpack_lines(raw_out, n_window, canvas)[c:]
            for k, ids in enumerate(new_ids):
                idx = start + k
                generated[idx] = ids
                if dedupe_lines:
                    rank = _dedupe_rank(ids, _line_confidence(raw_out, conf_row, c + k, S))
                    key = real_keys[idx]
                    prev = best_by_key.get(key)
                    if prev is None or rank > prev[0]:
                        best_by_key[key] = (rank, ids)
            start += n_new

    for j, i in enumerate(real_idx):
        ids = best_by_key[real_keys[j]][1] if dedupe_lines else generated[j]
        decoded = tokeniser.decode(ids)
        out_lines[i] = clean_doubled_punct(decoded) if clean_punct else decoded
    return {"lines": out_lines, "truncated": truncated}


def translate_songs(
    model,
    tokeniser,
    songs: Iterable[dict],
    steps: int = 16,
    ctx: int = 4,
    device: str = "cpu",
    **kwargs,
) -> Iterator[dict]:
    """Translate songs one at a time. Each input has "id" and "lines"; yields {"id", "lines", "truncated"}."""
    for song in songs:
        result = translate_song(
            model, tokeniser, list(song["lines"]), steps=steps, ctx=ctx, device=device, **kwargs
        )
        yield {"id": song["id"], **result}
