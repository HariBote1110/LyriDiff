"""1 曲を訳す: 行を K 行の窓で先頭から処理する（markdown/model-spec.md, section 5.4）。

- 空の行（strip 後に空）と、トークン化して 0 トークンになる行はモデルに渡さず、出力は ""。
- S トークンを超える行は先頭 S トークンに切り詰め、入力の添字を truncated に入れる。
- 最初の窓は文脈 0 行。以降の窓は直前に訳した ctx 行（原文と生成済みの訳のトークン）を
  先頭に置き、新しい行を K - ctx 行訳す。
- 決定的（温度なし）。torch.no_grad() の下で、モデルを eval モードにして動かす。
"""

from collections.abc import Iterable, Iterator

import torch

from lyridiff.canvas import pack_lines, unpack_lines
from lyridiff.diffusion import line_positions, sample


def translate_song(
    model,
    tokeniser,
    lines: list[str],
    steps: int = 16,
    ctx: int = 4,
    device: str = "cpu",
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
    for i, line in enumerate(lines):
        text = line.strip()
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

    n_real = len(real_idx)
    generated: list[list[int]] = [[] for _ in range(n_real)]

    model.eval()
    with torch.no_grad():
        start = 0
        while start < n_real:
            c = 0 if start == 0 else ctx
            n_new = min(K - c, n_real - start)
            n_window = c + n_new
            window = range(start - c, start + n_new)

            src = pack_lines([real_src[j] for j in window], canvas)
            src_t = torch.as_tensor(src, dtype=torch.long, device=device)[None]
            memory = model.encoder(src_t)

            ctx_ids = [generated[j] for j in range(start - c, start)]
            init = torch.as_tensor(pack_lines(ctx_ids, canvas), dtype=torch.long, device=device)[None]
            _, target_pos = line_positions(
                torch.tensor([n_window], device=device),
                torch.tensor([c], device=device),
                canvas,
            )

            out = sample(lambda x: model.denoiser(x, memory), init, target_pos, steps)
            new_ids = unpack_lines(out[0].tolist(), n_window, canvas)[c:]
            for k, ids in enumerate(new_ids):
                generated[start + k] = ids
            start += n_new

    for j, i in enumerate(real_idx):
        out_lines[i] = tokeniser.decode(generated[j])
    return {"lines": out_lines, "truncated": truncated}


def translate_songs(
    model,
    tokeniser,
    songs: Iterable[dict],
    steps: int = 16,
    ctx: int = 4,
    device: str = "cpu",
) -> Iterator[dict]:
    """Translate songs one at a time. Each input has "id" and "lines"; yields {"id", "lines", "truncated"}."""
    for song in songs:
        result = translate_song(
            model, tokeniser, list(song["lines"]), steps=steps, ctx=ctx, device=device
        )
        yield {"id": song["id"], **result}
