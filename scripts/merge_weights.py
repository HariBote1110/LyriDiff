#!/usr/bin/env python3
"""Weight-space merging and layer-scoped task-vector arithmetic for LyriDiff checkpoints.

Runs on CPU in a few seconds (0W GPU). Saves a slim inference checkpoint containing
`ema` and `model_config` (~780 MB for s195) directly loadable by `model_from_checkpoint()`.

Examples:
  # 50/50 Model Soup of v2 and v3a
  python scripts/merge_weights.py --out merged.pt \
    --base /path/v2/latest.pt=0.5 --base /path/v3a/latest.pt=0.5

  # Model Soup + layer-scoped context/first-person task vector 0.25 * (v3b - v3a) on attention only
  python scripts/merge_weights.py --out merged_ctx.pt \
    --base /path/v2/latest.pt=0.5 --base /path/v3a/latest.pt=0.5 \
    --add-diff /path/v3b/latest.pt /path/v3a/latest.pt 0.25 attn
"""

import argparse
import json
import sys
from pathlib import Path

import torch


def _key_matches_scope(key: str, scope: str) -> bool:
    if scope == "all":
        return True
    if scope == "attn":
        return ".attn." in key or ".self_attn." in key or ".cross_attn." in key
    if scope == "dec_attn":
        return key.startswith("denoiser.") and (".self_attn." in key or ".cross_attn." in key)
    if scope == "ffn":
        return ".ffn." in key
    if scope == "enc":
        return key.startswith("encoder.")
    if scope == "dec":
        return key.startswith("denoiser.")
    if scope == "no_embed":
        return "tok.weight" not in key
    raise ValueError(f"unknown scope: {scope!r}")


def _load_weights(path: str, section: str) -> tuple[dict[str, torch.Tensor], dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if section not in ck:
        raise KeyError(f"{path} has no section {section!r} (available: {list(ck)})")
    return ck[section], ck["model_config"]


def _slerp_tensor(a: torch.Tensor, b: torch.Tensor, w_a: float, dot_threshold: float = 0.9995) -> torch.Tensor:
    """Spherical linear interpolation returning weight w_a on a and (1 - w_a) on b.

    Falls back to linear interpolation for 1D tensors (norms/biases), near-zero norms,
    or nearly collinear tensors.
    """
    t = 1.0 - w_a
    if a.ndim < 2:
        return a.mul(w_a).add(b, alpha=t)
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    norm_a = torch.linalg.norm(a_flat)
    norm_b = torch.linalg.norm(b_flat)
    if norm_a < 1e-12 or norm_b < 1e-12:
        return a.mul(w_a).add(b, alpha=t)
    dot = torch.dot(a_flat / norm_a, b_flat / norm_b).clamp(-1.0, 1.0)
    if abs(float(dot)) > dot_threshold:
        return a.mul(w_a).add(b, alpha=t)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    s0 = torch.sin((1.0 - t) * theta) / sin_theta
    s1 = torch.sin(t * theta) / sin_theta
    out_norm = (1.0 - t) * norm_a + t * norm_b
    unit_interp = (a_flat / norm_a).mul(s0).add(b_flat / norm_b, alpha=float(s1))
    return unit_interp.mul(out_norm).reshape(a.shape)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Merge LyriDiff checkpoints in weight space (CPU).")
    p.add_argument("--out", required=True, help="output slim checkpoint path (.pt)")
    p.add_argument(
        "--base",
        action="append",
        required=True,
        help="base checkpoint and weight as PATH=WEIGHT (repeatable; weights should sum to 1.0)",
    )
    p.add_argument(
        "--slerp",
        action="store_true",
        help="use spherical linear interpolation (requires exactly 2 --base checkpoints)",
    )
    p.add_argument(
        "--add-diff",
        action="append",
        nargs=4,
        metavar=("POS", "NEG", "ALPHA", "SCOPE"),
        default=[],
        help="add ALPHA * (POS - NEG) on SCOPE (all|attn|dec_attn|ffn|enc|dec|no_embed)",
    )
    p.add_argument("--section", default="ema", choices=("ema", "model"))
    args = p.parse_args(argv)

    bases: list[tuple[str, float]] = []
    for spec in args.base:
        if "=" not in spec:
            raise ValueError(f"--base must be PATH=WEIGHT, got {spec!r}")
        path, w_str = spec.rsplit("=", 1)
        bases.append((path, float(w_str)))

    weight_sum = sum(w for _, w in bases)
    if abs(weight_sum - 1.0) > 1e-4:
        print(f"WARNING: base weights sum to {weight_sum:.6f} (expected 1.0)", file=sys.stderr)

    if args.slerp and len(bases) != 2:
        raise ValueError(f"--slerp requires exactly 2 --base checkpoints, got {len(bases)}")

    merged: dict[str, torch.Tensor] = {}
    ref_mc: dict | None = None
    if args.slerp:
        (path_a, w_a), (path_b, w_b) = bases
        w_norm = w_a / (w_a + w_b)
        sd_a, mc_a = _load_weights(path_a, args.section)
        sd_b, mc_b = _load_weights(path_b, args.section)
        if mc_a != mc_b:
            raise ValueError(f"model_config mismatch in {path_b}: {mc_b} != {mc_a}")
        ref_mc = mc_a
        for k, va in sd_a.items():
            if va.is_floating_point():
                merged[k] = _slerp_tensor(va.float(), sd_b[k].float(), w_norm)
            else:
                merged[k] = va.clone()
        del sd_a, sd_b
    else:
        for idx, (path, w) in enumerate(bases):
            sd, mc = _load_weights(path, args.section)
            if ref_mc is None:
                ref_mc = mc
                for k, v in sd.items():
                    merged[k] = v.float().mul(w) if v.is_floating_point() else v.clone()
            else:
                if mc != ref_mc:
                    raise ValueError(f"model_config mismatch in {path}: {mc} != {ref_mc}")
                for k, v in sd.items():
                    if v.is_floating_point():
                        merged[k].add_(v.float(), alpha=w)
            del sd

    applied_diffs = []
    for pos_path, neg_path, alpha_str, scope in args.add_diff:
        alpha = float(alpha_str)
        pos_sd, pos_mc = _load_weights(pos_path, args.section)
        neg_sd, neg_mc = _load_weights(neg_path, args.section)
        if pos_mc != ref_mc or neg_mc != ref_mc:
            raise ValueError(f"model_config mismatch in diff ({pos_path}, {neg_path})")
        n_edited = 0
        for k in merged:
            if merged[k].is_floating_point() and _key_matches_scope(k, scope):
                merged[k].add_(pos_sd[k].float() - neg_sd[k].float(), alpha=alpha)
                n_edited += 1
        del pos_sd, neg_sd
        applied_diffs.append({
            "pos": pos_path, "neg": neg_path, "alpha": alpha, "scope": scope, "keys_edited": n_edited
        })

    # Re-tie shared embedding keys cleanly if present
    if "tok.weight" in merged:
        for tied in ("encoder.tok.weight", "denoiser.tok.weight"):
            if tied in merged:
                merged[tied] = merged["tok.weight"]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ema": merged,
        "step": 0,
        "model_config": ref_mc,
        "merge_meta": {
            "section": args.section,
            "method": "slerp" if args.slerp else "linear",
            "bases": [{"path": p, "weight": w} for p, w in bases],
            "diffs": applied_diffs,
        },
    }
    torch.save(payload, out_path)
    print(json.dumps({
        "out": str(out_path),
        "method": "slerp" if args.slerp else "linear",
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 1),
        "bases": len(bases),
        "diffs": applied_diffs,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
