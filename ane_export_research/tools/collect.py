"""artefacts/<config>/{meta,parity,bench}.json を集めて notes/raw/results.json と results.md を作る。

値は JSON からのみ生成する（手で数値を書かない）。欠けているものは「未実行」と明記する。
"""

import json
import os

from common import CONFIGS, RAW_DIR, artefact_dir, config_name, lib_versions

UNITS = ["CPU_ONLY", "CPU_AND_NE", "CPU_AND_GPU", "ALL"]


def _load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def gather():
    configs = []
    for size, style, output in CONFIGS:
        d = artefact_dir(size, style, output)
        name = config_name(size, style, output)
        configs.append({
            "name": name, "size": size, "style": style, "output": output,
            "meta": _load(os.path.join(d, "meta.json")),
            "parity": _load(os.path.join(d, "parity.json")),
            "bench": _load(os.path.join(d, "bench.json")),
        })
    return configs


def _fmt(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _ms(stats):
    if not stats:
        return "—"
    return f"{stats['median']:.2f} / {stats['p10']:.2f} / {stats['p90']:.2f} / {stats['min']:.2f}"


def _cell(bench, module, unit, pass_idx):
    if bench is None:
        return None
    for c in bench.get("cells", []):
        if c.get("module") == module and c.get("compute_units") == unit and c.get("pass") == pass_idx:
            return c
    return None


def _err(rec):
    if rec is None:
        return "未実行"
    e = rec.get("error") or rec.get("error_type")
    return f"失敗: {e}"


def results_md(configs):
    lines = []
    w = lines.append
    w("# 計測結果（自動生成: tools/collect.py）")
    w("")
    w("単位: 時間は ms、サイズは bytes（mlpackage はディレクトリ合計）。遅延は `median / p10 / p90 / min`、30 回計測の pass 1（初回プロセス）。")
    w("")
    w("## 1. パラメータ数・成果物サイズ・変換時間")
    w("")
    w("| 構成 | enc params | dec params | unique total | CoreML enc bytes | CoreML dec bytes | ONNX enc bytes | ONNX dec bytes | CoreML enc wall s | CoreML dec wall s | ONNX enc wall s | ONNX dec wall s | ONNX method (enc/dec) |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for c in configs:
        m = c["meta"]
        if m is None:
            w(f"| {c['name']} | 未実行 | | | | | | | | | | | |")
            continue
        cm, on = m["coreml"], m["onnx"]
        def cf(key, field):
            v = cm.get(key, {})
            return v.get(field) if v.get("ok") else f"失敗({v.get('error_type')})"
        def of(key, field):
            v = on.get(key, {})
            return v.get(field) if v.get("ok") else f"失敗({v.get('error_type') or v.get('dynamo_error', {}).get('error_type')})"
        w(f"| {c['name']} | {m['params']['encoder_module']:,} | {m['params']['denoiser_module']:,} | "
          f"{m['params']['unique_total']:,} | {cf('encoder', 'bytes')} | {cf('denoiser', 'bytes')} | "
          f"{of('encoder', 'bytes')} | {of('denoiser', 'bytes')} | {cf('encoder', 'wall_s')} | {cf('denoiser', 'wall_s')} | "
          f"{of('encoder', 'wall_s')} | {of('denoiser', 'wall_s')} | "
          f"{on['encoder'].get('method')} / {on['denoiser'].get('method')} |")
    w("")
    w("失敗の詳細は各 meta.json の `error` を参照。")
    w("")

    w("## 2. PyTorch との一致（parity）")
    w("")
    w("encoder は memory の最大絶対誤差。denoiser は PyTorch の memory を入力に与えた上での比較。")
    w("")
    w("| 構成 | 対象 | ランタイム | 結果 |")
    w("|---|---|---|---|")
    for c in configs:
        p = c["parity"]
        if p is None:
            w(f"| {c['name']} | — | — | 未実行 |")
            continue
        for mod in ("encoder", "denoiser"):
            for rt in ("coreml_cpu_only", "onnxruntime_cpu"):
                r = p[mod].get(rt, {})
                if not r.get("ok"):
                    res = _err(r)
                elif mod == "encoder":
                    res = f"max abs diff {r['max_abs_diff']:.2e}, mean abs diff {r['mean_abs_diff']:.2e}"
                elif "argmax_agreement" in r:
                    res = (f"max abs diff {r['max_abs_diff']:.2e}, argmax 一致率 {r['argmax_agreement']:.4f} "
                           f"({r['positions']} 位置)")
                else:
                    res = (f"token 一致率 {r['token_agreement']:.4f} ({r['positions']} 位置), "
                           f"confidence 最大絶対誤差 {r['confidence_max_abs_diff']:.2e}")
                w(f"| {c['name']} | {mod} | {rt} | {res} |")
    w("")

    w("## 3. ロード時間（ms）")
    w("")
    w("| 構成 | 対象 | compute units | load pass1 | load pass2 |")
    w("|---|---|---|---:|---:|")
    for c in configs:
        for mod in ("encoder", "denoiser"):
            for unit in UNITS:
                p1, p2 = _cell(c["bench"], mod, unit, 1), _cell(c["bench"], mod, unit, 2)
                if p1 is None or not p1.get("ok"):
                    w(f"| {c['name']} | {mod} | {unit} | {_err(p1)} | {_err(p2)} |")
                    continue
                w(f"| {c['name']} | {mod} | {unit} | {_fmt(p1['load_ms'], 1)} | "
                  f"{_fmt(p2['load_ms'], 1) if p2 and p2.get('ok') else _err(p2)} |")
    w("")

    w("## 4. 推論遅延（ms、median / p10 / p90 / min、pass 1）")
    w("")
    w("| 構成 | 対象 | compute units | 結果 | pass 2 median |")
    w("|---|---|---|---|---:|")
    for c in configs:
        for mod in ("encoder", "denoiser"):
            for unit in UNITS:
                p1, p2 = _cell(c["bench"], mod, unit, 1), _cell(c["bench"], mod, unit, 2)
                if p1 is None or not p1.get("ok"):
                    w(f"| {c['name']} | {mod} | {unit} | {_err(p1)} | {_err(p2)} |")
                    continue
                p2s = f"{p2['latency_ms']['median']:.2f}" if p2 and p2.get("ok") else _err(p2)
                w(f"| {c['name']} | {mod} | {unit} | {_ms(p1['latency_ms'])} | {p2s} |")
    w("")

    w("## 5. CPU_AND_NE の compute plan（演算数、main のトップレベル）")
    w("")
    w("| 構成 | 対象 | 演算総数 | NeuralEngine | GPU | CPU | 使用情報なし(const 等) | 状態 |")
    w("|---|---|---:|---:|---:|---:|---:|---|")
    for c in configs:
        for mod in ("encoder", "denoiser"):
            cell = _cell(c["bench"], mod, "CPU_AND_NE", 1)
            cp = cell.get("compute_plan") if cell else None
            if cp is None:
                w(f"| {c['name']} | {mod} | — | — | — | — | — | {_err(cell)} |")
            elif cp.get("status") != "ok":
                w(f"| {c['name']} | {mod} | — | — | — | — | — | not determined: {cp.get('error')} |")
            else:
                k = cp["preferred_device_counts"]
                w(f"| {c['name']} | {mod} | {cp['operations_total']} | {k['neural_engine']} | {k['gpu']} | "
                  f"{k['cpu']} | {k['no_usage_info']} | ok |")
    w("")

    w("## 6. onnxruntime CPUExecutionProvider（denoiser、ms）")
    w("")
    w("| 構成 | pass | load ms | median / p10 / p90 / min |")
    w("|---|---:|---:|---|")
    for c in configs:
        b = c["bench"]
        if b is None:
            w(f"| {c['name']} | — | — | 未実行 |")
            continue
        for rec in b.get("ort_cpu_denoiser", []):
            if rec.get("ok"):
                w(f"| {c['name']} | {rec['pass']} | {_fmt(rec['load_ms'], 1)} | {_ms(rec['latency_ms'])} |")
            else:
                w(f"| {c['name']} | — | — | {_err(rec)} |")
    w("")
    return "\n".join(lines)


def main():
    configs = gather()
    os.makedirs(RAW_DIR, exist_ok=True)
    out = {
        "generated_by": "ane_export_research/tools/collect.py",
        "environment": lib_versions(),
        "configs": [],
    }
    for c in configs:
        entry = {"name": c["name"], "size": c["size"], "style": c["style"], "output": c["output"]}
        for key in ("meta", "parity", "bench"):
            entry[key] = c[key] if c[key] is not None else {"status": "未実行（該当ファイルなし）"}
        out["configs"].append(entry)
    with open(os.path.join(RAW_DIR, "results.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    with open(os.path.join(RAW_DIR, "results.md"), "w") as f:
        f.write(results_md(configs))
    print("wrote", os.path.join(RAW_DIR, "results.json"), "and results.md")


if __name__ == "__main__":
    main()
