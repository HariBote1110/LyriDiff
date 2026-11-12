"""Parent-side independent check: input dependence, ANE correctness, timing."""
import sys, time
sys.path.insert(0, "ane_export_research/tools")
import numpy as np, torch, coremltools as ct
import model as M, common as C

size, style, output = "s195", "ane", "logits"
torch.manual_seed(0)
built = M.build_pair(size, style, output)
enc, den = built[0], built[1]
enc.eval(); den.eval()
d = C.artefact_dir(size, style, output)
rng = np.random.default_rng(999)  # seeds never used by the harness
def ids(): return rng.integers(0, 32000, size=(1, 256), dtype=np.int32)
for cu in ("CPU_ONLY", "CPU_AND_NE"):
    mlm = ct.models.MLModel(str(d) + "/denoiser.mlpackage", compute_units=getattr(ct.ComputeUnit, cu))
    spec_in = [i.name for i in mlm.get_spec().description.input]
    outs = []
    for trial in range(2):
        src, tgt = ids(), ids()
        with torch.no_grad():
            mem = enc(torch.from_numpy(src))
            ref = den(torch.from_numpy(tgt), mem).numpy()
        feed = {}
        for n in spec_in:
            feed[n] = tgt if "ids" in n else mem.numpy().astype(np.float32)
        out = list(mlm.predict(feed).values())[0]
        outs.append(out)
        corr = np.corrcoef(out.ravel()[::97], ref.ravel()[::97])[0, 1]
        # argmax excluding the input token itself (tied embeddings make that trivial)
        r2 = ref.copy(); o2 = out.copy()
        idx = tgt[0]
        r2[0, np.arange(256), idx] = -1e9; o2[0, np.arange(256), idx] = -1e9
        print(cu, "trial", trial, "ref std %.3f" % ref.std(), "max abs diff %.4f" % np.abs(out - ref).max(),
              "corr %.6f" % corr,
              "argmax agree %.3f" % (out.argmax(-1) == ref.argmax(-1)).mean(),
              "trivial(argmax==input) %.3f" % (ref.argmax(-1)[0] == idx).mean(),
              "argmax agree excl. input token %.3f" % (o2.argmax(-1) == r2.argmax(-1)).mean())
    print(cu, "outputs differ between inputs: mean abs delta %.4f" % np.abs(outs[0] - outs[1]).mean())
    ts = []
    for i in range(25):
        t = time.perf_counter(); mlm.predict(feed); ts.append((time.perf_counter() - t) * 1e3)
    print(cu, "my timing median ms %.2f" % np.median(ts[5:]))
