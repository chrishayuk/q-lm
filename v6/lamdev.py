"""EXPLORATORY (2026-12-07, QLM-ARCH-009+): LAMBADA *development* split (cimec/lambada validation, disjoint from the
lambada_openai test that BENCH scores) as a fast dev diagnostic. Last-word prediction: greedy accuracy (argmax ==
target, as lm-eval's acc), target log-prob, split by whether the target is in vocabulary and in the passage.
    python3 v6/lamdev.py ARM=SPEC.json [...]   (SPEC: candidate spec, or an eptr spec with base_spec)  env LAMDEV_N"""
import json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
N = int(os.environ.get("LAMDEV_N", "800"))
rows = [json.loads(l)["text"] for l in open(os.path.expanduser("~/chris-source/qlm-bench-artifacts/lambada-dev.jsonl"))]
rows = [rows[i] for i in np.random.default_rng(9).permutation(len(rows))[:N]]


def load(spec):
    s = json.load(open(spec))
    if "collread" in s:  # the collection read (v6/collread.py)
        from collread import CollReadBackend
        return CollReadBackend(spec)
    if "numread" in s:  # the operation read (v6/numread.py)
        from numread import NumReadBackend
        return NumReadBackend(spec)
    if "spell" in s:  # open vocabulary (v6/openvocab.py)
        from openvocab import OVBackend
        return OVBackend(spec)
    if "ctx_state" in s:  # contextual state (v6/state.py)
        from state import StateBackend
        return StateBackend(spec)
    if "g_scene" in s:
        from scene import SceneBackend
        return SceneBackend(spec)
    if "rep_n" in s:
        from norepeat import RepBackend
        return RepBackend(spec)
    if "nfreq" in s:
        from onlinecopy import OCBackend
        return OCBackend(spec)
    if "g_pron" in s:
        from entcons import PronBackend
        return PronBackend(spec)
    if "g3" in s:
        from norestate import NRBackend
        return NRBackend(spec)
    if "g_new" in s:
        from entcons import EntBackend
        return EntBackend(spec)
    if "ngram" in s:
        from ngram import NgramMixBackend
        return NgramMixBackend(spec)
    if "a0" in s:
        from cal_backend import CalBackend
        return CalBackend(spec)
    if "base_spec" in s:
        from eptr_backend import EptrBackend
        return EptrBackend(spec)
    from engine_candidate import CandidateBackend
    return CandidateBackend(spec)


def run(be):
    out = []
    for t in rows:
        ctx, tgt = t.rsplit(" ", 1)
        tid = be.encode(tgt)
        if len(tid) != 1:
            continue
        tid = tid[0]
        s = be.session(4096)
        for x in be.encode(ctx):
            s.push_unscored(x)
        lp = np.asarray(s.next_log_probs())
        inv = tid != be.unk
        inctx = tgt in ctx.split()
        out.append((inv, inctx, int(np.argmax(lp)) == tid and inv, lp[tid] if inv else np.nan, int((lp > lp[tid]).sum()) if inv else -1))
    return out


for arm in (sys.argv[1:] if __name__ == "__main__" else []):
    name, spec = arm.split("=", 1)
    r = run(load(spec))
    a = np.array([x[2] for x in r]); iv = np.array([x[0] for x in r]); ic = np.array([x[1] for x in r])
    cp = iv & ic; lp = np.array([x[3] for x in r]); rk = np.array([x[4] for x in r])
    print(f"{name}: n {len(r)} acc {a.mean():.4f} | copyable {cp.mean():.3f}: acc {a[cp].mean():.4f} lp {np.nanmean(lp[cp]):.3f} "
          f"top10 {(rk[cp] < 10).mean():.3f} | in-vocab not-in-ctx acc {a[iv & ~ic].mean():.4f} lp {np.nanmean(lp[iv & ~ic]):.3f}", flush=True)
