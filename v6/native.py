"""THE NATIVE LEARNING PATH for runners that exec lcurve.py's definitions (2026-12-01, Rust-first policy).
install(G) replaces lcurve's numpy attention (states, loss_grad) with the engine's qlm.AttentionStep, one per
data split, after asserting parity against the numpy reference on that split at a seeded random point
(states 1e-12 abs; loss 1e-10 rel; gradient 1e-8 rel). It refuses an engine without AttentionStep and never
falls back to numpy. Returns a manifest of the backends to record in every experiment's results."""
import time

import numpy as np


def install(G, splits=("att", "ro", "fit", "sel"), check=True):
    qlm, e, DATA, EMB, EQ, START, NP, args = (G[k] for k in ("qlm", "e", "DATA", "EMB", "EQ", "START", "NP", "args"))
    if not hasattr(qlm, "AttentionStep"):
        raise SystemExit(f"engine {qlm.__file__} has no AttentionStep: refusing to fall back to numpy")
    src = {"att": e.train[:args.att], "ro": e.train[:args.ro], "fit": e.fit, "sel": e.sel}
    steps, man = {}, {"engine_module": qlm.__file__, "attention": "native qlm.AttentionStep", "readout": "native qlm.linear_grouped_tied_nll_grad (pread.fit_grouped_native)",
                      "optimiser": "SciPy L-BFGS-B (Python)", "parity": {}}
    num_states, num_loss_grad = G["states"], G["loss_grad"]
    rng = np.random.default_rng(0)
    p = 0.3 * rng.standard_normal(NP)
    for k in splits:
        d_ = DATA[k]
        if id(d_) in steps:
            continue
        seqs = src[k]
        tok = np.concatenate([np.asarray(s, dtype=np.int64) for s in seqs])
        off = np.r_[0, np.cumsum([len(s) for s in seqs])].astype(np.int64)
        assert np.array_equal(tok, d_["y"]), f"{k}: native token order differs from lcurve's pairs"
        cur = np.asarray(qlm.attn_queries(tok, off, START))
        assert np.array_equal(cur, d_["cur"]), f"{k}: native query words differ"
        A = qlm.AttentionStep(EMB, EQ, tok, off, cur, (1, 3, 7))
        assert A.n == d_["n"]
        steps[id(d_)] = A
        if check:
            t0 = time.time()
            xs = float(np.abs(np.asarray(A.states(p)) - num_states(d_, p)).max())
            rec = {"states_max_abs_diff": xs, "positions": int(A.n), "pairs": int(A.pairs)}
            if k in ("att", "fit"):
                W = np.ascontiguousarray(0.05 * rng.standard_normal((2 * EMB.shape[1] + 1, len(EMB) - 1)))  # V words + END
                fn, gn = A.loss_grad(p, W)
                fr, gr = num_loss_grad(p, d_, W)
                rec.update(loss_rel_diff=abs(fn - fr) / abs(fr), grad_max_rel_diff=float(np.abs(np.asarray(gn) - gr).max() / np.abs(gr).max()))
                assert rec["loss_rel_diff"] < 1e-10 and rec["grad_max_rel_diff"] < 1e-8, (k, rec)
            assert xs < 1e-12, (k, xs)
            rec["seconds"] = time.time() - t0
            man["parity"][k] = rec

    def states(d_, p_):
        return np.ascontiguousarray(steps[id(d_)].states(np.ascontiguousarray(p_, dtype=np.float64)))

    def loss_grad(p_, d_, W, want_grad=True):
        A = steps[id(d_)]
        p_ = np.ascontiguousarray(p_, dtype=np.float64)
        W = np.ascontiguousarray(W)
        if not want_grad:
            return float(A.loss(p_, W))
        f, g = A.loss_grad(p_, W)
        return float(f), np.asarray(g)

    G["states"], G["loss_grad"] = states, loss_grad
    G["NATIVE_MANIFEST"] = man
    e.log(f"[native] attention through qlm.AttentionStep ({qlm.__file__}); parity {man['parity']}")
    return man
