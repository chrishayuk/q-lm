"""CHECK (2026-12-01, Rust-first policy): the full native learning path (native.install: qlm.AttentionStep for
states and the attention loss/gradient; pread.fit_grouped_native for every readout) reproduces existing 1k and
10k results before anything is scaled. For each model: the native fit warm-started from the saved solution
(unique optimum: a correct native objective has ~zero gradient there and changes nothing) and its select bits
against the saved per-token scores; at 1k also a cold fit from zero. Usage: python3 v6/check_native_path.py 1k|10k
Results: docs/tables/native-path-check.json.
Prototype status: experiment harness; check: the native learning path reproduces existing 1k and 10k results; uses
qlm-block::fit::attention, qlm-block::readout::linear."""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = sys.argv[1]
N = {"1k": 1000, "10k": 10000}[CELL]
sys.argv = ["lcurve.py", "--tag", f"native-check-{CELL}", "--d", "32", "--rep", str(N), "--att", str(N), "--ro", str(N), "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import native, pread, xdiag  # noqa: E402

man = native.install(G)
qlm, e, DATA, NP, V, D, EMB0 = (G[k] for k in ("qlm", "e", "DATA", "NP", "V", "D", "EMB"))
states = G["states"]
V1 = V + 1
yr, ys = DATA["ro"]["y"], DATA["sel"]["y"]
POPS = xdiag.populations(e, N, ys)
PRIOR = np.ascontiguousarray(np.vstack([np.zeros((D, V1)), EMB0[:V1].T]))
lr = lambda c, r: np.r_[np.full(D, c), np.full(D, r)]
MODELS = {"1k": [("U pen (attreg-U)", np.zeros(NP), lr(1e-5, 1e-5), 1e-5, None, "attreg-U"),
                 ("BC coop, block-penalised", "coop-3e-05-r1-p", lr(1e-5, 3e-5), 1e-5, None, "coop-3e-05"),
                 ("BC coop tied", "coop-3e-05-r1-p", lr(1e-5, 3e-5), 1e-5, PRIOR, "combo-tied")],
          "10k": [("BC pen (t10-BC)", "t10-BC-p", lr(1e-6, 1e-6), 1e-5, None, "t10-BC")]}
WPATH = {"attreg-U": "attreg-U-W", "coop-3e-05": "coop-3e-05-r1-W", "combo-tied": "combo-tied-W", "t10-BC": "t10-BC-W"}
P = "docs/tables/native-path-check.json"
out = json.load(open(P)) if os.path.exists(P) else {}
cell = out[CELL] = {"manifest": man, "models": {}}
for name, p, LR, LB, prior, ref in MODELS[CELL]:
    p = p if isinstance(p, np.ndarray) else np.load(f"runs/explore/{p}.npy")
    X, Xs = states(DATA["ro"], p), states(DATA["sel"], p)
    W0 = np.load(f"runs/explore/{WPATH[ref]}.npy")
    # warm start: the saved full W in grouped coordinates (theta = W * sqrt(m); beta from a least-squares fit for tied)
    seen = np.bincount(yr, minlength=V1) > 0
    beta0 = 0.0
    if prior is not None:
        R = W0[D:2 * D]
        beta0 = float((R * prior[D:]).sum() / (prior[D:] ** 2).sum())
    th0 = None
    if prior is None:
        th0 = np.r_[pread.to_collapsed(W0, yr, V1).ravel(), 0.0]
    runs = {}
    for start, t in (("warm", th0), ("zero", None)):
        if start == "warm" and t is None:
            continue
        if start == "zero" and CELL == "10k":
            continue
        W, beta, _, rec = pread.fit_grouped_native(qlm, X, yr, V1, LR, LB, prior=prior, beta_free=prior is not None, W0c=t)
        tok = pread.diagnostics(Xs, ys, W, POPS["unseen"], POPS["common"])[0]
        reft = np.load(f"runs/explore/{ref}.tok.npy")
        rec.update(select=float(tok.mean()), select_ref=float(reft.mean()), max_token_gap=float(np.abs(tok - reft).max()),
                   saved_solution_rel_diff=float(np.abs(W - W0).max() / np.abs(W0).max()))
        runs[start] = rec
        e.log(f"[native-check {CELL}] {name} from {start}: select {rec['select']:.6f} (saved {rec['select_ref']:.6f}; max token gap {rec['max_token_gap']:.1e}); "
              f"objective {rec['objective']:.12f}; full grad {rec['grad_max']:.1e}; complete {rec['complete']}; {rec['iterations']} it; {rec['seconds']:.0f}s; beta {beta:.4f}")
    cell["models"][name] = runs
    json.dump(out, open(P, "w"), indent=1)
