"""EXPLORATORY (2026-12-01): the 10k soft-tied readouts on the overnight penalised BC attention
(runs/explore/t10-BC-p.npy), refitted with the exact grouped tied fit (pread.fit_tied_grouped), and
checkpointed for the NAME-RECALL diagnostic. lam_w = lam_t = 1e-6, lam_b = 1e-5 (the overnight dev choices).
  tied       prior E^T, beta free
  shuffled   prior columns permuted among words seen in the readout rows (np.random.default_rng(4)), beta free
The untied model is ckpt/explore-10k-BC-pen (beta = 0 at the same penalty, since lam_t = lam_w).
Checks: tied select against the overnight full-vocabulary fit (runs/explore/t10-BC-tied-1.tok.npy, 5.1942);
engine reproduction of each checkpoint. Results: docs/tables/explore/tied10k.json.
Prototype status: experiment harness; 10k soft-tied readouts, checkpointed; uses qlm-block::fit::attention,
qlm-block::model, qlm-block::readout::linear."""
import json, math, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-10k", "--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import ckpt, native, pread, xdiag  # noqa: E402

native.install(G)  # Rust-first: native attention states

qlm, e, DATA, states, V, D, EMB0 = (G[k] for k in ("qlm", "e", "DATA", "states", "V", "D", "EMB"))
V1 = V + 1
ET = np.ascontiguousarray(EMB0[:V1].T)
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
POPS = xdiag.populations(e, 10000, ys)
counts = np.bincount([w for s in e.train[:10000] for w in s], minlength=V1)
seen = np.flatnonzero(counts[:V] > 0)
PS = ET.copy()
PS[:, seen] = ET[:, np.random.default_rng(4).permutation(seen)]
p = np.load("runs/explore/t10-BC-p.npy")
X = {k: states(DATA[k], p) for k in ("ro", "fit", "sel")}
tokB = np.load("runs/explore/t10-BC.tok.npy")
RES = "docs/tables/explore/tied10k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"note": __doc__.split("\n")[0]}  # resumable: done priors are skipped
q1 = 17
M, bb, qb = p[:q1 * q1].reshape(q1, q1), p[q1 * q1:q1 * q1 + 4], p[q1 * q1 + 4:].reshape(4, q1)
for name, prior in (("tied", ET), ("shuffled", PS)):
    if name in res:
        continue
    # native (2026-12-01): the engine's tied kernel via pread.fit_grouped_native; same objective as fit_tied_grouped
    W, beta, _, rec = pread.fit_grouped_native(qlm, X["ro"], yr, V1, 1e-6, 1e-5, prior=np.vstack([np.zeros((D, V1)), prior]), beta_free=True)
    tok = pread.diagnostics(X["sel"], ys, W, POPS["unseen"], POPS["common"])[0]
    rec.update(dev=pread.dev_bits(qlm, X["fit"], yf, W), select=float(tok.mean()), vs_untied=xdiag.report(e, tok, tokB, POPS, ys))
    if name == "tied":
        ref = np.load("runs/explore/t10-BC-tied-1.tok.npy")
        rec["vs_overnight_full_vocab"] = {"select_ref": float(ref.mean()), "max_token_gap": float(np.abs(tok - ref).max())}
    np.save(f"runs/explore/t10-BC-{name}-g.tok.npy", tok)
    out = f"ckpt/explore-10k-BC-pen-{name}"
    if not os.path.exists(out):
        ckpt.derive("ckpt/fblock-F1-10k", out, note=f"EXPLORATORY 2026-12-01: 10k penalised BC, soft-tied readout ({name} prior), v6/tied10k.py",
                    attention={"selection": "all", "weighting": "softmax", "temp": 1.0}, readout=W, replace={"m": M, "bb": bb}, add={"qb": qb})
    mc = qlm.BlockModel(out)
    got = np.concatenate([mc.run(s)["logp"] for s in e.sel]) / -math.log(2)
    rec["engine_max_token_gap"] = float(np.abs(got - tok).max())
    assert rec["engine_max_token_gap"] < 1e-8
    res[name] = rec
    json.dump(res, open(RES, "w"), indent=1)
    e.log(f"[T10G] {name}: beta {beta:.4f}; objective {rec['objective']:.12f}; full grad {rec['grad_max']:.1e}; complete {rec['complete']}; {rec['iterations']} it, "
          f"{rec['seconds']:.0f}s; groups {rec['unseen_groups']}; dev {rec['dev']:.4f}; select {rec['select']:.4f}; vs untied: {xdiag.line(rec['vs_untied'])}; "
          f"engine gap {rec['engine_max_token_gap']:.1e}" + (f"; vs overnight full-vocab max token gap {rec['vs_overnight_full_vocab']['max_token_gap']:.1e}" if name == "tied" else ""))
