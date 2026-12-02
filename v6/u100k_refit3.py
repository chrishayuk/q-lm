"""Refit-matched U-100k under the EARLY-STOPPED rule (the ATTENTION-SCALE-001 confound measurement).
SCALE-001's U-100k had one readout fit; B and BC had three rounds, each refitting the readout from the previous
W. Here U's readout (runs/attnscale/100k/U-W.npy) is refitted three more times, each from the previous W, with
attention uniform, by the same rule (qexp.fit_linear, maxiter 300, dev 0-999 early stopping) on the same 15k
fitting sentences. Gate first: the states must reproduce U.tok.npy exactly. Writes
docs/tables/u100k-refit3.json and checkpoints ckpt/fblock-F1-100k-att-uniformU-refit3 (engine reproduces select).
Prototype status: experiment harness; refit-matched uniform-attention control; uses qlm-block::model,
qlm-block::readout::linear."""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "u100k-refit3", "--d", "64", "--rep", "100000", "--att", "15000", "--ro", "15000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import ckpt, pread  # noqa: E402
qlm, e, DATA, states, NP, tok_bits = (G[k] for k in ("qlm", "e", "DATA", "states", "NP", "tok_bits"))
p0 = np.zeros(NP)
W = np.load("runs/attnscale/100k/U-W.npy")
ref = np.load("runs/attnscale/100k/U.tok.npy")
t0 = tok_bits(p0, W, DATA["sel"])
gap = float(np.abs(t0 - ref).max())
e.log(f"[U3] gate: U-W.npy under these states reproduces U.tok.npy: max gap {gap:.1e}; select {t0.mean():.6f}")
assert gap < 1e-9, "states differ from SCALE-001's"
X, Xf = states(DATA["ro"], p0), states(DATA["fit"], p0)
y, yf = DATA["ro"]["y"], DATA["fit"]["y"]
out = {"start": {"select": float(t0.mean())}, "refits": []}
for k in range(3):
    W, r = e.fit_linear(X, y, Xf, yf, W, f"U-100k refit {k + 1}")
    t = tok_bits(p0, W, DATA["sel"])
    out["refits"].append({"dev": r["dev_fit_bits"], "select": float(t.mean()), "best_iter": r["best_iter"], "stop": r["stop"], "seconds": r["seconds"]})
    e.log(f"[U3] refit {k + 1}: {out['refits'][-1]}")
    np.save(f"runs/attnscale/100k/U-refit{k + 1}-W.npy", W)
    np.save(f"runs/attnscale/100k/U-refit{k + 1}.tok.npy", t)
bc, b = np.load("runs/attnscale/100k/BC-100k.tok.npy"), np.load("runs/attnscale/100k/B-100k.tok.npy")
out["contrasts"] = {"BC - U(1 fit)": e.contrast(bc, ref), "BC - U(refit3)": e.contrast(bc, t), "B - U(refit3)": e.contrast(b, t), "U(refit3) - U(1 fit)": e.contrast(t, ref)}
for k_, v in out["contrasts"].items():
    e.log(f"[U3] {k_}: {v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] counts {v['counts']}")
OUTC = "ckpt/fblock-F1-100k-att-uniformU-refit3"
if not os.path.exists(OUTC):
    cid = ckpt.derive("ckpt/fblock-F1-100k", OUTC, note="U-100k refit-matched (3 more early-stopped refits), u100k_refit3.py",
                      attention={"selection": "all", "weighting": "softmax", "temp": 1.0}, readout=W,
                      replace={"m": np.zeros((17, 17)), "bb": np.zeros(4)}, add={"qb": np.zeros((4, 17))})
mc = qlm.BlockModel(OUTC)
got = np.concatenate([mc.run(s)["logp"] for s in e.sel]) / -math.log(2)
out["checkpoint"] = {"path": OUTC, "engine_max_token_gap": float(np.abs(got - t).max())}
e.log(f"[U3] checkpoint {OUTC}: engine gap {out['checkpoint']['engine_max_token_gap']:.1e}")
assert out["checkpoint"]["engine_max_token_gap"] < 1e-9
json.dump(out, open("docs/tables/u100k-refit3.json", "w"), indent=1)
