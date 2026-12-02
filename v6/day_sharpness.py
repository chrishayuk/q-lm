"""READING ONLY (daytime 2026-12-01, workstream 6): why does the penalised 100k BC readout generate worse text than the
early-stopped one at the same select bits? Both readouts sit on the SAME attention (historical BC round 3) and states,
so per position: NLL (bits), predictive entropy H (bits), top-1 probability, and the mass on classes unseen in the
15k readout rows. A sharp-but-calibrated model has mean H close to mean NLL; H > NLL means over-dispersed.
Also by target frequency band. Output: docs/tables/explore/day-sharpness.json.
Prototype status: analysis or report; readout sharpness and dispersion; uses qlm-block::fit::attention,
qlm-block::readout::linear."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "day-sharpness", "--d", "64", "--rep", "100000", "--att", "15000", "--ro", "15000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import ckpt, native  # noqa: E402

native.install(G, splits=("sel",), check=False)
e, DATA, states, V = (G[k] for k in ("e", "DATA", "states", "V"))
V1 = V + 1
ys, yr = DATA["sel"]["y"], DATA["ro"]["y"]
seen = np.bincount(yr, minlength=V1) > 0
cnt = np.bincount(yr, minlength=V1)
p = np.load("runs/day100k/BCh-p.npy")
X = states(DATA["sel"], p)
X1 = np.hstack([X, np.ones((len(X), 1))])
_, arr, _ = ckpt.load("ckpt/fblock-F1-100k-att-learnBC")
MODELS = {"BC early-stopped (historical readout)": arr["w"], "BCh penalised (lam_w 1e-6, lam_b 1e-5)": np.load("runs/day100k/BCh-W.npy")}
out = {"note": __doc__.split("\n")[0], "positions": int(len(ys))}
band = np.where(cnt[ys] >= 500, "target count >= 500", np.where(cnt[ys] >= 20, "target count 20-499", "target count < 20"))
for name, W in MODELS.items():
    Z = X1 @ W
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    P /= P.sum(1, keepdims=True)
    nll = -np.log2(P[np.arange(len(ys)), ys])
    H = -(P * np.log2(np.maximum(P, 1e-300))).sum(1)
    r = {"nll": float(nll.mean()), "entropy": float(H.mean()), "entropy_minus_nll": float((H - nll).mean()), "top1_prob": float(P.max(1).mean()),
         "mass_on_readout_unseen": float(P[:, ~seen].sum(1).mean()), "mass_on_count_lt5": float(P[:, cnt < 5].sum(1).mean()),
         "by_band": {b: {"nll": float(nll[band == b].mean()), "entropy": float(H[band == b].mean()), "n": int((band == b).sum())} for b in np.unique(band)}}
    out[name] = r
    print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "by_band"}))
    for b, v in r["by_band"].items():
        print(f"   {b}: nll {v['nll']:.3f}, entropy {v['entropy']:.3f} (n {v['n']})")
json.dump(out, open("docs/tables/explore/day-sharpness.json", "w"), indent=1)
