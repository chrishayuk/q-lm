"""QLM-ATTENTION-GAP-001 addendum D (docs/qlm-attention-gap-001-protocol.md): score scale. Dense
softmax over Q-LM's own scores (N-soft's candidate set, since no C2 set counted) at
tau in {tau0/4, tau0/2, 2 tau0, 4 tau0}; tau chosen on dev 0-999 (tau0 = N-soft included, ties to
tau0); select scored only for the chosen tau.

    <qlm venv python> -E -P -u v6/attngap_d.py
Prototype status: experiment harness; ATTENTION-GAP-001 D: softmax score scale (qlm-block::attention); uses
qlm-block::model.
"""
import json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qexp  # noqa: E402

e = qexp.Exp("10k", "attngap-10k-d")
qlm = qexp.qlm
m = qlm.BlockModel("ckpt/fblock-F1-10k")
OUT = "runs/attngap/10k"
SPLITS = {"train": e.train, "fit": e.fit, "sel": e.sel}
main = json.load(open("docs/tables/attngap-10k.json"))
TAU0 = main["tau"]
c = json.load(open("docs/tables/attngap-10k-c.json"))
assert not any(c["contrasts"][k]["counts"] for k in ("C-self - N-soft", "C-start - N-soft", "C-both - N-soft")), "a C2 set counted: D would use it"
e.log(f"=== ATTENTION-GAP-001 D 10k at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; tau0 {TAU0:.4f}; candidate set: N-soft's (no C2 set counted)")
W0 = m.readout()
XK0 = np.asarray(m.states(e.train)[0])
res = {"tau0": TAU0, "sweep": {"tau0": {"tau": TAU0, "dev_fit_bits": main["arms"]["N-soft"]["refit"]["dev_fit_bits"]}}}
fits = {}
for label, f in (("tau0/4", 0.25), ("tau0/2", 0.5), ("2tau0", 2.0), ("4tau0", 4.0)):
    tau = TAU0 * f
    mm = m.with_reads(top=-1, weighting="softmax", temp=tau)
    X = {sp: mm.states(SPLITS[sp]) for sp in SPLITS}
    Xtr = np.asarray(X["train"][0])
    d = Xtr.shape[1] // 2
    scale = float(np.linalg.norm(XK0[:, d:], axis=1).mean() / max(np.linalg.norm(Xtr[:, d:], axis=1).mean(), 1e-300))
    Wst = W0.copy()
    Wst[d:2 * d] *= scale
    W, rec = e.fit_linear(Xtr, X["train"][1], X["fit"][0], X["fit"][1], Wst, f"N-soft {label}")
    res["sweep"][label] = {"tau": tau, "dev_fit_bits": rec["dev_fit_bits"], "refit": rec}
    fits[label] = (W, X["sel"])
    e.log(f"  {label:7s} tau {tau:.4f}: dev 0-999 {rec['dev_fit_bits']:.4f} ({rec['stop']}, best at {rec['best_iter']})")
best = min(res["sweep"], key=lambda k: (round(res["sweep"][k]["dev_fit_bits"], 6), k != "tau0"))
res["chosen"] = best
e.log(f"chosen on dev 0-999: {best}")
tok = {"N-soft": np.load(f"{OUT}/N-soft.tok.npy")}
if best != "tau0":
    W, (Xs, ys) = fits[best]
    Xs, ys = np.asarray(Xs), np.asarray(ys)
    lp = []
    for lo in range(0, len(Xs), 2000):
        z = Xs[lo:lo + 2000] @ W[:-1] + W[-1]
        z -= z.max(1, keepdims=True)
        lp.append(z[np.arange(len(z)), ys[lo:lo + 2000]] - np.log(np.exp(z).sum(1)))
    tok[best] = -np.concatenate(lp) / math.log(2)
    np.save(f"{OUT}/N-soft-{best.replace('/', '_')}.tok.npy", tok[best])
    c_ = e.contrast(tok[best], tok["N-soft"])
    res["select"] = {best: e.breakdown(tok[best])}
    res["contrast"] = {f"{best} - tau0": c_}
    e.log(f"{best} - tau0: {c_['diff']:+.4f} [{c_['ci95'][0]:+.4f}, {c_['ci95'][1]:+.4f}] counts {c_['counts']}  select {tok[best].mean():.4f}  "
          + " ".join(f"{g_}={v_:+.3f}" for g_, v_ in c_["by_group"].items() if g_.startswith("pos")))
else:
    e.log("tau0 stays best on dev 0-999: the fixed rule is adequate over tau0/4 .. 4 tau0")
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(res, open("docs/tables/attngap-10k-d.json", "w"), indent=1)
e.log("written docs/tables/attngap-10k-d.json")
