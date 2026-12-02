"""QLM-ATTENTION-GAP-001 addendum E (docs/qlm-attention-gap-001-protocol.md): E-zero (negatively
scored candidates normalise but are not read) and E-uniform (1/n over every earlier word), against
N-soft at D's chosen tau.

    <qlm venv python> -E -P -u v6/attngap_e.py
Prototype status: experiment harness; ATTENTION-GAP-001 E: E-zero and E-uniform weighting (qlm-block::attention);
uses qlm-block::model.
"""
import json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qexp  # noqa: E402

e = qexp.Exp("10k", "attngap-10k-e")
qlm = qexp.qlm
m = qlm.BlockModel("ckpt/fblock-F1-10k")
OUT = "runs/attngap/10k"
SPLITS = {"train": e.train, "fit": e.fit, "sel": e.sel}
D = json.load(open("docs/tables/attngap-10k-d.json"))
adm = {k: v for k, v in D["sweep"].items() if k == "tau0" or v["refit"]["stop"].startswith(("early stopping", "CONVERGENCE"))}
chosen = min(adm, key=lambda k: (round(adm[k]["dev_fit_bits"], 6), k != "tau0"))
TAU = adm[chosen]["tau"]
assert chosen == D["chosen"], f"admissible choice {chosen} differs from D's recorded {D['chosen']}: report before running E"
ref_tok = np.load(f"{OUT}/N-soft.tok.npy") if chosen == "tau0" else np.load(f"{OUT}/N-soft-{chosen.replace('/', '_')}.tok.npy")
e.log(f"=== ATTENTION-GAP-001 E 10k at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; tau {TAU:.4f} ({chosen})")
mpos = m.with_reads(top=-1)
mall = m.with_reads(top=-1, weighting="softmax", temp=1.0)


def policies(split, kind):
    pols = []
    for s in SPLITS[split]:
        rows = []
        rp, ra = mpos.run(s)["routes"], mall.run(s)["routes"]
        for t in range(len(s)):
            if kind == "uniform":
                n = t - 1 if t >= 2 else 0
                rows.append([(j, 1.0 / n) for j in range(n)])
                continue
            if not rp[t]:
                rows.append([])  # no positive candidate: nothing is read
                continue
            W = sum(w for _, w in rp[t])
            S = W / (1.0 - W)
            pos = {node: w * (S + 1.0) for node, w in rp[t]}
            la = {node: math.log(w) for node, w in ra[t]}
            i0 = next(iter(pos))
            c = pos[i0] - la[i0]
            sc = {node: lw + c for node, lw in la.items()}
            mx = max(sc.values())
            ex = {node: math.exp((x - mx) / TAU) for node, x in sc.items()}
            z = sum(ex.values())
            rows.append(sorted((node, ex[node] / z) for node in sc if sc[node] > 0))
        pols.append(("explicit", rows))
    return pols


W0 = m.readout()
XK0 = np.asarray(m.states(e.train)[0])
tok, res = {"N-soft": ref_tok}, {"tau": TAU, "tau_choice": chosen, "arms": {}}
for name, kind in (("E-zero", "zero"), ("E-uniform", "uniform")):
    X = {sp: m.states(SPLITS[sp], policies(sp, kind)) for sp in SPLITS}
    Xtr = np.asarray(X["train"][0])
    d = Xtr.shape[1] // 2
    scale = float(np.linalg.norm(XK0[:, d:], axis=1).mean() / max(np.linalg.norm(Xtr[:, d:], axis=1).mean(), 1e-300))
    Wst = W0.copy()
    Wst[d:2 * d] *= scale
    W, rec = e.fit_linear(Xtr, X["train"][1], X["fit"][0], X["fit"][1], Wst, name)
    Xs, ys = np.asarray(X["sel"][0]), np.asarray(X["sel"][1])
    lp = []
    for lo in range(0, len(Xs), 2000):
        z = Xs[lo:lo + 2000] @ W[:-1] + W[-1]
        z -= z.max(1, keepdims=True)
        lp.append(z[np.arange(len(z)), ys[lo:lo + 2000]] - np.log(np.exp(z).sum(1)))
    tok[name] = -np.concatenate(lp) / math.log(2)
    np.save(f"{OUT}/{name}.tok.npy", tok[name])
    res["arms"][name] = {"refit": rec, "select": e.breakdown(tok[name])}
    e.log(f"{name:10s} dev 0-999 {rec['dev_fit_bits']:.4f}  select {tok[name].mean():.4f}  ({rec['stop']}, best at {rec['best_iter']})")
res["contrasts"] = {"N-soft - E-zero": e.contrast(tok["N-soft"], tok["E-zero"]), "E-uniform - N-soft": e.contrast(tok["E-uniform"], tok["N-soft"])}
for k, c in res["contrasts"].items():
    e.log(f"{k:20s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] counts {c['counts']}  "
          + " ".join(f"{g_}={v_:+.3f}" for g_, v_ in c["by_group"].items() if g_.startswith("pos")))
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(res, open("docs/tables/attngap-10k-e.json", "w"), indent=1)
e.log("written docs/tables/attngap-10k-e.json")
