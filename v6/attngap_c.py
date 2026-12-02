"""QLM-ATTENTION-GAP-001 addendum C (docs/qlm-attention-gap-001-protocol.md): weighting x candidate
set (C1) and self / START candidates (C2), with Q-LM's own scores, the same refit and the
revision 1 warm start.

    <qlm venv python> -E -P -u v6/attngap_c.py
Prototype status: experiment harness; ATTENTION-GAP-001 C: weighting and candidate sets (qlm-block::attention); uses
qlm-block::model.
"""
import json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qexp  # noqa: E402

e = qexp.Exp("10k", "attngap-10k-c")
qlm = qexp.qlm
m = qlm.BlockModel("ckpt/fblock-F1-10k")
OUT = "runs/attngap/10k"
SPLITS = {"train": e.train, "fit": e.fit, "sel": e.sel}
TAU = json.load(open("docs/tables/attngap-10k.json"))["tau"]
e.log(f"=== ATTENTION-GAP-001 C 10k at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; {m.id}; tau {TAU:.4f}")


def pos_softmax(split, top):
    """Softmax at tau over the positively scored candidates (the top `top` of them, or all with
    top=-1). The exact scores come from the damped rule over the same set: w_i = s_i / (S + 1),
    so S = sum(w) / (1 - sum(w)) and s_i = w_i (S + 1)."""
    md = m.with_reads(top=top)
    pols = []
    for s in SPLITS[split]:
        rows = []
        for r in md.run(s)["routes"]:
            if not r:
                rows.append([])
                continue
            W = sum(w for _, w in r)
            S = W / (1.0 - W)
            sc = [(node, w * (S + 1.0)) for node, w in r]
            mx = max(x for _, x in sc)
            ex = [(node, math.exp((x - mx) / TAU)) for node, x in sc]
            z = sum(x for _, x in ex)
            rows.append(sorted((node, x / z) for node, x in ex))
        pols.append(("explicit", rows))
    return pols


ARMS = {
    "C-unit-allpos": (m.with_reads(top=-1, weighting="unit"), None),
    "C-soft-top4": (m, 4),  # softmax over Q-LM's positive top-4 (N-unit's nodes)
    "C-soft-allpos": (m, -1),  # softmax over every positive candidate
    "C-self": (m.with_reads(top=-1, weighting="softmax", temp=TAU, read_self=True), None),
    "C-start": (m.with_reads(top=-1, weighting="softmax", temp=TAU, read_start=True), None),
    "C-both": (m.with_reads(top=-1, weighting="softmax", temp=TAU, read_self=True, read_start=True), None),
}
W0 = m.readout()
XK0 = np.asarray(m.states(e.train)[0])
tok = {k: np.load(f"{OUT}/{k}.tok.npy") for k in ("N-unit", "N-soft")}
tok["K0"] = np.load("runs/role001/10k/K0.tok.npy")
res = {"tau": TAU, "arms": {}}
for name, (mm, special) in ARMS.items():
    pol = {sp: (pos_softmax(sp, special) if special is not None else None) for sp in SPLITS}
    X = {sp: mm.states(SPLITS[sp], pol[sp]) for sp in SPLITS}
    Xtr = np.asarray(X["train"][0])
    d = Xtr.shape[1] // 2
    scale = float(np.linalg.norm(XK0[:, d:], axis=1).mean() / max(np.linalg.norm(Xtr[:, d:], axis=1).mean(), 1e-300))
    Wst = W0.copy()
    Wst[d:2 * d] *= scale
    W, rec = e.fit_linear(Xtr, X["train"][1], X["fit"][0], X["fit"][1], Wst, name)
    rec["warm_start_read_scale"] = scale
    Xs, ys = np.asarray(X["sel"][0]), np.asarray(X["sel"][1])
    lp = []
    for lo in range(0, len(Xs), 2000):
        z = Xs[lo:lo + 2000] @ W[:-1] + W[-1]
        z -= z.max(1, keepdims=True)
        lp.append(z[np.arange(len(z)), ys[lo:lo + 2000]] - np.log(np.exp(z).sum(1)))
    tok[name] = -np.concatenate(lp) / math.log(2)
    np.save(f"{OUT}/{name}.tok.npy", tok[name])
    res["arms"][name] = {"refit": rec, "select": e.breakdown(tok[name])}
    e.log(f"{name:14s} dev 0-999 {rec['dev_fit_bits']:.4f}  select {tok[name].mean():.4f}  ({rec['stop']}, best at {rec['best_iter']})")
pairs = [("C-unit-allpos", "N-unit"), ("C-soft-top4", "N-unit"), ("N-soft", "C-soft-top4"), ("N-soft", "C-soft-allpos"),
         ("C-self", "N-soft"), ("C-start", "N-soft"), ("C-both", "N-soft"), ("C-both", "K0")]
res["contrasts"] = {f"{a} - {b}": e.contrast(tok[a], tok[b]) for a, b in pairs}
for k, c in res["contrasts"].items():
    e.log(f"{k:24s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] counts {c['counts']}  "
          + " ".join(f"{g_}={v_:+.3f}" for g_, v_ in c["by_group"].items() if g_.startswith("pos")))
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(res, open("docs/tables/attngap-10k-c.json", "w"), indent=1)
e.log("written docs/tables/attngap-10k-c.json")
