"""QLM-ATTENTION-GAP-001 addendum B (docs/qlm-attention-gap-001-protocol.md): matched selection.
Q-LM's own threshold route fixes each position's slot count and weights (rank order). Only which
candidates fill the slots changes: recency, random, or the transformer head's ranking.

    <qlm venv python> -E -P -u v6/attngap_b.py
Prototype status: experiment harness; ATTENTION-GAP-001 B: matched selection (qlm-block::route); uses
qlm-block::model.
"""
import json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qexp  # noqa: E402

e = qexp.Exp("10k", "attngap-10k-b")
qlm = qexp.qlm
m = qlm.BlockModel("ckpt/fblock-F1-10k")
A = np.load("runs/attngap/att1-10k-s1.npz")
OUT = "runs/attngap/10k"
SPLITS = {"train": e.train, "fit": e.fit, "sel": e.sel}
e.log(f"=== ATTENTION-GAP-001 B 10k at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; {m.id}")
rng = np.random.default_rng(0)


def policies(split, fill):
    ptr, w = A[f"{split}_ptr"], A[f"{split}_w"]
    pols, k = [], 0
    for s in SPLITS[split]:
        rt = m.run(s)["routes"]
        rows = []
        for t in range(len(s)):
            a = w[ptr[k]:ptr[k + 1]]
            k += 1
            slots = sorted(rt[t], key=lambda x: -x[1])  # Q-LM's weights in rank order
            n = t - 1 if t >= 2 else 0  # candidates: words 0..t-2
            if not slots or n == 0:
                rows.append([])
                continue
            if fill == "recency":
                order = list(range(n - 1, -1, -1))
            elif fill == "random":
                order = list(rng.permutation(n))
            else:  # the head's ranking over candidates (keys 1..t-1 = words 0..t-2); ties by node
                cand = a[1:t]
                order = sorted(range(n), key=lambda j: (-cand[j], j))
            rows.append([(int(order[i]), float(wt)) for i, (_, wt) in enumerate(slots[:n])])
        pols.append(("explicit", rows))
    assert k == len(ptr) - 1
    return pols


W0 = m.readout()
XK0 = np.asarray(m.states(e.train)[0])  # K0's training states (for the warm-start scale)
tok = {"K0": np.load("runs/role001/10k/K0.tok.npy")}
res = {"arms": {}}
for name, fill in (("M-recency", "recency"), ("M-random", "random"), ("M-tf", "tf")):
    X = {sp: m.states(SPLITS[sp], policies(sp, fill)) for sp in SPLITS}
    # warm start (fixed rule, revision 1): the read block of W0 rescaled by the ratio of mean read
    # norms on train, K0's over this arm's, so the start is on the same scale as K0's own fit
    Xtr = np.asarray(X["train"][0])
    d = Xtr.shape[1] // 2
    scale = float(np.linalg.norm(XK0[:, d:], axis=1).mean() / max(np.linalg.norm(Xtr[:, d:], axis=1).mean(), 1e-300))
    Wst = W0.copy()
    Wst[d:2 * d] *= scale
    W, rec = e.fit_linear(Xtr, X["train"][1], X["fit"][0], X["fit"][1], Wst, name)
    rec["warm_start_read_scale"] = scale
    rec["converged"] = "ITERATIONS REACHED LIMIT" not in rec["stop"]
    Xs, ys = np.asarray(X["sel"][0]), np.asarray(X["sel"][1])
    lp = []
    for lo in range(0, len(Xs), 2000):
        z = Xs[lo:lo + 2000] @ W[:-1] + W[-1]
        z -= z.max(1, keepdims=True)
        lp.append(z[np.arange(len(z)), ys[lo:lo + 2000]] - np.log(np.exp(z).sum(1)))
    tok[name] = -np.concatenate(lp) / math.log(2)
    np.save(f"{OUT}/{name}.tok.npy", tok[name])
    res["arms"][name] = {"refit": rec, "select": e.breakdown(tok[name])}
    e.log(f"{name:10s} dev 0-999 {rec['dev_fit_bits']:.4f}  select {tok[name].mean():.4f}")
pairs = [("M-recency", "K0"), ("M-random", "K0"), ("M-tf", "K0"), ("M-tf", "M-recency")]
res["contrasts"] = {f"{a} - {b}": e.contrast(tok[a], tok[b]) for a, b in pairs}
for k, c in res["contrasts"].items():
    e.log(f"{k:18s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] counts {c['counts']}  "
          + " ".join(f"{g_}={v_:+.3f}" for g_, v_ in c["by_group"].items() if g_.startswith("pos")))
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(res, open("docs/tables/attngap-10k-b.json", "w"), indent=1)
e.log("written docs/tables/attngap-10k-b.json")
