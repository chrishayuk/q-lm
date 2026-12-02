"""QLM-ROLE-001 (docs/qlm-role-001-protocol.md): causal HMM occurrence roles as extra inputs to
the F1 readout, against static controls, each with the same readout refit.

    <qlm venv python> -E -P -u v6/role001.py SIZE      # 10k first
Prototype status: mechanism prototype; causal HMM occurrence roles as extra readout inputs (early-stopped readout)
-> qlm-block::role (engine reference: v6/ctx10k.py); parity: none (v6/ctx10k.py is the reference).
"""
import json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qexp  # noqa: E402

sys.path.insert(0, os.path.join(qexp.R, "v5"))
import hmm as hmmmod  # noqa: E402

SIZE = sys.argv[1]
e = qexp.Exp(SIZE, f"role001-{SIZE}")
qlm, core = qexp.qlm, qexp.core
m = qlm.BlockModel(f"ckpt/fblock-F1-{SIZE}")
H = hmmmod.HMM.load(f"data-ts/hmm-{e.n}-50.npz", core.wid)
K, V1 = H.E.shape
V = len(core.vocab)
assert V1 == V + 1
OUT = f"runs/role001/{SIZE}"
os.makedirs(OUT, exist_ok=True)
e.log(f"=== ROLE-001 {SIZE} at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; {m.id}; HMM K={K}; engine {qlm.__file__}")

# the fixed projection: SVD of the column-centred next-token log-distributions of the states
L = np.log(np.maximum(H.A @ H.E, 1e-300))
L -= L.mean(0, keepdims=True)
U, S, _ = np.linalg.svd(L, full_matrices=False)
P = U[:, :32] * S[:32]
e.log(f"projection: 32 of {len(S)} singular values, {float((S[:32] ** 2).sum() / (S ** 2).sum()):.3f} of the energy")


def split_data(seqs):
    """Per position: state X (D), target, cur token, cur role (K), read role (K), read tokens and weights."""
    X, y = m.states(seqs)
    cur_tok, cur_role, read_role, reads = [], [], [], []
    for s in seqs:
        post, _ = H.forward(s)  # s ends with END (= V), the HMM's END column
        routes = m.run(s)["routes"]
        for t in range(len(s)):
            cur_tok.append(s[t - 1] if t > 0 else -1)
            cur_role.append(post[t - 1] if t > 0 else np.zeros(K))
            rr = np.zeros(K)
            for node, w in routes[t]:
                rr += w * post[node]
            read_role.append(rr)
            reads.append([(s[node], w) for node, w in routes[t]])
    return {"X": np.asarray(X), "y": np.asarray(y), "cur": np.array(cur_tok), "cur_role": np.array(cur_role), "read_role": np.array(read_role), "reads": reads}


t0 = time.time()
D = {name: split_data(seqs) for name, seqs in (("train", e.train), ("fit", e.fit), ("sel", e.sel))}
e.log(f"states and roles: {', '.join(f'{k} {len(v['y'])}' for k, v in D.items())} positions; {time.time() - t0:.0f}s")
tr = D["train"]
# static token-average roles (training occurrences); unseen tokens: zero
avg = np.zeros((V + 2, K))
cnt = np.zeros(V + 2)
for tok, r in zip(tr["cur"], tr["cur_role"]):
    if tok >= 0:
        avg[tok] += r
        cnt[tok] += 1
avg[cnt > 0] /= cnt[cnt > 0, None]
# static class of a token: the HMM's initial state for it (v2 class model seed 1); END -> end state
hard, C, _ = core.learn(np.arange(V), 256, 1)
cls = np.concatenate([np.where(hard < C, hard, C), [C, C]])  # unseen / END / START -> the end state
rng = np.random.default_rng(0)


def shuffled(d):
    r = d["cur_role"].copy()
    for tok in np.unique(d["cur"]):
        idx = np.flatnonzero(d["cur"] == tok)
        if len(idx) > 1:
            r[idx] = r[rng.permutation(idx)]
    return r


def feats(d, arm):
    cur_ok = (d["cur"] >= 0)[:, None]
    stat_cur = np.where(cur_ok, avg[np.maximum(d["cur"], 0)], 0.0)
    stat_read = np.array([sum((w * avg[tok] for tok, w in rs), np.zeros(K)) for rs in d["reads"]])
    onehot = np.zeros((len(d["y"]), K))
    onehot[np.arange(len(d["y"])), cls[np.maximum(d["cur"], 0)]] = cur_ok[:, 0]
    parts = {"K0": [], "K1": [onehot], "K2": [stat_cur], "H1": [d["cur_role"]], "H1-shuf": [shuffled(d)],
             "K3": [stat_cur, stat_read], "K4": [stat_read], "H2": [d["read_role"]], "H3": [d["cur_role"], d["read_role"]]}[arm]
    return np.hstack([d["X"]] + [p @ P for p in parts]) if parts else d["X"]


W0 = m.readout()  # (64 + 1) x V1: state rows, then the bias
res = {"size": SIZE, "checkpoint": m.id, "hmm": f"data-ts/hmm-{e.n}-50.npz", "projection_dims": 32, "arms": {}}
tok = {}
for arm in ("K0", "K1", "K2", "H1", "H1-shuf", "K4", "H2", "K3", "H3"):
    Xtr, Xf, Xs = feats(D["train"], arm), feats(D["fit"], arm), feats(D["sel"], arm)
    extra = Xtr.shape[1] - (W0.shape[0] - 1)
    Winit = np.vstack([W0[:-1], np.zeros((extra, W0.shape[1])), W0[-1:]])
    W, rec = e.fit_linear(Xtr, D["train"]["y"], Xf, D["fit"]["y"], Winit, arm)
    ys, lp = D["sel"]["y"], []
    for lo in range(0, len(Xs), 2000):  # chunked: never the full positions x vocabulary matrix
        z = Xs[lo:lo + 2000] @ W[:-1] + W[-1]
        z -= z.max(1, keepdims=True)
        lp.append(z[np.arange(len(z)), ys[lo:lo + 2000]] - np.log(np.exp(z).sum(1)))
    tok[arm] = -np.concatenate(lp) / math.log(2)
    np.save(f"{OUT}/{arm}.tok.npy", tok[arm])
    res["arms"][arm] = {"inputs": Xtr.shape[1], "refit": rec, "select": e.breakdown(tok[arm])}
    e.log(f"{arm:8s} inputs {Xtr.shape[1]:3d}  dev 0-999 {rec['dev_fit_bits']:.4f}  (select written to the results file)")
pairs = [("H1", "K2"), ("H1", "H1-shuf"), ("H2", "K4"), ("H3", "K3"), ("H3", "H1"), ("H3", "H2"), ("K1", "K0"), ("K2", "K0"), ("H1", "K0"), ("H2", "K0"), ("H3", "K0")]
res["contrasts"] = {f"{a} - {b}": e.contrast(tok[a], tok[b]) for a, b in pairs}
e.log("select:", json.dumps({k: round(float(v.mean()), 4) for k, v in tok.items()}))
for k, c in res["contrasts"].items():
    e.log(f"{k:14s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] counts {c['counts']}  "
          + " ".join(f"{g_}={v_:+.3f}" for g_, v_ in c["by_group"].items()))
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(res, open(f"docs/tables/role001-{SIZE}.json", "w"), indent=1)
e.log(f"written docs/tables/role001-{SIZE}.json")
