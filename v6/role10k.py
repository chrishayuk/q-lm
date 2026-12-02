"""EXPLORATORY (daytime programme 2026-12-01, workstream 4: occurrence-dependent representations).
ROLE-001 (10k, early-stopped readout, no learned attention) found the causal HMM occurrence role the largest
matched gain of its evening (H1 - K0 -0.053). Does it survive the penalised readout on top of learned attention?

Base: the 10k penalised BC (attention runs/explore/t10-BC-p.npy; states [e(cur); read] through the native
AttentionStep). Extra inputs, each projected to 32 dims by ROLE-001's fixed P (SVD of the HMM states' centred
next-token log-distributions), HMM data-ts/hmm-10000-50.npz (EM-trained, no backpropagation):
  K0      none (= the BC readout, refitted here for exact matching)
  K2      static: the current word's average role over its training occurrences (unseen: 0)
  H1      the current word's causal occurrence role: the forward posterior after it (depends on its prefix)
  H1-shuf H1's roles permuted among occurrences of the same word (separates "which occurrence" from "which word")
  H2      the read's role: attention-weighted forward posteriors of the read positions
  K4      H2's static control: attention-weighted AVERAGE roles of the read tokens
  H2-shuf H2 from occurrence-shuffled posteriors (each read position's role permuted among that word's occurrences)
  H3      H1 and H2
  K3      H3's static control: K2 and K4
  H3-shuf H3's shuffled control: H1-shuf and H2-shuf
(advisor correction 2026-12-01 08:17Z: static and shuffled controls for H2 and H3, not only H1)
Every fit stops at the day deadline; resumption verifies a configuration hash (native.check_resume).
Readout: pread.fit_grouped_native, lam_w 1e-6 on every weight row, lam_b 1e-5 (the 10k choice); exact.
Report: dev 0-999, select, subgroup contrasts against K0 and the matched control. Results: docs/tables/explore/role10k.json.
Prototype status: experiment harness; occurrence roles with the penalised readout on learned attention; uses
qlm-block::fit::attention, qlm-block::model, qlm-block::readout::linear."""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-role-10k", "--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v5"))
import hmm as hmmmod  # noqa: E402
import native, pread, xdiag  # noqa: E402

attend_np, split = G["attend"], G["split"]
MAN = native.install(G)
qlm, e, DATA, NP, V, D = (G[k] for k in ("qlm", "e", "DATA", "NP", "V", "D"))
states = G["states"]
V1 = V + 1
import qexp  # noqa: E402
H = hmmmod.HMM.load("data-ts/hmm-10000-50.npz", qexp.core.wid)
K = H.E.shape[0]
L = np.log(np.maximum(H.A @ H.E, 1e-300))
L -= L.mean(0, keepdims=True)
U_, S_, _ = np.linalg.svd(L, full_matrices=False)
P = U_[:, :32] * S_[:32]
p = np.load("runs/explore/t10-BC-p.npy")
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
POPS = xdiag.populations(e, 10000, ys)
SRC = {"ro": e.train[:10000], "fit": e.fit, "sel": e.sel}
RES = "docs/tables/explore/role10k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"note": __doc__.split("\n")[0], "manifest": MAN}
save = lambda: (json.dump(res, open(RES + ".tmp", "w"), indent=1), os.replace(RES + ".tmp", RES))
DEADLINE = float(open("runs/explore/day-deadline.txt").read())
native.check_resume(res, G, {"script": "role10k v2", "attention": "runs/explore/t10-BC-p.npy", "hmm": "data-ts/hmm-10000-50.npz", "proj": "SVD 32",
                             "readout": "fit_grouped_native lam_w 1e-6 lam_b 1e-5", "shuffle_seed": 0}, e.log)


def roles(k, shuffle_rng=None, avg_roles=None):
    """Per position: cur token, cur role (posterior after the previous token), read role, in lcurve's order.
    shuffle_rng: occurrence-shuffled posteriors (each position's posterior permuted among the occurrences of its
    word within the split); avg_roles: each position's posterior replaced by its word's average role (static)."""
    seqs, d_ = SRC[k], DATA[k]
    post_flat, cur_tok, cur_role = [], [], []
    for s in seqs:
        post, _ = H.forward(s)
        post = np.asarray(post)
        post_flat.append(post)
        for t in range(len(s)):
            cur_tok.append(s[t - 1] if t > 0 else -1)
            cur_role.append(post[t - 1] if t > 0 else np.zeros(K))
    post_flat = np.vstack(post_flat)
    toks_flat = np.concatenate([np.asarray(s) for s in seqs])
    if avg_roles is not None:
        post_flat = avg_roles[toks_flat]
    elif shuffle_rng is not None:
        sh = post_flat.copy()
        order = np.argsort(toks_flat, kind="stable")
        bounds = np.flatnonzero(np.r_[True, toks_flat[order][1:] != toks_flat[order][:-1], True])
        for a_, b_ in zip(bounds[:-1], bounds[1:]):
            idx = order[a_:b_]
            if len(idx) > 1:
                sh[idx] = post_flat[shuffle_rng.permutation(idx)]
        post_flat = sh
    # key positions of every pair, in pairs()'s order: for each sentence, t, j < t - 1
    keys, off = [], 0
    for s in seqs:
        for t in range(len(s)):
            keys.extend(range(off, off + max(t - 1, 0)))
        off += len(s)
    keys = np.asarray(keys)
    al, _ = attend_np(d_, *split(p))
    assert len(al) == len(keys)
    rr = np.stack([np.bincount(d_["pos"], al * post_flat[keys, c], minlength=d_["n"]) for c in range(K)], 1) if len(al) else np.zeros((d_["n"], K))
    return {"cur": np.asarray(cur_tok), "cur_role": np.asarray(cur_role), "read_role": rr}


t0 = time.time()
R = {k: roles(k) for k in ("ro", "fit", "sel")}
avg, cnt = np.zeros((V + 2, K)), np.zeros(V + 2)
for tok, r in zip(R["ro"]["cur"], R["ro"]["cur_role"]):
    if tok >= 0:
        avg[tok] += r
        cnt[tok] += 1
avg[cnt > 0] /= cnt[cnt > 0, None]
rng = np.random.default_rng(0)


def shuffled(r):
    out = r["cur_role"].copy()
    for tok in np.unique(r["cur"]):
        idx = np.flatnonzero(r["cur"] == tok)
        if len(idx) > 1:
            out[idx] = out[rng.permutation(idx)]
    return out


SHUF = {k: shuffled(R[k]) for k in R}
# per-token average posterior (the role AFTER the token; END/START included), from training occurrences
_tok = np.concatenate([np.asarray(s) for s in SRC["ro"]])
_post = np.vstack([np.asarray(H.forward(s)[0]) for s in SRC["ro"]])
avg_after = np.zeros((V + 2, K))
_c = np.bincount(_tok, minlength=V + 2).astype(float)
np.add.at(avg_after, _tok, _post)
avg_after[_c > 0] /= _c[_c > 0, None]
RS = {k: roles(k, shuffle_rng=np.random.default_rng(1)) for k in R}  # occurrence-shuffled read roles
RA = {k: roles(k, avg_roles=avg_after) for k in R}  # static read roles
e.log(f"[ROLE10k] roles for ro/fit/sel in {time.time() - t0:.0f}s; K {K}")
XB = {k: states(DATA[k], p) for k in ("ro", "fit", "sel")}


def feats(k, arm):
    r = R[k]
    ok = (r["cur"] >= 0)[:, None]
    k2 = np.where(ok, avg[np.maximum(r["cur"], 0)], 0.0)
    parts = {"K0": [], "K2": [k2], "H1": [r["cur_role"]], "H1-shuf": [SHUF[k]],
             "H2": [r["read_role"]], "K4": [RA[k]["read_role"]], "H2-shuf": [RS[k]["read_role"]],
             "H3": [r["cur_role"], r["read_role"]], "K3": [k2, RA[k]["read_role"]], "H3-shuf": [SHUF[k], RS[k]["read_role"]]}[arm]
    return np.ascontiguousarray(np.hstack([XB[k]] + [q @ P for q in parts]))


toks = {}
for arm in ("K0", "H1", "H1-shuf", "K2", "H2", "H2-shuf", "K4", "H3", "H3-shuf", "K3"):
    if arm in res:
        toks[arm] = np.load(f"runs/explore/role10k-{arm}.tok.npy")
        continue
    X = feats("ro", arm)
    W, _, _, rec = pread.fit_grouped_native(qlm, X, yr, V1, 1e-6, 1e-5, deadline=DEADLINE - 60)
    if W is None:
        save()
        raise SystemExit(f"{arm}: deadline inside the readout fit")
    tok = pread.diagnostics(feats("sel", arm), ys, W, POPS["unseen"], POPS["common"])[0]
    np.save(f"runs/explore/role10k-{arm}.tok.npy", tok)
    toks[arm] = tok
    out = {"inputs": X.shape[1], "dev": pread.dev_bits(qlm, feats("fit", arm), yf, W), "select": float(tok.mean()), "complete": rec["complete"],
           "iterations": rec["iterations"], "seconds": rec["seconds"], "cpu_seconds": rec["cpu_seconds"]}
    if arm != "K0":
        out["vs_K0"] = xdiag.report(e, tok, toks["K0"], POPS, ys)
    res[arm] = out
    save()
    e.log(f"[ROLE10k] {arm}: dev {out['dev']:.4f}; select {out['select']:.4f}; {rec['iterations']} it; complete {rec['complete']}; {rec['seconds']:.0f}s"
          + (f"; vs K0: {xdiag.line(out['vs_K0'])}" if arm != "K0" else ""))
for a, b in (("H1", "H1-shuf"), ("H1", "K2"), ("H2", "H2-shuf"), ("H2", "K4"), ("H3", "H3-shuf"), ("H3", "K3"), ("H3", "H1"), ("H2", "K0")):
    if a in toks and b in toks:
        res[f"{a} - {b}"] = xdiag.report(e, toks[a], toks[b], POPS, ys)
        e.log(f"[ROLE10k] {a} - {b}: {xdiag.line(res[f'{a} - {b}'])}")
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
