"""EXPLORATORY (contextual session 2026-12-01 20:32Z-22:32Z; CONTEXTUAL-REPRESENTATION / CONTEXTUAL-TRANSFORM
diagnostics, not registered). One block, one attention channel, no backpropagation: every arm keeps the 10k penalised BC
attention (runs/explore/t10-BC-p.npy) and its states x = [e(cur); r] (r = the attention read), adds a block of extra
inputs, and refits the exact penalised readout (pread.fit_grouped_native, lam_w 1e-6 every row, lam_b 1e-5: the 10k
choice, NOT re-chosen per arm) warm-started from the saved base readout (runs/explore/t10-BC-W.npy, zero rows for the
new inputs; strictly convex objective, so the start changes only the iterations). K0 = the base readout itself
(select 5.1936; role10k K0 reproduced it from zero today).

Family "roles" (occurrence-dependent representation; HMM data/ts/hmm-10000-50.npz, EM-trained; 50-state forward
posteriors projected to 32 dims by ROLE-001's fixed P):
  H1   current word's causal occurrence role (forward posterior after it; a function of the prefix only)
  H1s  H1 permuted among occurrences of the same word (same word-level information, occurrence identity destroyed)
  K2   static: the word's average role over its training occurrences
  H2   contextual values: the attention-weighted roles of the read positions (the same attention weights)
  K4   H2's static control: attention-weighted AVERAGE roles of the read tokens
Family "transform" (contextual transformation of the current word by the read):
  T1   e * r (element-wise; 32)            T1q  r * r (context-only quadratic; matched count, no current-word interaction)
  T2   outer(e[:8], r[:8]) (low-rank bilinear; 64)
  T3   relu(A [e; r] + c), 64 fixed random units (a random-feature 'FFN'; the readout is the only learned layer)
  T3s  relu(A_e e + c) (32) and relu(A_r r + c) (32): matched units, no mixing of e and r
Family "combo": arms named by '+' (e.g. H1+T1), from the blocks above.
New blocks are centred and scaled (constants from the readout split) to the base inputs' mean column RMS.
Prefix invariance is tested per family: features recomputed on truncated sentences must equal the full-sentence ones.
Usage: python3 v6/ctx10k.py roles|transform|combo [arms...]. Results: docs/tables/explore/ctx10k-<family>.json.
Prototype status: mechanism prototype; contextual inputs: roles H1 (occurrence), K2 (static), H2/K4 (read roles);
T1/T1q/T2 interactions; T3/T3s random features (excluded, never run) -> H1, K2: qlm-block::role; the others are not
ported; parity: reference for v6/derive_ctx.py, v6/derive_ctx100k.py."""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FAM = sys.argv[1]
ONLY = sys.argv[2:]
CELL = os.environ.get("CTXCELL", "10k")  # 100k (overnight 2026-12-02): the BCh attention, 15k readout, the 100k HMM
CFG = {"10k": dict(args=["--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000"], hmm="data/ts/hmm-10000-50.npz", p="runs/explore/t10-BC-p.npy",
                   W="runs/explore/t10-BC-W.npy", k0="runs/explore/role10k-K0.tok.npy", nro=10000, pfx="runs/explore/ctx10k-"),
       "100k": dict(args=["--d", "64", "--rep", "100000", "--att", "15000", "--ro", "15000"], hmm="data/ts/hmm-100000-50.npz", p="runs/day100k/BCh-p.npy",
                    W="runs/day100k/BCh-W.npy", k0="runs/day100k/BCh.tok.npy", nro=15000, pfx="runs/explore/ctx100k-")}[CELL]
if os.environ.get("CTXRO"):  # (2026-12-03) increased readout exposure: N_ro sentences; outputs get a "-ro<N>" prefix
    CFG["args"][CFG["args"].index("--ro") + 1] = os.environ["CTXRO"]
    CFG["nro"] = int(os.environ["CTXRO"])
    CFG["pfx"] = CFG["pfx"] + f"ro{os.environ['CTXRO']}-"
PFX = CFG["pfx"]
sys.argv = ["lcurve.py", "--tag", f"ctx{CELL}-{FAM}"] + CFG["args"] + ["--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v5"))
import hmm as hmmmod  # noqa: E402
import native, pread, xdiag  # noqa: E402

attend_np, split, pairs_fn = G["attend"], G["split"], G["pairs"]
MAN = native.install(G)
qlm, e, DATA, V, D, EMB = (G[k] for k in ("qlm", "e", "DATA", "V", "D", "EMB"))
states = G["states"]
V1 = V + 1
import qexp  # noqa: E402

H = hmmmod.HMM.load(CFG["hmm"], qexp.core.wid)
K = H.E.shape[0]
L = np.log(np.maximum(H.A @ H.E, 1e-300))
L -= L.mean(0, keepdims=True)
U_, S_, _ = np.linalg.svd(L, full_matrices=False)
P = U_[:, :32] * S_[:32]
p = np.load(CFG["p"])
W_base = np.load(CFG["W"])
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
POPS = xdiag.populations(e, CFG["nro"], ys)
SRC = {"ro": e.train[:CFG["nro"]], "fit": e.fit, "sel": e.sel}
RES = os.environ.get("CTXRES", f"docs/tables/explore/ctx10k-{FAM}.json")
res = json.load(open(RES)) if os.path.exists(RES) else {"note": __doc__.split("\n")[0], "manifest": MAN, "arms": {}}
save = lambda: (json.dump(res, open(RES + ".tmp", "w"), indent=1), os.replace(RES + ".tmp", RES))
DEADLINE = float(open(os.environ.get("CTXDEADLINE", "runs/explore/ctx-deadline.txt")).read())
rng0 = np.random.default_rng(0)
A_ER = rng0.standard_normal((2 * D, 64)) / np.sqrt(2 * D)
A_E, A_R = rng0.standard_normal((D, 32)) / np.sqrt(D), rng0.standard_normal((D, 32)) / np.sqrt(D)
C64, C32a, C32b = rng0.standard_normal(64) * 0.5, rng0.standard_normal(32) * 0.5, rng0.standard_normal(32) * 0.5


def comp(seqs, d_, avg_after=None, shuffle_rng=None):
    """Causal components per position (lcurve order): cur token, e, r (numpy attention; parity with the native
    path is checked below), the current word's role (posterior after it) and the read role."""
    post_l, cur, cur_role = [], [], []
    for s in seqs:
        post = np.asarray(H.forward(s)[0])
        post_l.append(post)
        for t in range(len(s)):
            cur.append(s[t - 1] if t > 0 else -1)
            cur_role.append(post[t - 1] if t > 0 else np.zeros(K))
    post_f = np.vstack(post_l)
    toks = np.concatenate([np.asarray(s) for s in seqs])
    if avg_after is not None:
        post_f = avg_after[toks]
    keys, off = [], 0
    for s in seqs:
        for t in range(len(s)):
            keys.extend(range(off, off + max(t - 1, 0)))
        off += len(s)
    al, r = attend_np(d_, *split(p))
    keys = np.asarray(keys, dtype=np.int64)
    rr = np.stack([np.bincount(d_["pos"], al * post_f[keys, c], minlength=d_["n"]) for c in range(K)], 1) if len(al) else np.zeros((d_["n"], K))
    return {"cur": np.asarray(cur), "e": EMB[d_["cur"]], "r": r, "cur_role": np.asarray(cur_role), "read_role": rr}


def raw_blocks(c, need):
    e_, r_ = c["e"], c["r"]
    out = {}
    if "H1" in need: out["H1"] = c["cur_role"] @ P
    if "H1s" in need: out["H1s"] = c["cur_role_shuf"] @ P
    if "K2" in need: out["K2"] = c["avg_role"] @ P
    if "HD" in need: out["HD"] = (c["cur_role"] - c["avg_role"]) @ P
    if "HDs" in need: out["HDs"] = (c["cur_role_shuf"] - c["avg_role"]) @ P
    if "H2" in need: out["H2"] = c["read_role"] @ P
    if "K4" in need: out["K4"] = c["read_role_avg"] @ P
    if "T1" in need: out["T1"] = e_ * r_
    if "T1q" in need: out["T1q"] = r_ * r_
    if "T2" in need: out["T2"] = (e_[:, :8, None] * r_[:, None, :8]).reshape(len(e_), 64)
    if "T3" in need: out["T3"] = np.maximum(np.hstack([e_, r_]) @ A_ER + C64, 0)
    if "T3s" in need: out["T3s"] = np.hstack([np.maximum(e_ @ A_E + C32a, 0), np.maximum(r_ @ A_R + C32b, 0)])
    return out


ARMS = {"roles": ["H1", "H1s", "K2", "H2", "K4"], "transform": ["T1", "T1q", "T3", "T3s", "T2"], "combo": [], "dev": ["HD", "K2", "HDs", "K2+HD", "H1@10"]}[FAM]
ARMS = [a for a in (ONLY or ARMS) if not (not ONLY and a.startswith("T3"))]
# AGENTS.md (2026-12-02): random-feature ReLU arms T3/T3s are excluded from the primary architecture and the queue
assert not any(b.split("@")[0] in ("T3", "T3s") for a in ARMS for b in a.split("+")), "T3/T3s are excluded (AGENTS.md architectural principles)"
blk_of = lambda a: [b.split("@")[0] for b in a.split("+")]  # "H1@10": block H1 with 10x the readout penalty on its rows
mult_of = lambda a: [float(b.split("@")[1]) if "@" in b else 1.0 for b in a.split("+")]
NEED = sorted({b for a in ARMS for b in blk_of(a)})
t0 = time.time()
need_avg = bool({"K2", "K4", "HD", "HDs"} & set(NEED))
C = {k: comp(SRC[k], DATA[k]) for k in ("ro", "fit", "sel")}
if need_avg:
    avg_cur = np.zeros((V + 2, K))
    cnt = np.zeros(V + 2)
    m = C["ro"]["cur"] >= 0
    np.add.at(avg_cur, C["ro"]["cur"][m], C["ro"]["cur_role"][m])
    np.add.at(cnt, C["ro"]["cur"][m], 1)
    avg_cur[cnt > 0] /= cnt[cnt > 0, None]
    tok_ro = np.concatenate([np.asarray(s) for s in SRC["ro"]])
    post_ro = np.vstack([np.asarray(H.forward(s)[0]) for s in SRC["ro"]])
    avg_after = np.zeros((V + 2, K))
    ca = np.bincount(tok_ro, minlength=V + 2).astype(float)
    np.add.at(avg_after, tok_ro, post_ro)
    avg_after[ca > 0] /= ca[ca > 0, None]
for k in C:
    c = C[k]
    if {"H1s", "HDs"} & set(NEED):
        rs = np.random.default_rng(0)
        sh = c["cur_role"].copy()
        for tok in np.unique(c["cur"]):
            idx = np.flatnonzero(c["cur"] == tok)
            if len(idx) > 1:
                sh[idx] = c["cur_role"][rs.permutation(idx)]
        c["cur_role_shuf"] = sh
    if need_avg:
        c["avg_role"] = np.where((c["cur"] >= 0)[:, None], avg_cur[np.maximum(c["cur"], 0)], 0.0)
        c["read_role_avg"] = comp(SRC[k], DATA[k], avg_after=avg_after)["read_role"]
XB = {k: states(DATA[k], p) for k in C}
par = max(float(np.abs(XB[k] - np.hstack([C[k]["e"], C[k]["r"]])).max()) for k in C)
assert par < 1e-10, par
e.log(f"[CTX10k {FAM}] components in {time.time() - t0:.0f}s; native/numpy state parity {par:.1e}")
RAW = {k: raw_blocks(C[k], NEED) for k in C}
base_rms = float(np.sqrt((XB["ro"] ** 2).mean(0)).mean())
NORM = {}
for b in NEED:
    mu = RAW["ro"][b].mean(0)
    rms = float(np.sqrt(((RAW["ro"][b] - mu) ** 2).mean(0)).mean())
    NORM[b] = (mu, base_rms / max(rms, 1e-12))
BLK = {k: {b: (RAW[k][b] - NORM[b][0]) * NORM[b][1] for b in NEED} for k in C}

# prefix invariance: recompute on truncated select sentences; features at positions before the cut must not change
ti = np.random.default_rng(7)
seqs = [s for s in e.sel[:300] if len(s) >= 4]
cuts = [int(ti.integers(2, len(s))) for s in seqs]
trunc = [s[:c_] for s, c_ in zip(seqs, cuts)]
cf, ct = comp(seqs, pairs_fn(seqs)), comp(trunc, pairs_fn(trunc))
keep_f = np.concatenate([np.arange(len(s)) < c_ for s, c_ in zip(seqs, cuts)])
pf = {b: v for b, v in raw_blocks(cf, [b for b in NEED if b not in ("H1s", "K2", "K4", "HD", "HDs")]).items()}
pt = raw_blocks(ct, list(pf))
pinv = {b: float(np.abs(pf[b][keep_f] - pt[b]).max()) for b in pf}
pinv["state [e; r]"] = float(np.abs(np.hstack([cf["e"], cf["r"]])[keep_f] - np.hstack([ct["e"], ct["r"]])).max())
assert all(v < 1e-9 for v in pinv.values()), pinv
res["prefix_invariance_max_abs_diff"] = pinv
e.log(f"[CTX10k {FAM}] prefix invariance (300 select sentences, random cuts): {pinv}")

toks = {"K0": np.load(CFG["k0"])}
pos_t = np.concatenate([np.arange(len(s)) for s in e.sel])
for arm in ARMS:
    if arm in res["arms"] and res["arms"][arm].get("complete"):
        toks[arm] = np.load(f"{PFX}{arm}.tok.npy")
        continue
    if time.time() > DEADLINE - 1200:
        e.log(f"[CTX10k {FAM}] {arm}: not started (under 20 min to the session deadline)")
        break
    bl, ml = blk_of(arm), mult_of(arm)
    X = {k: np.ascontiguousarray(np.hstack([XB[k]] + [BLK[k][b] for b in bl])) for k in C}
    F0, F = XB["ro"].shape[1], X["ro"].shape[1]
    LR = np.concatenate([np.full(F0, 1e-6)] + [np.full(BLK["ro"][b].shape[1], 1e-6 * m) for b, m in zip(bl, ml)])
    if os.environ.get("CTXWARM") and not os.path.exists(f"{PFX}{arm}-W.npy"):  # (2026-12-03) explicit warm start, e.g. the
        W0 = np.load(os.environ["CTXWARM"])  # 15k solution of the same features for a larger readout split (grouping is
        res.setdefault("warm_starts", {})[arm] = os.environ["CTXWARM"]  # recomputed for the new split by to_collapsed)
    elif arm in res["arms"] and os.path.exists(f"{PFX}{arm}-W.npy"):  # resume an incomplete fit from its last iterate
        W0 = np.load(f"{PFX}{arm}-W.npy")
        res["arms"][arm]["resumed_from_partial"] = res["arms"][arm].get("iterations")
    elif bl == ["H1"] and arm in ("H1", "H1@1") and os.path.exists(f"{PFX}H1@3-W.npy"):  # nearest penalty's solution
        W0 = np.load(f"{PFX}H1@3-W.npy")
    elif bl == ["H1"] and os.path.exists(f"{PFX}H1@10-W.npy") and arm != "H1@10":  # same features: start from H1@10's solution
        W0 = np.load(f"{PFX}H1@10-W.npy")
    elif bl == ["H1"] and os.path.exists(f"{PFX}H1-W.npy"):  # same features as H1: start from its solution
        W0 = np.load(f"{PFX}H1-W.npy")
    elif len(bl) > 1 and os.path.exists(f"{PFX}{arm.split('+')[0]}-W.npy"):  # (2026-12-03) combo: start from its first block's
        Wp = np.load(f"{PFX}{arm.split('+')[0]}-W.npy")  # solution, zero rows for the added blocks (convex: start changes only iterations)
        W0 = np.vstack([Wp[:-1], np.zeros((F - (Wp.shape[0] - 1), V1)), Wp[-1:]])
        res.setdefault("warm_starts", {})[arm] = f"{PFX}{arm.split('+')[0]}-W.npy"
    else:
        W0 = np.vstack([W_base[:F0], np.zeros((F - F0, V1)), W_base[F0:]])
    W, _, _, rec = pread.fit_grouped_native(qlm, X["ro"], yr, V1, LR, 1e-5, W0c=pread.to_collapsed(W0, yr, V1), deadline=DEADLINE - 600, partial=True)
    tok = pread.diagnostics(X["sel"], ys, W, POPS["unseen"], POPS["common"])[0]
    np.save(f"{PFX}{arm}.tok.npy", tok)
    np.save(f"{PFX}{arm}-W.npy", W)
    toks[arm] = tok
    rep = xdiag.report(e, tok, toks["K0"], POPS, ys)
    rep["early_pos_le4"] = xdiag.sub_contrast(e, tok, toks["K0"], pos_t <= 4)
    rep["late_pos_gt4"] = xdiag.sub_contrast(e, tok, toks["K0"], pos_t > 4)
    out = {"inputs": F, "train": pread.dev_bits(qlm, X["ro"], yr, W), "dev": pread.dev_bits(qlm, X["fit"], yf, W), "select": float(tok.mean()),
           "complete": rec["complete"], "stop": rec.get("stop"), "iterations": rec["iterations"], "seconds": rec["seconds"], "cpu_seconds": rec.get("cpu_seconds"), "vs_K0": rep}
    res["arms"][arm] = out
    save()
    e.log(f"[CTX10k {FAM}] {arm}: train {out['train']:.4f}; dev {out['dev']:.4f}; select {out['select']:.4f}; {rec['iterations']} it; complete {rec['complete']}; "
          f"{rec['seconds']:.0f}s; vs K0: {xdiag.line(rep)}; early {rep['early_pos_le4']['diff']:+.4f}; late {rep['late_pos_gt4']['diff']:+.4f}")
for a, b in (("H1", "H1s"), ("H1", "K2"), ("H2", "K4"), ("T1", "T1q"), ("T3", "T3s"), ("T2", "T1"), ("HD", "HDs"), ("HD", "K2"), ("K2+HD", "K2"), ("H1@10", "H1"), ("HD", "H1"), ("K2+HD", "H1")):
    if a not in toks and os.path.exists(f"{PFX}{a}.tok.npy"):
        toks[a] = np.load(f"{PFX}{a}.tok.npy")
    if b not in toks and os.path.exists(f"{PFX}{b}.tok.npy"):
        toks[b] = np.load(f"{PFX}{b}.tok.npy")
    if a in toks and b in toks:
        res[f"{a} - {b}"] = xdiag.report(e, toks[a], toks[b], POPS, ys)
        e.log(f"[CTX10k {FAM}] {a} - {b}: {xdiag.line(res[f'{a} - {b}'])}")
res["base_train_dev"] = {"train": pread.dev_bits(qlm, XB["ro"], yr, W_base), "dev": pread.dev_bits(qlm, XB["fit"], yf, W_base)}
save()
