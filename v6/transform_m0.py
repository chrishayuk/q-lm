"""EXPLORATORY (2026-12-03): QLM-TRANSFORM-001 stage 1, part A: M0, the direct statistical correction
(docs/qlm-transform-001-stage1-protocol.md, registered at f8c41cc). One block, one attention channel; FR frozen.

Mechanism (executable predictor, not a diagnostic): for causal context keys k_j of the current prefix,
  P'(y | prefix) ∝ P_FR(y | prefix) * prod_j ((c_j(k_j, y) + beta_j) / (m_j(k_j, y) + beta_j)) ** w_j
with c_j(k, y) the readout split's target counts under key k and m_j(k, y) the sum of FR's predicted P(y) over those
positions (frozen training statistics); an unseen key contributes ratio 1. Keys:
  M2   (s, rs): s = top HMM state of the current word's forward posterior, rs = top state of sum_j a_j T[k_j]
  M1b  k-means cluster of the read-only state [r; K4] (standardised; Lloyd 25 iterations from k-means++, rng 0, on
       60,000 readout-split positions); cluster count chosen on dev from {1024, 2048}
  M1a  the same on the full state [e; r; H1; K4] (comparison)
Controls (CC): the TABLE is built with the key permuted among readout-split positions sharing s (M2) or the current
word (M1); prediction and generation always look up the true causal key, so every control is computable in free
generation with the same key space, size and cost.
Choices: grid beta in {0.25, 0.5, 1, 2, 4}, w in {0.25, 0.5, 0.75, 1}, cluster count in {1024, 2048}; combinations use
the joint grid. Reported dev numbers are fully cross-fitted (every coefficient chosen on one half of dev 0-999 by story
parity, scored on the other; nothing shared across folds). Final coefficients: chosen on all of dev 0-999, frozen.
Select is read ONCE for all arms (refuses a second reading). Capacity: table sizes, entries with |w log ratio| > 0.01,
centroids; inference µs per token. Saves the frozen tables of the generation arms to runs/transform/m0-{cell}.npz.
Usage: TDCELL=10k python3 v6/transform_m0.py. Output docs/tables/explore/transform-m0-{cell}.json.
Prototype status: mechanism prototype (numpy); not ported. A table-lookup correction to the readout's distribution."""
import hashlib, itertools, json, os, sys, time

import numpy as np
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = os.environ.get("TDCELL", "10k")
os.environ["COOPCELL"] = CELL
T0 = time.time()
sys.argv = [os.path.join(HERE, "coop_attn.py"), "tm0"]
G2 = {"__file__": os.path.join(HERE, "coop_attn.py"), "__name__": "coop_defs"}
exec(compile(open(os.path.join(HERE, "coop_attn.py")).read().split('\nif STAGE == "check":')[0], os.path.join(HERE, "coop_attn.py"), "exec"), G2)
DATA, SRC, H, K, D, V1, avg_after, post_ro = (G2[k] for k in ("DATA", "SRC", "H", "K", "D", "V1", "avg_after", "post_ro"))
attend_np, split, state = G2["attend_np"], G2["split"], G2["state"]
OUT = f"docs/tables/explore/transform-m0-{CELL}.json"
os.makedirs("runs/transform", exist_ok=True)
FRP, FRW = f"runs/explore/coop{CELL}-FR-p.npy", f"runs/explore/coop{CELL}-FR-W.npy"
pFR, WFR = np.load(FRP), np.load(FRW)
coop = json.load(open(f"docs/tables/explore/coop-attn-{CELL}.json"))
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
PREV = res.get("arms", {})  # a run that stopped before select: its completed, deterministic searches are reused
if res.get("select_read_at"):
    sys.exit(f"select already read at {res['select_read_at']}; part A's select reading is spent")
res = {"note": __doc__.split("\n")[0], "cell": CELL, "protocol": "docs/qlm-transform-001-stage1-protocol.md (registered f8c41cc)",
       "manifest": G2["MAN"], "FR": {f: hashlib.sha256(open(x, "rb").read()).hexdigest() for f, x in (("p_sha256", FRP), ("W_sha256", FRW))}}
save = lambda: (json.dump(res, open(OUT + ".tmp", "w"), indent=1), os.replace(OUT + ".tmp", OUT))  # noqa: E731
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)  # noqa: E731
SPL = ("ro", "fit", "sel")


def cur_post(k):
    tp = post_ro if k == "ro" else np.vstack([np.asarray(H.forward(s)[0]) for s in SRC[k]])
    off = np.r_[0, np.cumsum([len(s) for s in SRC[k]])]
    out = np.zeros_like(tp)
    for a, b in zip(off[:-1], off[1:]):
        out[a + 1:b] = tp[a:b - 1]
    return out


def att_role(k):
    d_ = DATA[k]
    al, _ = attend_np(d_, *split(pFR))
    return np.stack([np.bincount(d_["pos"], al * avg_after[d_["k"], c], minlength=d_["n"]) for c in range(K)], 1)


def top(A):
    k = A.argmax(1)
    k[A.sum(1) <= 0] = K
    return k


def logsm(Z):
    Z = Z - Z.max(1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))


X = {k: state(k, pFR)[1] for k in SPL}
Y = {k: DATA[k]["y"] for k in SPL}
CUR = {k: DATA[k]["cur"] for k in SPL}
POS = {k: np.concatenate([np.arange(len(s)) for s in SRC[k]]) for k in SPL}
S = {k: top(cur_post(k)) for k in SPL}
RS = {k: top(att_role(k)) for k in SPL}
log("states")
LPd = logsm(X["fit"] @ WFR[:-1] + WFR[-1]).astype(np.float32)
yd = Y["fit"]
yi = np.arange(len(yd))
fr_dev = -LPd[yi, yd].astype(float) / np.log(2)
assert abs(fr_dev.mean() - coop["arms"]["FR"]["dev_bits"]) < 1e-5, (fr_dev.mean(), coop["arms"]["FR"]["dev_bits"])
res["FR"]["dev_bits"] = float(fr_dev.mean())

# ---- keys (true, causal) and the control keys used only to BUILD tables
cE, cR, cH, cK = np.arange(D), np.arange(D, 2 * D), np.arange(2 * D, 2 * D + 32), np.arange(2 * D + 32, 2 * D + 64)
CENT = {}


def kmeans(name, cols, kk):
    rng = np.random.default_rng(0)
    mu, sd = X["ro"][:, cols].mean(0), X["ro"][:, cols].std(0) + 1e-9
    Z = {k: ((X[k][:, cols] - mu) / sd).astype(np.float32) for k in SPL}
    sub = Z["ro"][rng.choice(len(Z["ro"]), min(60000, len(Z["ro"])), replace=False)]
    C = [sub[rng.integers(len(sub))]]
    d2 = ((sub - C[0]) ** 2).sum(1)
    for _ in range(kk - 1):
        C.append(sub[rng.choice(len(sub), p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((sub - C[-1]) ** 2).sum(1))
    C = np.array(C)

    def assign(A):
        out = np.empty(len(A), int)
        for a in range(0, len(A), 20000):
            B = A[a:a + 20000]
            out[a:a + 20000] = ((B ** 2).sum(1)[:, None] - 2 * B @ C.T + (C ** 2).sum(1)[None]).argmin(1)
        return out
    for _ in range(25):
        lab = assign(sub)
        for j in range(kk):
            m = lab == j
            if m.any():
                C[j] = sub[m].mean(0)
    CENT[name] = {"cols": cols, "mu": mu, "sd": sd, "C": C}
    log("kmeans", name)
    return {k: assign(Z[k]) for k in SPL}


def permute_within(kv, g, seed):
    rng = np.random.default_rng(seed)
    out = kv.copy()
    o = np.argsort(g, kind="stable")
    b = np.r_[0, np.flatnonzero(np.diff(g[o])) + 1, len(g)]
    for a, c in zip(b[:-1], b[1:]):
        idx = o[a:c]
        out[idx] = kv[idx][rng.permutation(c - a)]
    return out


KEY = {"M2": {k: S[k] * (K + 1) + RS[k] for k in SPL}}
for kk in (1024, 2048):
    KEY[f"M1b-{kk}"] = kmeans(f"M1b-{kk}", np.r_[cR, cK], kk)
    KEY[f"M1a-{kk}"] = kmeans(f"M1a-{kk}", np.r_[cE, cR, cH, cK], kk)
TRAINKEY = {n: v["ro"] for n, v in KEY.items()}  # the key each table is built from
TRAINKEY["CC-M2"] = S["ro"] * (K + 1) + permute_within(RS["ro"], S["ro"], 11)
for kk in (1024, 2048):
    TRAINKEY[f"CC-M1b-{kk}"] = permute_within(KEY[f"M1b-{kk}"]["ro"], CUR["ro"], 13)
    TRAINKEY[f"CC-M1a-{kk}"] = permute_within(KEY[f"M1a-{kk}"]["ro"], CUR["ro"], 17)
LOOKUP = {n: KEY[n.replace("CC-", "")] for n in TRAINKEY}  # prediction always uses the true causal key

# ---- tables over every training key
TAB = {}
for n, tk in TRAINKEY.items():
    u = np.unique(tk)
    TAB[n] = {"u": u, "kr": np.searchsorted(u, tk), "C": np.zeros((len(u), V1), np.float32), "M": np.zeros((len(u), V1), np.float32)}
n_ro = len(Y["ro"])
tb0 = time.time()
for a in range(0, n_ro, 20000):
    sl = slice(a, min(a + 20000, n_ro))
    Pc = np.exp(logsm(X["ro"][sl] @ WFR[:-1] + WFR[-1])).astype(np.float32)
    rows = np.arange(sl.stop - sl.start)
    for n, t in TAB.items():
        kr = t["kr"][sl]
        t["M"] += sparse.csr_matrix((np.ones(len(rows), np.float32), (kr, rows)), shape=(len(t["u"]), len(rows))) @ Pc
        np.add.at(t["C"], (kr, Y["ro"][sl]), 1.0)
res["table_build_seconds"] = time.time() - tb0
log("tables", {n: len(t["u"]) for n, t in TAB.items()})


def rows_of(n, split_):
    t = TAB[n]
    q = LOOKUP[n][split_]
    i = np.minimum(np.searchsorted(t["u"], q), len(t["u"]) - 1)
    return i, t["u"][i] == q


def logratio(n, split_, beta):
    i, f = rows_of(n, split_)
    t = TAB[n]
    L = np.log(t["C"][i] + beta) - np.log(t["M"][i] + beta)
    L[~f] = 0.0
    return L


sid_all = np.array([int(x) for x in open("data/ts/dev.txt.story")])
SID = {"fit": np.repeat(sid_all[:1000], [len(s) for s in SRC["fit"]]), "sel": np.repeat(sid_all[1000:1000 + len(SRC["sel"])], [len(s) for s in SRC["sel"]])}
HALF = SID["fit"] % 2
BETAS, WS = (0.25, 0.5, 1.0, 2.0, 4.0), (0.25, 0.5, 0.75, 1.0)


def bits(LP, Ls, ws, y):
    Z = LP.copy()
    for L, w in zip(Ls, ws):
        Z += w * L
    Z -= Z.max(1, keepdims=True)
    return -(Z[np.arange(len(y)), y] - np.log(np.exp(Z).sum(1))) / np.log(2)


def search(names_opts):
    """names_opts: per correction slot, the candidate table names (cluster counts). Returns fold sums per config."""
    out = {}
    for names in itertools.product(*names_opts):
        for betas in itertools.product(BETAS, repeat=len(names)):
            Ls = [logratio(n, "fit", b) for n, b in zip(names, betas)]
            for ws in itertools.product(WS, repeat=len(names)):
                tb = bits(LPd, Ls, ws, yd)
                out[(names, betas, ws)] = (tb[HALF == 0].sum(), tb[HALF == 1].sum())
    return out


def boot(d, sid):
    ug, inv = np.unique(sid, return_inverse=True)
    B = np.random.default_rng(0).integers(0, len(ug), size=(10000, len(ug)))
    sc = np.bincount(inv).astype(float)
    s_ = np.bincount(inv, d, minlength=len(ug))[B].sum(1) / sc[B].sum(1)
    return [float(d.mean()), float(np.quantile(s_, 0.025)), float(np.quantile(s_, 0.975))]


def pops(k):
    y, c = Y[k], CUR[k]
    END = int(SRC[k][0][-1])
    cnt = np.bincount(Y["ro"], minlength=V1)
    rank = np.empty(V1, int)
    rank[np.argsort(-cnt, kind="stable")] = np.arange(V1)
    bg = set(zip(CUR["ro"].tolist(), Y["ro"].tolist()))
    elig = np.zeros(len(y), bool)
    i = 0
    for s in SRC[k]:
        seen = set()
        for w in s:
            elig[i] = int(w) != END and int(w) in seen
            seen.add(int(w))
            i += 1
    novel = np.array([cnt[t] > 0 and (a, t) not in bg for a, t in zip(c.tolist(), y.tolist())]) & (y != END)
    return {"retrieval-eligible": elig, "not eligible": ~elig, "novel bigram": novel, "freq top50": (rank[y] < 50) & (y != END),
            "freq 51-500": (rank[y] >= 50) & (rank[y] < 500) & (y != END), "freq rarer": (rank[y] >= 500) & (y != END),
            "pos <= 4": POS[k] <= 4, "pos > 4": POS[k] > 4}


POPS = {"fit": pops("fit")}
ARMS = {"M0-M2": [["M2"]], "M0-M1b": [["M1b-1024", "M1b-2048"]], "M0-M2+M1b": [["M2"], ["M1b-1024", "M1b-2048"]],
        "M0-M1a": [["M1a-1024", "M1a-2048"]], "M0-M2+M1a": [["M2"], ["M1a-1024", "M1a-2048"]],
        "CC-M2": [["CC-M2"]], "CC-M1b": [["CC-M1b-1024", "CC-M1b-2048"]], "CC-M2+M1b": [["CC-M2"], ["CC-M1b-1024", "CC-M1b-2048"]],
        "CC-M1a": [["CC-M1a-1024", "CC-M1a-2048"]]}
CTRL = {"M0-M2": "CC-M2", "M0-M1b": "CC-M1b", "M0-M2+M1b": "CC-M2+M1b", "M0-M1a": "CC-M1a"}
res["arms"] = {}
FINAL = {}
for arm, opts in ARMS.items():
    if arm in PREV and "final (all dev)" in PREV[arm]:
        res["arms"][arm] = {**PREV[arm], "reused": "search from the first run (stopped in capacity accounting, before select)"}
        FINAL[arm] = tuple(tuple(x) for x in PREV[arm]["final (all dev)"])
        continue
    t0 = time.time()
    fs = search(opts)
    xf = np.empty(len(yd))
    ch = {}
    for h in (0, 1):
        best = min(fs, key=lambda c: fs[c][h])
        ch[f"chosen on half {h}"] = best
        names, betas, ws = best
        tb = bits(LPd, [logratio(n, "fit", b) for n, b in zip(names, betas)], ws, yd)
        xf[HALF != h] = tb[HALF != h]
    FINAL[arm] = min(fs, key=lambda c: fs[c][0] + fs[c][1])
    d = xf - fr_dev
    res["arms"][arm] = {**{k: [list(x) for x in v] for k, v in ch.items()}, "final (all dev)": [list(x) for x in FINAL[arm]],
                        "dev cross-fitted bits": float(xf.mean()), "dev cross-fitted minus C0": boot(d, SID["fit"]),
                        "dev by population (minus C0)": {g: float(d[m].mean()) for g, m in POPS["fit"].items()},
                        "grid_configs": len(fs), "search_seconds": time.time() - t0}
    log(arm, res["arms"][arm]["dev cross-fitted minus C0"], FINAL[arm])
    save()

# ---- capacity and inference cost of the final configurations
fr_params = int(WFR.size)
for arm, (names, betas, ws) in FINAL.items():
    tbytes = sum(2 * TAB[n]["C"].nbytes for n in names)
    nz = 0
    for n, b, w in zip(names, betas, ws):
        L = w * (np.log(TAB[n]["C"] + b) - np.log(TAB[n]["M"] + b))
        nz += int((np.abs(L) > 0.01).sum())
    cbytes = sum(CENT[n.replace("CC-", "")]["C"].nbytes + CENT[n.replace("CC-", "")]["mu"].nbytes + CENT[n.replace("CC-", "")]["sd"].nbytes for n in names if n.replace("CC-", "") in CENT)
    Ls = [w * logratio(n, "fit", b)[:2000] for n, b, w in zip(names, betas, ws)]
    t0 = time.perf_counter()
    for i in range(2000):  # per-token: add the looked-up rows, renormalise (the key computation is excluded: it reuses the state)
        z = LPd[i].copy()
        for L in Ls:
            z += L[i]
        z -= z.max()
        z -= np.log(np.exp(z).sum())
    us = (time.perf_counter() - t0) / 2000 * 1e6
    res["arms"][arm]["capacity"] = {"table_keys": {n: int(len(TAB[n]["u"])) for n in names}, "tables_dense_float32_MB (c and m)": tbytes / 2 ** 20,
                                    "entries |w log ratio| > 0.01": nz, "centroid_MB": cbytes / 2 ** 20, "FR_readout_params": fr_params,
                                    "added_values_dense (one log-ratio table per key)": int(sum(TAB[n]["C"].size for n in names)),
                                    "inference_us_per_token (lookup + reweight + renormalise, numpy, 1 thread-ish)": us}
save()

# ---- select: read once, all arms
res["select_read_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
LPs = logsm(X["sel"] @ WFR[:-1] + WFR[-1]).astype(np.float32)
ys = Y["sel"]
fr_sel = -LPs[np.arange(len(ys)), ys].astype(float) / np.log(2)
res["C0_select_bits"] = float(fr_sel.mean())
log("C0 select", fr_sel.mean(), "recorded", coop["arms"]["FR"]["select_bits"])
assert abs(fr_sel.mean() - coop["arms"]["FR"]["select_bits"]) < 1e-5
POPS["sel"] = pops("sel")
SELB = {}
for arm, (names, betas, ws) in FINAL.items():
    SELB[arm] = bits(LPs, [logratio(n, "sel", b) for n, b in zip(names, betas)], ws, ys)
for arm in FINAL:
    d = SELB[arm] - fr_sel
    r = {"select_bits": float(SELB[arm].mean()), "minus C0": boot(d, SID["sel"]),
         "by population (minus C0)": {g: float(d[m].mean()) for g, m in POPS["sel"].items()}}
    if arm in CTRL:
        r["minus its control"] = boot(SELB[arm] - SELB[CTRL[arm]], SID["sel"])
        r["counts (protocol criteria 1-3)"] = bool(r["minus C0"][2] < 0 and r["minus its control"][2] < 0 and r["by population (minus C0)"]["novel bigram"] <= 0.02)
    res["arms"][arm]["select"] = r
    log(arm, "select", r["select_bits"], r["minus C0"], r.get("minus its control"), "novel", round(r["by population (minus C0)"]["novel bigram"], 4), r.get("counts (protocol criteria 1-3)"))
save()

# ---- frozen tables for generation (M0-M2+M1b, its control, and the best counting arm)
gen_arms = {"M0-M2+M1b", "CC-M2+M1b"}
counting = [a for a in CTRL if res["arms"][a]["select"].get("counts (protocol criteria 1-3)")]
if counting:
    best = min(counting, key=lambda a: res["arms"][a]["select"]["select_bits"])
    gen_arms |= {best, CTRL[best]}
res["generation_arms"] = sorted(gen_arms)
store = {}
for arm in gen_arms:
    names, betas, ws = FINAL[arm]
    for j, (n, b, w) in enumerate(zip(names, betas, ws)):
        store[f"{arm}|{j}|u"] = TAB[n]["u"]
        store[f"{arm}|{j}|L"] = (w * (np.log(TAB[n]["C"] + b) - np.log(TAB[n]["M"] + b))).astype(np.float32)
        store[f"{arm}|{j}|name"] = np.array(n)
for n, c in CENT.items():
    for f in ("cols", "mu", "sd", "C"):
        store[f"cent|{n}|{f}"] = c[f]
np.savez(f"runs/transform/m0-{CELL}.npz", **store)
res["seconds"] = time.time() - T0
save()
log("done")
