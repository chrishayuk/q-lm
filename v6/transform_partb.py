"""EXPLORATORY (2026-12-04): QLM-TRANSFORM-001 stage 1, part B: fitted transformation features in the penalised readout
(docs/qlm-transform-001-stage1-protocol.md, registered f8c41cc; amendment 1, 54054ad). FR frozen; one block, one channel.

Features (per key type M2 = (s, rs), M1b = k-means-2048 of [r; K4], M1a = k-means-2048 of [e; r; H1; K4]; keys and
clusters exactly as v6/transform_m0.py, asserted against its saved centroids):
  z(k) = L(k) V_32,  L(k) = log((c(k, .) + beta) / (m(k, .) + beta))   (M0's log-ratio row at part A's beta for the key)
  V_32 = top 32 right singular vectors of the full-split table L with rows weighted by sqrt(key count)
  training positions use OUT-OF-FOLD tables (two folds by sentence parity of the readout split); dev / select use the
  full-split table; an unseen key gives z = 0. Columns centred and scaled to the base state's mean RMS (as H1, K4).
  F-M2ind: indicators of the (s, rs) pairs with readout-split count >= 200 (97 columns), centred and scaled the same.
  Controls (CC-...): the same construction from tables (or indicator assignments) built with keys permuted among
  readout-split positions sharing s (M2) or the current word (M1); looked up with the true key.
Learning: lam_new in {1e-4, 1e-5, 1e-6, 1e-7} (absolute, pread.fit_grouped_native's lam_rows; f = NLL + sum lam/2 |W_r|^2)
chosen on dev 0-999 by a BLOCK-ONLY fit (FR's logits frozen as an offset, new rows only, full readout split,
warm-started down the grid, stopping once dev worsens), then ONE full readout refit at that lam_new from [W_FR; 0]
(base rows 1e-6, role rows 1e-5, bias 1e-5, as FR); complete required.
Modes: fit [arms...] (resumable, one arm at a time; PARTB_DEADLINE epoch seconds bounds each fit) | select (reads select
ONCE for every fitted arm, refuses a second reading).
Output docs/tables/explore/transform-partb-{cell}.json; runs/transform/partb-{arm}-W.npy.
Prototype status: mechanism prototype (numpy features; native readout fit through pread.fit_grouped_native)."""
import hashlib, json, os, sys, time

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = os.environ.get("TDCELL", "10k")
os.environ["COOPCELL"] = CELL
MODE, WANT = sys.argv[1], sys.argv[2:]
DEADLINE = float(os.environ.get("PARTB_DEADLINE", "4102444800"))
T0 = time.time()
sys.argv = [os.path.join(HERE, "coop_attn.py"), "tpartb"]
G2 = {"__file__": os.path.join(HERE, "coop_attn.py"), "__name__": "coop_defs"}
exec(compile(open(os.path.join(HERE, "coop_attn.py")).read().split('\nif STAGE == "check":')[0], os.path.join(HERE, "coop_attn.py"), "exec"), G2)
DATA, SRC, H, K, D, V1, avg_after, post_ro, qlm, pread = (G2[k] for k in ("DATA", "SRC", "H", "K", "D", "V1", "avg_after", "post_ro", "qlm", "pread"))
attend_np, split, state, base_rms = G2["attend_np"], G2["split"], G2["state"], G2["base_rms"]
OUT = f"docs/tables/explore/transform-partb-{CELL}.json"
pFR, WFR = np.load(f"runs/explore/coop{CELL}-FR-p.npy"), np.load(f"runs/explore/coop{CELL}-FR-W.npy")
M0J = json.load(open(f"docs/tables/explore/transform-m0-{CELL}.json"))
NPZ = dict(np.load(f"runs/transform/m0-{CELL}.npz"))
res = json.load(open(OUT)) if os.path.exists(OUT) else {"note": __doc__.split("\n")[0], "cell": CELL, "manifest": G2["MAN"],
                                                       "protocol": "stage1 protocol f8c41cc + amendment 1 54054ad", "arms": {}}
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
S = {k: top(cur_post(k)) for k in SPL}
RS = {}
for k in SPL:
    d_ = DATA[k]
    al, _ = attend_np(d_, *split(pFR))
    rr = np.zeros((d_["n"], K))
    np.add.at(rr, d_["pos"], al[:, None] * avg_after[d_["k"]])
    RS[k] = top(rr)
log("states")


def km_assign(name):
    cols, mu, sd, C = (NPZ[f"cent|{name}|{f}"] for f in ("cols", "mu", "sd", "C"))
    out = {}
    for k in SPL:
        A = ((X[k][:, cols] - mu) / sd).astype(np.float32)
        o = np.empty(len(A), int)
        for a in range(0, len(A), 20000):
            B = A[a:a + 20000]
            o[a:a + 20000] = ((B ** 2).sum(1)[:, None] - 2 * B @ C.T + (C ** 2).sum(1)[None]).argmin(1)
        out[k] = o
    return out


def permute_within(kv, g, seed):
    rng = np.random.default_rng(seed)
    out = kv.copy()
    o = np.argsort(g, kind="stable")
    b = np.r_[0, np.flatnonzero(np.diff(g[o])) + 1, len(g)]
    for a, c in zip(b[:-1], b[1:]):
        idx = o[a:c]
        out[idx] = kv[idx][rng.permutation(c - a)]
    return out


KEY = {"M2": {k: S[k] * (K + 1) + RS[k] for k in SPL}, "M1b": km_assign("M1b-2048"), "M1a": km_assign("M1a-2048")}
TRAINKEY = {"M2": KEY["M2"]["ro"], "M1b": KEY["M1b"]["ro"], "M1a": KEY["M1a"]["ro"],
            "CC-M2": S["ro"] * (K + 1) + permute_within(RS["ro"], S["ro"], 11),
            "CC-M1b": permute_within(KEY["M1b"]["ro"], CUR["ro"], 13), "CC-M1a": permute_within(KEY["M1a"]["ro"], CUR["ro"], 17)}
BETA = {"M2": M0J["arms"]["M0-M2"]["final (all dev)"][1][0], "M1b": M0J["arms"]["M0-M1b"]["final (all dev)"][1][0],
        "M1a": M0J["arms"]["M0-M1a"]["final (all dev)"][1][0]}
assert M0J["arms"]["M0-M1b"]["final (all dev)"][0] == ["M1b-2048"] and M0J["arms"]["M0-M1a"]["final (all dev)"][0] == ["M1a-2048"]
res["beta (from part A)"] = BETA
SENT = np.repeat(np.arange(len(SRC["ro"])), [len(s) for s in SRC["ro"]])
FOLD = SENT % 2
LP_RO = None


def ro_probs_chunks():
    for a in range(0, len(Y["ro"]), 20000):
        sl = slice(a, min(a + 20000, len(Y["ro"])))
        yield sl, np.exp(logsm(X["ro"][sl] @ WFR[:-1] + WFR[-1])).astype(np.float32)


def table_feats(tname):
    """z for ro (out-of-fold), fit and sel (full table), via the weighted top-32 SVD of the full-split log-ratio table."""
    kname = tname.replace("CC-", "")
    tk, beta = TRAINKEY[tname], BETA[kname]
    u = np.unique(tk)
    kr = np.searchsorted(u, tk)
    C = np.zeros((3, len(u), V1), np.float32)  # full, fold 0, fold 1 (counts)
    M = np.zeros((3, len(u), V1), np.float32)
    for sl, Pc in ro_probs_chunks():
        rows = np.arange(sl.stop - sl.start)
        for f, sel_ in ((0, np.ones(len(rows), bool)), (1, FOLD[sl] == 0), (2, FOLD[sl] == 1)):
            r_ = rows[sel_]
            M[f] += sparse.csr_matrix((np.ones(len(r_), np.float32), (kr[sl][r_], r_)), shape=(len(u), len(rows))) @ Pc
            np.add.at(C[f], (kr[sl][r_], Y["ro"][sl][r_]), 1.0)
    L = np.log(C + beta) - np.log(M + beta)  # (3, keys, V1)
    n = C[0].sum(1)
    Lw = L[0] * np.sqrt(n)[:, None]
    Gm = (Lw.T.astype(np.float64) @ Lw.astype(np.float64))
    ev, evec = np.linalg.eigh(Gm)
    V32 = evec[:, ::-1][:, :32].astype(np.float32)
    Zt = L @ V32  # (3, keys, 32)
    out = {}
    q = KEY[kname]["ro"]  # training positions: their TRUE key, looked up in the table of the OTHER fold
    i = np.minimum(np.searchsorted(u, q), len(u) - 1)
    f_ = u[i] == q
    zo = np.zeros((len(q), 32), np.float32)
    other = np.where(FOLD == 0, 2, 1)  # fold 0 positions use the fold-1 table (index 2), and vice versa
    zo[f_] = Zt[other[f_], i[f_]]
    out["ro"] = zo
    for k in ("fit", "sel"):
        q = KEY[kname][k]
        i = np.minimum(np.searchsorted(u, q), len(u) - 1)
        f_ = u[i] == q
        z = np.zeros((len(q), 32), np.float32)
        z[f_] = Zt[0, i[f_]]
        out[k] = z
    log("features", tname, len(u), "keys; top-32 share of weighted table energy", float(ev[::-1][:32].sum() / ev.sum()))
    return out, {"keys": int(len(u)), "top32_energy_share": float(ev[::-1][:32].sum() / ev.sum()), "z_table_floats": int(len(u) * 32)}


def ind_feats(cc):
    trk = TRAINKEY["CC-M2" if cc else "M2"]
    u, c = np.unique(KEY["M2"]["ro"], return_counts=True)
    keep = u[c >= 200]
    out = {}
    for k in SPL:
        q = trk if k == "ro" else KEY["M2"][k]
        j = np.searchsorted(keep, q)
        j = np.minimum(j, len(keep) - 1)
        f_ = keep[j] == q
        Z = np.zeros((len(q), len(keep)), np.float32)
        Z[np.flatnonzero(f_), j[f_]] = 1.0
        out[k] = Z
    return out, {"pairs": int(len(keep)), "z_table_floats": 0}


FEAT_CACHE = {}


def block(name):
    if name not in FEAT_CACHE:
        FEAT_CACHE[name] = ind_feats(name.startswith("CC")) if name.endswith("ind") else table_feats(name)
    return FEAT_CACHE[name]


ARMS = {"CR": [], "F-M2+M1b": ["M2", "M1b"], "CC-F-M2+M1b": ["CC-M2", "CC-M1b"], "F-M1b": ["M1b"], "CC-F-M1b": ["CC-M1b"],
        "F-M2": ["M2"], "CC-F-M2": ["CC-M2"], "F-M1a": ["M1a"], "CC-F-M1a": ["CC-M1a"], "F-M2ind": ["M2ind"], "CC-F-M2ind": ["CC-M2ind"]}
CTRL = {"F-M2+M1b": "CC-F-M2+M1b", "F-M1b": "CC-F-M1b", "F-M2": "CC-F-M2", "F-M1a": "CC-F-M1a", "F-M2ind": "CC-F-M2ind"}


def design(arm):
    Zs = {k: [] for k in SPL}
    info = {}
    for b in ARMS[arm]:
        f, inf = block(b)
        info[b] = inf
        mu = f["ro"].mean(0)
        sc = base_rms / max(float(np.sqrt(((f["ro"] - mu) ** 2).mean(0)).mean()), 1e-12)
        for k in SPL:
            Zs[k].append((f[k] - mu) * sc)
    return {k: (np.hstack(v) if v else np.zeros((len(Y[k]), 0))) for k, v in Zs.items()}, info


def block_only(Z, LPr, LPf, lam):
    """New rows only, FR's log-probabilities as a frozen offset; f = mean NLL + lam/2 |B|^2 (lam_rows convention)."""
    n, k = Z.shape
    yi = np.arange(n)

    def fg(b):
        B = b.reshape(k, V1).astype(np.float32)
        L = LPr + Z @ B
        L -= L.max(1, keepdims=True)
        E = np.exp(L)
        s_ = E.sum(1)
        f = -(L[yi, Y["ro"]] - np.log(s_)).mean() + lam / 2 * float(b @ b)
        E /= s_[:, None]
        E[yi, Y["ro"]] -= 1
        return f, (Z.T @ E / n).astype(np.float64).ravel() + lam * b
    return fg


if MODE == "fit":
    LPr = logsm(X["ro"] @ WFR[:-1] + WFR[-1]).astype(np.float32)
    LPf = logsm(X["fit"] @ WFR[:-1] + WFR[-1]).astype(np.float32)
    yf = Y["fit"]
    fr_dev = float(-LPf[np.arange(len(yf)), yf].mean() / np.log(2))
    res["C0_dev_bits"] = fr_dev
    for arm in (WANT or list(ARMS)):
        if res["arms"].get(arm, {}).get("complete") is True:
            continue
        if time.time() > DEADLINE - 1800:
            log("deadline: not starting", arm)
            break
        t0 = time.time()
        Zs, info = design(arm)
        r = {"blocks": ARMS[arm], "block_info": info, "added_columns": int(Zs["ro"].shape[1]), "added_readout_params": int(Zs["ro"].shape[1] * V1)}
        lam_new = None
        if Zs["ro"].shape[1]:
            Zr, Zf = Zs["ro"].astype(np.float32), Zs["fit"].astype(np.float32)
            b, best, path = None, None, []
            for lam in (1e-4, 1e-5, 1e-6, 1e-7):
                fg = block_only(Zr, LPr, LPf, lam)
                o = minimize(fg, np.zeros(Zr.shape[1] * V1) if b is None else b, jac=True, method="L-BFGS-B", options={"maxiter": 100})
                b = o.x
                Lf = LPf + Zf @ b.reshape(-1, V1).astype(np.float32)
                db = float(-logsm(Lf)[np.arange(len(yf)), yf].mean() / np.log(2))
                path.append({"lam": lam, "dev_bits": db, "iterations": int(o.nit), "message": str(o.message)})
                log(arm, "block-only", path[-1])
                if best is None or db < best[1]:
                    best = (lam, db)
                elif db > best[1]:
                    break
            lam_new = best[0]
            r["block_only_path"] = path
            r["lam_new"] = lam_new
        Xr = np.hstack([X["ro"], Zs["ro"]])
        Xf = np.hstack([X["fit"], Zs["fit"]])
        LR = np.concatenate([np.full(2 * D, 1e-6), np.full(64, 1e-5), np.full(Zs["ro"].shape[1], lam_new or 0.0)])
        W0 = np.vstack([WFR[:-1], np.zeros((Zs["ro"].shape[1], V1)), WFR[-1:]])
        W, _, _, rec = pread.fit_grouped_native(qlm, Xr, Y["ro"], V1, LR, 1e-5, W0c=pread.to_collapsed(W0, Y["ro"], V1), partial=True, deadline=DEADLINE)
        np.save(f"runs/transform/partb-{arm}-W.npy", W)
        r.update(dev_bits=float(pread.dev_bits(qlm, Xf, yf, W)), complete=bool(rec["complete"]), iterations=int(rec["iterations"]),
                 fit_seconds=float(rec["seconds"]), grad_max=rec.get("grad_max"), stop=rec.get("stop"), wall_seconds=time.time() - t0,
                 W_sha256=hashlib.sha256(W.tobytes()).hexdigest())
        r["dev_minus_C0"] = r["dev_bits"] - fr_dev
        res["arms"][arm] = r
        save()
        log(arm, "dev", r["dev_bits"], "minus C0", r["dev_minus_C0"], "complete", r["complete"], r["iterations"], "it", f"{r['fit_seconds']:.0f}s")
    sys.exit(0)

if MODE == "select":
    if res.get("select_read_at"):
        sys.exit(f"select already read at {res['select_read_at']}")
    done = [a for a, v in res["arms"].items() if v.get("complete") is True]
    res["select_read_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["select_arms"] = done
    res["select_not_read (incomplete or not run)"] = [a for a in ARMS if a not in done]
    save()
    ys = Y["sel"]
    LPs = logsm(X["sel"] @ WFR[:-1] + WFR[-1])
    c0 = -LPs[np.arange(len(ys)), ys] / np.log(2)
    sid = np.repeat(np.array([int(x) for x in open("data/ts/dev.txt.story")])[1000:1000 + len(SRC["sel"])], [len(s) for s in SRC["sel"]])
    ug, inv = np.unique(sid, return_inverse=True)
    BOOT = np.random.default_rng(0).integers(0, len(ug), size=(10000, len(ug)))
    sc_ = np.bincount(inv).astype(float)

    def boot(d):
        s_ = np.bincount(inv, d, minlength=len(ug))[BOOT].sum(1) / sc_[BOOT].sum(1)
        return [float(d.mean()), float(np.quantile(s_, 0.025)), float(np.quantile(s_, 0.975))]
    cnt = np.bincount(Y["ro"], minlength=V1)
    bg = set(zip(CUR["ro"].tolist(), Y["ro"].tolist()))
    END = int(SRC["sel"][0][-1])
    novel = np.array([cnt[t] > 0 and (a, t) not in bg for a, t in zip(CUR["sel"].tolist(), ys.tolist())]) & (ys != END)
    m0 = M0J["arms"]["M0-M2+M1b"]["select"]["select_bits"]
    TB = {}
    for arm in done:
        Zs, _ = design(arm)
        W = np.load(f"runs/transform/partb-{arm}-W.npy")
        Z = np.hstack([X["sel"], Zs["sel"]]) @ W[:-1] + W[-1]
        TB[arm] = -logsm(Z)[np.arange(len(ys)), ys] / np.log(2)
    for arm in done:
        d = TB[arm] - c0
        r = {"select_bits": float(TB[arm].mean()), "minus C0": boot(d), "novel bigram minus C0": float(d[novel].mean()),
             "minus M0-M2+M1b (select bits, descriptive)": float(TB[arm].mean() - m0)}
        if arm in CTRL and CTRL[arm] in TB:
            r["minus its control"] = boot(TB[arm] - TB[CTRL[arm]])
            r["counts (protocol criteria 1-3)"] = bool(r["minus C0"][2] < 0 and r["minus its control"][2] < 0 and r["novel bigram minus C0"] <= 0.02)
        res["arms"][arm]["select"] = r
        log(arm, r)
    save()
