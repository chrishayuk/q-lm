"""NAME-RECALL-E5 (protocol docs/qlm-name-recall-e5-protocol.md v2, frozen 79fbd1f before any fit). LABELLED SPIKE:
a bounded exception to convergence approved by the owner on 2026-12-09. The research numpy reference of fr (coop_attn.py
on lcurve.py's attend, whose FR arm IS the published fr: W and M identical to 0.0) extended with
  - contextual keys: score(t, j) += (EQ[q_t] Qc) . (EQ[w_{j-1}] C)   (rank r = 8; w_{-1} = START)
  - identity read:   logit(w) += beta[class(q_t)] * sum_j a_j [w_j = w]  (general over all tokens; 8 classes from fr's
                     projected static roles TP by k-means, seed 0)
Learning: C/Qc by local attention credit through the frozen readout (the chain rule across one frozen stage, as
coop_attn), then the readout refit (pread.fit_grouped_native, as fr); beta by exact NLL through the frozen readout of the
matching no-copy arm (a joint refit needs a logit offset in the readout kernel: recorded, not built).
Stages: parity | C | K | KC | eval.   Output runs/e5/."""
import json, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
E5STAGE = sys.argv[1]
os.environ.setdefault("COOPCELL", "100k")
sys.argv = [sys.argv[0], "lib"]
_src = open(os.path.join(HERE, "coop_attn.py")).read().split('\nif STAGE == "check":')[0]
exec(compile(_src, os.path.join(HERE, "coop_attn.py"), "exec"), globals())  # noqa: S102  the fr reference's setup
os.makedirs("runs/e5", exist_ok=True)
pF, WF = np.load("runs/explore/coop100k-FR-p.npy"), np.load("runs/explore/coop100k-FR-W.npy")
START = G["START"]
R = 8
NAMES = [n for n in json.load(open("data/ts/story001/lexicons.json"))["names"] if n not in {"the", "mr", "blue"}]
FRAMES = {"F1": "the girl named X had a red ball , and every day the girl named",
          "F2": "a boy named X went to the park , and there the boy named",
          "F3": "once there was a dog named X , and everyone loved the dog named",
          "F4": "the cat named X liked to sleep , so the cat named",
          "F5": "my friend named X came to play , and my friend named"}
CONFIRM = {"C1": "there was a bunny named X who lived in a hole , and one day the bunny named",
           "C2": "the boy named X had a new kite , but the boy named",
           "C3": "a little bird named X sang every morning , so the bird named",
           "C4": "my sister named X found a shiny shell , and my sister named",
           "C5": "the old dog named X slept by the fire , while the old dog named"}
WID = qexp.core.wid


def prevk(seqs):
    """The previous token of every pair's key position, in lcurve.pairs' order."""
    out = []
    for s in seqs:
        for t in range(len(s)):
            for j in range(t - 1):
                out.append(s[j - 1] if j > 0 else START)
    return np.asarray(out, dtype=np.int64)


for k in DATA:
    if "pk" not in DATA[k]:
        DATA[k]["pk"] = prevk(SRC[k])
        assert len(DATA[k]["pk"]) == len(DATA[k]["pos"]), k

# identity-read classes: k-means (8) of the query token's projected static role
from scipy.cluster.vq import kmeans2  # noqa: E402
_freq = np.bincount(DATA["ro"]["cur"], minlength=TP.shape[0]).astype(float)
_seen = np.flatnonzero(_freq > 0)
_cent, _lab = kmeans2(TP[_seen], 8, seed=0, minit="++")
CLS = np.zeros(TP.shape[0], dtype=np.int64)
CLS[_seen] = _lab
CLS[_freq == 0] = ((TP[_freq == 0][:, None, :] - _cent[None]) ** 2).sum(2).argmin(1)


def unpack(ctx):
    return (None, None) if ctx is None else (ctx[:Q1 * R].reshape(Q1, R), ctx[Q1 * R:].reshape(Q1, R))


def attend_ctx(d_, p, ctx):
    M, bb, qb = split(p)
    Q = EQ[d_["q"]]
    s = ((Q @ M) * EQ[d_["k"]]).sum(1) + bb[d_["b"]] + (Q * qb[d_["b"]]).sum(1)
    Qc, C = unpack(ctx)
    if Qc is not None:
        s = s + ((Q @ Qc) * (EQ[d_["pk"]] @ C)).sum(1)
    mx = np.zeros(d_["n"])
    mx[d_["segpos"]] = np.maximum.reduceat(s, d_["starts"])
    ex = np.exp(s - mx[d_["pos"]])
    z = np.bincount(d_["pos"], ex, minlength=d_["n"])
    return ex / z[d_["pos"]]


def state_ctx(d_, h1raw, p, ctx):
    al = attend_ctx(d_, p, ctx) if len(d_["pos"]) else np.zeros(0)
    r = np.stack([np.bincount(d_["pos"], al * EMB[d_["k"], c], minlength=d_["n"]) for c in range(D)], 1)
    k4 = np.stack([np.bincount(d_["pos"], al * TP[d_["k"], c], minlength=d_["n"]) for c in range(32)], 1)
    X = np.hstack([EMB[d_["cur"]], r, (h1raw - NORM["H1"][0]) * NORM["H1"][1], (k4 - NORM["K4"][0]) * NORM["K4"][1]])
    return al, np.ascontiguousarray(X)


def nll_beta(d_, X, al, W, beta, grad=True, chunk=4000):
    """Mean NLL (nats) with the identity read, and d/dbeta. Offsets o[n, w] = sum_j a_j [k_j = w]."""
    n, f, g = d_["n"], 0.0, np.zeros(8)
    cls = CLS[d_["cur"]]
    order = np.argsort(d_["pos"], kind="stable")
    pos, kk, aa = d_["pos"][order], d_["k"][order], al[order]
    bnd = np.searchsorted(pos, np.arange(0, n + chunk, chunk))
    for ci, a0 in enumerate(range(0, n, chunk)):
        a1 = min(n, a0 + chunk)
        Z = X[a0:a1] @ W[:-1] + W[-1]
        O = np.zeros_like(Z)
        sl = slice(bnd[ci], bnd[ci + 1])
        kv = kk[sl]
        ok = kv < Z.shape[1]
        np.add.at(O, (pos[sl][ok] - a0, kv[ok]), aa[sl][ok])
        Z = Z + beta[cls[a0:a1], None] * O
        Z -= Z.max(1, keepdims=True)
        lse = np.log(np.exp(Z).sum(1))
        y = d_["y"][a0:a1]
        rows = np.arange(a1 - a0)
        f += float((lse - Z[rows, y]).sum())
        if grad:
            P = np.exp(Z - lse[:, None])
            gi = (P * O).sum(1) - O[rows, y]
            g += np.bincount(cls[a0:a1], gi, minlength=8)
    return f / n, g / n


def dev_bits(p, W, ctx=None, beta=None, k="fit"):
    al, X = state_ctx(DATA[k], H1RAW[k], p, ctx)
    if beta is None:
        return pread.dev_bits(qlm, X, DATA[k]["y"], W)
    return nll_beta(DATA[k], X, al, W, beta, grad=False)[0] / np.log(2)


def frame_logits(text, p, W, ctx=None, beta=None):
    """Full logits and the read's part (r and the copy term) at the position after `text`."""
    ids = [WID[w] for w in text.split()] + [0]
    seqs = [ids] if len(ids) >= 3 else [ids, [0, 0, 0]]  # a sequence under 3 tokens has no pairs; pad the batch
    last = len(ids) - 1
    d_ = G["pairs"](seqs)
    d_["pk"] = prevk(seqs)
    h1 = cur_role(seqs)
    al, X = state_ctx(d_, h1, p, ctx)
    x = X[last]
    z = x @ W[:-1] + W[-1]
    read = x[D:2 * D] @ W[D:2 * D]
    if beta is not None:
        m = d_["pos"] == last
        o = np.zeros(len(z))
        np.add.at(o, d_["k"][m], al[m])
        z, read = z + beta[CLS[d_["cur"][-1]]] * o, read + beta[CLS[d_["cur"][-1]]] * o
    return z, read


def name_recall(p, W, ctx=None, beta=None, frames=FRAMES):
    ni = np.array([WID[n] for n in NAMES])
    S, top = {}, {}
    for n in NAMES:
        s_, t_ = [], []
        for fr in frames.values():
            z, rd = frame_logits(fr.replace("X", n), p, W, ctx, beta)
            i = NAMES.index(n)
            rn = rd[ni]
            s_.append(rn[i] - np.delete(rn, i).mean())
            t_.append(int(np.argmax(z[ni]) == i))
        S[n], top[n] = float(np.mean(s_)), int(sum(t_) >= 3)
    return S, top


def summary(S, top, Sref=None):
    v = np.array([S[n] for n in NAMES])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(v), (10000, len(v)))
    out = {"S": float(v.mean()), "S_ci": [float(x) for x in np.percentile(v[idx].mean(1), [2.5, 97.5])],
           "swap": float(np.mean([top[n] for n in NAMES]))}
    if Sref is not None:
        dv = v - np.array([Sref[n] for n in NAMES])
        out["S_minus_fr"] = float(dv.mean())
        out["S_minus_fr_ci"] = [float(x) for x in np.percentile(dv[idx].mean(1), [2.5, 97.5])]
    return out


def save_res(key, val):
    f = "runs/e5/e5.json"
    r = json.load(open(f)) if os.path.exists(f) else {}
    r[key] = val
    json.dump(r, open(f + ".tmp", "w"), indent=1)
    os.replace(f + ".tmp", f)


def fit_beta(d_, X, al, W, tag):
    t0 = time.time()
    res_ = minimize(lambda b: nll_beta(d_, X, al, W, b), np.zeros(8), jac=True, method="L-BFGS-B", options={"maxiter": 60})
    print(f"  {tag} beta: {np.round(res_.x, 3).tolist()} nll {res_.fun:.5f} it {res_.nit} {time.time() - t0:.0f}s", flush=True)
    return res_.x, {"iterations": int(res_.nit), "converged": bool(res_.success), "grad_max": float(np.abs(res_.jac).max())}


def step_ctx(p, W, tag, maxiter=200):
    """Fit Qc, C (fr's M, bb, qb frozen) by local credit through the frozen readout on the attention split,
    early-stopped on dev (as coop_attn's step)."""
    d_ = DATA["att"]
    rng = np.random.default_rng(0)
    ctx0 = rng.normal(0, 0.05, 2 * Q1 * R)
    best = {"dev": dev_bits(p, W, ctx0 * 0), "ctx": ctx0 * 0, "it": 0}
    hist = []

    def fg(ctx):
        al, X = state_ctx(d_, H1RAW["ro"][:d_["n"]], p, ctx)
        f, g = qlm.linear_nll_grad_input(X, d_["y"], np.ascontiguousarray(W), D, X.shape[1])
        g = np.asarray(g)
        gv = np.hstack([g[:, :D], g[:, D + 32:D + 64]])
        a = np.einsum("pd,pd->p", gv[d_["pos"]], VAL[d_["k"]])
        abar = np.bincount(d_["pos"], al * a, minlength=d_["n"])
        ds = al * (a - abar[d_["pos"]])
        Qc, C = unpack(ctx)
        Eq, Ep = EQ[d_["q"]], EQ[d_["pk"]]
        dQc = Eq.T @ (ds[:, None] * (Ep @ C))
        dC = Ep.T @ (ds[:, None] * (Eq @ Qc))
        return f, np.concatenate([dQc.ravel(), dC.ravel()])

    it = [0]

    def cb(x):
        it[0] += 1
        if it[0] % 5 == 0:
            dv = dev_bits(p, W, x)
            hist.append((it[0], dv))
            print(f"  {tag} step it {it[0]} dev {dv:.4f}", flush=True)
            if dv < best["dev"] - 1e-5:
                best.update(dev=dv, ctx=x.copy(), it=it[0])
            elif it[0] - best["it"] >= 20:
                raise StopIteration
    try:
        minimize(fg, ctx0, jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": maxiter})
    except StopIteration:
        pass
    return best["ctx"], {"best_it": best["it"], "dev_bits_frozen_readout": best["dev"], "history": hist}


if E5STAGE == "parity":
    import qlm as Q_
    m = Q_.load("fr", offline=True)
    mx_l, mx_r = 0.0, 0.0
    for n in NAMES[:12]:
        for fr in FRAMES.values():
            t = fr.replace("X", n)
            z, rd = frame_logits(t, pF, WF)
            parts = m.logit_parts(t, NAMES)
            ni = np.array([WID[x] for x in NAMES])
            mx_l = max(mx_l, float(np.abs(z[ni] - np.array([q["logit"] for q in parts])).max()))
            mx_r = max(mx_r, float(np.abs(rd[ni] - np.array([q["read"] for q in parts])).max()))
    S, top = name_recall(pF, WF)
    out = {"logit_max_abs_diff_vs_engine": mx_l, "read_max_abs_diff_vs_engine": mx_r, "fr": summary(S, top),
           "fr_dev_bits": dev_bits(pF, WF)}
    print(json.dumps(out), flush=True)
    save_res("parity", out)
    save_res("S_fr", S)

if E5STAGE == "C":  # identity read only, fr's attention and readout
    d_ = DATA["att"]
    al, X = state_ctx(d_, H1RAW["ro"][:d_["n"]], pF, None)
    beta, rec = fit_beta(d_, X, al, WF, "E5-C")
    np.save("runs/e5/C-beta.npy", beta)
    S, top = name_recall(pF, WF, None, beta)
    Sref = json.load(open("runs/e5/e5.json"))["S_fr"]
    out = {"beta": beta.tolist(), "fit": rec, "dev_bits": dev_bits(pF, WF, None, beta), **summary(S, top, Sref)}
    print(json.dumps(out), flush=True)
    save_res("E5-C", out)

if E5STAGE == "K":  # contextual keys: step through fr's frozen readout, then the readout refit
    ctx, rec = step_ctx(pF, WF, "E5-K")
    np.save("runs/e5/K-ctx.npy", ctx)
    S0, top0 = name_recall(pF, WF, ctx)
    Sref = json.load(open("runs/e5/e5.json"))["S_fr"]
    save_res("E5-K-frozen-readout", {"step": rec, **summary(S0, top0, Sref)})
    print("frozen readout:", summary(S0, top0, Sref), flush=True)
    al, X = state_ctx(DATA["ro"], H1RAW["ro"], pF, ctx)
    W, _, _, rr = pread.fit_grouped_native(qlm, X, DATA["ro"]["y"], V1, LR, 1e-5, W0c=pread.to_collapsed(WF, DATA["ro"]["y"], V1),
                                           partial=True, deadline=float(os.environ.get("E5_DEADLINE", "4102444800")))
    np.save("runs/e5/K-W.npy", W)
    S, top = name_recall(pF, W, ctx)
    out = {"step": rec, "readout": {k: rr.get(k) for k in ("complete", "iterations", "seconds", "grad_max")},
           "dev_bits": dev_bits(pF, W, ctx), **summary(S, top, Sref)}
    print(json.dumps(out), flush=True)
    save_res("E5-K", out)

if E5STAGE == "KC":  # identity read on top of E5-K
    ctx, W = np.load("runs/e5/K-ctx.npy"), np.load("runs/e5/K-W.npy")
    d_ = DATA["att"]
    al, X = state_ctx(d_, H1RAW["ro"][:d_["n"]], pF, ctx)
    beta, rec = fit_beta(d_, X, al, W, "E5-KC")
    np.save("runs/e5/KC-beta.npy", beta)
    S, top = name_recall(pF, W, ctx, beta)
    Sref = json.load(open("runs/e5/e5.json"))["S_fr"]
    out = {"beta": beta.tolist(), "fit": rec, "dev_bits": dev_bits(pF, W, ctx, beta), **summary(S, top, Sref)}
    print(json.dumps(out), flush=True)
    save_res("E5-KC", out)

if E5STAGE == "gen":  # repetition admission check (protocol v2): sentences from START, T 0.7 top-k 20, same seeds per arm
    arms = {"fr": (pF, WF, None, None)}
    if os.path.exists("runs/e5/C-beta.npy"):
        arms["E5-C"] = (pF, WF, None, np.load("runs/e5/C-beta.npy"))
    if os.path.exists("runs/e5/K-W.npy"):
        arms["E5-K"] = (pF, np.load("runs/e5/K-W.npy"), np.load("runs/e5/K-ctx.npy"), None)
    if os.path.exists("runs/e5/KC-beta.npy"):
        arms["E5-KC"] = (pF, np.load("runs/e5/K-W.npy"), np.load("runs/e5/K-ctx.npy"), np.load("runs/e5/KC-beta.npy"))
    VOC = {v: k for k, v in WID.items()}
    END_ = V  # the readout's END class
    NS = int(os.environ.get("E5_NGEN", "300"))
    out = {}
    for arm, (p, W, ctx, beta) in arms.items():
        sents = []
        for i in range(NS):
            rng = np.random.default_rng([i, 7])
            ids = []
            for _ in range(40):
                z, _ = frame_logits(" ".join(VOC[t] for t in ids), p, W, ctx, beta)  # "" = the position after START
                z = z / 0.7
                top = np.argsort(z)[-20:]
                pr = np.exp(z[top] - z[top].max()); pr /= pr.sum()
                t = int(top[min(np.searchsorted(np.cumsum(pr), rng.random()), 19)])
                if t == END_:
                    break
                ids.append(t)
            sents.append(ids)
        rep = [np.mean([t in s[:i] for i, t in enumerate(s)]) if s else 0 for s in sents]
        tri = [1 - len({tuple(s[i:i + 3]) for i in range(len(s) - 2)}) / max(len(s) - 2, 1) if len(s) > 2 else 0 for s in sents]
        runs = [any(s[i] == s[i + 1] == s[i + 2] for i in range(len(s) - 2)) for s in sents]
        out[arm] = {"token_repeats_earlier": float(np.mean(rep)), "repeated_trigrams": float(np.mean(tri)), "runs3": float(np.mean(runs)),
                    "mean_len": float(np.mean([len(s) for s in sents])), "capped": float(np.mean([len(s) == 40 for s in sents])),
                    "examples": [" ".join(VOC[t] for t in s) for s in sents[:3]]}
        print(arm, {k: v for k, v in out[arm].items() if k != "examples"}, flush=True)
    save_res("gen", out)

if E5STAGE == "attn":  # did the contextual keys move attention onto X? weight on X at the frame's last position
    arms = {"fr": None}
    if os.path.exists("runs/e5/K-ctx.npy"):
        arms["E5-K"] = np.load("runs/e5/K-ctx.npy")
    out = {}
    for arm, ctx in arms.items():
        w = []
        for n in NAMES:
            for fr in FRAMES.values():
                ids = [WID[t] for t in fr.replace("X", n).split()] + [0]
                d_ = G["pairs"]([ids]); d_["pk"] = prevk([ids])
                al, _ = state_ctx(d_, cur_role([ids]), pF, ctx)
                m = (d_["pos"] == d_["n"] - 1) & (d_["k"] == WID[n])
                w.append(float(al[m].sum()))
        w = np.array(w)
        out[arm] = {"median": float(np.median(w)), "mean": float(w.mean()), "p75": float(np.percentile(w, 75)), "share_over_half": float(np.mean(w > 0.5))}
        print(arm, out[arm], flush=True)
    save_res("attn", out)

if E5STAGE == "export":  # fitted arrays for the engine port (qlm-f0), one npz per arm
    import subprocess
    sha = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", "v6/e5_fit.py"], text=True).strip()
    common = dict(cls=CLS, eq1_start=EQ[START], r=R, start=START, reference_sha=sha,
                  note="cls: class per vocabulary row; bos = eq1[START] raw (not fitted); fr M/bb/qb unchanged (p)")
    for arm, files in {"C": {"beta": "C-beta.npy"}, "K": {"ctx": "K-ctx.npy", "W": "K-W.npy"},
                       "KC": {"ctx": "K-ctx.npy", "W": "K-W.npy", "beta": "KC-beta.npy"}}.items():
        if not all(os.path.exists(f"runs/e5/{f}") for f in files.values()):
            continue
        a = {k: np.load(f"runs/e5/{f}") for k, f in files.items()}
        if "ctx" in a:
            Qc, C = unpack(a.pop("ctx"))
            a.update(Qc=Qc, C=C)
        a.setdefault("W", WF)
        np.savez(f"runs/e5/E5-{arm}.npz", p=pF, **a, **common)
        print("wrote", f"runs/e5/E5-{arm}.npz", sorted(a), flush=True)
