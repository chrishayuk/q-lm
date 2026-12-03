"""EXPLORATORY (overnight 2026-12-03, BIND-MIX screening): (1) the copy pointer and the signed previous-sentence
memory fitted JOINTLY on dev, against their independent fits; (2) a statistically learned copy-versus-generate
selection, an explicit normalised two-component mixture
    p(w | s) = (1 - pi(s)) p_base(w | s) + pi(s) q(w | s),
where q is a story-level copy distribution and pi(s) is estimated by EM with smoothed conditional counts over a
discrete context cell. No neural gate and no lexicon; every fitted quantity uses dev 0-999 (the 82 STORY-CONTEXT-001
dev stories); select stories are read.
Model: 100k H1@10, frozen (v6/bind_night.py's numpy features; the same model as v6/gen_bind.py).
Part 1 (joint). On top of the saturating cache + content trigger (betas fixed at their dev fit):
  signed term:  class-preserving reallocation by b2 * signed PMI(previous sentence's stopwords -> w) (64 PPMI-SVD classes)
  pointer:      p = (1 - beta g) p_mem + beta g c, g = 1 - prod(1 - rho), c from rho(current word, earlier word) over the
                sentence's attention reads (v6/bind_night.py part D statistics)
  arms: cache; + signed (b2 from its own fit); + pointer (beta from part D, fitted on the model WITHOUT the cache: what
  v6/gen_bind.py used); + pointer (beta refitted on the cache); both (independent fits); both (b2, beta fitted jointly).
Part 2 (selection), on the model alone (no cache), components:
  p_base  the model's distribution
  q       story-level copy distribution: q(w) proportional to sum over earlier story positions j (earlier sentences and the
          current sentence before the current word) of rho(current word, w_j) 1[w_j = w]
  cell    (HMM role of the current word: argmax forward posterior, 50 states + START) x (entropy tercile of p_base) x
          (tercile of the strongest copy evidence max_j rho) x (distance of q's top word: this sentence / previous / earlier)
          x (copy streak: the current word itself occurred earlier in the story) x (competition: q's second word has
          at least half the top word's mass). Terciles from dev.
  pi      EM on dev: responsibilities r = pi q(y) / p(y); pi_cell = (sum r + a pi_parent) / (n + a), a = 20, parents by
          dropping the role (then all features: the constant). 100 EM iterations.
  arms: base; existing pointer on base (part D's beta); constant mixture (pi fitted on dev); context mixture;
        ORACLE selection (pi = 1 where q(y) > p_base(y), else 0; diagnostic only).
Part 3 (added overnight): selection between mechanisms, p = sum_m pi_m(cell) p_m over m in {base, cache (+ trigger),
q}, the same cells and EM with backoff; arms cache alone, constant 3-way mixture, context 3-way mixture, ORACLE.
Readings on select (bits; paired story bootstrap): overall, retrieval-eligible tokens (the word occurred earlier in the
story), non-eligible (novel-word prediction), and exact identity recall (top-1 of the final distribution is the target,
eligible tokens).
Usage: python3 v6/bind_mix.py. Output: docs/tables/explore/bind-mix.json; arms_for_generation in
docs/tables/explore/bind-mix-joint.json.
Prototype status: mechanism prototype; joint memory/copy fit and an EM-estimated copy-versus-generate mixture ->
not ported; parity: none."""
import json, math, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
GB = os.path.join(HERE, "gen_bind.py")
G3 = {"__file__": GB, "__name__": "gen_bind_defs"}
src = open(GB).read()
exec(compile(src.split("\nchunks = [tuple(")[0], GB, "exec"), G3)
g_ = lambda k: G3[k]  # noqa: E731
M, PMI, PMI2, CLS, rho_of, np_pairs = (g_(k) for k in ("M", "PMI", "PMI2", "CLS", "rho_of", "np_pairs"))
bc, bs, bt, b2_ind, bD = (g_(k) for k in ("bc", "bs", "bt", "b2", "bptr"))
e, END, V1, is_stop = (g_(k) for k in ("e", "END", "V1", "is_stop"))
import hmm as hmmmod, qexp  # noqa: E402

HM = hmmmod.HMM.load("data/ts/hmm-100000-50.npz", qexp.core.wid)
KH = HM.E.shape[0]
CLSIDX = [np.flatnonzero(CLS == c) for c in range(64)]
T0 = time.time()


def chunks_of(split):
    if split == "sel":
        rows = [tuple(map(int, l.split("\t")[:3])) for l in open("data/ts/story001/select-chunks.tsv").read().splitlines()[1:]]
        return rows, e.sel, 1000
    rows = [tuple(map(int, l.split("\t"))) for l in open("data/ts/story001/prompts.tsv").read().splitlines() if not l.startswith("#")]
    return rows, e.fit, 0


def table(split):
    rows, sents, l0 = chunks_of(split)
    R = []
    for ci, (story, first, n) in enumerate(rows):
        lines = [first + k - l0 for k in range(n) if 0 <= first + k - l0 < len(sents)]
        S = [list(sents[li]) for li in lines]
        Z = M["seqs"](S, np_pairs(S))
        off = np.cumsum([0] + [len(s) for s in S])
        hist, hsent, story_toks = {}, {}, []  # story_toks: (word, sentence index) of earlier sentences
        for k, s in enumerate(S):
            trig = [w for w in hist if not is_stop[w]]
            gtrig = np.asarray(PMI[trig].mean(0)).ravel() if trig else np.zeros(V1)
            sl = [w for w in hist if is_stop[w] and w != END and hsent.get(w) == k - 1]
            gstop = np.asarray(PMI2[sl].mean(0)).ravel() if sl else None
            post = np.asarray(HM.forward(s)[0])
            bump = np.zeros(V1)
            if hist:
                ws = np.fromiter(hist.keys(), int, len(hist))
                bump[ws] = np.where(is_stop[ws], bs, bc) * np.log1p(np.fromiter(hist.values(), float, len(hist)))
            bump += bt * gtrig
            for t in range(len(s)):
                y = s[t]
                z = Z[off[k] + t]
                zb = z - z.max()
                pb = np.exp(zb)
                pb /= pb.sum()
                zc = z + bump
                zc -= zc.max()
                pc = np.exp(zc)
                pc /= pc.sum()
                cy = CLSIDX[CLS[y]]
                h = (gstop[cy] if gstop is not None else np.zeros(len(cy)))
                hy = float(gstop[y]) if gstop is not None else 0.0
                cur = s[t - 1] if t > 0 else -1
                # sentence pointer (reads j < t - 1)
                kk = np.asarray(s[:max(t - 1, 0)], dtype=np.int64)
                if len(kk):
                    rho = rho_of(cur, kk)
                    g = 1.0 - float(np.prod(1.0 - np.minimum(rho, 0.999)))
                    cyp = float(rho[kk == y].sum() / rho.sum())
                else:
                    g, cyp = 0.0, 0.0
                # story copy distribution over earlier story positions (excluding the current word itself)
                cand = [(w, k_) for w, k_ in story_toks] + [(w, k) for w in s[:max(t - 1, 0)]]
                if cand:
                    cw = np.array([w for w, _ in cand], dtype=np.int64)
                    csn = np.array([k_ for _, k_ in cand])
                    rr = rho_of(cur, cw)
                    sup, inv = np.unique(cw, return_inverse=True)
                    qv = np.bincount(inv, rr) / rr.sum()
                    last_s = np.full(len(sup), -1)
                    np.maximum.at(last_s, inv, csn)
                    top = int(np.argmax(qv))
                    qs = np.sort(qv)[::-1]
                    dist = min(k - int(last_s[top]), 2)
                    feat = (int(np.argmax(post[t - 1])) if t > 0 else KH, float(-(pb * np.log2(np.maximum(pb, 1e-300))).sum()), float(rr.max()),
                            dist, int(cur in set(cw.tolist())) if cur >= 0 else 0, int(len(qs) > 1 and qs[1] >= 0.5 * qs[0]))
                    qy = float(qv[np.searchsorted(sup, y)]) if y in set(sup.tolist()) else 0.0
                    pbs = pb[sup]
                else:
                    sup, qv, qy, pbs = np.zeros(0, int), np.zeros(0), 0.0, np.zeros(0)
                    feat = (int(np.argmax(post[t - 1])) if t > 0 else KH, float(-(pb * np.log2(np.maximum(pb, 1e-300))).sum()), 0.0, 2, 0, 0)
                elig = y in hist or y in set(s[:t])
                R.append(dict(ci=ci, y=y, pb=float(pb[y]), pbmax=float(pb.max()), pbarg=int(pb.argmax()), pc=float(pc[y]), hy=hy,
                              pccls=pc[cy], hcls=h, g=g, cyp=cyp, qy=qy, sup=sup, qv=qv, pbs=pbs, feat=feat, elig=elig))
            for w in s:
                if w != END:
                    hist[w] = hist.get(w, 0) + 1
                    hsent[w] = k
            story_toks += [(w, k) for w in s if w != END]
    return R


TB = {k: table(k) for k in ("fit", "sel")}
print(f"tables: fit {len(TB['fit'])}, sel {len(TB['sel'])} tokens; {time.time() - T0:.0f}s", flush=True)


def mem_p(R, b2):
    out = np.empty(len(R))
    for i, r in enumerate(R):
        if b2 == 0 or not r["hcls"].any():
            out[i] = r["pc"]
            continue
        mc = r["pccls"].sum()
        out[i] = r["pc"] * math.exp(b2 * r["hy"]) * mc / float((r["pccls"] * np.exp(b2 * r["hcls"])).sum())
    return out


def arr(R, k):
    return np.array([r[k] for r in R], float)


def bits_joint(R, b2, beta):
    pm = mem_p(R, b2)
    g, c = arr(R, "g"), arr(R, "cyp")
    return -np.log2(np.maximum((1 - beta * g) * pm + beta * g * c, 1e-300))


def boot(d, groups, n=10000, seed=0):
    d = np.asarray(d, float)
    ug, inv = np.unique(groups, return_inverse=True)
    s, c = np.bincount(inv, d), np.bincount(inv)
    rng = np.random.default_rng(seed)
    b = []
    for _ in range(n):
        k = rng.integers(0, len(ug), len(ug))
        b.append(s[k].sum() / c[k].sum())
    return [float(d.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


res = {"note": __doc__.split("\n")[0], "engine": G3["G2"]["MAN"].get("engine_module"), "part1": {}, "part2": {}}
F, Sl = TB["fit"], TB["sel"]
gsel = arr(Sl, "ci")
el_s = np.array([r["elig"] for r in Sl])
# ---- part 1
fb = lambda R, b2, be: float(bits_joint(R, b2, be).mean())  # noqa: E731
o_ptr = minimize(lambda x: fb(F, 0.0, x[0]), [0.2], method="L-BFGS-B", bounds=[(0, 1)])
o_joint = minimize(lambda x: fb(F, x[0], x[1]), [b2_ind, 0.2], method="L-BFGS-B", bounds=[(0, 10), (0, 1)])
A1 = {"cache": (0.0, 0.0), "cache + signed (independent)": (b2_ind, 0.0), "cache + pointer (part D beta)": (0.0, bD),
      "cache + pointer (beta refit on cache)": (0.0, float(o_ptr.x[0])), "both (independent fits)": (b2_ind, bD),
      "both (joint fit)": (float(o_joint.x[0]), float(o_joint.x[1]))}
tok1 = {a: bits_joint(Sl, *v) for a, v in A1.items()}
for a, (x2, xb) in A1.items():
    d = tok1[a] - tok1["cache"]
    res["part1"][a] = {"b2": x2, "beta": xb, "dev_bits": fb(F, x2, xb), "select_bits": float(tok1[a].mean()),
                       "vs cache": {"overall": boot(d, gsel), "eligible": boot(d[el_s], gsel[el_s]), "non-eligible": boot(d[~el_s], gsel[~el_s])}}
    print(f"[1] {a}: b2 {x2:.3f} beta {xb:.3f}; dev {res['part1'][a]['dev_bits']:.4f}; select {tok1[a].mean():.4f}; vs cache {d.mean():+.4f}", flush=True)
json.dump({"note": "joint dev fit (v6/bind_mix.py part 1); flags = (cache, signed, pointer)",
           "arms_for_generation": {"both-joint": {"flags": [1, 1, 1], "betas": {"b2": A1["both (joint fit)"][0], "bptr": A1["both (joint fit)"][1]}},
                                   "ptr-refit": {"flags": [1, 0, 1], "betas": {"bptr": A1["cache + pointer (beta refit on cache)"][1]}}}},
          open("docs/tables/explore/bind-mix-joint.json", "w"), indent=1)

# ---- part 2
def cells(R, cut_e, cut_v):
    out = []
    for r in R:
        role, ent, ev, dist, streak, comp = r["feat"]
        rest = (int(np.searchsorted(cut_e, ent)), int(np.searchsorted(cut_v, ev)), dist, streak, comp)
        out.append(((role,) + rest, rest))
    return out


ent_f = np.array([r["feat"][1] for r in F])
ev_f = np.array([r["feat"][2] for r in F])
cut_e, cut_v = np.quantile(ent_f, [1 / 3, 2 / 3]), np.quantile(ev_f[ev_f > 0], [1 / 3, 2 / 3])
pbF, qF = arr(F, "pb"), arr(F, "qy")
cF = cells(F, cut_e, cut_v)
A_SM = 20.0
pi0 = 0.1
for _ in range(100):
    r_ = pi0 * qF / np.maximum((1 - pi0) * pbF + pi0 * qF, 1e-300)
    pi0 = float(r_.mean())
pi_rest, pi_full = {}, {}
for _ in range(100):
    pr = np.array([pi_full.get(c[0], pi_rest.get(c[1], pi0)) for c in cF])
    r_ = pr * qF / np.maximum((1 - pr) * pbF + pr * qF, 1e-300)
    sr, nr, sf, nf = {}, {}, {}, {}
    for (cf, cr), x in zip(cF, r_):
        sr[cr] = sr.get(cr, 0.0) + x; nr[cr] = nr.get(cr, 0) + 1
        sf[cf] = sf.get(cf, 0.0) + x; nf[cf] = nf.get(cf, 0) + 1
    pi_rest = {c: (sr[c] + A_SM * pi0) / (nr[c] + A_SM) for c in sr}
    pi_full = {c: (sf[c] + A_SM * pi_rest[c[1:]]) / (nf[c] + A_SM) for c in sf}
o_c = minimize(lambda x: float(-np.log2((1 - x[0]) * pbF + x[0] * qF).mean()), [0.1], method="L-BFGS-B", bounds=[(0, 0.99)])
pic = float(o_c.x[0])
cS = cells(Sl, cut_e, cut_v)
piS = np.array([pi_full.get(c[0], pi_rest.get(c[1], pi0)) for c in cS])
pbS, qS = arr(Sl, "pb"), arr(Sl, "qy")
gS, cpS = arr(Sl, "g"), arr(Sl, "cyp")


def top1(R, pis):
    """exact identity recall: is the target the top-1 word of the final mixture? (eligible tokens)"""
    hit = []
    for r, pi in zip(R, pis):
        if not r["elig"]:
            continue
        best_out, arg_out = (1 - pi) * r["pbmax"], r["pbarg"]
        if len(r["sup"]):
            mix = (1 - pi) * r["pbs"] + pi * r["qv"]
            j = int(np.argmax(mix))
            best, arg = (mix[j], int(r["sup"][j])) if mix[j] >= best_out else (best_out, arg_out)
            if arg_out in set(r["sup"].tolist()) and arg != arg_out:
                pass
        else:
            best, arg = best_out, arg_out
        hit.append(arg == r["y"])
    return float(np.mean(hit))


A2 = {"base": np.zeros(len(Sl)), "constant mixture": np.full(len(Sl), pic), "context mixture (EM)": piS,
      "ORACLE selection": (qS > pbS).astype(float)}
tok2 = {a: -np.log2(np.maximum((1 - p) * pbS + p * qS, 1e-300)) for a, p in A2.items()}
tok2["existing pointer (part D)"] = -np.log2(np.maximum((1 - bD * gS) * pbS + bD * gS * cpS, 1e-300))
for a, tk in tok2.items():
    d = tk - tok2["base"]
    rec = {"select_bits": float(tk.mean()), "vs base": {"overall": boot(d, gsel), "eligible": boot(d[el_s], gsel[el_s]), "non-eligible (novel words)": boot(d[~el_s], gsel[~el_s])}}
    if a in A2:
        rec["exact identity recall (top-1, eligible)"] = top1(Sl, A2[a])
        rec["mean pi eligible / non-eligible"] = [float(A2[a][el_s].mean()), float(A2[a][~el_s].mean())]
    res["part2"][a] = rec
    print(f"[2] {a}: select {tk.mean():.4f}; vs base {d.mean():+.4f}; eligible {d[el_s].mean():+.3f}; novel {d[~el_s].mean():+.4f}; "
          f"recall {rec.get('exact identity recall (top-1, eligible)')}", flush=True)
res["part2_settings"] = {"pi_constant": pic, "pi0_em": pi0, "cells_full": len(pi_full), "cells_rest": len(pi_rest), "smoothing_a": A_SM,
                         "entropy_terciles": cut_e.tolist(), "evidence_terciles": cut_v.tolist(), "eligible_share_select": float(el_s.mean()),
                         "pi_rest_examples": {str(k): v for k, v in sorted(pi_rest.items(), key=lambda kv: -kv[1])[:12]}}
# ---- part 3 (added overnight): selection BETWEEN mechanisms, p = sum_m pi_m(cell) p_m, m in {base, cache, copy}
pcF, pcS = arr(F, "pc"), arr(Sl, "pc")
CF, CS = np.stack([pbF, pcF, qF], 1), np.stack([pbS, pcS, qS], 1)


def em3(Cm, cl, iters=100):
    p0 = np.full(3, 1 / 3)
    for _ in range(iters):
        r = p0 * Cm / np.maximum((p0 * Cm).sum(1, keepdims=True), 1e-300)
        p0 = r.mean(0)
    pr_, pf_ = {}, {}
    for _ in range(iters):
        P = np.array([pf_.get(c[0], pr_.get(c[1], p0)) for c in cl])
        r = P * Cm / np.maximum((P * Cm).sum(1, keepdims=True), 1e-300)
        sr, nr, sf, nf = {}, {}, {}, {}
        for (cf, cr), x in zip(cl, r):
            sr[cr] = sr.get(cr, 0.0) + x; nr[cr] = nr.get(cr, 0) + 1
            sf[cf] = sf.get(cf, 0.0) + x; nf[cf] = nf.get(cf, 0) + 1
        pr_ = {c: (sr[c] + A_SM * p0) / (nr[c] + A_SM) for c in sr}
        pf_ = {c: (sf[c] + A_SM * pr_[c[1:]]) / (nf[c] + A_SM) for c in sf}
    return p0, pr_, pf_


p03, pr3, pf3 = em3(CF, cF)
P3 = np.array([pf3.get(c[0], pr3.get(c[1], p03)) for c in cS])
A3 = {"cache alone": np.tile([0, 1, 0], (len(Sl), 1)).astype(float), "constant 3-way mixture": np.tile(p03, (len(Sl), 1)),
      "context 3-way mixture (EM)": P3, "ORACLE selection (best component per token)": np.eye(3)[np.argmax(CS, 1)]}
tok3 = {a: -np.log2(np.maximum((W_ * CS).sum(1), 1e-300)) for a, W_ in A3.items()}
res["part3"] = {}
for a, tk in tok3.items():
    d = tk - tok3["cache alone"]
    res["part3"][a] = {"select_bits": float(tk.mean()), "mean weights (base, cache, copy)": A3[a].mean(0).tolist(),
                       "vs cache alone": {"overall": boot(d, gsel), "eligible": boot(d[el_s], gsel[el_s]), "non-eligible": boot(d[~el_s], gsel[~el_s])}}
    print(f"[3] {a}: select {tk.mean():.4f}; vs cache {d.mean():+.4f}; eligible {d[el_s].mean():+.3f}; novel {d[~el_s].mean():+.4f}; weights {np.round(A3[a].mean(0), 3)}", flush=True)
res["part3_settings"] = {"pi_constant": p03.tolist(), "cells_full": len(pf3)}
import pickle  # noqa: E402

pickle.dump({"cut_e": cut_e, "cut_v": cut_v, "p03": p03, "pr3": pr3, "pf3": pf3, "a": A_SM}, open("runs/explore/bind-mix-sel3.pkl", "wb"))
json.dump(res, open("docs/tables/explore/bind-mix.json", "w"), indent=1)
print(f"done {time.time() - T0:.0f}s", flush=True)
