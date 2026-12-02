"""EXPLORATORY / OUT-OF-DISTRIBUTION (night session 2026-12-02): HMM state carry-over across sentence boundaries
for the 10k H1@10 model. NOT a STORY-CONTEXT-001 result. No parameter is fitted: the HMM (data-ts/hmm-10000-50.npz,
Baum-Welch on sentences), the 10k penalised BC attention (runs/explore/t10-BC-p.npy) and the H1@10 readout
(runs/explore/ctx10k-H1@10-W.npy) are used exactly as saved; features and normalisation as v6/ctx10k.py (block H1:
the current word's causal occurrence role, the forward posterior after it, projected by ROLE-001's fixed P,
centred and scaled with constants from the 10k readout split).

Mechanism of the carry-over (the only change): the HMM forward recursion
    pred_t = a_t E,   post_t = a_t * E[:, y_t] / Z,   a_{t+1} = post_t A,
is normally restarted from pi at every sentence (role at t = post_{t-1}; the zero vector at t = 0). Variants, over
each story chunk of the protocol's select set (data-ts/story001/select-chunks.tsv):
  reset       restart from pi at every sentence (the training condition; reproduces the saved H1@10 scores)
  carry-END   one recursion over the chunk's tokens, END included: after a sentence's END the next sentence starts
              from post_END A (the HMM's own transition out of its end state)
  carry-skip  one recursion over the chunk's words only: END is predicted but not absorbed, so the next sentence's
              first word is read from post_lastword A
In all variants the role input at a sentence's first position stays the zero vector (as in training); the attention
read is the sentence-level read (S) unless stated ("+ST read": the protocol's cross-sentence read, native path).
Also reported: the HMM alone as a predictor (per-token bits of pred_t) under the three recursions.
Bootstrap: paired over the 121 select stories, 95%, 10,000 resamples (seed 0).
    RAYON_NUM_THREADS=4 OMP_NUM_THREADS=2 nice -n 10 python3 v6/storyctx_hmm.py
Output: docs/tables/explore/storyctx-hmm.json.
Prototype status: mechanism prototype; HMM forward-state carry-over across sentence boundaries -> not ported
(qlm-block::role restarts the filter at each sentence); parity: none."""
import collections, json, math, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "storyctx-hmm", "--d", "32", "--rep", "10000", "--att", "1000", "--ro", "10000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v5"))
import hmm as hmmmod  # noqa: E402
import native  # noqa: E402

MAN = native.install(G, splits=("ro", "sel"))
qlm, e, DATA, EMB, EQ, START, D, V = (G[k] for k in ("qlm", "e", "DATA", "EMB", "EQ", "START", "D", "V"))
states = G["states"]
END = V
core = __import__("qexp").core
WID = core.wid
T0 = time.time()
log = lambda m: e.log(f"[storyctx-hmm {time.strftime('%H:%M:%SZ', time.gmtime())}] {m}")
OUTJ = "docs/tables/explore/storyctx-hmm.json"

H = hmmmod.HMM.load("data-ts/hmm-10000-50.npz", WID)
K = H.E.shape[0]
L = np.log(np.maximum(H.A @ H.E, 1e-300))
L -= L.mean(0, keepdims=True)
U_, S_, _ = np.linalg.svd(L, full_matrices=False)
P = U_[:, :32] * S_[:32]
p = np.load("runs/explore/t10-BC-p.npy")
W = np.load("runs/explore/ctx10k-H1@10-W.npy")


def cur_roles(seqs):
    out = []
    for s in seqs:
        post = np.asarray(H.forward(s)[0])
        out.extend([post[t - 1] if t > 0 else np.zeros(K) for t in range(len(s))])
    return np.asarray(out)


XB_ro = states(DATA["ro"], p)
base_rms = float(np.sqrt((XB_ro ** 2).mean(0)).mean())
Zro = cur_roles(e.train[:10000]) @ P
mu = Zro.mean(0)
scl = base_rms / float(np.sqrt(((Zro - mu) ** 2).mean(0)).mean())
del XB_ro, Zro

# ------------------------------------------------ select chunks and metadata (as v6/storyctx_pred.py)
dev = [l.rstrip("\n").split("\t")[-1].split() for l in open("data-ts/dev.txt") if l.strip()]
LEX = json.load(open("data-ts/story001/lexicons.json"))
NAMES = set(LEX["names"])
PRON = set(LEX["pronouns"]["female"] + LEX["pronouns"]["male"])
chunks = [list(map(int, l.split("\t"))) for l in open("data-ts/story001/select-chunks.tsv").read().splitlines()[1:]]
C, meta = [], collections.defaultdict(list)
for ci, (story, first, n, k0, _, _) in enumerate(chunks):
    sents, seen, last = [], collections.Counter(), {}
    for k in range(n):
        s = dev[first + k]
        sents.append([WID[w] for w in s] + [END])
        for t, w in enumerate(s + ["END"]):
            cls = 0 if w == "END" else 1 if w in s[:t] else 2 if seen[w] else 3
            meta["story"].append(story), meta["sent_index"].append(k0 + k + 1), meta["pos"].append(t), meta["cls"].append(cls)
            meta["name"].append(w in NAMES), meta["the"].append(w == "the"), meta["k"].append((k0 + k + 1) - last[w] if (w in NAMES and w in last) else -1)
            meta["pron"].append(w in PRON), meta["chunk_first_sentence"].append(k == 0), meta["line"].append(first + k)
            last[w] = k0 + k + 1
        seen.update(s)
    C.append(sents)
meta = {k: np.array(v) for k, v in meta.items()}
ref = np.load("data-ts/story001/select-tokens.npz")
for k in ("story", "sent_index", "pos", "cls", "line"):
    assert np.array_equal(meta[k], ref[k]), k
y = np.concatenate([np.concatenate(ch) for ch in C])
sel_off = np.r_[0, np.cumsum([len(s) for s in e.sel])]
sel_index = sel_off[meta["line"] - 1000] + meta["pos"]


def recursion(mode):
    """roles (n x K, role input per position) and HMM-alone bits, over all select chunks."""
    roles, hb = [], []
    for sents in C:
        a = H.pi
        for s in sents:
            if mode == "reset":
                a = H.pi
            for t, w in enumerate(s):
                roles.append(post if t > 0 else np.zeros(K))  # noqa: F821  (post of the previous token, set below)
                pred = a @ H.E
                hb.append(-math.log2(pred[w]))
                if mode == "carry-skip" and w == END:
                    continue  # predicted, not absorbed
                post = a * H.E[:, w]
                post = post / post.sum()
                a = post @ H.A
    return np.asarray(roles), np.asarray(hb)


def logits_bits(X):
    out = np.empty(len(y))
    for lo in range(0, len(y), 4000):
        z = X[lo:lo + 4000] @ W
        mx = z.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(z - mx).sum(1))
        out[lo:lo + 4000] = (lse - z[np.arange(len(z)), y[lo:lo + 4000]]) / math.log(2)
    return out


# reads: sentence-level (S) and the protocol's cross-sentence (ST), native
tok_all = y.astype(np.int64)
lens_s = [len(s) for ch in C for s in ch]
off_s = np.r_[0, np.cumsum(lens_s)].astype(np.int64)
off_c = np.r_[0, np.cumsum([sum(len(s) for s in ch) for ch in C])].astype(np.int64)
XS = np.asarray(qlm.AttentionStep(EMB, EQ, tok_all, off_s, np.asarray(qlm.attn_queries(tok_all, off_s, START)), [1, 3, 7]).states(p))
XT = np.asarray(qlm.AttentionStep(EMB, EQ, tok_all, off_c, np.asarray(qlm.attn_queries(tok_all, off_c, START, END)), [1, 3, 7]).states(p))
feat = lambda XB, R: np.hstack([XB, (R @ P - mu) * scl, np.ones((len(R), 1))])

TOK, HB = {}, {}
for mode in ("reset", "carry-END", "carry-skip"):
    R, hb = recursion(mode)
    HB[mode] = hb
    TOK[mode] = logits_bits(feat(XS, R))
    if mode != "reset":
        TOK[mode + " + ST read"] = logits_bits(feat(XT, R))
    if mode == "reset":
        TOK["reset + ST read"] = logits_bits(feat(XT, R))
        gap = float(np.abs(np.load("runs/explore/ctx10k-H1@10.tok.npy")[sel_index] - TOK["reset"]).max())
        log(f"reset reproduces the saved H1@10 per-token scores: max gap {gap:.1e}")
        assert gap < 1e-8
        # the HMM-alone reset recursion equals hmm.forward's probabilities sentence by sentence
        ref_hb = -np.log2(np.concatenate([np.asarray(H.forward(s)[1]) for ch in C for s in ch]))
        assert np.abs(ref_hb - hb).max() < 1e-9
for k in TOK:
    assert np.abs(TOK[k] - TOK["reset"])[meta["chunk_first_sentence"]].max() < 1e-9 or "ST" in k

st = np.unique(meta["story"])
sidx = np.searchsorted(st, meta["story"])
BOOT = np.random.default_rng(0).integers(0, len(st), size=(10000, len(st)))


def contrast(a, b, mask):
    if not mask.any():
        return {"tokens": 0}
    d = np.bincount(sidx[mask], (a - b)[mask], minlength=len(st))
    n = np.bincount(sidx[mask], minlength=len(st)).astype(float)
    num, den = d[BOOT].sum(1), n[BOOT].sum(1)
    ok = den > 0
    bs = num[ok] / den[ok]
    pt = float(d.sum() / n.sum())
    lo, hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
    return {"tokens": int(mask.sum()), "A": float(a[mask].mean()), "B": float(b[mask].mean()), "diff": pt, "ci95": [lo, hi],
            "counts": bool((lo > 0 or hi < 0) and abs(pt) >= 0.05), "descriptive_only": bool(mask.sum() < 100)}


si, cls, nt = meta["sent_index"], meta["cls"], ~meta["the"]
g = {"all": si > 0, "index 1": si == 1, "index >= 2": si >= 2, "index 2": si == 2, "index 3-5": (si >= 3) & (si <= 5), "index 6+": si >= 6,
     "index >= 2, position 1 (first role after the boundary)": (si >= 2) & (meta["pos"] == 1) & ~meta["chunk_first_sentence"],
     "index >= 2, positions >= 2": (si >= 2) & (meta["pos"] >= 2) & ~meta["chunk_first_sentence"],
     "(a) same sentence": cls == 1, "(b) earlier sentence only": cls == 2, "(c) new": cls == 3, "END": cls == 0,
     "names, earlier sentence only, class b (without 'the')": meta["name"] & nt & (cls == 2),
     "names, first mention (without 'the')": meta["name"] & nt & (cls == 3), "pronouns, index >= 2": meta["pron"] & (si >= 2)}
res = {"label": "EXPLORATORY / OUT-OF-DISTRIBUTION: sentence-trained H1@10 with the HMM forward state carried across sentences; NOT STORY-CONTEXT-001",
       "doc": __doc__, "manifest": MAN, "hmm_end_state_row": {"argmax": int(H.A[K - 1].argmax()), "max": float(H.A[K - 1].max()),
                                                             "entropy_bits": float(-(H.A[K - 1] * np.log2(np.maximum(H.A[K - 1], 1e-300))).sum()),
                                                             "pi_entropy_bits": float(-(H.pi * np.log2(np.maximum(H.pi, 1e-300))).sum()),
                                                             "tv_distance_to_pi": float(0.5 * np.abs(H.A[K - 1] - H.pi).sum())},
       "bits": {k: float(v.mean()) for k, v in TOK.items()}, "hmm_alone_bits": {k: float(v.mean()) for k, v in HB.items()}, "contrasts": {}}
for k in TOK:
    if k != "reset":
        res["contrasts"][f"H1@10: {k} - reset"] = {gk: contrast(TOK[k], TOK["reset"], gm) for gk, gm in g.items()}
res["contrasts"]["H1@10: carry-skip + ST read - reset + ST read"] = {gk: contrast(TOK["carry-skip + ST read"], TOK["reset + ST read"], gm) for gk, gm in g.items()}
res["contrasts"]["H1@10: carry-END + ST read - reset + ST read"] = {gk: contrast(TOK["carry-END + ST read"], TOK["reset + ST read"], gm) for gk, gm in g.items()}
for k in ("carry-END", "carry-skip"):
    res["contrasts"][f"HMM alone: {k} - reset"] = {gk: contrast(HB[k], HB["reset"], gm) for gk, gm in g.items()}
res["seconds"] = time.time() - T0
json.dump(res, open(OUTJ, "w"), indent=1)
log(f"bits {res['bits']}; HMM alone {res['hmm_alone_bits']}; end-state row {res['hmm_end_state_row']}")
for k, v in res["contrasts"].items():
    log(f"{k}: " + "; ".join(f"{gk} {v[gk]['diff']:+.3f} [{v[gk]['ci95'][0]:+.3f},{v[gk]['ci95'][1]:+.3f}]" for gk in
                             ("index >= 2", "index 2", "index 6+", "index >= 2, position 1 (first role after the boundary)", "(b) earlier sentence only",
                              "names, earlier sentence only, class b (without 'the')", "pronouns, index >= 2") if v[gk].get("tokens")))
log(f"done in {res['seconds']:.0f}s")
