"""EXPLORATORY (overnight 2026-12-03): story memory refitted for the 100k H1@3+K4@3 readout, plus a learned within-
sentence repetition term, and generation with them (matched to v6/gen_bind.py).
Logits at a position: z = z_model + bc*log(1+n_w) [content] + bs*log(1+n_w) [stop] + bt*trigger_w - b_in*log(1+m_w),
n_w = count of w in the story's earlier sentences (the cache), trigger = mean PMI of the earlier content words,
m_w = count of w earlier in the CURRENT sentence (b_in fitted freely, sign included: the data decide whether in-sentence
recurrence is penalised); then the signed previous-sentence class-preserving reallocation (b2, 64 PPMI-SVD classes).
Fitted on dev 0-999 (82 stories) by L-BFGS, two fits: (bc, bs, bt, b2) with b_in = 0 ("signed, refit") and all five
("signed + in-sentence term"). Select read: bits overall and on eligible / pronoun-like tokens.
Generation arms (suffix @H1@3+K4@3): signed-refit, signed-inpen; same prompts, seeds, T = 1.
Usage: [GENMODEL_RO=30000] [REFIT_DEV_CHUNKS=256] [REFIT_NO_GEN=1] python3 v6/refit_h1k4.py (30k: outputs refit-h1k4-ro30k.json, arms @ro30k-H1@3+K4@3). Output: docs/tables/explore/refit-h1k4.json; docs/stories/gen-bind/<arm>@H1@3+K4@3.jsonl.
Prototype status: mechanism prototype, kept as the numpy reference; story memory with a learned in-sentence repetition
term on the H1+K4 readout -> qlm-block::story (StoryMemory, StorySession, score_story; checkpoint section story/1, FR's
in ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story by v6/derive_story_fr.py); parity: v6/story_fr_parity.py."""
import json, math, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
GM = os.path.join(HERE, "gen_model.py")
sys.argv = [GM, "H1@3+K4@3"]
G6 = {"__file__": GM, "__name__": "gen_model_defs"}
exec(compile(open(GM).read().split("\nchunks = [tuple(")[0], GM, "exec"), G6)
logits, G3 = G6["logits"], G6["G3"]
e, END, V1, is_stop, PMI, PMI2, CLS, np_pairs, vocab = (G3[k] for k in ("e", "END", "V1", "is_stop", "PMI", "PMI2", "CLS", "np_pairs", "vocab"))
PAD3, NS, CAP, NSAMP = G3["PAD3"], G3["NS"], G3["CAP"], G3["NSAMP"]
T0 = time.time()
RO_SFX = ("" if G6["NRO"] == 15000 else f"-ro{G6['NRO'] // 1000}k") + (f"-coop{G6['COOP']}" if G6["COOP"] else "") + ("-dev256" if os.environ.get("REFIT_DEV_CHUNKS") == "256" else "")  # (2026-12-03) GENMODEL_RO=30000: the 30k-readout fit
MODEL_TAG = ("H1@3+K4@3" if G6["NRO"] == 15000 else f"ro{G6['NRO'] // 1000}k-H1@3+K4@3") + (f"-coop{G6['COOP']}" if G6["COOP"] else "")  # (2026-12-03) GENMODEL_COOP


def chunks_of(split):
    if split == "sel":
        rows = [tuple(map(int, l.split("\t")[:3])) for l in open("data/ts/story001/select-chunks.tsv").read().splitlines()[1:]]
        return rows, e.sel, 1000
    rows = [tuple(map(int, l.split("\t"))) for l in open("data/ts/story001/prompts.tsv").read().splitlines() if not l.startswith("#")]
    if os.environ.get("REFIT_DEV_CHUNKS") == "256":  # (2026-12-03) the transformers' dev chunking (v6/tf_memory_h1k4.py):
        rows = dev_chunks_256(rows, e.fit, 0)  # story001's 256-token rule, so Q-LM and the transformers fit on identical chunks
    return rows, e.fit, 0


def dev_chunks_256(rows, sents, l0):
    """v6/story001.py's 256-token chunking of whole-story rows ([START] + words per sentence, plus the story-end token on
    a story's last sentence); chunks still over 256 tokens are dropped (none on dev 0-999)."""
    out = []
    for story, first, n in rows:
        cur, used = [], 0
        for k in range(n):
            need = len(sents[first + k - l0]) + (1 if k == n - 1 else 0)
            if cur and used + need > 256:
                out.append((story, cur[0], len(cur)))
                cur, used = [], 0
            cur.append(first + k)
            used += need
        if cur:
            out.append((story, cur[0], len(cur)))
    return [r for r in out if sum(len(sents[r[1] + k - l0]) for k in range(r[2])) <= 256]


def table(split):
    rows, sents, l0 = chunks_of(split)
    T = []
    for ci, (story, first, n) in enumerate(rows):
        S = [list(sents[first + k - l0]) for k in range(n) if 0 <= first + k - l0 < len(sents)]
        Z = logits(S, np_pairs(S))
        off = np.cumsum([0] + [len(s) for s in S])
        hist, hsent = {}, {}
        for k, s in enumerate(S):
            ws = np.fromiter(hist.keys(), int, len(hist)) if hist else np.zeros(0, int)
            lc = np.log1p(np.fromiter(hist.values(), float, len(hist))) if hist else np.zeros(0)
            trig = [w for w in hist if not is_stop[w]]
            gt = np.asarray(PMI[trig].mean(0)).ravel() if trig else np.zeros(V1)
            sl = [w for w in hist if is_stop[w] and w != END and hsent.get(w) == k - 1]
            gs = np.asarray(PMI2[sl].mean(0)).ravel() if sl else None
            m = {}
            for t in range(len(s)):
                mw = np.fromiter(m.keys(), int, len(m)) if m else np.zeros(0, int)
                ml = np.log1p(np.fromiter(m.values(), float, len(m))) if m else np.zeros(0)
                T.append((ci, s[t], Z[off[k] + t], ws, lc, gt, gs, mw, ml))
                if s[t] != END:
                    m[s[t]] = m.get(s[t], 0) + 1
            for w in s:
                if w != END:
                    hist[w] = hist.get(w, 0) + 1
                    hsent[w] = k
    return T


def bits(T, x):
    bc, bs, bt, b2, bin_ = x
    out = np.empty(len(T))
    for i, (_, y, z0, ws, lc, gt, gs, mw, ml) in enumerate(T):
        z = z0 + bt * gt
        if len(ws):
            z[ws] += np.where(is_stop[ws], bs, bc) * lc
        if len(mw):
            z[mw] -= bin_ * ml
        z = z - z.max()
        p = np.exp(z)
        p /= p.sum()
        py = p[y]
        if gs is not None and b2 != 0:
            c = CLS == CLS[y]
            q = p[c] * np.exp(b2 * gs[c])
            py = py * math.exp(b2 * gs[y]) * p[c].sum() / q.sum()
        out[i] = -math.log2(max(py, 1e-300))
    return out


TF, TS = table("fit"), table("sel")
print(f"tables {len(TF)} / {len(TS)} tokens, {time.time() - T0:.0f}s", flush=True)
x_tr = [G3["bc"], G3["bs"], G3["bt"], G3["b2"], 0.0]
f = lambda x: float(bits(TF, x).mean())  # noqa: E731
o4 = minimize(lambda x: f(list(x) + [0.0]), x_tr[:4], method="L-BFGS-B", bounds=[(-2, 5), (-2, 5), (-2, 10), (0, 10)], options={"maxiter": 25})
o5 = minimize(f, list(o4.x) + [0.0], method="L-BFGS-B", bounds=[(-2, 5), (-2, 5), (-2, 10), (0, 10), (-3, 5)], options={"maxiter": 25})
X = {"model alone": [0, 0, 0, 0, 0], "signed, H1@10 betas (transferred)": x_tr, "signed, refit": list(o4.x) + [0.0], "signed + in-sentence term, refit": list(o5.x)}
g = np.array([t[0] for t in TS])
res = {"note": __doc__.split("\n")[0], "arms": {}}
base = bits(TS, X["signed, H1@10 betas (transferred)"])
for a, x in X.items():
    b = bits(TS, x)
    d = b - base
    ug, inv = np.unique(g, return_inverse=True)
    S_, C_ = np.bincount(inv, d), np.bincount(inv)
    rng = np.random.default_rng(0)
    bs_ = [S_[k].sum() / C_[k].sum() for k in (rng.integers(0, len(ug), len(ug)) for _ in range(5000))]
    res["arms"][a] = {"params (bc, bs, bt, b2, b_in)": [float(v) for v in x], "dev_bits": f(x), "select_bits": float(b.mean()),
                      "vs transferred": [float(d.mean()), float(np.quantile(bs_, 0.025)), float(np.quantile(bs_, 0.975))]}
    print(f"{a}: {np.round(x, 3)} dev {f(x):.4f} select {b.mean():.4f} vs transferred {d.mean():+.4f}", flush=True)
json.dump(res, open(f"docs/tables/explore/refit-h1k4{RO_SFX}.json", "w"), indent=1)
if os.environ.get("REFIT_NO_GEN"):
    sys.exit(0)


# ---- generation
def step(ids, hist, gt, gs, x):
    bc, bs, bt, b2, bin_ = x
    seq = ids + [END]
    z = logits([seq, PAD3], np_pairs([seq, PAD3]))[len(ids)].astype(float)
    if hist:
        ws = np.fromiter(hist.keys(), int, len(hist))
        z[ws] += np.where(is_stop[ws], bs, bc) * np.log1p(np.fromiter(hist.values(), float, len(hist)))
    if gt is not None:
        z += bt * gt
    if ids and bin_ != 0:
        u_, c_ = np.unique(np.asarray(ids), return_counts=True)
        z[u_] -= bin_ * np.log1p(c_)
    p = np.exp(z - z.max())
    p /= p.sum()
    if gs is not None and b2 != 0:
        q = p * np.exp(b2 * gs)
        cm, qm = np.bincount(CLS, p, minlength=64), np.bincount(CLS, q, minlength=64)
        p = q * (cm / np.maximum(qm, 1e-300))[CLS]
        p /= p.sum()
    return p


chunks = [tuple(map(int, l.split("\t")[:4])) for l in open("data/ts/story001/select-chunks.tsv").read().splitlines()[1:]]
chunks = [c[:3] for c in chunks if c[3] == 0]
W_ = lambda s: [w for w in s if w != END]  # noqa: E731
items = [(sid, [W_(e.sel[first - 1000]), W_(e.sel[first - 999])]) for sid, first, n in chunks if n >= 2 and first - 999 < len(e.sel)]
for arm, x in (("signed-refit", X["signed, refit"]), ("signed-inpen", X["signed + in-sentence term, refit"])):
    path = f"docs/stories/gen-bind/{arm}@{MODEL_TAG}.jsonl"
    with open(path + ".tmp", "w") as fh:
        for i, (sid, prompt) in enumerate(items):
            for smp in range(NSAMP):
                seeds = [700000 + sid * 100 + smp * 10 + j for j in range(NS)]
                sents = [list(s) for s in prompt]
                hist, hsent = {}, {}
                for k, s in enumerate(sents):
                    for w in s:
                        hist[w] = hist.get(w, 0) + 1
                        hsent[w] = k
                for j in range(NS):
                    k = len(sents)
                    trig = [w for w in hist if not is_stop[w]]
                    gt = np.asarray(PMI[trig].mean(0)).ravel() if trig else None
                    sl = [w for w in hist if is_stop[w] and w != END and hsent.get(w) == k - 1]
                    gs = np.asarray(PMI2[sl].mean(0)).ravel() if sl else None
                    u = np.random.default_rng(seeds[j]).random(CAP + 1)
                    ids = []
                    while len(ids) < CAP:
                        p = step(ids, hist, gt, gs, x)
                        nxt = int(min(np.searchsorted(np.cumsum(p), u[len(ids)] * p.sum()), len(p) - 1))
                        if nxt == END:
                            break
                        ids.append(nxt)
                    sents.append(ids)
                    for w in ids:
                        hist[w] = hist.get(w, 0) + 1
                        hsent[w] = k
                fh.write(json.dumps({"story": sid, "sample": smp, "seeds": seeds, "prompt": [[vocab[w] for w in s] for s in prompt],
                                     "gen": [[vocab[w] for w in s] for s in sents[2:]], "mean_gate": None}) + "\n")
            if i % 30 == 0:
                print(f"{arm} {i}/{len(items)} {time.time() - T0:.0f}s", flush=True)
    os.replace(path + ".tmp", path)
print("done", flush=True)
