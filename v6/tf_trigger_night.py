"""READING ONLY / COMPARATOR (overnight 2026-12-02): the story cache AND trigger model of v6/trigger_night.py applied to
the one-block transformer references (trigger PMI from the 100k training stories, the same statistics Q-LM used, mapped
by word), so Q-LM + cache + triggers has matched controls. Based on v6/tf_cache_night.py: so the Q-LM + cache result has matched controls. Transformers are comparators only.
Models (100k, seeds 1-3, one layer, MLP ablated): TF-ATT-1 / TF-ATT-4
  S   sentence-trained, run per sentence ([START] words -> words END)
  ST  STORY-CONTEXT-001's story-trained models, run per chunk in their own format (v6/story001.py st_sequence:
      [START] before each sentence; the story-end class excluded from every probability, as the protocol does)
Each model with and without the same 2-parameter cache (content / stopword boosts by log(1 + earlier-sentence count),
fitted on the protocol's dev 0-999 chunks for that model). Evaluated on the protocol's select chunk tokens
(data-ts/story001/select-tokens.npz). Parity: S without cache must reproduce the saved per-token select dumps
(data-ts/llama*-sel-100000-s*.tok.npy) on these tokens. Paired story-bootstrap contrasts against Q-LM BCh40 with and
without the cache (runs/explore/cache-night-100k-BCh40.npy). Output: docs/tables/explore/tf-trigger-night.json.
Prototype status: comparator or judge (neural, evaluation only); story cache and triggers applied to the transformer
references; uses qlm-block::model."""
import collections, json, math, os, sys

os.environ.setdefault("AMEND", "")
sys.modules["torchvision"] = None
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen001 as g  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

dev = g.read(f"{g.DIR}/dev.txt")
LEX = json.load(open("data-ts/story001/lexicons.json"))
V0 = len(g.vocab)
STOPW = set(LEX["stopwords"])
is_stop = np.array([True, True, True] + [(w in STOPW) or not any(c.isalpha() for c in w) for w in g.vocab[3:]])
meta = dict(np.load("data-ts/story001/select-tokens.npz"))
import qexp  # noqa: E402
import scipy.sparse as sp  # noqa: E402

EX = qexp.Exp("100k", "tf-trigger-night")
QV = [w for w, _ in sorted(EX.vocab.items(), key=lambda kv: kv[1])] if isinstance(EX.vocab, dict) else list(EX.vocab)
QEND, QV1 = len(QV), len(QV) + 1
qidx = {w: i for i, w in enumerate(QV)}
q_stop = np.array([(w in STOPW) or not any(c.isalpha() for c in w) for w in QV] + [True])
tf2q = np.array([-1, -1, QEND] + [qidx.get(w, -1) for w in g.vocab[3:]])
q2tf = np.full(QV1, -1)
q2tf[tf2q[tf2q >= 0]] = np.flatnonzero(tf2q >= 0)


def trigger_pmi():
    ch = [tuple(map(int, l.split("\t")[:3])) for l in open("data-ts/story001/train-100000-chunks.tsv").read().splitlines() if not l.startswith("#")]
    rows_h, cols_h, rows_c, cols_c, vals_c, lens = [], [], [], [], [], []
    si = 0
    for story, first, n in ch:
        hist = set()
        for k in range(n):
            li = first + k
            if li >= 100000:
                break
            s_ = [w for w in EX.train[li] if w != QEND]
            if hist:
                hl = sorted(hist)
                rows_h += [si] * len(hl); cols_h += hl
                cnt = {}
                for w in s_:
                    cnt[w] = cnt.get(w, 0) + 1
                rows_c += [si] * len(cnt); cols_c += list(cnt); vals_c += list(cnt.values())
                lens.append(len(s_))
                si += 1
            hist |= {w for w in s_ if not q_stop[w]}
    Hm = sp.csr_matrix((np.ones(len(rows_h)), (rows_h, cols_h)), shape=(si, QV1))
    Cm = sp.csr_matrix((np.asarray(vals_c, float), (rows_c, cols_c)), shape=(si, QV1))
    lens = np.asarray(lens, float)
    Co = (Hm.T @ Cm).tocoo()
    Nu = Hm.T @ lens
    Pw = np.asarray(Cm.sum(0)).ravel() / lens.sum()
    pmi = np.log((Co.data + 50.0 * Pw[Co.col]) / (Nu[Co.row] + 50.0)) - np.log(np.maximum(Pw[Co.col], 1e-300))
    keep = pmi > 0
    return sp.csr_matrix((pmi[keep], (Co.row[keep], Co.col[keep])), shape=(QV1, QV1))


PMI = trigger_pmi()


def gvec_of(hist):
    trig = [int(tf2q[t]) for t in hist if tf2q[t] >= 0 and not q_stop[tf2q[t]]]
    if not trig:
        return np.zeros(0, int), np.zeros(0)
    gv = np.asarray(PMI[trig].mean(0)).ravel()
    gi = np.flatnonzero(gv)
    ti = q2tf[gi]
    ok = ti >= 0
    return ti[ok], gv[gi][ok]


def chunk_story(story, lines, lens, ends, max_len=256):  # v6/story001.py's rule
    out, cur, used = [], [], 0
    for k, (ln, n) in enumerate(zip(lines, lens)):
        need = n + (1 if ends and k == len(lines) - 1 else 0)
        if cur and used + need > max_len:
            out.append([story, cur[0][0], len(cur), cur[0][1], 0, 0])
            cur, used = [], 0
        cur.append((ln, k))
        used += need
        if used > max_len:
            out.append([story, ln, 1, k, 0, 1])
            cur, used = [], 0
    if cur:
        out.append([story, cur[0][0], len(cur), cur[0][1], 1 if ends else 0, 0])
    return out


sid = [int(x) for x in open("data-ts/dev.txt.story")]
by = collections.OrderedDict()
for i, s in enumerate(sid):
    by.setdefault(s, []).append(i)
DEVCH = [c for s, ls in by.items() if ls[0] >= 0 and ls[-1] < 1000 for c in chunk_story(s, ls, [len(dev[i]) + 1 for i in ls], True)]
SELCH = [list(map(int, l.split("\t"))) for l in open("data-ts/story001/select-chunks.tsv").read().splitlines()[1:]]


def run_chunks(m, chunks, mode):
    """Per target token (words and END, chunk order): logits over the base vocabulary, (line, pos), history counts."""
    Z, keys, hists = [], [], []
    with torch.no_grad():
        for story, first, n, _, _, _ in chunks:
            sents = [dev[first + k] for k in range(n)]
            hist = {}
            if mode == "ST":
                x, lines = [], []
                for k, s in enumerate(sents):
                    x += [g.BOS] + [g.index[w] for w in s]
                lg = g.predict(m, torch.tensor([x[:256]], device=g.device))[0].float().cpu().double()[:, :V0]
                rows = []
                p0 = 0
                for k, s in enumerate(sents):
                    for t in range(len(s) + 1):
                        rows.append((first + k, t, p0 + t))  # input position p0 + t predicts word t (or END)
                    p0 += len(s) + 1
                rows = [r for r in rows if r[2] < lg.shape[0]]
                per_sent = collections.defaultdict(list)
                for r in rows:
                    per_sent[r[0]].append(r)
                for k, s in enumerate(sents):
                    for (ln, t, pi) in per_sent[first + k]:
                        Z.append(lg[pi].numpy()); keys.append((ln, t)); hists.append(dict(hist))
                    for w in s:
                        hist[g.index[w]] = hist.get(g.index[w], 0) + 1
            else:
                for k, s in enumerate(sents):
                    ids = [g.BOS] + [g.index[w] for w in s]
                    lg = g.predict(m, torch.tensor([ids], device=g.device))[0].float().cpu().double()[:, :V0]
                    for t in range(len(s) + 1):
                        Z.append(lg[t].numpy()); keys.append((first + k, t)); hists.append(dict(hist))
                    for w in s:
                        hist[g.index[w]] = hist.get(g.index[w], 0) + 1
    return np.vstack(Z), keys, hists


def target(ln, t):
    s = dev[ln]
    return g.index[s[t]] if t < len(s) else g.EOS


def prep(Z, keys, hists):
    out, memo = [], {}
    for z, (ln, t), hist in zip(Z, keys, hists):
        z = np.where(np.isfinite(z), z, -1e30)
        m = float(z.max())
        S = float(np.exp(z - m).sum())
        y = target(ln, t)
        hk = tuple(sorted(hist))
        if hk not in memo:
            memo = {hk: gvec_of(hist)}
        gi, gv = memo[hk]
        ws = np.fromiter(hist.keys(), int, len(hist))
        cc = np.log1p(np.fromiter(hist.values(), float, len(hist)))
        sup = np.union1d(ws, gi).astype(int)
        cvec = np.zeros(len(sup)); cvec[np.searchsorted(sup, ws)] = cc
        gvv = np.zeros(len(sup)); gvv[np.searchsorted(sup, gi)] = gv
        out.append((m, S, float(z[y]), np.exp(z[sup] - m), cvec, is_stop[sup], gvv, sup == y))
    return out


def cache_bits(PP, beta):
    bc, bs = beta[0], beta[1]
    bt = beta[2] if len(beta) > 2 else 0.0
    out = np.empty(len(PP))
    for i, (m, S, zy, ez, c, st, gv, isy) in enumerate(PP):
        if len(c):
            bump = np.where(st, bs, bc) * c + bt * gv
            out[i] = (m + math.log(S + (ez * np.expm1(bump)).sum()) - zy - bump[isy].sum()) / math.log(2)
        else:
            out[i] = (m + math.log(S) - zy) / math.log(2)
    return out


us = np.unique(meta["story"])
sidx = np.searchsorted(us, meta["story"])
BOOT = np.random.default_rng(0).integers(0, len(us), size=(10000, len(us)))
nt = np.array([dev[l][q] != "the" if q < len(dev[l]) else True for l, q in zip(meta["line"], meta["pos"])])
MASKS = {"overall": np.ones(len(sidx), bool), "sentence index >= 2": meta["sent_index"] >= 2, "class b": meta["cls"] == 2,
         "names from an earlier sentence": meta["name_earlier_sentence"] & nt, "first mentions": meta["cls"] == 3}


def boot(d, m):
    ss = np.bincount(sidx, d * m, minlength=len(us))
    sc = np.bincount(sidx, m.astype(float), minlength=len(us))
    bs_ = ss[BOOT].sum(1) / np.maximum(sc[BOOT].sum(1), 1)
    return {"diff": float((d * m).sum() / max(m.sum(), 1)), "ci95": [float(np.quantile(bs_, 0.025)), float(np.quantile(bs_, 0.975))]}


res = {"note": __doc__.split("\n")[0], "models": {}, "contrasts": {}}
tok = {}
order = {(int(l), int(q)): i for i, (l, q) in enumerate(zip(meta["line"], meta["pos"]))}
for h in (1, 4):
    for mode in ("S", "ST"):
        acc_b, acc_c = [], []
        for s in (1, 2, 3):
            stem = f"llama-L1-nomlp{'-H1' if h == 1 else ''}"
            name = f"{stem}-story-b5-st5891-sel-100000-s{s}" if mode == "ST" else f"{stem}-sel-100000-s{s}"
            g.vocab.extend(["<STORY_END>"] * (mode == "ST"))
            try:
                m = g.TF(1, h, "mlp")
            finally:
                del g.vocab[V0:]
            m.load_state_dict(torch.load(f"{g.DIR}/{name}.pt", map_location="cpu"), strict=True)
            m = m.to(g.device).eval()
            Zd, kd, hd = run_chunks(m, DEVCH, mode)
            PPd = prep(Zd, kd, hd)
            del Zd
            o2 = minimize(lambda b: float(cache_bits(PPd, b).mean()), np.zeros(2), method="L-BFGS-B", bounds=[(-2, 5), (-2, 5)], options={"maxiter": 60})
            o = minimize(lambda b: float(cache_bits(PPd, b).mean()), np.r_[o2.x, 0.0], method="L-BFGS-B", bounds=[(-2, 5), (-2, 5), (-2, 10)], options={"maxiter": 60})
            Zs, ks, hs = run_chunks(m, SELCH, mode)
            PPs = prep(Zs, ks, hs)
            del Zs
            b0, b1 = cache_bits(PPs, (0.0, 0.0)), cache_bits(PPs, o.x)
            idx = np.array([order.get(k, -1) for k in ks])
            keep = idx >= 0
            B0, B1 = np.full(len(sidx), np.nan), np.full(len(sidx), np.nan)
            B0[idx[keep]], B1[idx[keep]] = b0[keep], b1[keep]
            rec = {"beta": [float(x) for x in o.x], "coverage": float(np.isfinite(B0).mean()), "select_no_cache": float(np.nanmean(B0)), "select_cache": float(np.nanmean(B1))}
            if mode == "S":
                ref = np.load(f"{g.DIR}/{name}.tok.npy") if os.path.exists(f"{g.DIR}/{name}.tok.npy") else None
                if ref is not None:
                    starts = np.cumsum([0] + [len(x) + 1 for x in dev[1000:3000]])
                    ri = np.array([starts[l - 1000] + q for l, q in zip(meta["line"], meta["pos"])])
                    rec["parity_max_abs_vs_saved"] = float(np.nanmax(np.abs(B0 - ref[ri])))
            res["models"][f"TF-ATT-{h} {mode} s{s}"] = rec
            print(f"TF-ATT-{h} {mode} s{s}: {json.dumps(rec)}", flush=True)
            acc_b.append(B0)
            acc_c.append(B1)
        tok[f"TF-ATT-{h} {mode}"] = np.nanmean(acc_b, 0)
        tok[f"TF-ATT-{h} {mode} + cache + triggers"] = np.nanmean(acc_c, 0)
q = np.load("runs/explore/trigger-night-100k-BCh40.npy")
tok["BCh40"], tok["BCh40 + cache"], tok["BCh40 + cache + triggers"] = q[0], q[1], q[2]
ok = np.all(np.isfinite(np.vstack(list(tok.values()))), 0)
res["tokens_compared"] = int(ok.sum())
res["select_means"] = {k: float(v[ok].mean()) for k, v in tok.items()}
print(json.dumps(res["select_means"], indent=0))
for a, b in (("BCh40 + cache + triggers", "TF-ATT-1 S + cache + triggers"), ("BCh40 + cache + triggers", "TF-ATT-1 ST + cache + triggers"),
             ("BCh40 + cache + triggers", "TF-ATT-4 S + cache + triggers"), ("BCh40 + cache + triggers", "TF-ATT-4 ST + cache + triggers"),
             ("BCh40 + cache + triggers", "TF-ATT-1 S"), ("BCh40 + cache + triggers", "TF-ATT-1 ST"), ("TF-ATT-1 S + cache + triggers", "TF-ATT-1 S"),
             ("TF-ATT-1 ST + cache + triggers", "TF-ATT-1 ST"), ("BCh40 + cache + triggers", "BCh40")):
    d = np.where(ok, tok[a] - tok[b], 0.0)
    res["contrasts"][f"{a} - {b}"] = {k: boot(d, m & ok) for k, m in MASKS.items()}
    print(f"{a} - {b}: " + "; ".join(f"{k} {v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in res["contrasts"][f"{a} - {b}"].items()), flush=True)
json.dump(res, open("docs/tables/explore/tf-trigger-night.json", "w"), indent=1)
