"""EXPLORATORY (overnight 2026-12-02): a story CACHE as an explicit associative memory, the classical statistical
mechanism (Kuhn & De Mori 1990) for document-level persistence, added to frozen sentence-level Q-LM models.
NOT a STORY-CONTEXT-001 result (that protocol's Q-LM arms are gated and test attention reading earlier sentences).

Mechanism: the readout's logits gain, for each vocabulary word w,
    z'_w = z_w + beta_c * log(1 + n_w) [w a content word] + beta_s * log(1 + n_w) [w a stopword / punctuation]
where n_w counts w's occurrences in the EARLIER sentences of the same story chunk (never the current sentence, never
the future). END is never boosted. Two parameters, fitted on dev 0-999 stories (82 whole stories, the protocol's
dev 0-999 set) by L-BFGS with the model frozen; reported on the protocol's select chunks (data-ts/story001/
select-chunks.tsv, 121 stories, 25,781 tokens) against the same model without the cache.
Why this mechanism: the night's story diagnostics (docs/results/night-storyctx-2026-12-02.md) found that
sentence-trained attention spreads over a whole story and the untied readout cannot turn a read into a name; a cache
gives the readout a direct, inspectable copy channel from story memory. Stopwords from data-ts/story001/lexicons.json.
Models: 10k K0 and H1@10 (v6/ctx10k.py features), 100k BCh40 (runs/day100k/BCh40-W.npy, BCh attention).
Readings: paired story bootstrap (10,000 resamples, seed 0): overall; sentence index >= 2; tokens whose word occurred
only in an earlier sentence (class b); names from an earlier sentence ("the" excluded); first sentences (must be 0).
Usage: python3 v6/cache_night.py 10k|100k. Output: docs/tables/explore/cache-night-<cell>.json.
Prototype status: mechanism prototype; story cache: explicit associative memory of earlier story words added to the
logits -> not ported; parity: none."""
import json, math, os, sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = sys.argv[1]
ARGS = {"10k": ["--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000"], "100k": ["--d", "64", "--rep", "100000", "--att", "15000", "--ro", "15000"]}[CELL]
sys.argv = ["lcurve.py", "--tag", f"cache-night-{CELL}"] + ARGS + ["--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v5"))
import native  # noqa: E402

MAN = native.install(G, splits=("fit", "sel", "ro") if CELL == "10k" else ("fit", "sel"), check=False)
e, DATA, V, D, states = (G[k] for k in ("e", "DATA", "V", "D", "states"))
END, V1 = V, V + 1
vocab = [w for w, _ in sorted(e.vocab.items(), key=lambda kv: kv[1])] if isinstance(e.vocab, dict) else list(e.vocab)
LEX = json.load(open("data-ts/story001/lexicons.json"))
STOP = set(LEX["stopwords"]) | {w for w in vocab if not any(ch.isalpha() for ch in w)}
is_stop = np.array([w in STOP for w in vocab] + [True])  # END counted as stop, and never boosted (below)


def logits_models():
    """Per model: a function split -> logits (n x V1) for that split's positions, lcurve order."""
    out = {}
    if CELL == "10k":
        import hmm as hmmmod, qexp
        H = hmmmod.HMM.load("data-ts/hmm-10000-50.npz", qexp.core.wid)
        L = np.log(np.maximum(H.A @ H.E, 1e-300))
        L -= L.mean(0, keepdims=True)
        U_, S_, _ = np.linalg.svd(L, full_matrices=False)
        P = U_[:, :32] * S_[:32]
        p = np.load("runs/explore/t10-BC-p.npy")
        XBro = states(DATA["ro"], p)
        base_rms = float(np.sqrt((XBro ** 2).mean(0)).mean())

        def roles(seqs):
            r = []
            for s in seqs:
                post = np.asarray(H.forward(s)[0])
                r.extend([post[t - 1] if t > 0 else np.zeros(H.E.shape[0]) for t in range(len(s))])
            return np.asarray(r) @ P

        Rro = roles(e.train[:10000])
        mu = Rro.mean(0)
        scl = base_rms / float(np.sqrt(((Rro - mu) ** 2).mean(0)).mean())
        SRC = {"fit": e.fit, "sel": e.sel}
        W0, W1 = np.load("runs/explore/t10-BC-W.npy"), np.load("runs/explore/ctx10k-H1@10-W.npy")
        out["K0"] = lambda k: np.hstack([states(DATA[k], p), np.ones((DATA[k]["n"], 1))]) @ W0
        out["H1@10"] = lambda k: np.hstack([states(DATA[k], p), (roles(SRC[k]) - mu) * scl, np.ones((DATA[k]["n"], 1))]) @ W1
    else:
        p, W = np.load("runs/day100k/BCh-p.npy"), np.load("runs/day100k/BCh40-W.npy")
        out["BCh40"] = lambda k: np.hstack([states(DATA[k], p), np.ones((DATA[k]["n"], 1))]) @ W
    return out


def story_tokens(split):
    """(position index in DATA[split], story id, chunk id, sentence index in chunk, history counts dict) per token."""
    if split == "sel":
        lines0, sents = 1000, e.sel
        chunks = [list(map(int, l.split("\t"))) for l in open("data-ts/story001/select-chunks.tsv").read().splitlines()[1:]]
        chunks = [(c[0], c[1], c[2]) for c in chunks]
    else:
        lines0, sents = 0, e.fit
        chunks = [tuple(map(int, l.split("\t"))) for l in open("data-ts/story001/prompts.tsv").read().splitlines() if not l.startswith("#")]
    off = np.cumsum([0] + [len(s) for s in sents])
    assert off[-1] == DATA[split]["n"], (off[-1], DATA[split]["n"])
    rows = []
    for ci, (story, first, n) in enumerate(chunks):
        hist = {}
        for k in range(n):
            li = first + k - lines0
            if li < 0 or li >= len(sents):
                continue
            s = sents[li]
            for t in range(len(s)):
                rows.append((int(off[li] + t), story, ci, k, dict(hist)))
            for w in s:
                if w != END:
                    hist[w] = hist.get(w, 0) + 1
    return rows


def prep(Z, ys, rows):
    """Per token: log-sum-exp pieces of the frozen logits and the cache words' logits (computed once)."""
    out = []
    for i, (_, _, _, _, hist) in enumerate(rows):
        z = Z[i]
        m = float(z.max())
        S = float(np.exp(z - m).sum())
        ws = np.fromiter(hist.keys(), int, len(hist))
        c = np.log1p(np.fromiter(hist.values(), float, len(hist)))
        out.append((m, S, float(z[ys[i]]), np.exp(z[ws] - m), c, is_stop[ws], ws == ys[i]))
    return out


def cache_bits(PP, beta):
    """Per-token bits with the cache (beta = (content, stop))."""
    bc, bs = beta
    out = np.empty(len(PP))
    for i, (m, S, zy, ez, c, st, isy) in enumerate(PP):
        if len(c):
            bump = np.where(st, bs, bc) * c
            lse = m + math.log(S + (ez * np.expm1(bump)).sum())
            out[i] = (lse - zy - bump[isy].sum()) / math.log(2)
        else:
            out[i] = (m + math.log(S) - zy) / math.log(2)
    return out


res = {"note": __doc__.split("\n")[0], "cell": CELL, "models": {}}
meta = dict(np.load("data-ts/story001/select-tokens.npz"))
R = {k: story_tokens(k) for k in ("fit", "sel")}
for name, fz in logits_models().items():
    Zs, ys_, idxs = {}, {}, {}
    for k in ("fit", "sel"):
        idx = np.array([r[0] for r in R[k]])
        Zall = fz(k)
        Zs[k], ys_[k], idxs[k] = Zall[idx], DATA[k]["y"][idx], idx
        del Zall
    PP = {k: prep(Zs[k], ys_[k], R[k]) for k in ("fit", "sel")}
    f = lambda b: float(cache_bits(PP["fit"], b).mean())  # noqa: E731
    o = minimize(f, np.zeros(2), method="L-BFGS-B", bounds=[(-2, 5), (-2, 5)], options={"maxiter": 60})
    beta = o.x
    base = cache_bits(PP["sel"], (0.0, 0.0))
    withc = cache_bits(PP["sel"], beta)
    # align with the protocol's token metadata (line, pos)
    starts = np.cumsum([0] + [len(s) for s in e.sel])
    key = {int(p): i for i, p in enumerate(idxs["sel"])}
    mi = np.array([key[int(starts[l - 1000] + q)] for l, q in zip(meta["line"], meta["pos"])])
    np.save(f"runs/explore/cache-night-{CELL}-{name}.npy", np.stack([base[mi], withc[mi]]))  # per protocol token: no cache, cache
    d, story = (withc - base)[mi], meta["story"]
    us = np.unique(story)
    sid = np.searchsorted(us, story)
    BOOT = np.random.default_rng(0).integers(0, len(us), size=(10000, len(us)))
    nt = np.array([vocab[ys_["sel"][i]] != "the" if ys_["sel"][i] < len(vocab) else True for i in mi])

    def boot(m):
        ss = np.bincount(sid, d * m, minlength=len(us))
        sc = np.bincount(sid, m.astype(float), minlength=len(us))
        bs_ = ss[BOOT].sum(1) / np.maximum(sc[BOOT].sum(1), 1)
        return {"diff": float((d * m).sum() / max(m.sum(), 1)), "ci95": [float(np.quantile(bs_, 0.025)), float(np.quantile(bs_, 0.975))], "tokens": int(m.sum())}

    one = np.ones(len(d), bool)
    r = {"beta_content": float(beta[0]), "beta_stop": float(beta[1]), "dev_bits_no_cache": f((0.0, 0.0)), "dev_bits_cache": f(beta),
         "select_bits_no_cache": float(base[mi].mean()), "select_bits_cache": float(withc[mi].mean()),
         "change": {"overall": boot(one), "sentence index >= 2": boot(meta["sent_index"] >= 2), "first sentence (must be 0)": boot(meta["sent_index"] == 1),
                    "word only in an earlier sentence (class b)": boot(meta["cls"] == 2),
                    "names from an earlier sentence (without 'the')": boot(meta["name_earlier_sentence"] & nt),
                    "first mentions (class 3)": boot(meta["cls"] == 3)}}
    res["models"][name] = r
    print(name, json.dumps({k: v for k, v in r.items() if k != "change"}), flush=True)
    for k, v in r["change"].items():
        print(f"   {k}: {v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] ({v['tokens']} tokens)", flush=True)
json.dump(res, open(f"docs/tables/explore/cache-night-{CELL}.json", "w"), indent=1)
