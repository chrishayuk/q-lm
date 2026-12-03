"""EXPLORATORY / OUT-OF-DISTRIBUTION (night session 2026-12-02): what do SENTENCE-TRAINED Q-LM blocks do when
their attention may also read the earlier sentences of the same story? NOT a STORY-CONTEXT-001 result: the
registered Q-LM arms (fitted in ST) wait for the penalised readout's qualification and are not run here. No
parameter is fitted: every model's attention parameters and readout are used exactly as saved.

Re-uses the protocol's (docs/qlm-story-context-001-protocol.md) data: the story-level select set (121 stories
wholly in dev 1000-2999, chunked greedily at <= 256 targets: data/ts/story001/select-chunks.tsv), its token
metadata (data/ts/story001/select-tokens.npz: sentence index, retrieval class, name flags) and lexicons. The
same rule chunks the dev 0-999 stories (82 whole stories) for a dev replication. The story-end token is not
used (the sentence-trained readouts have no class for it).

Mechanism (unchanged from lcurve.py; only the candidate set changes). At position t with query word q (START
at each sentence start, the previous token otherwise), each candidate key j has score
    s(t, j) = EQ[q]^T M EQ[tok_j] + bb[band] + EQ[q] . qb[band],   band = band(t - 1 - j) over edges (1, 3, 7),
weights alpha = softmax over the candidates, read r = sum_j alpha_j EMB[tok_j], state x = [EMB[q]; r], and the
log-linear readout p(y | x) = softmax(x W[:-1] + W[-1]).
Conditions (candidate sets):
  S        keys j < t-1 in the same sentence (the training condition; reproduces the saved per-token scores)
  ST       the protocol's construction: the chunk as one sequence (words and END), START as the query after
           every END, keys j < t-1 anywhere earlier in the chunk (END keys included: zero value vector),
           distance bands over chunk positions. Native qlm.AttentionStep (attn_queries with end=END).
  ST-noEND as ST without END keys (numpy, dense per chunk)
  ST-far   as ST-noEND, every cross-sentence key in the furthest band (3) whatever its distance (numpy)
  ST-prev  as ST-noEND, cross-sentence keys from the immediately preceding sentence only (numpy)
The numpy dense path is checked against the native path on S and ST (max |state diff| < 1e-10).

Mechanistic diagnostics (question 3; oracle interventions are diagnostics, not capabilities), on name tokens
(registered lexicon, "the" excluded) that occurred only in an earlier sentence of the chunk (class b):
  - attention mass on keys equal to the target, its uniform baseline (matching keys / keys), mass on END,
    same-sentence and cross-sentence keys, score parts (content, band) of matching vs other keys;
  - forced attention: move mass a in {0.25, 0.5, 1} onto the earlier occurrence(s) of the target,
    r' = (1 - a) r + a EMB[y]  (a = 1: the read is exactly the name's vector);
  - the same oracle on in-sentence retrieval (class a) positions under S, as the in-distribution reference.
Bootstrap: paired over stories, 95%, 10,000 resamples (seed 0), ratio of sums as in v6/story001.py.
    RAYON_NUM_THREADS=4 OMP_NUM_THREADS=2 nice -n 10 python3 v6/storyctx_pred.py 100k|10k
Output: docs/tables/explore/storyctx-pred-<model>.json.
Prototype status: experiment harness; sentence-trained blocks reading earlier sentences; numpy candidate-set
variants (ST-noEND, ST-far, ST-prev) not ported; uses qlm-block::fit::attention, qlm-block::readout::linear."""
import collections, json, math, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = sys.argv[1]
CFG = {"100k": dict(d=64, rep=100000, arms={"BC-pen (BCh)": ("runs/day100k/BCh-p.npy", "runs/day100k/BCh-W.npy", "runs/day100k/BCh.tok.npy"),
                                             "BCh40": ("runs/day100k/BCh-p.npy", "runs/day100k/BCh40-W.npy", "runs/day100k/BCh40.tok.npy"),
                                             "U-pen": (None, "runs/day100k/U-W.npy", "runs/day100k/U.tok.npy")}),
       "10k": dict(d=32, rep=10000, arms={"K0 (t10-BC)": ("runs/explore/t10-BC-p.npy", "runs/explore/t10-BC-W.npy", "runs/explore/t10-BC.tok.npy"),
                                           "K0-tied (soft-tied readout, NAME-RECALL 10k)": ("ckpt:ckpt/explore-10k-BC-pen-tied", "ckpt:ckpt/explore-10k-BC-pen-tied",
                                                                                           "runs/explore/t10-BC-tied-g.tok.npy|runs/explore/t10-BC-tied-1.tok.npy|runs/explore/t10-BC-tied-3.tok.npy")})}[MODEL]
sys.argv = ["lcurve.py", "--tag", f"storyctx-{MODEL}", "--d", str(CFG["d"]), "--rep", str(CFG["rep"]), "--att", "1000", "--ro", "1000",
            "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import native  # noqa: E402

MAN = native.install(G, splits=("sel",))
qlm, e, DATA, EMB, EQ, START, NP, Q1, D, V, split = (G[k] for k in ("qlm", "e", "DATA", "EMB", "EQ", "START", "NP", "Q1", "D", "V", "split"))
END = V
core = __import__("qexp").core
WID = core.wid
OUTJ = f"docs/tables/explore/storyctx-pred-{MODEL}.json"
T0 = time.time()
log = lambda m: e.log(f"[storyctx {MODEL} {time.strftime('%H:%M:%SZ', time.gmtime())}] {m}")
BANDS = (1, 3, 7)
band = lambda d_: 0 if d_ <= 1 else 1 if d_ <= 3 else 2 if d_ <= 7 else 3

# ---------------------------------------------------------------- data: chunks and per-token metadata
dev = [l.rstrip("\n").split("\t")[-1].split() for l in open("data/ts/dev.txt") if l.strip()]
LEX = json.load(open("data/ts/story001/lexicons.json"))
NAMES = set(LEX["names"])
PRON = set(LEX["pronouns"]["female"] + LEX["pronouns"]["male"]) if isinstance(LEX["pronouns"], dict) else set(LEX["pronouns"])


def chunk_story(story, lines, lens, ends, max_len=256):  # v6/story001.py's rule (copied: that module runs on import)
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


def dev_chunks(lo, hi):
    sid = [int(x) for x in open("data/ts/dev.txt.story")]
    by = collections.OrderedDict()
    for i, s in enumerate(sid):
        by.setdefault(s, []).append(i)
    ch = []
    for s, ls in by.items():
        if ls[0] >= lo and ls[-1] < hi:
            ch += chunk_story(s, ls, [len(dev[i]) + 1 for i in ls], True)
    return ch


def build(chunks):
    """Per chunk: token ids (words and END), sentence id within the chunk, position in the sentence; and per-token
    metadata in target order (= corpus order)."""
    C, meta = [], collections.defaultdict(list)
    for ci, (story, first, n, k0, _, _) in enumerate(chunks):
        tok, sid, upos, words = [], [], [], []
        seen = collections.Counter()
        last = {}
        for k in range(n):
            s = dev[first + k]
            for t, w in enumerate(s + ["END"]):
                tok.append(END if w == "END" else WID[w]), sid.append(k), upos.append(t), words.append(w)
                cls = 0 if w == "END" else 1 if w in s[:t] else 2 if seen[w] else 3
                kd = (k0 + k + 1) - last[w] if (w in NAMES and w in last) else -1
                meta["story"].append(story), meta["chunk"].append(ci), meta["sent_index"].append(k0 + k + 1), meta["pos"].append(t)
                meta["cls"].append(cls), meta["name"].append(w in NAMES), meta["the"].append(w == "the"), meta["k"].append(kd)
                meta["pron"].append(w in PRON), meta["chunk_first_sentence"].append(k == 0), meta["line"].append(first + k)
                last[w] = k0 + k + 1
            seen.update(s)
        C.append({"tok": np.array(tok), "sid": np.array(sid), "upos": np.array(upos), "words": words})
    return C, {k: np.array(v) for k, v in meta.items()}


NAME_IDS = np.array(sorted(WID[w] for w in NAMES if w in WID and w != "the"))
SETS = {}
sel_chunks = [list(map(int, l.split("\t"))) for l in open("data/ts/story001/select-chunks.tsv").read().splitlines()[1:]]
SETS["select"] = build(sel_chunks)
SETS["dev0-999"] = build(dev_chunks(0, 1000))
ref = np.load("data/ts/story001/select-tokens.npz")
m = SETS["select"][1]
for k in ("story", "chunk", "sent_index", "pos", "cls", "name", "line"):
    assert np.array_equal(m[k], ref[k]), k
log(f"select: {len(sel_chunks)} chunks, {len(m['story'])} tokens (= story001's metadata); dev 0-999: {len(SETS['dev0-999'][0])} chunks, "
    f"{len(SETS['dev0-999'][1]['story'])} tokens, {len(np.unique(SETS['dev0-999'][1]['story']))} stories")
# select positions inside lcurve's e.sel order (for the saved-score reproduction)
sel_off = np.r_[0, np.cumsum([len(s) for s in e.sel])]
sel_index = sel_off[m["line"] - 1000] + m["pos"]


# ---------------------------------------------------------------- attention: dense per chunk (numpy) and native
def masks(c, cond):
    """allowed (n x n) and band (n x n) for one chunk under a condition."""
    n = len(c["tok"])
    t_, j_ = np.arange(n)[:, None], np.arange(n)[None, :]
    same = c["sid"][:, None] == c["sid"][None, :]
    allowed = j_ < t_ - 1
    bandm = np.vectorize(band)(np.maximum(t_ - 1 - j_, 0))
    if cond == "S":
        allowed &= same
    elif cond != "ST":
        allowed &= same | (c["tok"][None, :] != END)
        if cond == "ST-far":
            bandm = np.where(same, bandm, 3)
        if cond == "ST-prev":
            allowed &= same | (c["sid"][None, :] == c["sid"][:, None] - 1)
    return allowed, bandm


def queries(c):
    return np.where(c["upos"] == 0, START, np.r_[START, c["tok"][:-1]])


def attend_chunk(c, cond, p, detail=False):
    M, bb, qb = split(p)
    cur = queries(c)
    allowed, bandm = masks(c, cond)
    Qe = EQ[cur]
    content = (Qe @ M) @ EQ[c["tok"]].T
    bpart = bb[None, :] + Qe @ qb.T  # n x 4
    bterm = np.take_along_axis(bpart, bandm, 1)
    s = np.where(allowed, content + bterm, -np.inf)
    mx = s.max(1, keepdims=True)
    mx[~np.isfinite(mx)] = 0
    ex = np.where(allowed, np.exp(s - mx), 0.0)
    z = ex.sum(1, keepdims=True)
    al = np.divide(ex, z, out=np.zeros_like(ex), where=z > 0)
    r = al @ EMB[c["tok"]]
    out = {"cur": cur, "r": r}
    if detail:
        out.update(al=al, allowed=allowed, content=content, bterm=bterm)
    return out


def states_numpy(chunks, cond, p, detail=False):
    parts = [attend_chunk(c, cond, p, detail) for c in chunks]
    X = np.vstack([np.hstack([EMB[q["cur"]], q["r"]]) for q in parts])
    return X, parts


def states_native(chunks, cond, p):
    tok = np.concatenate([c["tok"] for c in chunks]).astype(np.int64)
    if cond == "S":
        lens = [int(x) for c in chunks for x in np.bincount(c["sid"])]
        off = np.r_[0, np.cumsum(lens)].astype(np.int64)
        cur = np.asarray(qlm.attn_queries(tok, off, START))
    else:
        off = np.r_[0, np.cumsum([len(c["tok"]) for c in chunks])].astype(np.int64)
        cur = np.asarray(qlm.attn_queries(tok, off, START, END))
    A = qlm.AttentionStep(EMB, EQ, tok, off, cur, list(BANDS))
    return np.ascontiguousarray(A.states(np.ascontiguousarray(p, dtype=np.float64))), int(A.pairs)


def bits(X, y, W, rows=4000):
    out = np.empty(len(y))
    for lo in range(0, len(y), rows):
        z = X[lo:lo + rows] @ W[:-1] + W[-1]
        mx = z.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(z - mx).sum(1))
        out[lo:lo + rows] = (lse - z[np.arange(len(z)), y[lo:lo + rows]]) / math.log(2)
    return out


# ---------------------------------------------------------------- bootstrap
BOOT = {}


def boot_idx(meta):
    key = id(meta)
    if key not in BOOT:
        st = np.unique(meta["story"])
        BOOT[key] = (st, np.searchsorted(st, meta["story"]), np.random.default_rng(0).integers(0, len(st), size=(10000, len(st))))
    return BOOT[key]


def contrast(meta, a, b, mask):
    """mean(a - b) over masked tokens; paired story bootstrap of the ratio of sums."""
    st, sidx, B = boot_idx(meta)
    if mask.sum() == 0:
        return {"tokens": 0}
    d = np.bincount(sidx[mask], (a - b)[mask], minlength=len(st))
    n = np.bincount(sidx[mask], minlength=len(st)).astype(float)
    num, den = d[B].sum(1), n[B].sum(1)
    ok = den > 0
    bs = num[ok] / den[ok]
    pt = float(d.sum() / n.sum())
    lo, hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
    return {"tokens": int(mask.sum()), "A": float(a[mask].mean()), "B": float(b[mask].mean()), "diff": pt, "ci95": [lo, hi],
            "counts": bool((lo > 0 or hi < 0) and abs(pt) >= 0.05), "descriptive_only": bool(mask.sum() < 100), "empty_resamples": int((~ok).sum())}


def mean_ci(meta, v, mask):
    return contrast(meta, v, np.zeros_like(v), mask)


def groups(m):
    si, cls = m["sent_index"], m["cls"]
    nt = ~m["the"]
    g = {"all": si > 0, "index 1": si == 1, "index >= 2": si >= 2, "index 2": si == 2, "index 3-5": (si >= 3) & (si <= 5), "index 6+": si >= 6,
         "index >= 2, chunk-initial sentence (no earlier context)": (si >= 2) & m["chunk_first_sentence"],
         "(a) same sentence": cls == 1, "(b) earlier sentence only": cls == 2, "(c) new": cls == 3, "END": cls == 0,
         "names, earlier sentence (without 'the')": m["name"] & nt & (m["k"] >= 1),
         "names, earlier sentence only, class b (without 'the')": m["name"] & nt & (cls == 2),
         "names, first mention (without 'the')": m["name"] & nt & (cls == 3),
         "names, earlier sentence (with 'the', as registered)": m["name"] & (m["k"] >= 1),
         "pronouns (she/her/hers/he/him/his)": m["pron"], "pronouns, index >= 2": m["pron"] & (si >= 2)}
    for b, (lo, hi) in {"k=0": (0, 0), "k=1": (1, 1), "k=2": (2, 2), "k=3-4": (3, 4), "k=5-9": (5, 9), "k=10+": (10, 10 ** 6)}.items():
        g[f"reading-6 style {b} (without 'the')"] = m["name"] & nt & (m["k"] >= lo) & (m["k"] <= hi)
    return g


# ---------------------------------------------------------------- run
res = {"label": "EXPLORATORY / OUT-OF-DISTRIBUTION: sentence-trained models read across sentences at test time; NOT STORY-CONTEXT-001 results",
       "doc": __doc__, "model": MODEL, "manifest": MAN, "numpy_paths": "ST-noEND, ST-far, ST-prev and the mechanistic detail use the dense numpy "
       "attention, checked against the native path on S and ST", "arms": {}}
save = lambda: (json.dump(res, open(OUTJ + ".tmp", "w"), indent=1), os.replace(OUTJ + ".tmp", OUTJ))
CONDS = ["S", "ST", "ST-noEND", "ST-far", "ST-prev"]
for arm, (pp, wp, tp) in CFG["arms"].items():
    if pp is not None and pp.startswith("ckpt:"):
        import ckpt
        _, CA, _ = ckpt.load(pp[5:])
        p, W = np.concatenate([CA["m"].ravel(), CA["bb"], CA["qb"].ravel()]), CA["w"]
        assert np.abs(CA["ein"] - EMB).max() < 1e-12 and np.abs(CA["eq1"] - EQ).max() < 1e-12
    else:
        p = np.zeros(NP) if pp is None else np.load(pp)
        W = np.load(wp)
    A = res["arms"][arm] = {"files": {"p": pp or "zeros (uniform)", "W": wp}}
    for setname, (chunks, meta) in SETS.items():
        y = np.concatenate([c["tok"] for c in chunks])
        R = A[setname] = {"conditions": {}, "contrasts": {}}
        TOK, XS, DET = {}, {}, {}
        for cond in CONDS:
            Xn, det = states_numpy(chunks, cond, p, detail=(cond in ("S", "ST", "ST-noEND")))
            if cond in ("S", "ST"):
                Xv, npairs = states_native(chunks, cond, p)
                gap = float(np.abs(Xv - Xn).max())
                assert gap < 1e-10, (cond, gap)
                R["conditions"][cond] = {"native_numpy_state_gap": gap, "pairs": npairs}
                X = Xv
            else:
                X = Xn
                R["conditions"][cond] = {"pairs": int(sum(int(d_["allowed"].sum()) if "allowed" in d_ else int(masks(c, cond)[0].sum()) for d_, c in zip(det, chunks)))}
            TOK[cond], XS[cond], DET[cond] = bits(X, y, W), X, det
            R["conditions"][cond]["bits"] = float(TOK[cond].mean())
        if setname == "select":
            gaps = {f: float(np.abs(np.load(f)[sel_index] - TOK["S"]).max()) for f in tp.split("|")}
            R["S_reproduces_saved_scores"] = min(gaps, key=gaps.get)
            R["S_reproduces_saved_scores_max_gap"] = min(gaps.values())
            log(f"S vs saved per-token scores: max gap {R['S_reproduces_saved_scores_max_gap']:.1e}")
            assert R["S_reproduces_saved_scores_max_gap"] < 1e-8
        gate = np.abs(TOK["ST"] - TOK["S"])[meta["chunk_first_sentence"]].max()
        R["gate_chunk_first_sentences_max_abs_diff"] = float(gate)
        assert all(np.abs(TOK[c] - TOK["S"])[meta["chunk_first_sentence"]].max() < 1e-9 for c in CONDS)
        g = groups(meta)
        for cond in CONDS[1:]:
            R["contrasts"][f"{cond} - S"] = {k: contrast(meta, TOK[cond], TOK["S"], v) for k, v in g.items()}
        R["S_by_group"] = {k: float(TOK["S"][v].mean()) if v.any() else None for k, v in g.items()}
        log(f"{arm} {setname}: " + "; ".join(f"{c} {R['conditions'][c]['bits']:.4f}" for c in CONDS) + f"; gate {gate:.1e}")
        for cond in CONDS[1:]:
            cc = R["contrasts"][f"{cond} - S"]
            log("   " + f"{cond} - S: " + "; ".join(f"{k} {cc[k]['diff']:+.3f} [{cc[k]['ci95'][0]:+.3f},{cc[k]['ci95'][1]:+.3f}] n={cc[k]['tokens']}"
                                                 for k in ("index >= 2", "index 2", "index 6+", "(b) earlier sentence only", "(c) new",
                                                           "names, earlier sentence only, class b (without 'the')", "pronouns, index >= 2")))
        # ---------------- mechanistic (question 3)
        mech = R["mechanistic"] = {}
        off = np.r_[0, np.cumsum([len(c["tok"]) for c in chunks])]
        name_b = meta["name"] & ~meta["the"] & (meta["cls"] == 2)
        in_a = meta["cls"] == 1
        for cond, target_mask in (("ST", name_b), ("ST-noEND", name_b), ("S", in_a), ("ST", in_a)):
            det = DET[cond]
            idx0 = np.flatnonzero(target_mask)
            # keep positions whose target has at least one earlier occurrence among the condition's keys (keys are
            # j < t - 1, so an occurrence that is the current word itself, or the word before START, is not a key)
            reach = np.array([bool((det[int(meta["chunk"][i])]["allowed"][i - off[int(meta["chunk"][i])]]
                                    & (chunks[int(meta["chunk"][i])]["tok"] == y[i])).any()) for i in idx0], dtype=bool)
            idx = idx0[reach]
            rows = collections.defaultdict(list)
            for i in idx:
                ci = int(meta["chunk"][i])
                t = i - off[ci]
                c, d_ = chunks[ci], det[ci]
                al, allowed = d_["al"][t], d_["allowed"][t]
                match = allowed & (c["tok"] == y[i])
                cross = allowed & (c["sid"] != c["sid"][t])
                endk = allowed & (c["tok"] == END)
                sc = d_["content"][t] + d_["bterm"][t]
                other = allowed & ~match
                rows["mass_on_target"].append(al[match].sum())
                rows["uniform_mass_on_target"].append(match.sum() / max(allowed.sum(), 1))
                rows["keys"].append(allowed.sum())
                rows["mass_on_END"].append(al[endk].sum())
                rows["mass_cross_sentence"].append(al[cross].sum())
                rows["mass_same_sentence"].append(al[allowed & ~cross].sum())
                rows["content_target_minus_others"].append(d_["content"][t][match].mean() - (d_["content"][t][other].mean() if other.any() else 0))
                rows["band_target_minus_others"].append(d_["bterm"][t][match].mean() - (d_["bterm"][t][other].mean() if other.any() else 0))
                rows["score_rank_of_best_target_key (0 = top)"].append(int((sc[allowed] > sc[match].max()).sum()))
                rows["target_key_is_argmax"].append(float(sc[match].max() >= sc[allowed].max()))
            rows = {k: np.asarray(v, dtype=float) for k, v in rows.items()}
            Xc = XS[cond][idx]
            ycur = y[idx]
            orc = {}
            for a in (0.25, 0.5, 1.0):
                Xo = Xc.copy()
                Xo[:, D:] = (1 - a) * Xo[:, D:] + a * EMB[ycur]
                orc[a] = bits(Xo, ycur, W)
            # identity control: the same forced read, but onto ANOTHER lexicon name (seeded); the difference is the
            # identity-specific part of what the forced read does for the target
            rngn = np.random.default_rng(3)
            oth = np.array([rngn.choice(NAME_IDS[NAME_IDS != t_]) for t_ in ycur])
            orc_other = {}
            for a in (0.5, 1.0):
                Xo = Xc.copy()
                Xo[:, D:] = (1 - a) * Xo[:, D:] + a * EMB[oth]
                orc_other[a] = bits(Xo, ycur, W)
            full = np.zeros(len(y), bool)
            full[idx] = True
            vec = lambda v: np.bincount(idx, v, minlength=len(y))  # noqa: E731
            key = f"{cond} on {'names class b (no the)' if target_mask is name_b else 'class a (same-sentence retrieval)'}"
            mm = mech[key] = {"tokens": int(len(idx)), "excluded_no_reachable_earlier_occurrence": int((~reach).sum())}
            for k, v in rows.items():
                mm[k] = mean_ci(meta, vec(v), full)
            mm["cost_S"] = mean_ci(meta, TOK["S"], full)
            mm["cost_cond"] = mean_ci(meta, TOK[cond], full)
            for a, v in orc.items():
                mm[f"cost_forced_mass_{a}"] = mean_ci(meta, vec(v), full)
                mm[f"forced_{a} - cond"] = contrast(meta, vec(v), TOK[cond], full)
            for a, v in orc_other.items():
                mm[f"cost_forced_other_name_{a}"] = mean_ci(meta, vec(v), full)
                mm[f"forced_{a}: target - other name (identity-specific)"] = contrast(meta, vec(orc[a]), vec(v), full)
            o1 = orc[1.0]
            tc = TOK[cond][idx]
            mm["share_oracle_read_below_1bit"] = float((o1 < 1).mean())
            mm["share_oracle_read_cheaper_than_cond"] = float((o1 < tc).mean())
            mm["share_mass_on_target_below_0.1"] = float((rows["mass_on_target"] < 0.1).mean())
            # failure taxonomy (descriptive): a failure = cost under the condition >= 4 bits
            fail = tc >= 4
            mm["failure_taxonomy (cost >= 4 bits)"] = {
                "failures": int(fail.sum()),
                "addressing (oracle read < 2 bits)": int((fail & (o1 < 2)).sum()),
                "reading/readout (oracle read >= 2 bits)": int((fail & (o1 >= 2)).sum()),
                "of addressing failures, target mass < 0.1": int((fail & (o1 < 2) & (rows["mass_on_target"] < 0.1)).sum())}
            log(f"   mech {key}: n {len(idx)}; mass on target {rows['mass_on_target'].mean():.3f} (uniform {rows['uniform_mass_on_target'].mean():.3f}); "
                f"END {rows['mass_on_END'].mean():.3f}; cross {rows['mass_cross_sentence'].mean():.3f}; cost S {TOK['S'][idx].mean():.3f}, "
                f"{cond} {tc.mean():.3f}, forced .25 {orc[0.25].mean():.3f}, .5 {orc[0.5].mean():.3f}, 1 {o1.mean():.3f}; other-name 1 {orc_other[1.0].mean():.3f}; taxonomy {mm['failure_taxonomy (cost >= 4 bits)']}")
        save()
res["seconds"] = time.time() - T0
save()
log(f"done in {time.time() - T0:.0f}s")
