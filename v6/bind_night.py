"""EXPLORATORY (identity and binding session 2026-12-02 08:10Z-09:40Z; BIND-001 / BIND-ORACLE-001 / BIND-LEARN-001 /
IDENTITY-READ-001 screening). Frozen sentence-level Q-LM models; nothing here refits a readout.
Models: 10k K0 (t10-BC) and H1@10 (ctx10k); 100k BCh40 and H1@10 (ctx100k). Choices (betas, lambdas) on dev 0-999 only;
select (dev 1000-2999) is read. Lexicons (data-ts/story001/lexicons.json: names, gendered pronouns, gender cues) are used
ONLY to build diagnostics and evaluation masks, and to define the ORACLE features (labelled as oracles); no learned
arm uses them.
Part A  BIND-001: minimal pairs with the same words and different relationships, scored by the model's own next-word
        logits. "Query sensitivity" = the change in the correct-minus-wrong margin when only the query entity changes;
        a lexical or positional heuristic scores 0 on it. Also the frozen attention's mass on the correct vs wrong
        attribute/entity position (addressing) and the identity read c(correct) - c(wrong).
Part B  BIND-ORACLE / BIND-LEARN on the protocol's select story chunks (STORY-CONTEXT-001 tokens), on top of the
        night's cache + trigger memory (v6/trigger_night.py): oracle = boost the pronoun set of the story's majority
        pronoun gender (from the whole chunk, i.e. future information: an oracle), controls flipped / shuffled across
        stories. Learned arms (no lexicon): trigger by max PMI over the history instead of the mean (one salient
        associate wins), and a recency-weighted trigger (lambda^sentence distance).
Part C  IDENTITY-READ: pointer read c_t(w) = sum_j alpha_tj 1[w_j = w] from the frozen attention, mixed as a normalised
        mixture p = (1 - lam) p_model + lam c_t. Controls: uniform weights over the read positions, weights shuffled
        within each query, and forced-correct routing (all mass on earlier occurrences of the target: an oracle).
Part D  learned statistical copy pointer rho(current word, earlier word) (see part_d's docstring).
Part B options (env, all learned and lexicon-free): BIND_STOPTRIG=1 earlier-sentence stopwords as trigger sources;
BIND_CLASSES=emb 64 k-means classes of the PPMI-SVD word vectors for the class-preserving trigger; BIND_GK2 which
trigger feeds it (stop, stopmax, stoplast = previous sentence only); BIND_SIGNED=1 keep negative PMI (no clipping).
Prototype status (AGENTS.md): Python prototypes for discovery only; no qlm module implements these mechanisms. The
attention and readout come from the qlm engine (.so, recorded in the table's "engine" field).
Usage: python3 v6/bind_night.py 10k|100k [A B C D]. Output docs/tables/explore/bind-night-<cell>.json.
Prototype status: mechanism prototype; binding: max-PMI and recency-weighted triggers, identity pointer-read
mixture, learned copy pointer -> not ported; parity: none."""
import json, math, os, sys, time

import numpy as np
from scipy.optimize import minimize, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = sys.argv[1]
PARTS = set(sys.argv[2:]) or {"A", "B", "C"}
ARGS = {"10k": ["--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000"], "100k": ["--d", "64", "--rep", "100000", "--att", "15000", "--ro", "15000"]}[CELL]
sys.argv = ["lcurve.py", "--tag", f"bind-night-{CELL}"] + ARGS + ["--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v5"))
np_attend, np_split, np_pairs, EMB = G["attend"], G["split"], G["pairs"], G["EMB"]
import native  # noqa: E402

MAN = native.install(G, splits=("fit", "sel", "ro"), check=False)
e, DATA, V, D, states = (G[k] for k in ("e", "DATA", "V", "D", "states"))
END, V1 = V, V + 1
vocab = [w for w, _ in sorted(e.vocab.items(), key=lambda kv: kv[1])] if isinstance(e.vocab, dict) else list(e.vocab)
IX = {w: i for i, w in enumerate(vocab)}
LEX = json.load(open("data-ts/story001/lexicons.json"))
STOP = set(LEX["stopwords"]) | {w for w in vocab if not any(ch.isalpha() for ch in w)}
is_stop = np.array([w in STOP for w in vocab] + [True])
PF = [IX[w] for w in LEX["pronouns"]["female"] if w in IX]
PM = [IX[w] for w in LEX["pronouns"]["male"] if w in IX]
PRON = np.array(PF + PM)
res = {"note": __doc__.split("\n")[0], "cell": CELL, "engine": MAN.get("engine_module"), "A": {}, "B": {}, "C": {}}
OUT = f"docs/tables/explore/bind-night-{CELL}.json"


def save():  # merge at save time: parts may run as separate concurrent processes
    cur = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for k in res:
        if isinstance(res[k], dict):
            if res[k]:
                cur[k] = res[k]
        else:
            cur[k] = res[k]
    json.dump(cur, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)


# ---------------------------------------------------------------- models
def build_models():
    import hmm as hmmmod, qexp
    out = {}
    if CELL == "10k":
        p, Wb, hm, nro, Wh = np.load("runs/explore/t10-BC-p.npy"), np.load("runs/explore/t10-BC-W.npy"), "data-ts/hmm-10000-50.npz", 10000, "runs/explore/ctx10k-H1@10-W.npy"
        bname = "K0"
    else:
        p, Wb, hm, nro, Wh = np.load("runs/day100k/BCh-p.npy"), np.load("runs/day100k/BCh40-W.npy"), "data-ts/hmm-100000-50.npz", 15000, "runs/explore/ctx100k-H1@10-W.npy"
        bname = "BCh40"
    H = hmmmod.HMM.load(hm, qexp.core.wid)
    L = np.log(np.maximum(H.A @ H.E, 1e-300))
    L -= L.mean(0, keepdims=True)
    U_, S_, _ = np.linalg.svd(L, full_matrices=False)
    P = U_[:, :32] * S_[:32]
    base_rms = float(np.sqrt((states(DATA["ro"], p) ** 2).mean(0)).mean())

    def roles(seqs):
        r = []
        for s in seqs:
            post = np.asarray(H.forward(s)[0])
            r.extend([post[t - 1] if t > 0 else np.zeros(H.E.shape[0]) for t in range(len(s))])
        return np.asarray(r) @ P

    Rro = roles(e.train[:nro])
    mu = Rro.mean(0)
    scl = base_rms / float(np.sqrt(((Rro - mu) ** 2).mean(0)).mean())
    W1 = np.load(Wh)

    def np_states(d_):
        return np.hstack([EMB[d_["cur"]], np_attend(d_, *np_split(p))[1]])

    out[bname] = dict(p=p, split=lambda k: np.hstack([states(DATA[k], p), np.ones((DATA[k]["n"], 1))]) @ Wb,
                      seqs=lambda seqs, d_: np.hstack([np_states(d_), np.ones((d_["n"], 1))]) @ Wb)
    SRC = {"fit": e.fit, "sel": e.sel}
    out["H1@10"] = dict(p=p, split=lambda k: np.hstack([states(DATA[k], p), (roles(SRC[k]) - mu) * scl, np.ones((DATA[k]["n"], 1))]) @ W1,
                        seqs=lambda seqs, d_: np.hstack([np_states(d_), (roles(seqs) - mu) * scl, np.ones((d_["n"], 1))]) @ W1)
    return out


MODELS = build_models()


def boot_mean(x, groups=None, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    if groups is None:
        bs = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    else:
        ug = np.unique(groups)
        gi = np.searchsorted(ug, groups)
        ss, sc = np.bincount(gi, x, minlength=len(ug)), np.bincount(gi, minlength=len(ug)).astype(float)
        B = rng.integers(0, len(ug), size=(n, len(ug)))
        bs = ss[B].sum(1) / sc[B].sum(1)
    return {"mean": float(x.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "n": int(len(x))}


# ---------------------------------------------------------------- Part A: minimal pairs
def part_a():
    names = [w for w in LEX["names"] if w in IX and w not in ("the", "blue", "mr")]
    cnt = LEX["names_counts"]
    common = [w for w in names if cnt.get(w, 0) >= 20]
    rare = [w for w in names if cnt.get(w, 0) < 20]
    ATTR = [("red", "blue"), ("big", "small"), ("happy", "sad"), ("green", "yellow"), ("old", "new")]
    OBJ = ["ball", "hat", "box", "car", "toy"]
    ATTR = [a for a in ATTR if all(w in IX for w in a)]
    OBJ = [o for o in OBJ if o in IX]
    ANIM = [(a, b) for a, b in (("dog", "cat"), ("cat", "bird"), ("dog", "bird"), ("bunny", "fox"), ("bear", "dog")) if a in IX and b in IX]
    rng = np.random.default_rng(1)
    fam = {}
    # F1 attribute ownership: "A had a X1 O and B had a X2 O and Q liked the __" ; answer X1 if Q = A else X2
    items = []
    for _ in range(240):
        A, B = rng.choice(names, 2, replace=False)
        x1, x2 = ATTR[rng.integers(len(ATTR))]
        if rng.random() < 0.5:
            x1, x2 = x2, x1
        o = OBJ[rng.integers(len(OBJ))]
        pre = f"{A} had a {x1} {o} and {B} had a {x2} {o} and".split()
        items.append(dict(qA=pre + [A, "liked", "the"], qB=pre + [B, "liked", "the"], c1=x1, c2=x2, A=A, B=B, pos1=4 - 1 + 0, rare=A in rare or B in rare))
    fam["attribute ownership"] = items
    # F2 recipient: "A gave B a O and then Q said thank you to __" ; Q = B -> A ; Q = A -> B
    items = []
    for _ in range(240):
        A, B = rng.choice(names, 2, replace=False)
        o = OBJ[rng.integers(len(OBJ))]
        pre = f"{A} gave {B} a {o} and then".split()
        items.append(dict(qA=pre + [B, "said", "thank", "you", "to"], qB=pre + [A, "said", "thank", "you", "to"], c1=A, c2=B, A=A, B=B, rare=A in rare or B in rare))
    fam["source / recipient"] = items
    # F3 relationship direction (same words): "the X chased the Y and then the Y ran away from the __" -> X ; "... the X ran after the __" -> Y
    items = []
    for _ in range(120):
        X, Y = ANIM[rng.integers(len(ANIM))]
        if rng.random() < 0.5:
            X, Y = Y, X
        pre = f"the {X} chased the {Y} and then the".split()
        items.append(dict(qA=pre + [Y, "ran", "away", "from", "the"], qB=pre + [X, "ran", "away", "from", "the"], c1=X, c2=Y, A=X, B=Y, rare=False))
    fam["relationship direction"] = items
    # F4 pronoun from a gender cue bound to a name: "there was a little girl|boy named A . <next sentence> __" is cross-sentence;
    # within one sentence: "A was a little girl|boy and every day __" ; answer she / he
    items = []
    for _ in range(240):
        A = names[rng.integers(len(names))]
        items.append(dict(qA=f"{A} was a little girl and every day".split(), qB=f"{A} was a little boy and every day".split(), c1="she", c2="he", A=A, B=A, rare=A in rare))
    fam["pronoun from a cue"] = items
    # F5 two entities with cues: "the girl and the boy played and then the girl|boy said that __" -> she|he (cue repeated: the query entity's gender)
    items = []
    for _ in range(60):
        o = ["played", "ran", "danced", "jumped"][rng.integers(4)]
        if o not in IX:
            o = "played"
        items.append(dict(qA=f"the girl and the boy {o} and then the girl said that".split(), qB=f"the girl and the boy {o} and then the boy said that".split(), c1="she", c2="he", A="girl", B="boy", rare=False))
    fam["pronoun, two entities"] = items
    # transmission controls (no binding needed: only one candidate is in the prefix)
    items = []
    for _ in range(240):
        A = names[rng.integers(len(names))]
        x1, x2 = ATTR[rng.integers(len(ATTR))]
        o = OBJ[rng.integers(len(OBJ))]
        items.append(dict(qA=f"{A} had a {x1} {o} and {A} liked the".split(), qB=f"{A} had a {x2} {o} and {A} liked the".split(), c1=x1, c2=x2, A=A, B=A, rare=False))
    fam["CONTROL attribute transmission (one entity)"] = items
    items = []
    for _ in range(60):
        o = ["played", "ran", "danced", "jumped"][rng.integers(4)]
        items.append(dict(qA=f"the girl {o} in the park and then".split(), qB=f"the boy {o} in the park and then".split(), c1="she", c2="he", A="girl", B="boy", rare=False))
    fam["CONTROL pronoun from a cue (one entity)"] = items
    out = {}
    for fname, items in fam.items():
        items = [it for it in items if all(w in IX for w in it["qA"] + it["qB"] + [it["c1"], it["c2"]])]
        seqs = []
        for it in items:
            seqs += [[IX[w] for w in it["qA"]] + [IX[it["c1"]]], [IX[w] for w in it["qB"]] + [IX[it["c2"]]]]
        d_ = np_pairs(seqs)
        last = np.cumsum([len(s) for s in seqs]) - 1  # the slot position (predicting the appended answer)
        c1 = np.array([IX[it["c1"]] for it in items])
        c2 = np.array([IX[it["c2"]] for it in items])
        rare = np.array([it["rare"] for it in items])
        rec = {"items": len(items), "example": " ".join(items[0]["qA"]) + " __ -> " + items[0]["c1"]}
        for mname, M in MODELS.items():
            Z = M["seqs"](seqs, d_)[last]
            mA = Z[0::2, :][np.arange(len(items)), c1] - Z[0::2, :][np.arange(len(items)), c2]  # query A: c1 correct
            mB = Z[1::2, :][np.arange(len(items)), c1] - Z[1::2, :][np.arange(len(items)), c2]  # query B: c2 correct
            sens = (mA - mB) / 2
            r = {"query_sensitivity_logits": boot_mean(sens), "both_correct": float(np.mean((mA > 0) & (mB < 0))),
                 "correct_A": float(np.mean(mA > 0)), "correct_B": float(np.mean(mB < 0))}
            if rare.any() and (~rare).any():
                r["query_sensitivity_rare_names"] = boot_mean(sens[rare])
                r["query_sensitivity_common_names"] = boot_mean(sens[~rare])
            rec[mname] = r
        # addressing: attention mass on positions holding c1 vs c2 at the slot (base model's attention; same p for both)
        al, _ = np_attend(d_, *np_split(list(MODELS.values())[0]["p"]))
        slotset = set(last.tolist())
        idm = np.array([p_ in slotset for p_ in d_["pos"]])
        pos_of = {int(s): i for i, s in enumerate(last)}
        mass = np.zeros((len(seqs), 2))
        for a_, pp, kk in zip(al[idm], d_["pos"][idm], d_["k"][idm]):
            i = pos_of[int(pp)]
            it = i // 2
            if kk == c1[it]:
                mass[i, 0] += a_
            elif kk == c2[it]:
                mass[i, 1] += a_
        dA = mass[0::2, 0] - mass[0::2, 1]
        dB = mass[1::2, 0] - mass[1::2, 1]
        rec["attention"] = {"identity_read_sensitivity c(c1)-c(c2)": boot_mean((dA - dB) / 2), "mass_on_answers": float(mass.sum(1).mean()),
                            "addresses_correct_A": float(np.mean(dA > 0)), "addresses_correct_B": float(np.mean(dB < 0))}
        out[fname] = rec
        print(f"[A] {fname}: " + json.dumps({k: (v if not isinstance(v, dict) else {kk: (vv['mean'] if isinstance(vv, dict) else vv) for kk, vv in v.items()}) for k, v in rec.items()}), flush=True)
    res["A"] = out
    save()


# ---------------------------------------------------------------- shared: story tokens and the trigger PMI
def trigger_pmi(stop_sources=False):
    import scipy.sparse as sp
    NTR = {"10k": 10000, "100k": 100000}[CELL]
    ch = [tuple(map(int, l.split("\t")[:3])) for l in open("data-ts/story001/train-100000-chunks.tsv").read().splitlines() if not l.startswith("#")]
    rows_h, cols_h, rows_c, cols_c, vals_c, lens = [], [], [], [], [], []
    si = 0
    for story, first, n in ch:
        if first >= NTR:
            continue
        hist = set()
        for k in range(n):
            li = first + k
            if li >= NTR:
                break
            s_ = [w for w in e.train[li] if w != END]
            if hist:
                hl = sorted(hist)
                rows_h += [si] * len(hl); cols_h += hl
                cnt = {}
                for w in s_:
                    cnt[w] = cnt.get(w, 0) + 1
                rows_c += [si] * len(cnt); cols_c += list(cnt); vals_c += list(cnt.values())
                lens.append(len(s_))
                si += 1
            hist |= {w for w in s_ if (is_stop[w] if stop_sources else not is_stop[w])}
    Hm = sp.csr_matrix((np.ones(len(rows_h)), (rows_h, cols_h)), shape=(si, V1))
    Cm = sp.csr_matrix((np.asarray(vals_c, float), (rows_c, cols_c)), shape=(si, V1))
    lens = np.asarray(lens, float)
    Co = (Hm.T @ Cm).tocoo()
    Nu = Hm.T @ lens
    Pw = np.asarray(Cm.sum(0)).ravel() / lens.sum()
    k = 50.0
    pmi = np.log((Co.data + k * Pw[Co.col]) / (Nu[Co.row] + k)) - np.log(np.maximum(Pw[Co.col], 1e-300))
    keep = pmi > 0
    if stop_sources and os.environ.get("BIND_SIGNED") == "1":  # learned, signed: keep negative evidence (no clipping at 0)
        keep = np.isfinite(pmi)
    return sp.csr_matrix((pmi[keep], (Co.row[keep], Co.col[keep])), shape=(V1, V1))


def part_b():
    PMI = trigger_pmi()
    STOPTRIG = os.environ.get("BIND_STOPTRIG") == "1"  # learned: earlier-sentence STOPWORDS (incl. pronouns) as trigger sources
    PMI2 = trigger_pmi(stop_sources=True) if STOPTRIG else None
    meta = dict(np.load("data-ts/story001/select-tokens.npz"))

    def story_tokens(split):
        if split == "sel":
            lines0, sents = 1000, e.sel
            chunks = [tuple(map(int, l.split("\t")[:3])) for l in open("data-ts/story001/select-chunks.tsv").read().splitlines()[1:]]
        else:
            lines0, sents = 0, e.fit
            chunks = [tuple(map(int, l.split("\t"))) for l in open("data-ts/story001/prompts.tsv").read().splitlines() if not l.startswith("#")]
        off = np.cumsum([0] + [len(s) for s in sents])
        rows, labels = [], []
        for ci, (story, first, n) in enumerate(chunks):
            hist, hsent = {}, {}
            lines = [first + k - lines0 for k in range(n) if 0 <= first + k - lines0 < len(sents)]
            allw = [w for li in lines for w in sents[li]]
            nf, nm = sum(w in PF for w in allw), sum(w in PM for w in allw)
            labels.append(1 if nf > nm else (-1 if nm > nf else 0))  # ORACLE label: the chunk's majority pronoun gender
            for k, li in enumerate(lines):
                s = sents[li]
                trig = [w for w in hist if not is_stop[w]]
                gs = {}
                if trig:
                    Mt = PMI[trig]
                    gs["mean"] = np.asarray(Mt.mean(0)).ravel()
                    gs["max"] = Mt.max(0).toarray().ravel()
                    dist = np.array([k - hsent[w] for w in trig], float)
                    for lam in (0.3, 0.6):
                        wts = lam ** (dist - 1)
                        gs[f"recency {lam}"] = np.asarray(Mt.T @ (wts / wts.sum())).ravel()
                strig = [w for w in hist if is_stop[w] and w != END]
                if STOPTRIG and trig:
                    gs["stop"] = np.asarray(PMI2[strig].mean(0)).ravel() if strig else np.zeros(V1)
                    gs["stopmax"] = PMI2[strig].max(0).toarray().ravel() if strig else np.zeros(V1)
                    sl = [w for w in strig if hsent.get(w) == k - 1]  # stopword sources from the previous sentence only (recency slot)
                    gs["stoplast"] = np.asarray(PMI2[sl].mean(0)).ravel() if sl else np.zeros(V1)
                h_ = dict(hist)
                for t in range(len(s)):
                    rows.append((int(off[li] + t), ci, h_, gs))
                for w in s:
                    if w != END:
                        hist[w] = hist.get(w, 0) + 1
                        hsent[w] = k
        return rows, np.array(labels)

    R = {k: story_tokens(k) for k in ("fit", "sel")}
    GK = ["mean"] if os.environ.get("BIND_STOPTRIG") == "1" and (not os.environ.get("BIND_CLASSES") or os.environ.get("BIND_GK2")) else ["mean", "max"]  # recency-weighted triggers (0.3, 0.6) lost to the mean on 10k dev (run log runs/bind/bind10k-B.log); dropped for time
    import hmm as hmmmod, qexp
    Hh = hmmmod.HMM.load({"10k": "data-ts/hmm-10000-50.npz", "100k": "data-ts/hmm-100000-50.npz"}[CELL], qexp.core.wid)
    KH, VE = Hh.E.shape
    CLS = np.arange(V1) + KH  # each word its own class unless the HMM assigns it
    CLS[:min(VE, V1)] = np.argmax(Hh.E[:, :min(VE, V1)] * Hh.pi[:, None] if np.ndim(Hh.pi) == 1 else Hh.E[:, :min(VE, V1)], 0)
    if os.environ.get("BIND_CLASSES") == "emb":  # learned, lexicon-free: 64 k-means classes of the (statistical PPMI-SVD) word vectors
        Xw = EMB[:V1] / np.maximum(np.linalg.norm(EMB[:V1], axis=1, keepdims=True), 1e-12)
        rk_ = np.random.default_rng(0)
        Cn = Xw[rk_.choice(len(Xw), 64, replace=False)]
        for _ in range(25):
            asg = np.argmax(Xw @ Cn.T, 1)
            for j in range(64):
                if (asg == j).any():
                    v_ = Xw[asg == j].mean(0)
                    Cn[j] = v_ / max(np.linalg.norm(v_), 1e-12)
        CLS = np.argmax(Xw @ Cn.T, 1)
    print("[B] classes (diagnostic): " + json.dumps({vocab[w]: int(CLS[w]) for w in list(PF) + list(PM)}), flush=True)
    out = {}
    for mname, M in MODELS.items():
        PP = {}
        for k in ("fit", "sel"):
            rows, lab = R[k]
            idx = np.array([r[0] for r in rows])
            Zf = M["split"](k)[idx]
            ys = DATA[k]["y"][idx]
            shuf = lab[np.random.default_rng(3).permutation(len(lab))]
            pp = []
            for i, (_, ci, hist, gs) in enumerate(rows):
                z = Zf[i]
                m = float(z.max())
                ez_all = np.exp(z - m)
                S = float(ez_all.sum())
                y = int(ys[i])
                ws = np.fromiter(hist.keys(), int, len(hist))
                sup = np.union1d(np.union1d(ws, PRON), np.flatnonzero(gs["max"]) if gs else []).astype(int)
                if "stop" in gs:
                    sup = np.union1d(sup, np.flatnonzero(gs["stop"])).astype(int)
                    sup = np.union1d(sup, np.flatnonzero(gs["stopmax"])).astype(int)
                    sup = np.union1d(sup, np.flatnonzero(gs["stoplast"])).astype(int)
                cvec = np.zeros(len(sup))
                if len(ws):
                    cvec[np.searchsorted(sup, ws)] = np.log1p(np.fromiter(hist.values(), float, len(hist)))
                gm = {g: (gs[g][sup] if g in gs else np.zeros(len(sup))) for g in GK + (["stop", "stopmax", "stoplast"] if STOPTRIG else [])}
                fem, mal = np.isin(sup, PF).astype(float), np.isin(sup, PM).astype(float)
                L, Ls = lab[ci], shuf[ci]
                orc = {"oracle": fem * (L == 1) + mal * (L == -1), "oracle flipped": fem * (L == -1) + mal * (L == 1),
                       "oracle shuffled": fem * (Ls == 1) + mal * (Ls == -1)}
                ypron = y in PF or y in PM
                # class masses of the target's class: the pronoun set (oracle) and the HMM class (learned)
                cls_o = (fem + mal) > 0 if ypron else np.zeros(len(sup), bool)
                sco = float(ez_all[PRON].sum()) if ypron else 0.0
                cls_h = CLS[sup] == CLS[y]
                sch = float(ez_all[CLS == CLS[y]].sum())
                pp.append((m, S, float(z[y]), ez_all[sup], cvec, is_stop[sup], gm, orc, sup == y, cls_o, sco, cls_h, sch))
            PP[k] = (pp, ys)

        def bits(pp, bc, bs, bt, gkey, ob, okey, within=False, b2=0.0, gk2=None):
            """cache + trigger bump; then either an additive oracle bump (within=False) or a class-preserving
            reallocation inside the target's class (oracle: the pronoun set; b2/gk2: learned HMM class + trigger)."""
            o = np.empty(len(pp))
            for i, (m, S, zy, ez, c, st, gm, orc, isy, cls_o, sco, cls_h, sch) in enumerate(pp):
                bump = np.where(st, bs, bc) * c + bt * gm[gkey]
                if okey and not within:
                    bump = bump + ob * orc[okey]
                eb = ez * np.expm1(bump)
                S2 = S + eb.sum()
                v = (m + math.log(S2) - zy - bump[isy].sum()) / math.log(2)
                for (h, cm, sc) in (((ob * orc[okey]) if (okey and within) else None, cls_o, sco), ((b2 * gm[gk2]) if gk2 else None, cls_h, sch)):
                    if h is None or not cm.any():
                        continue
                    MC = (sc + eb[cm].sum()) / S2
                    pv = ez[cm] * np.exp(bump[cm]) / S2
                    den = MC + (pv * np.expm1(h[cm])).sum()
                    v -= (h[isy].sum() + math.log(MC) - math.log(den)) / math.log(2)
                o[i] = v
            return o

        rec = {}
        ysel = PP["sel"][1]
        selrows = R["sel"][0]
        ci_sel = np.array([r[1] for r in selrows])
        pron = np.isin(ysel, PRON)
        later = np.array([len(r[2]) > 0 for r in selrows])
        base = bits(PP["sel"][0], 0, 0, 0, "mean", 0, None)
        arms = {}
        x0 = np.array([2.9, 0.45, 1.2]) if CELL == "10k" else np.array([2.6, 0.4, 1.5])  # near the 10k / 100k optima of the first pass
        for gk in GK:
            f = lambda b: float(bits(PP["fit"][0], b[0], b[1], b[2], gk, 0, None).mean())  # noqa: E731
            o = minimize(f, x0, method="L-BFGS-B", bounds=[(-2, 5), (-2, 5), (-2, 10)], options={"maxiter": 15})
            arms[f"cache + trigger ({gk})"] = dict(b=o.x, gk=gk)
            print(f"[B] fitted {gk}: {o.x} dev {o.fun:.4f} ({o.nfev} evaluations)", flush=True)
        bc, bs, bt = arms["cache + trigger (mean)"]["b"]
        for okey in (("oracle", "oracle shuffled") if STOPTRIG else ("oracle", "oracle flipped", "oracle shuffled")):
            for within in ((True,) if STOPTRIG else (False, True)):
                f = lambda ob: float(bits(PP["fit"][0], bc, bs, bt, "mean", ob, okey, within).mean())  # noqa: E731
                ob = minimize_scalar(f, bounds=(0, 8), method="bounded").x
                arms[f"cache + trigger (mean) + {okey}{' (within pronouns)' if within else ' (additive)'}"] = dict(b=np.array([bc, bs, bt]), gk="mean", ob=ob, okey=okey, within=within)
                print(f"[B] {okey} within={within}: beta {ob:.3f}", flush=True)
        if STOPTRIG:
            arms = {k_: v_ for k_, v_ in arms.items() if k_ in ("cache + trigger (mean)", "cache + trigger (mean) + oracle (within pronouns)", "cache + trigger (mean) + oracle shuffled (within pronouns)")}
        for gk2 in ((os.environ.get("BIND_GK2", "stop mean max").split() if os.environ.get("BIND_CLASSES") else ("stop",)) if STOPTRIG else ("mean", "max")):
            f = lambda b2: float(bits(PP["fit"][0], bc, bs, bt, "mean", 0, None, False, b2, gk2).mean())  # noqa: E731
            b2 = minimize_scalar(f, bounds=(0, 10), method="bounded").x
            arms[f"cache + trigger (mean) + class-preserving trigger ({gk2}; {os.environ.get("BIND_CLASSES", "HMM")} classes, learned)"] = dict(b=np.array([bc, bs, bt]), gk="mean", b2=b2, gk2=gk2)
            print(f"[B] class-preserving {gk2}: beta {b2:.3f}", flush=True)
        tok = {"no memory": base}
        for a, A_ in arms.items():
            b = A_["b"]
            tok[a] = bits(PP["sel"][0], b[0], b[1], b[2], A_["gk"], A_.get("ob", 0.0), A_.get("okey"), A_.get("within", False), A_.get("b2", 0.0), A_.get("gk2"))
            rec[a] = {"betas": [float(x) for x in b], "extra_beta": float(A_.get("ob", A_.get("b2", 0.0))), "select_bits": float(tok[a].mean())}

        ref = "cache + trigger (mean)"
        for a in tok:
            if a in (ref,):
                continue
            d = tok[a] - tok[ref]
            rec.setdefault(a, {})["vs cache + trigger (mean)"] = {"overall": boot_mean(d, ci_sel), "pronoun targets": boot_mean(d[pron], ci_sel[pron]),
                                                                  "pronouns, sentence index >= 2": boot_mean(d[pron & later], ci_sel[pron & later])}
        out[mname] = rec
        print(f"[B] {mname}: " + json.dumps({a: (r.get("select_bits"), r.get("extra_beta"), {k: v["mean"] for k, v in r.get("vs cache + trigger (mean)", {}).items()}) for a, r in rec.items()}), flush=True)
    res["B" + ("_stoptrig" if STOPTRIG else "") + ("_" + os.environ["BIND_CLASSES"] if os.environ.get("BIND_CLASSES") else "") + ("_" + os.environ["BIND_GK2"] if os.environ.get("BIND_GK2") else "") + ("_signed" if os.environ.get("BIND_SIGNED") == "1" else "")] = out
    save()


# ---------------------------------------------------------------- Part C: identity read
def part_c():
    out = {}
    rng = np.random.default_rng(5)
    for mname, M in MODELS.items():
        recs = {}
        cache = {}
        for k in ("fit", "sel"):
            d_ = DATA[k]
            Z = M["split"](k)
            Z = Z - Z.max(1, keepdims=True)
            Pm = np.exp(Z)
            Pm /= Pm.sum(1, keepdims=True)
            y = d_["y"]
            py = Pm[np.arange(d_["n"]), y]
            al, _ = np_attend(d_, *np_split(M["p"]))
            pos, kk = d_["pos"], d_["k"]
            hit = (kk == y[pos]).astype(float)
            nread = np.bincount(pos, minlength=d_["n"]).astype(float)
            # shuffled weights within each query
            als = al.copy()
            for s0, s1 in zip(d_["starts"], np.r_[d_["starts"][1:], len(pos)]):
                als[s0:s1] = al[s0:s1][rng.permutation(s1 - s0)]
            uni = 1.0 / nread[pos]
            nh = np.bincount(pos, hit, minlength=d_["n"])
            cy = {"attention (identity read)": np.bincount(pos, al * hit, minlength=d_["n"]),
                  "uniform over read positions": np.bincount(pos, uni * hit, minlength=d_["n"]),
                  "attention shuffled within query": np.bincount(pos, als * hit, minlength=d_["n"]),
                  "forced-correct routing (oracle)": (nh > 0).astype(float)}
            # exact recall: among positions whose target was read, is the target the word with the largest identity mass?
            if k == "sel":
                best = {}
                for s0, s1 in zip(d_["starts"], np.r_[d_["starts"][1:], len(pos)]):
                    q = int(pos[s0])
                    if nh[q] == 0:
                        continue
                    agg = {}
                    for a_, w in zip(al[s0:s1], kk[s0:s1]):
                        agg[w] = agg.get(w, 0.0) + a_
                    best[q] = max(agg, key=agg.get) == y[q]
                recs["exact recall: target is the top identity in the read (eligible positions)"] = {"rate": float(np.mean(list(best.values()))), "eligible": len(best)}
                Pt_rank = (Pm > py[:, None]).sum(1)
                elig = nh > 0
                recs["model rank-0 rate on eligible positions (distributed readout)"] = float(np.mean(Pt_rank[elig] == 0))
            cache[k] = (py, cy, nh > 0)
        sel_eligible = cache["sel"][2]
        lines = np.repeat(np.arange(len(e.sel)), [len(s) for s in e.sel])
        isname = np.isin(DATA["sel"]["y"], [IX[w] for w in LEX["names"] if w in IX and w != "the"])
        base = -np.log2(cache["sel"][0])
        recs["select_bits_model"] = float(base.mean())
        for arm in cache["fit"][1]:
            pyf, cyf = cache["fit"][0], cache["fit"][1][arm]
            f = lambda lam: float(-np.log2((1 - lam) * pyf + lam * cyf).mean())  # noqa: E731
            lam = minimize_scalar(f, bounds=(0, 0.5), method="bounded").x
            b = -np.log2((1 - lam) * cache["sel"][0] + lam * cache["sel"][1][arm])
            d = b - base
            recs[arm] = {"lambda": float(lam), "select_bits": float(b.mean()), "change": boot_mean(d, lines),
                         "change on eligible (target read earlier in the sentence)": boot_mean(d[sel_eligible], lines[sel_eligible]),
                         "change on names, eligible": boot_mean(d[sel_eligible & isname], lines[sel_eligible & isname]) if (sel_eligible & isname).sum() > 5 else None,
                         "change on non-eligible": boot_mean(d[~sel_eligible], lines[~sel_eligible])}
            print(f"[C] {mname} {arm}: lam {lam:.4f}; select {b.mean():.4f} (model {base.mean():.4f}); eligible {recs[arm]['change on eligible (target read earlier in the sentence)']['mean']:+.3f}", flush=True)
        recs["eligible_share"] = float(sel_eligible.mean())
        out[mname] = recs
    res["C"] = out
    save()


# ---------------------------------------------------------------- Part D: learned statistical copy routing
def part_d():
    """BIND-LEARN / IDENTITY-READ, learned: a statistical pointer. From the readout split's sentences (DATA['ro'];
    no lexicon), estimate for every (current word c, earlier word k) pair the probability that the next word copies k:
        r(k)     = (copies of k + 1 * r0) / (reads of k + 1)                  (per-word copy propensity, backed off to r0)
        rho(c,k) = (copies of k after c + a r(k)) / (reads of k after c + a),  a = 5
    At position t: the copy gate g_t = 1 - prod_j (1 - rho_tj) over the read positions j, the copy distribution
    c_t(w) = sum_j rho_tj 1[k_j = w] / sum_j rho_tj, and p = (1 - beta g_t) p_model + beta g_t c_t, beta in [0, 1]
    fitted on dev 0-999. Arms: rho(c, k) (current-word-conditioned), r(k) only, and r(k) re-weighted by the frozen
    attention (rho' = r(k) * alpha * n_read, clipped to 1)."""
    out = {}
    dr = DATA["ro"]
    hit = (dr["k"] == dr["y"][dr["pos"]]).astype(float)
    cur = dr["cur"][dr["pos"]]
    r0 = hit.mean()
    nk = np.bincount(dr["k"], minlength=V1 + 1).astype(float)
    ck = np.bincount(dr["k"], hit, minlength=V1 + 1)
    rk = (ck + r0) / (nk + 1.0)
    key = (cur.astype(np.int64) + 1) * (V1 + 2) + dr["k"]
    uk, inv = np.unique(key, return_inverse=True)
    n_ck = np.bincount(inv).astype(float)
    c_ck = np.bincount(inv, hit)
    a = 5.0

    def rho_of(d_):
        kk = (d_["cur"][d_["pos"]].astype(np.int64) + 1) * (V1 + 2) + d_["k"]
        i = np.searchsorted(uk, kk)
        i = np.minimum(i, len(uk) - 1)
        found = uk[i] == kk
        n_ = np.where(found, n_ck[i], 0.0)
        c_ = np.where(found, c_ck[i], 0.0)
        return (c_ + a * rk[d_["k"]]) / (n_ + a)

    for mname, M in MODELS.items():
        recs = {"copy_rate_ro": float(r0), "pairs_ro": int(len(hit))}
        cache = {}
        for k in ("fit", "sel"):
            d_ = DATA[k]
            Z = M["split"](k)
            Z = Z - Z.max(1, keepdims=True)
            Pm = np.exp(Z)
            Pm /= Pm.sum(1, keepdims=True)
            y = d_["y"]
            py = Pm[np.arange(d_["n"]), y]
            del Pm, Z
            pos, kk = d_["pos"], d_["k"]
            h = (kk == y[pos]).astype(float)
            al, _ = np_attend(d_, *np_split(M["p"]))
            nread = np.bincount(pos, minlength=d_["n"]).astype(float)
            arms = {"rho(current word, earlier word)": rho_of(d_), "r(earlier word) only": rk[kk],
                    "r(earlier word) x attention": np.minimum(rk[kk] * al * nread[pos], 1.0)}
            res_k = {}
            for an, rho in arms.items():
                g = 1.0 - np.exp(np.bincount(pos, np.log1p(-np.minimum(rho, 0.999)), minlength=d_["n"]))
                cy = np.bincount(pos, rho * h, minlength=d_["n"]) / np.maximum(np.bincount(pos, rho, minlength=d_["n"]), 1e-300)
                res_k[an] = (g, cy)
                if k == "sel":
                    best = {}
                    nh = np.bincount(pos, h, minlength=d_["n"])
                    for s0, s1 in zip(d_["starts"], np.r_[d_["starts"][1:], len(pos)]):
                        q = int(pos[s0])
                        if nh[q] == 0:
                            continue
                        agg = {}
                        for a_, w in zip(rho[s0:s1], kk[s0:s1]):
                            agg[w] = agg.get(w, 0.0) + a_
                        best[q] = max(agg, key=agg.get) == y[q]
                    recs.setdefault(an, {})["exact recall: target is the top identity (eligible)"] = float(np.mean(list(best.values())))
            cache[k] = (py, res_k, np.bincount(pos, h, minlength=d_["n"]) > 0)
        lines = np.repeat(np.arange(len(e.sel)), [len(s) for s in e.sel])
        el = cache["sel"][2]
        isname = np.isin(DATA["sel"]["y"], [IX[w] for w in LEX["names"] if w in IX and w != "the"])
        base = -np.log2(cache["sel"][0])
        for an in cache["fit"][1]:
            pyf, (gf, cf) = cache["fit"][0], cache["fit"][1][an]
            f = lambda b: float(-np.log2((1 - b * gf) * pyf + b * gf * cf).mean())  # noqa: E731
            b = minimize_scalar(f, bounds=(0, 1), method="bounded").x
            gs, cs = cache["sel"][1][an]
            bb = -np.log2((1 - b * gs) * cache["sel"][0] + b * gs * cs)
            d = bb - base
            recs[an] |= {"beta": float(b), "select_bits": float(bb.mean()), "change": boot_mean(d, lines),
                         "change on eligible": boot_mean(d[el], lines[el]), "change on non-eligible": boot_mean(d[~el], lines[~el]),
                         "change on names, eligible": boot_mean(d[el & isname], lines[el & isname]) if (el & isname).sum() > 5 else None,
                         "mean gate on eligible / non-eligible": [float(gs[el].mean()), float(gs[~el].mean())]}
            print(f"[D] {mname} {an}: beta {b:.3f}; select {bb.mean():.4f} (model {base.mean():.4f}); change {d.mean():+.4f}; eligible {d[el].mean():+.3f}; "
                  f"non-eligible {d[~el].mean():+.4f}; exact recall {recs[an]['exact recall: target is the top identity (eligible)']:.3f}", flush=True)
        out[mname] = recs
    res["D"] = out
    save()


t0 = time.time()
for part, fn in (("A", part_a), ("C", part_c), ("D", part_d), ("B", part_b)):
    if part in PARTS:
        fn()
        print(f"part {part} done at {time.time() - t0:.0f}s", flush=True)
