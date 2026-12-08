"""EXPLORATORY (overnight 2026-12-02, QLM-GENERATION-DIAGNOSTIC, stories): can the models tell a multi-sentence story?
Prompts: the first sentence of each of STORY-CONTEXT-001's 82 dev stories (data/ts/story001/prompts.tsv; dev 0-999).
Each model writes 4 more sentences, one sample per story (seed 7000 + story).
  Q-LM BCh40 (100k; ckpt/day-100k-BCh40-pen-T, dev T*), through the engine CLI:
    reset   every new sentence starts afresh (an empty prompt): what a sentence-level model does by construction
    carry   the story so far is the prompt (sentences joined as text; the CLI cannot express the END token inside a
            prompt, so sentence boundaries are only the '.'): OUT OF DISTRIBUTION for a sentence-trained model
  TF-ATT-1 / TF-ATT-4 sentence-trained (S, 100k, seeds 1-3, dev T*): reset, and carry in the ST format
  TF-ATT-1 / TF-ATT-4 story-trained (ST, STORY-CONTEXT-001's llama-L1-nomlp{-H1}-story-b5-st5891-sel-100000-s1..3, T = 1)
    in their own format ([START] before each sentence, END closes a sentence): the in-distribution story reference.
Measures (fixed lexicons from data/ts/story001/lexicons.json; measurement only): if the first sentence names a lexicon
name, the share of generated sentences that mention it (name persistence) and that introduce a different lexicon name;
the share mentioning a pronoun; distinct-2 over the story; J1 bits per token of each generated sentence (the sentence
judge; sentence quality only). Raw stories and a blind set (key separate). No hand-coded story rules in any model.
Output: docs/stories/story-night/ and docs/tables/story-gen-night.json.
Prototype status: comparator or judge (neural, evaluation only); multi-sentence story generation; transformer
references; uses qlm-block::model, qlm-cli::block (CLI `qlm block`)."""
import json, math, os, random, subprocess, sys

os.environ.setdefault("AMEND", "")
sys.modules["torchvision"] = None
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen001 as g  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

OUT = "docs/stories/story-night"
os.makedirs(OUT, exist_ok=True)
g.LOG = "docs/tables/story-gen-night.log"
dev = g.read(f"{g.DIR}/dev.txt")
rows = [l.split("\t") for l in open("data/ts/story001/prompts.tsv").read().splitlines() if not l.startswith("#")]
FIRST = [dev[int(r[1])] for r in rows]
LEX = json.load(open("data/ts/story001/lexicons.json"))
NAMES, PRON = set(LEX["names"]), set(LEX["pronouns"]["female"]) | set(LEX["pronouns"]["male"])
PF, PM = set(LEX["pronouns"]["female"]), set(LEX["pronouns"]["male"])
FEM_CUE, MALE_CUE = set(LEX["female_cues"]), set(LEX["male_cues"])  # measurement only: the first sentence's gender cue
TT = json.load(open("docs/tables/explore/tf-temp.json"))["arms"]
NS, CAP = 4, 40


def qlm_sentence(ck, prompt, seed):
    args = [g.QLM, "block", "generate", ck, "--samples", "1", "--seed", str(seed), "--max", str(len(prompt) + CAP)]
    if prompt:
        args += ["--prompt", " ".join(prompt)]
    toks = subprocess.run(args, capture_output=True, text=True, check=True).stdout.split()
    assert toks[:len(prompt)] == prompt
    return toks[len(prompt):]


def qlm_story(ck, first, seed, carry):
    story = [first]
    for k in range(NS):
        prompt = [w for s in story for w in s] if carry else []
        story.append(qlm_sentence(ck, prompt, seed * 10 + k))
    return story


def load_any(name, heads, extra):
    g.vocab.extend(["<STORY_END>"] * extra)
    try:
        m = g.TF(1, heads, "mlp")
    finally:
        del g.vocab[len(g.vocab) - extra:]
    m.load_state_dict(torch.load(f"{g.DIR}/{name}.pt", map_location="cpu"), strict=True)
    return m.to(g.device).eval()


def tf_story(m, first, seed, T, carry):
    """carry: [START] s1 [START] s2 ... (the ST format); reset: [START] + the new sentence only."""
    gen = torch.Generator().manual_seed(seed)
    story = [first]
    with torch.no_grad():
        for _ in range(NS):
            ids = ([x for s in story for x in [g.BOS] + [g.index[w] for w in s]] if carry else []) + [g.BOS]
            cont = []
            while len(cont) < CAP:
                lg = g.predict(m, torch.tensor([ids], device=g.device))[0, -1].float().cpu()[:len(g.vocab)]
                nxt = torch.multinomial(F.softmax(lg / T, -1), 1, generator=gen).item()
                if nxt == g.EOS:
                    break
                ids.append(nxt)
                cont.append(g.vocab[nxt])
            story.append(cont)
    return story


_PMI = {}


def pmi_for(cell):
    """The trigger model's PMI (v6/trigger_night.py's estimator) from the cell's training stories."""
    if cell in _PMI:
        return _PMI[cell]
    import scipy.sparse as sp
    ex = qexp.Exp(cell, "story-gen-night-pmi")
    voc = [w for w, _ in sorted(ex.vocab.items(), key=lambda kv: kv[1])] if isinstance(ex.vocab, dict) else list(ex.vocab)
    END_, V1_ = len(voc), len(voc) + 1
    st_ = np.array([(w in LEX_STOP) or not any(c.isalpha() for c in w) for w in voc] + [True])
    NTR = {"10k": 10000, "100k": 100000}[cell]
    ch = [tuple(map(int, l.split("\t")[:3])) for l in open("data/ts/story001/train-100000-chunks.tsv").read().splitlines() if not l.startswith("#")]
    rh, chh, rc, cc, vc, lens, si = [], [], [], [], [], [], 0
    for story, first, n in ch:
        if first >= NTR:
            continue
        hist = set()
        for k in range(n):
            li = first + k
            if li >= NTR:
                break
            s_ = [w for w in ex.train[li] if w != END_]
            if hist:
                hl = sorted(hist); rh += [si] * len(hl); chh += hl
                cnt = {}
                for w in s_:
                    cnt[w] = cnt.get(w, 0) + 1
                rc += [si] * len(cnt); cc += list(cnt); vc += list(cnt.values()); lens.append(len(s_)); si += 1
            hist |= {w for w in s_ if not st_[w]}
    Hm = sp.csr_matrix((np.ones(len(rh)), (rh, chh)), shape=(si, V1_))
    Cm = sp.csr_matrix((np.asarray(vc, float), (rc, cc)), shape=(si, V1_))
    lens = np.asarray(lens, float)
    Co = (Hm.T @ Cm).tocoo()
    Nu = Hm.T @ lens
    Pw = np.asarray(Cm.sum(0)).ravel() / lens.sum()
    v = np.log((Co.data + 50.0 * Pw[Co.col]) / (Nu[Co.row] + 50.0)) - np.log(np.maximum(Pw[Co.col], 1e-300))
    keep = v > 0
    _PMI[cell] = (sp.csr_matrix((v[keep], (Co.row[keep], Co.col[keep])), shape=(V1_, V1_)), st_)
    return _PMI[cell]


def qlm_cache_story(ck, beta, first, seed, cell):
    """Q-LM + story cache: every sentence starts afresh at START (sentence-level block, native engine states via
    BlockModel.states), and the readout's logits gain beta_c / beta_s * log(1 + n_w) for words w in the story's earlier
    sentences (v6/cache_night.py's mechanism; beta fitted there on dev 0-999 with T = 1; here applied to the dev-T*
    readout). Sampling in numpy from the engine's states."""
    import ckpt as ck_
    if ck not in _CK:
        man, arr, voc = ck_.load(ck)
        _CK[ck] = (qexp_qlm.BlockModel(ck), arr["w"], voc)
    mc, W, voc = _CK[ck]
    widx = {w: i for i, w in enumerate(voc)}
    END_ = len(voc)
    stop = np.array([(w in LEX_STOP) or not any(c.isalpha() for c in w) for w in voc] + [True])
    rng = np.random.default_rng(seed)
    story, hist = [first], {}
    for w in first:
        if w in widx:
            hist[widx[w]] = hist.get(widx[w], 0) + 1
    for _ in range(NS):
        ids = []
        gtrig = None
        if len(beta) > 2:
            PM_, st_ = pmi_for(cell)
            trig = [w for w in hist if not st_[w]]
            if trig:
                gtrig = np.asarray(PM_[trig].mean(0)).ravel()
        while len(ids) < CAP:
            X, _ = mc.states([ids + [END_]])
            z = np.r_[np.asarray(X)[-1], 1.0] @ W
            if hist:
                ws = np.fromiter(hist.keys(), int, len(hist))
                cnt_ = np.fromiter(hist.values(), float, len(hist))
                z[ws] += np.where(stop[ws], beta[1], beta[0]) * (np.full(len(ws), math.log(2.0)) if len(beta) > 3 else np.log1p(cnt_))
            if len(beta) > 2 and gtrig is not None:
                z += beta[2] * gtrig
            z -= z.max()
            pr = np.exp(z)
            pr /= pr.sum()
            nxt = int(rng.choice(len(pr), p=pr))
            if nxt == END_:
                break
            ids.append(nxt)
        story.append([voc[i] for i in ids])
        for i in ids:
            hist[i] = hist.get(i, 0) + 1
    return story


_CK = {}
LEX_STOP = set(LEX["stopwords"])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qexp  # noqa: E402  (the engine package from main: requirement 8; the legacy pyrepr build ignored the heads/1,
#                            values/1 and context-value/1 sections, so it is no longer forced here)

qexp_qlm = qexp.qlm
CB = {c: json.load(open(f"docs/tables/explore/cache-night-{c}.json"))["models"] for c in ("10k", "100k")}
ARMS = {"BCh40-reset": ("qlm", False), "BCh40-carry": ("qlm", True)}
ARMS["BCh40-cache"] = ("qlmcache", "ckpt/day-100k-BCh40-pen-T", (CB["100k"]["BCh40"]["beta_content"], CB["100k"]["BCh40"]["beta_stop"]), "100k")
ARMS["H1@10-cache"] = ("qlmcache", "ckpt/ctx10k-H1@10-T", (CB["10k"]["H1@10"]["beta_content"], CB["10k"]["H1@10"]["beta_stop"]), "10k")
ARMS["H1@10-reset"] = ("qlmcache", "ckpt/ctx10k-H1@10-T", (0.0, 0.0), "10k")
TB = {c: json.load(open(f"docs/tables/explore/trigger-night-{c}.json"))["models"] for c in ("10k", "100k")}
ARMS["BCh40-cachetrig"] = ("qlmcache", "ckpt/day-100k-BCh40-pen-T", tuple(TB["100k"]["BCh40"][k] for k in ("beta_content", "beta_stop", "beta_trigger")), "100k")
TP = json.load(open("docs/tables/explore/trigger-night-100k-presence.json"))["models"]["BCh40"]
ARMS["BCh40-ctpres"] = ("qlmcache", "ckpt/day-100k-BCh40-pen-T", (TP["beta_content"], TP["beta_stop"], TP["beta_trigger"], "presence"), "100k")
ARMS["H1@10-cachetrig"] = ("qlmcache", "ckpt/ctx10k-H1@10-T", tuple(TB["10k"]["H1@10"][k] for k in ("beta_content", "beta_stop", "beta_trigger")), "10k")
for h in (1, 4):
    for s in (1, 2, 3):
        ARMS[f"TF-ATT-{h}-S-reset-s{s}"] = ("S", h, s, False)
        ARMS[f"TF-ATT-{h}-S-carry-s{s}"] = ("S", h, s, True)
        ARMS[f"TF-ATT-{h}-ST-s{s}"] = ("ST", h, s, True)
stories = {}
for a, spec in ARMS.items():
    path = f"{OUT}/{a}.jsonl"
    if os.path.exists(path):
        stories[a] = [json.loads(l) for l in open(path)]
        continue
    out = []
    if spec[0] == "qlmcache":
        for i, f in enumerate(FIRST):
            out.append(qlm_cache_story(spec[1], spec[2], f, 7000 + i, spec[3]))
    elif spec[0] == "qlm":
        for i, f in enumerate(FIRST):
            out.append(qlm_story("ckpt/day-100k-BCh40-pen-T", f, 7000 + i, spec[1]))
    else:
        kind, h, s, carry = spec
        stem = f"llama-L1-nomlp{'-H1' if h == 1 else ''}"
        name = f"{stem}-story-b5-st5891-sel-100000-s{s}" if kind == "ST" else f"{stem}-sel-100000-s{s}"
        m = load_any(name, h, 1 if kind == "ST" else 0)
        T = 1.0 if kind == "ST" else TT[f"TF-ATT-{h} 100000 s{s}"]["T_star"]
        for i, f in enumerate(FIRST):
            out.append(tf_story(m, f, 7000 + i, T, carry))
    with open(path, "w") as fh:
        for st in out:
            fh.write(json.dumps(st) + "\n")
    stories[a] = out
    g.log(f"{a}: {len(out)} stories")

judge = g.load_tf(g.JUDGE)


def measures(sts):
    persist, other, pron, d2, j1b, j1n, named, agree = [], [], [], [], 0.0, 0, 0, []
    recs = []
    for st in sts:
        first, gen_ = st[0], st[1:]
        nm = [w for w in first if w in NAMES]
        for s in gen_:
            recs.append({"prompt": [], "cont": s, "stopped": "end" if len(s) < CAP else "cap"})
        if nm:
            named += 1
            persist += [nm[0] in s for s in gen_]
            other += [any(w in NAMES and w not in nm for w in s) for s in gen_]
        pron += [any(w in PRON for w in s) for s in gen_]
        fem = any(w in FEM_CUE for w in first) and not any(w in MALE_CUE for w in first)
        mal = any(w in MALE_CUE for w in first) and not any(w in FEM_CUE for w in first)
        if fem or mal:
            want, other_ = (PF, PM) if fem else (PM, PF)
            for s in gen_:
                a_, b_ = sum(w in want for w in s), sum(w in other_ for w in s)
                if a_ + b_:
                    agree.append(a_ / (a_ + b_))
        words = [w for s in gen_ for w in s]
        bg = list(zip(words, words[1:]))
        d2.append(len(set(bg)) / max(len(bg), 1))
    jc = g.j1_costs(judge, recs)
    sc = g.j1_bits(jc, recs)
    j1b, j1n = sum(b for b, _ in sc), sum(n for _, n in sc)
    return {"stories": len(sts), "stories_with_named_protagonist": named, "name_persistence": float(np.mean(persist)) if persist else None,
            "introduces_other_name": float(np.mean(other)) if other else None, "mentions_pronoun": float(np.mean(pron)),
            "distinct_2": float(np.mean(d2)), "J1_bits_per_token": j1b / max(j1n, 1), "_persist": persist,
            "pronoun_gender_agreement": float(np.mean(agree)) if agree else None, "sentences_with_gendered_pronoun": len(agree)}


res = {"note": __doc__.split("\n")[0], "arms": {}}
groups = {a: [a] for a in ("BCh40-reset", "BCh40-carry", "BCh40-cache", "H1@10-cache", "H1@10-reset", "BCh40-cachetrig", "H1@10-cachetrig", "BCh40-ctpres")}
for h in (1, 4):
    for kind in ("S-reset", "S-carry", "ST"):
        groups[f"TF-ATT-{h}-{kind}"] = [f"TF-ATT-{h}-{kind}-s{s}" for s in (1, 2, 3)]
for gname, members in groups.items():
    sts = [st for a in members for st in stories[a]]
    r = measures(sts)
    p = np.asarray(r.pop("_persist"), float)
    if len(p):
        bs = [p[np.random.default_rng(k).integers(0, len(p), len(p))].mean() for k in range(2000)]
        r["name_persistence_ci95"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    res["arms"][gname] = r
    g.log(f"{gname}: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
rb = random.Random(42)
blind = []
for gname in ("BCh40-cache", "H1@10-cache", "BCh40-reset", "TF-ATT-1-ST", "TF-ATT-4-ST"):
    pool = [st for a in groups[gname] for st in stories[a]]
    for st in rb.sample(pool, 6):
        blind.append((gname, " / ".join(" ".join(s) for s in st)))
rb.shuffle(blind)
open(f"{OUT}/blind.txt", "w").write("".join(f"{i + 1:3d}. {t}\n\n" for i, (_, t) in enumerate(blind)))
json.dump({str(i + 1): a for i, (a, _) in enumerate(blind)}, open(f"{OUT}/blind-key.json", "w"), indent=0)
json.dump(res, open("docs/tables/story-gen-night.json", "w"), indent=1)
g.log("done")
