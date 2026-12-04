"""EXPLORATORY (2026-12-03, GEN-BIND screening): measurement of v6/gen_bind.py's stories (evaluation only; no model
is trained or changed here, and nothing here feeds any Q-LM model).
Per generated story (3 sentences after a 2-sentence select prompt), with fixed lexicons (data/ts/story001/lexicons.json,
measurement only; names exclude "the", "blue", "mr"):
  identity  name recall (share of sentences mentioning a prompt name; prompts with a name), name intrusion (share of
            sentences mentioning a lexicon name absent from the prompt), name precision (prompt-name tokens / all
            name tokens), both names (2+-name prompts: both of the prompt's first two names reappear)
  pronouns  agreement (single-gender prompts: gendered pronoun tokens matching the prompt's gender, from its pronouns,
            else its exclusive gender cues), share of sentences with a gendered pronoun
  repetition  sentences with a repeated bigram, sentences that copy an earlier story sentence exactly, distinct-2 over
            the generated words, share of sentences hitting the 40-token cap, mean length
  quality   J1 bits per token of each sentence alone (the sentence judge: llama-100000-s1)
  coherence the story-trained TF-ATT-4 (llama-L1-nomlp-story-b5-st5891-sel-100000-s1; STORY-CONTEXT-001 ST, trained on
            training stories only, select held out) as an external judge: bits per token of each generated sentence
            given the story so far, and the gain over the same sentence alone (alone - in story; higher = the story
            makes the sentence more predictable). A proxy for coherence, not a human judgement.
Readings: arm - cache (the saturating-cache baseline), per-story means over the 8 samples, paired bootstrap over the
121 stories (10,000 resamples, seed 0); by prompt group (0 / 1 / 2+ names; mixed-gender prompts). The human
continuation is scored the same way as a reference. A blind reading set (key separate) is written.
Usage: python3 v6/gen_bind_score.py. Output: docs/tables/explore/gen-bind.json; docs/stories/gen-bind/blind*.
Prototype status: comparator or judge (neural, evaluation only); scores v6/gen_bind.py's generations with J1 and a
story-trained transformer judge."""
import json, math, os, random, sys

os.environ.setdefault("AMEND", "")
sys.modules["torchvision"] = None
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen001 as g  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

D = os.environ.get("GEN_BIND_DIR", "docs/stories/gen-bind")  # (2026-12-03) overridable for TRANSFORM-001; defaults unchanged
OUT = os.environ.get("GEN_BIND_OUT", "docs/tables/explore/gen-bind.json")
BASE = os.environ.get("GEN_BIND_BASE", "cache")
g.LOG = "runs/gen-bind-score.log"
ARMS = os.environ.get("GEN_BIND_ARMS", "none cache ptr signed both").split()  # cache must be included (the baseline)
LEX = json.load(open("data/ts/story001/lexicons.json"))
NAMES = set(LEX["names"]) - {"the", "blue", "mr"}
PF, PM = set(LEX["pronouns"]["female"]), set(LEX["pronouns"]["male"])
FC, MC = set(LEX["female_cues"]), set(LEX["male_cues"])
CAP = json.load(open(f"{D}/manifest.json"))["cap"]
rows = {a: [json.loads(l) for l in open(f"{D}/{a}.jsonl")] for a in ARMS}
human = [json.loads(l) for l in open(f"{D}/human.jsonl")]
for r in human:
    r["sample"] = 0


def prompt_info(prompt):
    pw = [w for s in prompt for w in s]
    names = list(dict.fromkeys(w for w in pw if w in NAMES))
    nf, nm = sum(w in PF for w in pw), sum(w in PM for w in pw)
    if nf or nm:
        gender = "F" if nf and not nm else ("M" if nm and not nf else "mixed")
    else:
        f_, m_ = any(w in FC for w in pw), any(w in MC for w in pw)
        gender = "F" if f_ and not m_ else ("M" if m_ and not f_ else ("mixed" if f_ else None))
    return names, gender


def measures(r):
    names, gender = prompt_info(r["prompt"])
    gen = r["gen"]
    m = {}
    nt = [w for s in gen for w in s if w in NAMES]
    if names:
        m["name recall"] = float(np.mean([any(w in names for w in s) for s in gen]))
        if nt:
            m["name precision"] = float(np.mean([w in names for w in nt]))
    m["name intrusion"] = float(np.mean([any(w in NAMES and w not in names for w in s) for s in gen]))
    if len(names) >= 2:
        allw = {w for s in gen for w in s}
        m["both names"] = float(names[0] in allw and names[1] in allw)
    if gender in ("F", "M"):
        want, other = (PF, PM) if gender == "F" else (PM, PF)
        a_, b_ = sum(w in want for s in gen for w in s), sum(w in other for s in gen for w in s)
        if a_ + b_:
            m["pronoun agreement"] = a_ / (a_ + b_)
    m["sentences with a gendered pronoun"] = float(np.mean([any(w in PF or w in PM for w in s) for s in gen]))
    m["repeated bigram in sentence"] = float(np.mean([len(set(zip(s, s[1:]))) < len(s) - 1 for s in gen]))
    prev = [tuple(s) for s in r["prompt"]]
    cp = []
    for s in gen:
        cp.append(tuple(s) in prev)
        prev.append(tuple(s))
    m["copies an earlier sentence"] = float(np.mean(cp))
    words = [w for s in gen for w in s]
    bg = list(zip(words, words[1:]))
    m["distinct-2"] = len(set(bg)) / max(len(bg), 1)
    m["hits cap"] = float(np.mean([len(s) >= CAP for s in gen]))
    m["mean length"] = float(np.mean([len(s) for s in gen]))
    grp = "2+ names" if len(names) >= 2 else ("1 name" if names else "no name")
    return m, grp, gender == "mixed"


# ---- judges
judge = g.load_tf(g.JUDGE)
g.vocab.extend(["<STORY_END>"])
try:
    st = g.TF(1, 4, "mlp")
finally:
    del g.vocab[-1]
st.load_state_dict(torch.load(f"{g.DIR}/llama-L1-nomlp-story-b5-st5891-sel-100000-s1.pt", map_location="cpu"), strict=True)
st = st.to(g.device).eval()


def st_bits(seqs):
    """seqs: list of (ids, targets) with targets a list of (position, token) to score. Returns per-seq bit arrays."""
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), 64):
            ch = seqs[i:i + 64]
            L = max(len(x) for x, _ in ch)
            ids = torch.tensor([x + [g.PAD] * (L - len(x)) for x, _ in ch], device=g.device)
            lg = g.predict(st, ids).float()
            lp = F.log_softmax(lg, -1).cpu().double().numpy()
            for k, (_, tg) in enumerate(ch):
                out.append(np.array([-lp[k, p, t] / math.log(2) for p, t in tg]))
    return out


def st_story(r):
    """(bits in story, bits alone) per generated sentence; END scored only when the sentence ended."""
    ix = g.index
    ids, tg_story, alone = [], [], []
    for s in r["prompt"]:
        ids += [g.BOS] + [ix[w] for w in s]
    for s in r["gen"]:
        i0 = len(ids)
        ids += [g.BOS] + [ix[w] for w in s]
        toks = [ix[w] for w in s] + ([g.EOS] if len(s) < CAP else [])
        tg_story.append([(i0 + j, t) for j, t in enumerate(toks)])
        alone.append(([g.BOS] + [ix[w] for w in s] + [g.PAD], [(j, t) for j, t in enumerate(toks)]))
    return (ids, [x for t in tg_story for x in t]), [len(t) for t in tg_story], alone


def judge_all(rs):
    stories, lens, alones = [], [], []
    for r in rs:
        a, ln, al = st_story(r)
        stories.append(a), lens.append(ln), alones.extend(al)
    sb = st_bits(stories)
    ab = st_bits(alones)
    recs = [{"prompt": [], "cont": s, "stopped": "end" if len(s) < CAP else "cap"} for r in rs for s in r["gen"]]
    j1 = g.j1_bits(g.j1_costs(judge, recs), recs)
    k = 0
    for r, b, ln in zip(rs, sb, lens):
        n = sum(ln)
        bs_ = b.sum()
        ba = sum(ab[k + j].sum() for j in range(len(ln)))
        jb = sum(j1[k + j][0] for j in range(len(ln)))
        jn = sum(j1[k + j][1] for j in range(len(ln)))
        k += len(ln)
        r["_judge"] = {"J1 bits per token": jb / max(jn, 1), "ST bits per token in story": bs_ / max(n, 1),
                       "ST coherence gain (alone - in story)": (ba - bs_) / max(n, 1)}


allm = {}
for a, rs in list(rows.items()) + [("human", human)]:
    judge_all(rs)
    ms = []
    for r in rs:
        m, grp, mixed = measures(r)
        m.update(r.pop("_judge"))
        ms.append((r["story"], grp, mixed, m))
    allm[a] = ms
    g.log(f"judged {a}: {len(rs)} stories")

KEYS = list(dict.fromkeys(k for a in allm for _, _, _, m in allm[a] for k in m))


def per_story(ms, key, filt=lambda grp, mixed: True):
    acc = {}
    for sid, grp, mixed, m in ms:
        if key in m and filt(grp, mixed):
            acc.setdefault(sid, []).append(m[key])
    return {s: float(np.mean(v)) for s, v in acc.items()}


def boot(d, n=10000, seed=0):
    d = np.asarray(d, float)
    if len(d) < 5:
        return {"mean": float(d.mean()) if len(d) else None, "n_stories": int(len(d))}
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {"mean": float(d.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "n_stories": int(len(d))}


FILTERS = {"all": lambda grp, mixed: True, "1 name": lambda grp, mixed: grp == "1 name",
           "2+ names (competing entities)": lambda grp, mixed: grp == "2+ names", "mixed-gender prompts": lambda grp, mixed: mixed}
res = {"note": __doc__.split("\n")[0], "manifest": json.load(open(f"{D}/manifest.json")), "levels": {}, "vs cache": {}, "baseline (the \"vs cache\" key compares against it)": BASE}
for fname, filt in FILTERS.items():
    lv, vs = {}, {}
    for key in KEYS:
        base = per_story(allm[BASE], key, filt)
        for a in ARMS + ["human"]:
            ps = per_story(allm[a], key, filt)
            if ps:
                lv.setdefault(a, {})[key] = {"mean": float(np.mean(list(ps.values()))), "n_stories": len(ps)}
            if a in ARMS and a != BASE:
                common = sorted(set(ps) & set(base))
                vs.setdefault(a, {})[key] = boot([ps[s] - base[s] for s in common])
    res["levels"][fname], res["vs cache"][fname] = lv, vs
json.dump(res, open(OUT, "w"), indent=1)
for fname in FILTERS:
    g.log(f"== {fname}")
    for key in KEYS:
        lv = res["levels"][fname]
        line = "  ".join(f"{a} {lv[a][key]['mean']:.3f}" for a in ARMS + ["human"] if key in lv.get(a, {}))
        d = res["vs cache"][fname]
        line2 = "  ".join(f"{a}-cache {d[a][key]['mean']:+.3f}" + (f" [{d[a][key]['ci95'][0]:+.3f},{d[a][key]['ci95'][1]:+.3f}]" if "ci95" in d[a][key] else "")
                          for a in ARMS if a != BASE and key in d.get(a, {}) and d[a][key]["mean"] is not None)
        g.log(f"{key}: {line}\n      {line2}")

rb = random.Random(42)
blind = []
for a in ARMS + ["human"]:
    pool = rows[a] if a != "human" else human
    for r in rb.sample(pool, 6):
        blind.append((a, " / ".join(" ".join(s) for s in r["prompt"]) + "  ||  " + " / ".join(" ".join(s) for s in r["gen"])))
rb.shuffle(blind)
open(f"{D}/blind.txt", "w").write("".join(f"{i + 1:3d}. {t}\n\n" for i, (_, t) in enumerate(blind)))
json.dump({str(i + 1): a for i, (a, _) in enumerate(blind)}, open(f"{D}/blind-key.json", "w"), indent=0)
g.log("done")
