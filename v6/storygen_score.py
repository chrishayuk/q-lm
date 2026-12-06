"""EXPLORATORY (2026-12-05, QLM-GEN-001): measurement of v6/storygen.py's stories (evaluation only; nothing here feeds
any Q-LM model). Per story, over its generated sentences:
  grammar     J1 bits per token of each generated sentence alone (the sentence judge llama-100000-s1, as GEN-BIND). J1
              rewards sharp, generic text, so it is read only beside the diversity and repetition measures
  coherence   the story-trained judge (llama-L1-nomlp-story-b5-st5891-sel-100000-s1, trained on training stories only):
              bits per token of each generated sentence given the previous WINDOW sentences, and the gain over the
              sentence alone (higher = the story so far makes the sentence more predictable). A proxy, not a reading
  repetition  sentences with a repeated bigram; immediate word repeats ("box box") per 100 words; sentences copying an
              earlier one; distinct-2 over the story; the share of the story's content-word tokens that are its single
              most frequent content word
  degeneration short sentences (<= 4 tokens); cap hits; story restarts ("once upon a time" after the first sentence);
              mojibake tokens (the data's mis-encoded quotes); <unk>
  entities    with the fixed measurement lexicons (data/ts/story001/lexicons.json; never used by a model): name recall
              (share of sentences naming a prompt name, prompts with a name), name intrusion (sentences naming a lexicon
              name absent from the prompt), pronoun agreement (single-gender prompts)
  length      words (alphabetic tokens), sentences
Usage: python3 v6/storygen_score.py DIR ARM [ARM ...] (reads DIR/ARM.jsonl; writes DIR/ARM.score.json and prints a table)
Prototype status: comparator or judge (neural, evaluation only)."""
import json, math, os, sys

ARGS = sys.argv[1:]
sys.argv = [sys.argv[0]]
sys.modules["torchvision"] = None
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen001 as g  # noqa: E402  (chdirs to the research root)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

WINDOW = 4
LEX = json.load(open("data/ts/story001/lexicons.json"))
NAMES = set(LEX["names"]) - {"the", "blue", "mr"}
PF, PM = set(LEX["pronouns"]["female"]), set(LEX["pronouns"]["male"])
FC, MC = set(LEX["female_cues"]), set(LEX["male_cues"])
MOJI = {"â", "€", "™", "œ", "\u009d"}
CAP = 40

judge = g.load_tf(g.JUDGE)
g.vocab.extend(["<STORY_END>"])
try:
    st = g.TF(1, 4, "mlp")
finally:
    del g.vocab[-1]
st.load_state_dict(torch.load(f"{g.DIR}/llama-L1-nomlp-story-b5-st5891-sel-100000-s1.pt", map_location="cpu"), strict=True)
st = st.to(g.device).eval()
UNK = g.index.get("<unk>")


def ix(w):
    return g.index.get(w, UNK)


def st_bits(seqs):
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), 64):
            ch = seqs[i:i + 64]
            L = max(len(x) for x, _ in ch)
            ids = torch.tensor([x + [g.PAD] * (L - len(x)) for x, _ in ch], device=g.device)
            lp = F.log_softmax(g.predict(st, ids).float(), -1).cpu().double().numpy()
            for k, (_, tg) in enumerate(ch):
                out.append(np.array([-lp[k, p, t] / math.log(2) for p, t in tg]))
    return out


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


def text_measures(r):
    gen = [s for s in r["gen"] if s] or [[]]
    names, gender = prompt_info(r["prompt"])
    m = {}
    if names:
        m["name recall"] = float(np.mean([any(w in names for w in s) for s in gen]))
    m["name intrusion"] = float(np.mean([any(w in NAMES and w not in names for w in s) for s in gen]))
    if gender in ("F", "M"):
        want, other = (PF, PM) if gender == "F" else (PM, PF)
        a_, b_ = sum(w in want for s in gen for w in s), sum(w in other for s in gen for w in s)
        if a_ + b_:
            m["pronoun agreement"] = a_ / (a_ + b_)
    words = [w for s in gen for w in s]
    alpha = [w for w in words if w.isalpha()]
    m["repeated bigram in sentence"] = float(np.mean([len(set(zip(s, s[1:]))) < len(s) - 1 for s in gen]))
    m["immediate repeats per 100 words"] = 100 * sum(a == b and a.isalpha() for a, b in zip(words, words[1:])) / max(len(alpha), 1)
    prev, cp = [tuple(s) for s in r["prompt"]], []
    for s in gen:
        cp.append(tuple(s) in prev)
        prev.append(tuple(s))
    m["copies an earlier sentence"] = float(np.mean(cp))
    bg = list(zip(words, words[1:]))
    m["distinct-2"] = len(set(bg)) / max(len(bg), 1)
    content = [w for w in alpha if w not in g_stop]
    m["top content word share"] = max((content.count(w) for w in set(content)), default=0) / max(len(content), 1)
    # QLM-BND-005 (2026-12-06): restatement, persistence and progression, from the text alone (content words: alphabetic,
    # outside the 150 most frequent training words; no lexicon)
    cw = lambda s: set(w for w in s if w.isalpha() and w not in g_stop)  # noqa: E731
    earlier, rest, novel = [cw(s) for s in r["prompt"]], [], []
    seen = set().union(*earlier) if earlier else set()
    for s in gen:
        c = cw(s)
        # a restatement: not an exact copy, but at least 2 content words and 60% overlap (Jaccard) with an earlier sentence
        rest.append(len(c) >= 2 and tuple(s) not in [tuple(x) for x in r["prompt"]] and any(len(c & e) / len(c | e) >= 0.6 for e in earlier if e))
        novel.append(len(c - seen) / len(c) if c else 0.0)
        earlier.append(c)
        seen |= c
    m["restates an earlier sentence"] = float(np.mean(rest))
    m["new content share per sentence"] = float(np.mean(novel))
    m["sentences with new content"] = float(np.mean([x > 0 for x in novel]))
    pc = set().union(*[cw(s) for s in r["prompt"]]) if r["prompt"] else set()
    if pc and len(gen) >= 4:
        late = set(w for s in gen[len(gen) // 2:] for w in s)
        m["prompt content persisting late"] = len(pc & late) / len(pc)
    m["short sentences"] = float(np.mean([len(s) <= 4 for s in gen]))
    m["hits cap"] = float(np.mean([len(s) >= CAP for s in gen]))
    m["restarts"] = float(np.mean([" ".join(s).startswith("once upon a time") for s in gen]))
    m["mojibake per 100 words"] = 100 * sum(w in MOJI for w in words) / max(len(alpha), 1)
    m["unk per 100 words"] = 100 * words.count("<unk>") / max(len(alpha), 1)
    m["words"] = len(alpha)
    m["sentences"] = len(gen)
    return m


def judge_story(rs):
    """J1 per sentence alone; the story judge in a window of WINDOW previous sentences, and alone."""
    recs, win, alone, where = [], [], [], []
    for i, r in enumerate(rs):
        ctx = [s for s in r["prompt"]]
        for s in r["gen"]:
            if not s:
                continue
            recs.append({"prompt": [], "cont": s, "stopped": "end" if len(s) < CAP else "cap"})
            toks = [ix(w) for w in s] + ([g.EOS] if len(s) < CAP else [])
            ids = []
            for c in ctx[-WINDOW:]:
                ids += [g.BOS] + [ix(w) for w in c]
            i0 = len(ids)
            ids += [g.BOS] + [ix(w) for w in s]
            win.append((ids + [g.PAD], [(i0 + j, t) for j, t in enumerate(toks)]))
            alone.append(([g.BOS] + [ix(w) for w in s] + [g.PAD], [(j, t) for j, t in enumerate(toks)]))
            where.append(i)
            ctx.append(s)
    j1 = g.j1_bits(g.j1_costs(judge, recs), recs)
    wb, ab = st_bits(win), st_bits(alone)
    acc = [[0.0, 0, 0.0, 0.0, 0] for _ in rs]
    for i, (jb, jn), w, a in zip(where, j1, wb, ab):
        acc[i][0] += jb
        acc[i][1] += jn
        acc[i][2] += w.sum()
        acc[i][3] += a.sum()
        acc[i][4] += len(w)
    return [{"J1 bits per token": a[0] / max(a[1], 1), "story judge bits per token": a[2] / max(a[4], 1),
             "coherence gain (alone - in story)": (a[3] - a[2]) / max(a[4], 1)} for a in acc]


g_stop = set(w for w, _ in __import__("collections").Counter(
    w for l in open(f"{g.DIR}/train-100000.txt") for w in l.split()).most_common(150))


def score(d, arm):
    rs = [json.loads(l) for l in open(os.path.join(d, f"{arm}.jsonl"))]
    js = judge_story(rs)
    per = []
    for r, j in zip(rs, js):
        m = text_measures(r)
        m.update(j)
        per.append({"prompt_index": r["prompt_index"], "seed": r["seed"], **m})
    keys = list(dict.fromkeys(k for p in per for k in p if k not in ("prompt_index", "seed")))
    summ = {k: float(np.mean([p[k] for p in per if k in p])) for k in keys}
    out = {"arm": arm, "stories": len(rs), "summary": summ, "per_story": per}
    json.dump(out, open(os.path.join(d, f"{arm}.score.json"), "w"), indent=1)
    return summ


if __name__ == "__main__":
    d, arms = ARGS[0], ARGS[1:]
    res = {a: score(d, a) for a in arms}
    keys = list(dict.fromkeys(k for a in res for k in res[a]))
    print("measure".ljust(36) + "".join(a[:14].rjust(15) for a in arms))
    for k in keys:
        print(k[:36].ljust(36) + "".join((f"{res[a][k]:.3f}" if k in res[a] else "-").rjust(15) for a in arms))
