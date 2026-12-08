"""PRE-01 (2026-12-07, exploratory diagnostic, no architectural change): does QLM know what happens next?

Partial story (sentences 0..t-1) + four grammatical candidate next sentences:
  TRUE   the story's own sentence t
  LATER  the same story's sentence t+k (k >= 2): right story, wrong time (progression)
  PAST   the same story's sentence j < t-1: an earlier event restated (the generation loop)
  OTHER  sentence t' of another story starting with the same word as TRUE (fits locally, wrong story)
Scores: raw  = sum log p(candidate | context)                        (raw/w: per word)
        pmi  = raw - sum log p(candidate | no story)   (removes the candidate's own prior; the "no story" prior is a
               story opening, which depends on the model's opening treatment)
        npmi = raw - mean log p(candidate | 2 unrelated mid-story contexts)   (the neutral prior, 2026-12-08)
Data: TinyStories v2 development split (validation 0-999), stories with >= 7 sentences. Development only.
    python3 v6/pre01.py N ARM=SPEC [ARM=SPEC ...]       env PRE01_SEED (default 1), PRE01_OUT (jsonl of scores)"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lamdev as LD

DEV = os.path.expanduser("~/chris-source/training-corpus/pretrain/data/tinystories-v2/dev.txt")
KINDS = ("TRUE", "LATER", "PAST", "OTHER")


def stories():
    lines = [l.strip() for l in open(DEV)]
    ids = [int(l) for l in open(DEV + ".story")]
    by = {}
    for s, i in zip(lines, ids):
        by.setdefault(i, []).append(s)
    return [v for _, v in sorted(by.items())]


def items(n, seed):
    rng = np.random.default_rng(seed)
    st = [s for s in stories() if len(s) >= 7]
    first = {}
    for si, s in enumerate(st):
        for ti, x in enumerate(s):
            first.setdefault(x.split()[0], []).append((si, ti))
    out = []
    used = {it["story"] for it in items(400, 1)} if os.environ.get("PRE01_FRESH") and seed != 1 else set()
    for si in rng.permutation(len(st)):
        if int(si) in used:
            continue
        s = st[si]
        t = int(rng.integers(2, len(s) - 2))
        later = s[int(rng.integers(t + 2, len(s)))]
        past = s[int(rng.integers(0, t - 1))]
        pool = [(a, b) for a, b in first.get(s[t].split()[0], []) if a != si]
        if not pool or len({s[t], later, past}) < 3:
            continue
        a, b = pool[int(rng.integers(len(pool)))]
        other = st[a][b]
        if other in (s[t], later, past):
            continue
        out.append({"story": int(si), "t": t, "ctx": s[:t], "cand": [s[t], later, past, other]})
        if len(out) == n:
            break
    return out


def prefix(be, ctx):
    """The token prefix for a context. Protocol v3 (2026-12-08): a LIST of sentences is encoded sentence by sentence,
    each followed by END (a joined string is ambiguous at dialogue: after "... ." an opening quote reads as a closing
    one, so v2 put the sentence end after the quote in 41/400 items), and each line without internal ENDs (see line). A string keeps v2 (one END after a final
    terminal), for single-line contexts such as ARCH-S's; v1 (PRE01_PROTO=v1) encoded the string with no END."""
    if not ctx:
        return []
    if isinstance(ctx, (list, tuple)):
        return [x for snt in ctx for x in line(be, snt) + [be.END]]
    pre = be.encode(ctx)
    if os.environ.get("PRE01_PROTO") != "v1" and pre and pre[-1] != be.END and ctx.split()[-1] in (".", "!", "?", '"'):
        pre = pre + [be.END]
    return pre


def line(be, text):
    """One corpus line's tokens. A line is one training sequence: the backend's sentence splitter would put an END
    inside dialogue lines such as '" can i play ? " she asked .' (after the quote), which training never saw."""
    return [x for x in be.encode(text) if x != be.END]


def score(be, ctx, cand):
    """sum log p(cand | ctx), END not scored; ctx a string or a list of sentences (see prefix)."""
    s = be.session(4096)
    for x in prefix(be, ctx):
        s.push_unscored(x)
    tot = 0.0
    for x in line(be, cand):
        tot += float(np.asarray(s.next_log_probs())[x]); s.push_unscored(x)
    return tot


def sentences(it, mode):
    """Context interventions (PRE-01E/F) as a list of sentences: orig, shuf (permuted), rev (reversed), last."""
    c = list(it["ctx"])
    if mode == "shuf":
        r = np.random.default_rng(it["story"] * 7 + it["t"]); p = r.permutation(len(c))
        while len(c) > 1 and (p == np.arange(len(c))).all():
            p = r.permutation(len(c))
        c = [c[i] for i in p]
    elif mode == "rev":
        c = c[::-1]
    elif mode == "last":
        c = c[-1:]
    return c


def context(it, mode):
    """The same context as one string (for comparators that read raw text)."""
    return " ".join(sentences(it, mode))


def neutral(it, k=2):
    """The neutral MID-STORY prior's contexts: k unrelated mid-story contexts (the 3 sentences before a cut >= 3 of
    another development story), fixed per item. prior = mean over them of log p(cand | context), so the candidate's
    own probability in a story-middle position cancels without the story-opening bias of the empty context."""
    st = _stories(); r = np.random.default_rng(10007 + it["story"] * 13 + it["t"]); out = []
    while len(out) < k:
        j = int(r.integers(len(st)))
        if j != it["story"] and len(st[j]) >= 5:
            c = int(r.integers(3, len(st[j]) - 1)); out.append(st[j][c - 3:c])
    return out


_ST = []


def _stories():
    if not _ST:
        _ST.append([s for s in stories() if len(s) >= 7])
    return _ST[0]


MODE = os.environ.get("PRE01_CTX", "orig")


def run(be, its):
    res = []
    for it in its:
        ctx = sentences(it, MODE)
        raw = [score(be, ctx, c) for c in it["cand"]]
        prior = [score(be, "", c) for c in it["cand"]]
        nctx = neutral(it)
        nprior = [float(np.mean([score(be, n, c) for n in nctx])) for c in it["cand"]]
        res.append(row(raw, prior, nprior, it))
    return res


def row(raw, prior, nprior, it):
    return {"raw": raw, "pmi": [r - p for r, p in zip(raw, prior)], "npmi": [r - p for r, p in zip(raw, nprior)],
            "nw": [len(c.split()) for c in it["cand"]]}


def report(name, res, keys=("raw", "raw/w", "pmi", "npmi", "npmi/w")):
    for key in keys:
        base = key.split("/")[0]
        if base not in res[0]:
            continue
        m = np.array([[a / n for a, n in zip(r[base], r["nw"])] if key.endswith("/w") else r[base] for r in res])
        acc = (m.argmax(1) == 0).mean()
        pair = {k: (m[:, 0] > m[:, i]).mean() for i, k in enumerate(KINDS) if i}
        chosen = {k: (m.argmax(1) == i).mean() for i, k in enumerate(KINDS)}
        se = np.sqrt(acc * (1 - acc) / len(m))
        print(f"{name:12s} {MODE:4s} {key:6s} n {len(m)} 4-way {acc:.3f}±{se:.3f} | TRUE beats " +
              " ".join(f"{k} {v:.2f}" for k, v in pair.items()) + " | chosen " +
              " ".join(f"{k} {v:.2f}" for k, v in chosen.items()), flush=True)


if __name__ == "__main__":
    n = int(sys.argv[1]); its = items(n, int(os.environ.get("PRE01_SEED", "1")))
    out = os.environ.get("PRE01_OUT")
    for arm in sys.argv[2:]:
        name, spec = arm.split("=", 1); t0 = time.time()
        res = run(LD.load(spec), its)
        report(name, res); print(f"  ({time.time() - t0:.0f}s)", flush=True)
        if out:
            with open(out, "a") as f:
                for it, r in zip(its, res):
                    f.write(json.dumps({"arm": name, "ctx": MODE, "story": it["story"], "t": it["t"], **r}) + "\n")
