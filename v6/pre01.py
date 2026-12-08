"""PRE-01 (2026-12-07, exploratory diagnostic, no architectural change): does QLM know what happens next?

Partial story (sentences 0..t-1) + four grammatical candidate next sentences:
  TRUE   the story's own sentence t
  LATER  the same story's sentence t+k (k >= 2): right story, wrong time (progression)
  PAST   the same story's sentence j < t-1: an earlier event restated (the generation loop)
  OTHER  sentence t' of another story starting with the same word as TRUE (fits locally, wrong story)
Scores: raw  = sum log p(candidate | context)
        pmi  = raw - sum log p(candidate | no story)   (removes the candidate's own prior)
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


def score(be, ctx, cand):
    """Protocol v2 (default, 2026-12-08 01:20): context and candidate encoded as ONE text, so the backend inserts the
    sentence end between them (v1, PRE01_PROTO=v1, encoded them separately: the candidate continued the context's last
    sentence and the story read never saw it as the previous sentence)."""
    s = be.session(4096)
    c = be.encode(cand)
    if os.environ.get("PRE01_PROTO") == "v1" or not ctx:
        pre = be.encode(ctx) if ctx else []
    else:  # an explicit sentence end after the context (the backend inserts one only when text follows a terminal)
        pre = be.encode(ctx)
        if pre and pre[-1] != be.END and ctx.split()[-1] in (".", "!", "?", '"'):
            pre = pre + [be.END]
    for x in pre:
        s.push_unscored(x)
    tot = 0.0
    for x in c:
        tot += float(np.asarray(s.next_log_probs())[x]); s.push_unscored(x)
    return tot


def context(it, mode):
    """Context interventions (PRE-01E/F): orig, shuf (sentences permuted), rev (reversed), last (most recent only)."""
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
    return " ".join(c)


MODE = os.environ.get("PRE01_CTX", "orig")


def run(be, its):
    res = []
    for it in its:
        ctx = context(it, MODE)
        raw = [score(be, ctx, c) for c in it["cand"]]
        prior = [score(be, "", c) for c in it["cand"]]
        res.append({"raw": raw, "pmi": [r - p for r, p in zip(raw, prior)], "nw": [len(c.split()) for c in it["cand"]]})
    return res


def report(name, res):
    for key in ("raw", "pmi", "pmi/w"):
        m = np.array([[a / n for a, n in zip(r["pmi"], r["nw"])] if key == "pmi/w" else r[key] for r in res])
        acc = (m.argmax(1) == 0).mean()
        pair = {k: (m[:, 0] > m[:, i]).mean() for i, k in enumerate(KINDS) if i}
        chosen = {k: (m.argmax(1) == i).mean() for i, k in enumerate(KINDS)}
        se = np.sqrt(acc * (1 - acc) / len(m))
        print(f"{name:12s} {MODE:4s} {key:5s} n {len(m)} 4-way {acc:.3f}±{se:.3f} | TRUE beats " +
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
