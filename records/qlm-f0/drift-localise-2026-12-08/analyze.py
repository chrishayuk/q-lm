"""DRIFT-LOCALISE analysis: story-level paired bootstrap 95% intervals (samples averaged within a story first).
    python3 analyze.py drift.jsonl"""
import json, sys
import numpy as np

R = [json.loads(l) for l in open(sys.argv[1])]
rng = np.random.default_rng(0)
K = ["3", "4", "5", "6", "7"]


def ci(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return "n/a"
    bs = [rng.choice(x, len(x)).mean() for _ in range(3000)]
    return f"{x.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


def per_story(arm, k, guard=False, comp=None):
    out = []
    for r in R:
        v = [s[arm if comp is None else "comp_FREE"][k] if comp is None else s["comp_FREE"][comp][k]
             for s in r["samples"] if s["guard"] == guard and (comp is not None or k in s[arm])]
        out.append(float(np.mean(v)) if v else None)
    return out


def true(k, comp=None):
    return [r["TRUE"][k] if comp is None else r["comp_TRUE"][comp][k] for r in R]


print(f"{len(R)} stories, {sum(1 for s in R[0]['samples'] if not s['guard'])} free samples per story and arm\n")
print("== A. reference loss of the TRUE sentence k (bits/token), and the cost of each context against TRUE context")
print(f"{'k (gen before)':16s} {'TRUE':>6s}  " + "  ".join(f"{a:>28s}" for a in ("FREE-TRUE", "PROMPT-TRUE", "FROZEN+GENLOC-TRUE")))
for k in K:
    t = true(k); n = int(k) - 3
    row = [f"{k} ({n})".ljust(16), f"{np.mean(t):6.3f}"]
    for arm in ("FREE", "PROMPT", "FROZEN+GENLOC"):
        v = [r["PROMPT"][k] for r in R] if arm == "PROMPT" else per_story(arm, k)
        row.append(ci([a - b for a, b in zip(v, t) if a is not None]).rjust(28))
    print("  ".join(row))
print(f"\n{'k':16s} " + "  ".join(f"{a:>28s}" for a in ("TRUEDOC+GENLOC-TRUE", "GENDOC+TRUELOC-TRUE", "FREE-PROMPT")))
for k in K[1:]:
    t = true(k)
    a = per_story("TRUEDOC+GENLOC", k); b = per_story("GENDOC+TRUELOC", k); fr = per_story("FREE", k)
    pr = [r["PROMPT"][k] for r in R]
    print(f"{k:16s} " + "  ".join(ci(x).rjust(28) for x in ([p - q for p, q in zip(a, t)], [p - q for p, q in zip(b, t)],
                                                           [p - q for p, q in zip(fr, pr)])))

print("\n== B. components: drift (FREE - TRUE) with one story component off, and its change against the full model")
comps = sorted(R[0]["comp_TRUE"])
full = {k: [f - t for f, t in zip(per_story("FREE", k), true(k))] for k in K}
for c in comps:
    print(f"-- {c}")
    for k in K[2:]:
        d = [f - t for f, t in zip(per_story(None, k, comp=c), true(k, c))]
        print(f"   k={k}: TRUE {np.mean(true(k, c)):.3f} (full {np.mean(true(k)):.3f}); drift {ci(d)}; "
              f"drift change {ci([a - b for a, b in zip(d, full[k])])}")

print("\n== C. the generated sentences, by position (1-4 after the prompt): free vs repetition-guarded decoding")
keys = ["len", "rep_within", "rep_prev", "names_new", "has_prompt_name", "specificity", "topical", "empty"]
print(f"{'pos guard':10s} " + " ".join(f"{k:>14s}" for k in keys))
for i in range(4):
    for g in (False, True):
        vals = []
        for k in keys:
            v = [float(s["stats"][i][k]) for r in R for s in r["samples"] if s["guard"] == g and s["stats"][i][k] is not None]
            vals.append(f"{np.mean(v):14.3f}")
        print(f"{i + 1} {'guard' if g else 'free':8s} " + " ".join(vals))
true_stats = []
print("\n== D. repetition guard: drift (FREE - TRUE) under guarded generation vs free")
for k in K[1:]:
    fg = [f - t for f, t in zip(per_story("FREE", k, guard=True), true(k))]
    print(f"   k={k}: guarded drift {ci(fg)}; guarded - free {ci([a - b for a, b in zip(fg, full[k])])}")
