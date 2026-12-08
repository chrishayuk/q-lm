"""Summaries of v6/diag_gen.py outputs (judged where available), with story-paired bootstrap CIs (2000 resamples).
    python3 v6/diag_gen_report.py drift|sample|oracle FILE.jsonl"""
import json, sys
from collections import defaultdict
import numpy as np

MODE, PATH = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(PATH)]
rng = np.random.default_rng(0)


def ci(per_story):
    v = np.array(list(per_story.values()), dtype=float); v = v[~np.isnan(v)]
    if len(v) < 3:
        return float(np.mean(v)) if len(v) else float("nan"), (np.nan, np.nan)
    b = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
    return float(v.mean()), tuple(np.percentile(b, [2.5, 97.5]))


def fmt(x):
    m, (lo, hi) = x
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


if MODE == "drift":
    print("bits/token of the TRUE sentence k given TRUE / FREE / ANCHOR context; story-paired differences")
    for k in sorted({r["k"] for r in rows}):
        R = [r for r in rows if r["k"] == k]
        line = f"k {k} n {len(R):3d} TRUE {np.mean([r['TRUE'] for r in R]):.3f} FREE {np.mean([r['FREE'] for r in R]):.3f}"
        line += " | FREE-TRUE " + fmt(ci({r["story"]: r["FREE"] - r["TRUE"] for r in R}))
        if "ANCHOR" in R[0]:
            line += " | ANCHOR-TRUE " + fmt(ci({r["story"]: r["ANCHOR"] - r["TRUE"] for r in R}))
        print(line)
elif MODE == "sample":
    def tri_rep(ws):
        t = [tuple(ws[i:i + 3]) for i in range(len(ws) - 2)]
        return 1 - len(set(t)) / len(t) if t else 0.0
    by = defaultdict(list)
    for r in rows:
        by[r["rule"]].append(r)
    print(f"{'rule':9s} {'len':>5s} {'END':>5s} {'rep3':>6s} {'rep-sent':>8s} {'dist2':>6s} {'names':>6s} {'judge':>6s}")
    for rule, R in by.items():
        lens = [len(g.split()) for r in R for g in r["gen"]]; ends = [e for r in R for e in r["ends"]]
        rep3 = [tri_rep(" ".join(r["gen"]).split()) for r in R]
        reps = [len(r["gen"]) - len(set(r["gen"])) > 0 for r in R]
        d2 = []
        for s in {r["story"] for r in R}:
            bg = [tuple(w) for r in R if r["story"] == s for g in r["gen"] for w in zip(g.split(), g.split()[1:])]
            d2.append(len(set(bg)) / max(len(bg), 1))
        import re
        names = [len({w for w in " ".join(r["gen"]).split()} & {w for w in " ".join(r["prompt"]).split() if re.match(r"^[a-z]+$", w)} & set(r.get("names", []) or [])) for r in R]
        j = [x for r in R for x in (r.get("judge") or []) if x is not None]
        print(f"{rule:9s} {np.mean(lens):5.1f} {np.mean(ends):5.2f} {np.mean(rep3):6.3f} {np.mean(reps):8.2f} {np.mean(d2):6.3f} "
              f"{'':>6s} {np.mean(j) if j else float('nan'):6.3f}")
elif MODE == "oracle":
    arms = sorted({r["arm"] for r in rows})
    key = lambda r: (r["story"], r["k"])  # noqa: E731
    base = {key(r): r for r in rows if r["arm"] == "A"}
    print(f"{'arm':3s} {'recall':>7s} {'ent':>6s} {'END':>5s} {'len':>5s} {'judge':>6s} | recall-A (story-paired)        | judge-A")
    for a in arms:
        R = [r for r in rows if r["arm"] == a]
        ent = [r["ent_match"] for r in R if r["ent_match"] is not None]
        j = [r["judge"] for r in R if r.get("judge") is not None]
        dr, dj = defaultdict(list), defaultdict(list)
        for r in R:
            b = base[key(r)]; dr[r["story"]].append(r["recall"] - b["recall"])
            if r.get("judge") is not None and b.get("judge") is not None:
                dj[r["story"]].append(r["judge"] - b["judge"])
        print(f"{a:3s} {np.mean([r['recall'] for r in R]):7.3f} {np.mean(ent):6.3f} {np.mean([r['end'] for r in R]):5.2f} "
              f"{np.mean([len(r['gen'].split()) for r in R]):5.1f} {np.mean(j) if j else float('nan'):6.3f} | "
              f"{fmt(ci({s: np.mean(v) for s, v in dr.items()}))} | {fmt(ci({s: np.mean(v) for s, v in dj.items()})) if dj else ''}")
    jt = [r["judge_true"] for r in rows if r["arm"] == "A" and r.get("judge_true") is not None]
    if jt:
        print(f"judge of the TRUE sentences: {np.mean(jt):.3f}")
