"""ADMIT-001 analysis and judge export.
    python3 analyze.py admit.jsonl            tables (story-level paired bootstrap 95% intervals)
    python3 analyze.py admit.jsonl --export   writes samples/<arm>.stories.txt (## story sections: prompt + generated,
                                              for q-lm tools/story_metrics.py) and samples/<arm>.sents.txt (generated
                                              sentences, one per line, for tools/gram_proxy.py J1)"""
import json, os, sys
import numpy as np

R = [json.loads(l) for l in open(sys.argv[1])]
ARMS = list(R[0]["arms"])
rng = np.random.default_rng(0)
here = os.path.dirname(os.path.abspath(sys.argv[1]))

if "--export" in sys.argv:
    os.makedirs(f"{here}/samples", exist_ok=True)
    for a in ARMS:
        with open(f"{here}/samples/{a}.stories.txt", "w") as fs, open(f"{here}/samples/{a}.sents.txt", "w") as fl:
            n = 0
            for r in R:
                for smp in r["arms"][a]:
                    n += 1
                    fs.write(f"\n## story {n}\n" + " ".join(r["true"][:2] + [g for g in smp["gen"] if g]) + "\n")
                    for g in smp["gen"]:
                        if g:
                            fl.write(g + "\n")
    with open(f"{here}/samples/true.stories.txt", "w") as fs, open(f"{here}/samples/true.sents.txt", "w") as fl:
        for n, r in enumerate(R, 1):
            fs.write(f"\n## story {n}\n" + " ".join(r["true"][:6]) + "\n")
            for t in r["true"][2:6]:
                fl.write(t + "\n")
    sys.exit(0)


def ci(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    bs = [rng.choice(x, len(x)).mean() for _ in range(3000)]
    return f"{x.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


def story_mean(a, key, k=None):
    out = []
    for r in R:
        v = [s["loss"][k] if k else s[key] for s in r["arms"][a]]
        v = [x for x in v if x is not None]
        out.append(float(np.mean(v)) if v else None)
    return out


full_true = {k: [r["genuine"]["base"][k] for r in R] for k in ("3", "4", "5", "6", "7")}
print(f"{len(R)} stories x {len(R[0]['arms']['base'])} samples per arm (dev 5000-6999, usable stories 60-119)\n")
print("== genuine-context price: bits/token of the true sentence with the policy applied to TRUE context, minus the base model")
print(f"{'arm':14s} " + " ".join(f"{'k=' + k:>24s}" for k in ("4", "5", "6", "7")))
for a in ARMS:
    print(f"{a:14s} " + " ".join(ci([r['genuine'][a][k] - t for r, t in zip(R, full_true[k])]).rjust(24) for k in ("4", "5", "6", "7")))
print("\n== free running: bits/token of the true sentence k given the arm's OWN generated context under its policy, "
      "minus the base model on TRUE context")
for a in ARMS:
    print(f"{a:14s} " + " ".join(ci([x - t for x, t in zip(story_mean(a, None, k), full_true[k])]).rjust(24) for k in ("4", "5", "6", "7")))
print("\n== free running, difference from the base arm (negative = better than base)")
for a in ARMS[1:]:
    print(f"{a:14s} " + " ".join(ci([x - y for x, y in zip(story_mean(a, None, k), story_mean('base', None, k))]).rjust(24)
                                 for k in ("4", "5", "6", "7")))
print("\n== generated text (per continuation of 4 sentences)")
keys = ("rep3", "repeated_sentence", "names_kept", "names_new", "topical", "len")
print(f"{'arm':14s} " + " ".join(f"{k:>18s}" for k in keys))
for a in ARMS:
    print(f"{a:14s} " + " ".join(f"{np.mean([v for v in story_mean(a, k) if v is not None]):18.3f}" for k in keys))
print("\n   difference from base (story-level 95% CI):")
for a in ARMS[1:]:
    print(f"   {a:12s} rep3 {ci([x - y for x, y in zip(story_mean(a, 'rep3'), story_mean('base', 'rep3'))])}; topical "
          f"{ci([x - y for x, y in zip(story_mean(a, 'topical'), story_mean('base', 'topical')) if x is not None and y is not None])}; "
          f"names_new {ci([x - y for x, y in zip(story_mean(a, 'names_new'), story_mean('base', 'names_new'))])}")
