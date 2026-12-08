"""PRED-READ v3 comparison (2026-12-08 night): the eight arms' select-split results, story-paired.

Per arm: features, parameters, iterations, convergence (final objective, max |gradient|, relative objective decrease over
the last 5 iterations and over the whole fit), dev/select bits change (all, END, word rows).
Paired by STORY (select split, dev sentences 1000+; 10000 bootstrap resamples over stories, seed 0), each on the arms'
per-row bits:
  prediction vs controls   pred-x - cur-x, pred-x - doc-x, pred-x - shuf-x   (same feature count)
                           pred - cur, pred - doc, pred - shuf
  conjunctions             pred-x - pred (and the controls' own increment: cur-x - cur, doc-x - doc, shuf-x - shuf);
                           the prediction-specific increment (pred-x - pred) - (shuf-x - shuf)
  END rows alone           the same comparisons restricted to END rows
    python3 v6/predread_compare.py [OUT]   -> OUT/predread-compare.json"""
import json, os, sys
import numpy as np
OUT = sys.argv[1] if len(sys.argv) > 1 else "runs/graphpre-pr3"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
ARMS = [a for a in os.environ.get("ARMS", "pred-x cur-x doc-x shuf-x pred cur doc shuf").split()]

rec, bits = {}, {}
for a in ARMS:
    p = f"{OUT}/predread-{a}"
    if os.path.exists(p + ".json"):
        rec[a] = json.load(open(p + ".json")); z = np.load(p + ".npz"); bits[a] = (z["sel_bits0"], z["sel_bits1"])
assert rec, f"no arms in {OUT}"
n = len(next(iter(bits.values()))[0])
base = next(iter(bits.values()))[0]
assert all(np.allclose(b[0], base) for b in bits.values()), "arms disagree on the base bits"

# story of each held-out row, and END rows: stored with the arms (v3 runs before that: from the select split)
z0 = np.load(f"{OUT}/predread-{next(iter(rec))}.npz")
if "sel_story" in z0.files:
    story, y = z0["sel_story"], z0["sel_y"]; END_ID = int(y.max())  # END is the largest id in the readout's vocabulary
    assert len(story) == n
    is_end = y == END_ID
else:
    sys.argv = ["predread", "pred"]; sys.path.insert(0, os.path.join(ROOT, "v6"))
    import gen003 as G3  # noqa: E402
    sel = G3.SRC["sel"]; assert sum(len(s) for s in sel) == n, (sum(len(s) for s in sel), n)
    sid = np.array([int(x) for x in open("data/ts/dev.txt.story")][1000:1000 + len(sel)])
    story = np.repeat(sid, [len(s) for s in sel]); y = np.concatenate([np.asarray(s) for s in sel]); is_end = y == G3.V
u, inv = np.unique(story, return_inverse=True)
R = np.random.default_rng(0).integers(0, len(u), size=(10000, len(u)))


def paired(d, rows=None):
    w = np.ones(n) if rows is None else rows.astype(float)
    s_sum = np.bincount(inv, d * w, len(u)); s_n = np.bincount(inv, w, len(u))
    boot = s_sum[R].sum(1) / np.maximum(s_n[R].sum(1), 1)
    lo, hi = np.percentile(boot, [2.5, 97.5]); m = float((d * w).sum() / w.sum())
    per_story = s_sum[s_n > 0] / s_n[s_n > 0]
    return {"mean": m, "ci95": [float(lo), float(hi)], "stories_better": int((per_story < 0).sum()),
            "stories_worse": int((per_story > 0).sum()), "stories": int((s_n > 0).sum())}


out = {"out": OUT, "arms": {}, "paired": {}}
print(f"{'arm':7s} {'feat':>4s} {'params':>7s} {'it':>4s} {'grad max':>9s} {'dF last5':>9s} | "
      f"{'sel all':>8s} {'sel END':>8s} {'sel word':>8s} | {'dev all':>8s}")
for a, r in rec.items():
    c = r.get("convergence", {})
    out["arms"][a] = {k: r.get(k) for k in ("features", "parameters", "stop", "seconds", "sel_all", "sel_END", "sel_word", "dev_all", "dev_END")}
    out["arms"][a]["convergence"] = {k: v for k, v in c.items() if k != "objective_by_iter"}
    print(f"{a:7s} {r['features']:4d} {r.get('parameters', 0):7d} {c.get('iterations', 0):4d} {c.get('final_grad_max') or 0:9.2e} "
          f"{c.get('rel_decrease_last5') or 0:9.2e} | {r['sel_all'][2]:+8.4f} {r['sel_END'][2]:+8.4f} {r['sel_word'][2]:+8.4f} | {r['dev_all'][2]:+8.4f}")

pairs = [tuple(p.split("~")) for p in os.environ.get("PAIRS", "").split()] or [("pred-x", "cur-x"), ("pred-x", "doc-x"), ("pred-x", "shuf-x"), ("pred", "cur"), ("pred", "doc"), ("pred", "shuf"),
         ("pred-x", "pred"), ("cur-x", "cur"), ("doc-x", "doc"), ("shuf-x", "shuf")]
print("\nstory-paired differences on select (bits/token; negative = first arm better)")
for a, b in pairs:
    if a in bits and b in bits:
        d = bits[a][1] - bits[b][1]
        res = {"all": paired(d), "END": paired(d, is_end), "word": paired(d, ~is_end)}
        out["paired"][f"{a} - {b}"] = res
        print(f"  {a:6s} - {b:6s}: all {res['all']['mean']:+.4f} [{res['all']['ci95'][0]:+.4f}, {res['all']['ci95'][1]:+.4f}] "
              f"({res['all']['stories_better']}/{res['all']['stories']} stories better) | END {res['END']['mean']:+.4f} "
              f"[{res['END']['ci95'][0]:+.4f}, {res['END']['ci95'][1]:+.4f}]")
if all(k in bits for k in ("pred-x", "pred", "shuf-x", "shuf")):
    d = (bits["pred-x"][1] - bits["pred"][1]) - (bits["shuf-x"][1] - bits["shuf"][1])
    out["paired"]["(pred-x - pred) - (shuf-x - shuf)"] = {"all": paired(d), "END": paired(d, is_end)}
    r_ = out["paired"]["(pred-x - pred) - (shuf-x - shuf)"]["all"]
    print(f"  prediction-specific conjunction increment: {r_['mean']:+.4f} [{r_['ci95'][0]:+.4f}, {r_['ci95'][1]:+.4f}]")
json.dump(out, open(f"{OUT}/predread-compare.json", "w"), indent=1)
