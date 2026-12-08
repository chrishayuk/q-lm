"""M5 confirmation (2026-12-08): dv3c vs dv3 on the SELECT split (dev sentences 1000-2999), which no fit or choice has
read. The dv3c-vs-dv3 decision used dev 0-999 (its own early-stopping and choice set) at unmatched iterations.

bnd005.py is in the frozen lineage and is not edited. This script imports it and evaluates states with its own Frame
and report, on SRC["sel"] with the same story ids (dev.txt.story offset 1000). Iterations are not matched, so the
comparison brackets them: dv3 at 148 (bnd005-dv3-ro100k) and at 243 (bnd005-dv3-ro100k-c), against dv3c at 177. If dv3c
beats dv3 at 243, more iterations do not explain the difference.
Paired by STORY: per-story bit differences, with a bootstrap over stories (10000 resamples, seed 0).
    python3 v6/bnd005_select.py STATE.npz ...   -> docs/tables/explore/bnd005-select-confirm.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
STATES = sys.argv[1:]
sys.argv = ["bnd005", "eval", "select-confirm"]
import bnd005 as B  # noqa: E402  (changes directory to the repository root)
G3 = B.G3

sel = G3.SRC["sel"]
sid = np.array(B.stories("data/ts/dev.txt.story", 1000 + len(sel))[1000:])
hd = B.Frame(G3.frame(G3.DATA["sel"], sel, G3.pF, G3.H1RAW["sel"]), sel, list(sid), B.A.win)
story_of_row = np.repeat(sid, [len(s) for s in sel])
res = {"split": "select dev 1000-%d" % (999 + len(sel)), "sentences": len(sel), "states": {}}
bits = {}
for p in STATES:
    st = B.load_state(p, B.A.win); tb = hd.tok_bits(st); bits[p] = tb
    res["states"][p] = {"bits": float(tb.mean()), "rows": int(len(tb))}
    print(f"{p}: select bits {tb.mean():.4f} ({len(tb)} tokens)", flush=True)
u, inv = np.unique(story_of_row, return_inverse=True)
rng = np.random.default_rng(0); R = rng.integers(0, len(u), size=(10000, len(u)))
res["paired"] = {}
for i, a in enumerate(STATES):
    for b in STATES[i + 1:]:
        d = bits[a] - bits[b]; s_sum = np.bincount(inv, d, len(u)); s_n = np.bincount(inv, None, len(u))
        boot = s_sum[R].sum(1) / s_n[R].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        res["paired"][f"{a} - {b}"] = {"mean": float(d.mean()), "ci95": [float(lo), float(hi)], "stories": int(len(u))}
        print(f"  {os.path.basename(a)} - {os.path.basename(b)}: {d.mean():+.4f} bits/token, 95% CI [{lo:+.4f}, {hi:+.4f}] over {len(u)} stories", flush=True)
json.dump(res, open("docs/tables/explore/bnd005-select-confirm.json", "w"), indent=1)
