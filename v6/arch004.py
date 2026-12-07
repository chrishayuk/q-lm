"""EXPLORATORY (2026-12-07, QLM-ARCH-004): SELECTION of the entity-addressed copy configuration ON THE ENGINE CANDIDATE
(dv3-ro100k-engine, its own story cache on), dev data only. Rule, written before this run (docs/results/arch-2026-12-07.md):
among hops in {1, 2 (rho 0.5)} x gamma in {1, 2, 3}, keep those whose TinyStories dev cost is <= +0.01 bits/token
against the engine candidate alone; choose the best mean dev-probe accuracy over LOC, ATTR, CARRY.
TinyStories dev: the 40 stories of ARCH-002/003 (data/ts/dev.txt, first line index >= 3000), each encoded as one stream
by the backend (sentence ENDs as the engine inserts them), every token scored. Dev probe: ARCH-001's items.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eptr_backend import EptrBackend  # noqa: E402

REF = "docs/tables/explore/candidates/dv3-ro100k-engine.json"  # the budget's reference: the engine candidate with its cache
BASE = os.environ.get("ARCH_BASE", REF)
GS = [float(g) for g in os.environ.get("ARCH_GS", "1,2,3").split(",")]
CONFIGS = [(1, g) for g in GS] + [(2, g) for g in GS]
spec_dir = "docs/tables/explore/candidates"


def make(hops, gamma, base=None):
    base = base or BASE
    name = f"eboost-h{hops}-g{gamma:g}" + ("-nocache" if "nocache" in base else "")
    path = os.path.join(spec_dir, name + ".json")
    json.dump({"base_spec": base, "gamma": float(gamma), "hops": hops, "rho": 0.5,
               "salience_state": "runs/explore/bnd005-dv3-ro100k.npz"}, open(path, "w"), indent=1)
    return path


lines = open("data/ts/dev.txt").read().splitlines()
sid = [int(x) for x in open("data/ts/dev.txt.story")]
stories = {}
for i, (l, s) in enumerate(zip(lines, sid)):
    stories.setdefault(s, []).append((i, l))
picked = [" ".join(l for _, l in v) for v in stories.values() if v[0][0] >= 3000][:40]

be0 = EptrBackend(make(1, 0.0, REF))  # gamma 0: the engine candidate alone, with its cache (same code path)
streams = [be0.encode(t) for t in picked]


def ts_bits(be):
    out = []
    for ids in streams:
        s = be.session(len(ids) + 2)
        for t in ids:
            out.append(-s.push(t) / np.log(2))
    return np.array(out)


def dev_probe(be, n=60):
    sys.argv = [sys.argv[0]]
    import arch001 as A1  # noqa: E402  (items only; its model is not used here)
    rng = np.random.default_rng(20261207)
    res = {}
    for cls, k, ctx, prefix, ans, foil, sup in A1.items(rng, n):
        ids = be.encode(" ".join(ctx) + " " + prefix)
        s = be.session(len(ids) + 2)
        for t in ids:
            s.push_unscored(t)
        lp = s.next_log_probs()
        ix = be.inner.model.index
        res.setdefault(cls, []).append(lp[ix[ans]] - lp[ix[foil]])
    return {c: float(np.mean(np.array(v) > 0)) for c, v in res.items()}


b0 = ts_bits(be0)
p0 = dev_probe(be0)
print(f"engine alone: TS dev {b0.mean():.4f} bits/token over {len(b0)} tokens; probe {p0}", flush=True)
rows = []
for hops, g in CONFIGS:
    be = EptrBackend(make(hops, g))
    d = ts_bits(be) - b0
    p = dev_probe(be)
    feas = d.mean() <= 0.01
    rows.append({"hops": hops, "gamma": g, "ts_delta": float(d.mean()), "ts_se": float(d.std(ddof=1) / np.sqrt(len(d))),
                 "probe": p, "probe_mean": float(np.mean([p["LOC"], p["ATTR"], p["CARRY"]])), "feasible": bool(feas)})
    print(f"hops {hops} gamma {g:g}: TS {d.mean():+.4f} ± {rows[-1]['ts_se']:.4f}  probe {p}  mean(LOC,ATTR,CARRY) "
          f"{rows[-1]['probe_mean']:.3f}  {'feasible' if feas else 'over budget'}", flush=True)
ok = [r for r in rows if r["feasible"]]
choice = max(ok, key=lambda r: r["probe_mean"]) if ok else None
print("CHOSEN:", choice)
json.dump({"engine_alone": {"ts_bits": float(b0.mean()), "probe": p0}, "rows": rows, "choice": choice},
          open(os.environ.get("ARCH_OUT", "docs/tables/explore/arch-004.json"), "w"), indent=1)
