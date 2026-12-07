"""EXPLORATORY (2026-12-07, QLM-ARCH-005): second selection round on the ENGINE candidate (cache ON), dev data only.
Rule: docs/results/arch-2026-12-07.md, "Second round". Key/value split (kv) and recency 0.5 fixed; hops x gamma grid.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eptr_backend import EptrBackend  # noqa: E402

REF = "docs/tables/explore/candidates/dv3-ro100k-engine.json"
CONFIGS = [(h, g) for h in (1, 2) for g in (1.0, 2.0, 3.0)]
DIR = "docs/tables/explore/candidates"
DEVFILL = ["it was fun .", "the dog ran .", "mom smiled .", "the cat slept .", "it was late ."]


TOPK = int(os.environ.get("ARCH_TOPK", "0"))
ZS = os.environ.get("ARCH_ZEROSUM") == "1"


def make(hops, gamma):
    name = f"ekv-h{hops}-g{gamma:g}" + (f"-top{TOPK}" if TOPK else "") + ("-zs" if ZS else "")
    path = os.path.join(DIR, name + ".json")
    json.dump({"base_spec": REF, "gamma": gamma, "hops": hops, "rho": 0.5, "kv": True, "recency": 0.5, "topk": TOPK, "zerosum": ZS,
               "salience_state": "runs/explore/bnd005-dv3-ro100k.npz"}, open(path, "w"), indent=1)
    return path


lines = open("data/ts/dev.txt").read().splitlines()
sid = [int(x) for x in open("data/ts/dev.txt.story")]
stories = {}
for i, (l, s) in enumerate(zip(lines, sid)):
    stories.setdefault(s, []).append((i, l))
picked = [" ".join(l for _, l in v) for v in stories.values() if v[0][0] >= 3000][:100]


def probe_items(n=60):
    sys.argv = [sys.argv[0]]
    import arch001 as A1  # noqa: E402  (items only)
    rng = np.random.default_rng(20261207)
    out = [(c, ctx, pre, a, f) for c, k, ctx, pre, a, f, _ in A1.items(rng, n) if c != "COPY"]
    rng = np.random.default_rng(20261208)
    P, N = A1.POOLS["places"], A1.POOLS["names"]
    for k in range(n):
        a, b = rng.choice(N, 2, replace=False)
        x, y, z = rng.choice(P, 3, replace=False)
        fill = list(rng.choice(DEVFILL, int(rng.integers(0, 4)), replace=False))
        for first, last in ((x, z), (z, x)):
            ctx = [f"{a} sat in the {first} .", f"{b} sat in the {y} ."] + fill + [f"{a} sat in the {last} ."]
            out.append(("UPD", ctx, f"{a} slept in the", last, first))
    return out


def probe(be):
    ix, res = be.inner.model.index, {}
    for cls, ctx, prefix, ans, foil in ITEMS:
        ids = be.encode(" ".join(ctx) + " " + prefix)
        s = be.session(len(ids) + 2)
        for t in ids:
            s.push_unscored(t)
        lp = s.next_log_probs()
        res.setdefault(cls, []).append(lp[ix[ans]] - lp[ix[foil]] > 0)
    return {c: float(np.mean(v)) for c, v in res.items()}


def ts(be, streams):
    out = []
    for ids in streams:
        s = be.session(len(ids) + 2)
        for t in ids:
            out.append(-s.push(t) / np.log(2))
    return np.array(out)


be0 = EptrBackend(make(1, 0.0))  # build the engine backend before arch001 imports the research qlm module
ITEMS = probe_items()
streams = [be0.encode(t) for t in picked]
b0, p0 = ts(be0, streams), probe(be0)
print(f"engine alone: TS dev {b0.mean():.4f} bits/token over {len(b0)} tokens; probe {p0}", flush=True)
rows = []
for h, g in CONFIGS:
    be = EptrBackend(make(h, g))
    d, p = ts(be, streams) - b0, probe(be)
    mean = float(np.mean([p[c] for c in ("LOC", "ATTR", "CARRY", "UPD")]))
    feas = bool(d.mean() <= 0.01 and p["UPD"] >= p0["UPD"])
    rows.append({"hops": h, "gamma": g, "ts_delta": float(d.mean()), "ts_se": float(d.std(ddof=1) / np.sqrt(len(d))),
                 "probe": p, "probe_mean": mean, "feasible": feas})
    print(f"hops {h} gamma {g:g}: TS {d.mean():+.4f} ± {rows[-1]['ts_se']:.4f}  probe {p}  mean {mean:.3f}  "
          f"{'feasible' if feas else 'not feasible'}", flush=True)
ok = [r for r in rows if r["feasible"]]
choice = max(ok, key=lambda r: r["probe_mean"]) if ok else None
print("CHOSEN:", choice)
json.dump({"engine_alone": {"ts_bits": float(b0.mean()), "probe": p0}, "rows": rows, "choice": choice},
          open(os.environ.get("ARCH_OUT", "docs/tables/explore/arch-005.json"), "w"), indent=1)
