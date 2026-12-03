"""READING ONLY (2026-12-01; 100k cell added in the daytime programme): the overnight exploratory Q-LM arms against every transformer seed.
No fitting. Reads per-token select dumps (dev 1000-2999, 25,865 tokens, bits):
  Q-LM:  runs/explore/*.tok.npy (exploratory, chosen on dev 0-999)
  TF:    data/ts/llama-L1-nomlp[-H1]-sel-N-sS.tok.npy (TF-ATT-4 / TF-ATT-1, seeds 1-3; stored as log2 p, negated)
Reports per-seed totals, seed range, and Q-LM minus the seed mean and minus each seed with the frozen
BLOCK-PARITY-001 story bootstrap (10,000 resamples, rng 0), overall and on retrieval-eligible tokens.
The BLOCK-PARITY-001 counting rule (interval excludes 0, |size| >= 0.05, exceeds the seed range) is
applied descriptively; nothing here is a qualified reading.
Output: docs/tables/explore/tf-seed-compare.json.
Prototype status: analysis or report; Q-LM arms against every transformer seed; no qlm engine use."""
import json, os

import numpy as np

dev = [l.split() for l in open("data/ts/dev.txt")]
story = [int(x) for x in open("data/ts/dev.txt.story")]
elig, tok_story = [], []
for i in range(1000, 3000):
    s = dev[i] + ["END"]
    for t, w in enumerate(s):
        elig.append(w != "END" and w in s[:t])
        tok_story.append(story[i])
elig, tok_story = np.array(elig), np.array(tok_story)
assert len(elig) == 25865
us, sidx = np.unique(tok_story, return_inverse=True)
BOOT = np.random.default_rng(0).integers(0, len(us), size=(10000, len(us)))


def boot(d, m):
    ssum = np.bincount(sidx, d * m, minlength=len(us))
    scnt = np.bincount(sidx, m.astype(float), minlength=len(us))
    bs = ssum[BOOT].sum(1) / scnt[BOOT].sum(1)
    return {"diff": float((d * m).sum() / m.sum()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}


TF = {"TF-ATT-4": "llama-L1-nomlp", "TF-ATT-1": "llama-L1-nomlp-H1"}
QLM = {1000: {"BC coop (block-penalised, cooperative)": "coop-3e-05", "BC coop tied": "combo-tied"},
       10000: {"U penalised": "t10-U", "B penalised": "t10-B", "BC penalised": "t10-BC", "BC penalised tied": "t10-BC-tied-1", "H1 occurrence role (ctx, exploratory)": "ctx10k-H1", "H1s shuffled-role control (ctx)": "ctx10k-H1s", "H1@10 (ctx, dev-best)": "ctx10k-H1@10", "K2@10 static-role control": "ctx10k-K2@10"},
       # daytime 2026-12-01 (v6/day100k.py, m15 cell; paths relative to runs/) and the historical early-stopped arms
       100000: {"U refit3 (historical, early-stopped)": "../attnscale/100k/U-refit3", "BC (historical, early-stopped)": "../attnscale/100k/BC-100k",
                "B (historical, early-stopped)": "../attnscale/100k/B-100k",
                **{f"{a} (day, penalised)": f"../day100k/{a}" for a in ("U", "BCh", "Bh", "BC", "B", "BCh40")}, "H1@10 (ctx, 15k readout)": "ctx100k-H1@10", "K2@10 (ctx, 15k readout)": "ctx100k-K2@10", "H1@3 (ctx, 15k readout, dev-best)": "ctx100k-H1@3",
                # (2026-12-03) the converged 30k-readout H1@3+K4@3 and COOP-ATTN-001's FR (its native checkpoint's numpy reference)
                "H1@3+K4@3 (30k readout, converged)": "ctx100k-ro30000-H1@3+K4@3", "FR (COOP-ATTN-001, cooperative attention + readout refit)": "ctx100k-ro30000-H1@3+K4@3-coopFR"}}
ALL = np.ones(len(elig), bool)
out = {"note": "READING ONLY; exploratory Q-LM arms against transformer seeds; select split, story bootstrap"}
for n, arms in QLM.items():
    cell = out[str(n)] = {}
    tf = {k: {s: -np.load(f"data/ts/{v}-sel-{n}-s{s}.tok.npy") for s in (1, 2, 3)} for k, v in TF.items()}
    for k, seeds in tf.items():
        assert all(len(b) == 25865 and np.all(np.isfinite(b)) for b in seeds.values())
        tot = {s: float(b.mean()) for s, b in seeds.items()}
        cell[k] = {"seed_totals": tot, "seed_mean": float(np.mean(list(tot.values()))), "seed_range": max(tot.values()) - min(tot.values()),
                   "retrieval_seed_totals": {s: float(b[elig].mean()) for s, b in seeds.items()}}
    for name, f in arms.items():
        if not os.path.exists(f"runs/explore/{f}.tok.npy"):
            continue
        q = np.load(f"runs/explore/{f}.tok.npy")
        assert len(q) == 25865
        r = cell[name] = {"select": float(q.mean()), "retrieval": float(q[elig].mean())}
        for k, seeds in tf.items():
            mean = np.mean(list(seeds.values()), axis=0)
            o = boot(q - mean, ALL)
            rng = cell[k]["seed_range"]
            r[f"vs {k} mean"] = {"overall": o, "retrieval_eligible": boot(q - mean, elig),
                                 "counts_by_parity_rule": bool((o["ci95"][1] < 0 or o["ci95"][0] > 0) and abs(o["diff"]) >= 0.05 and abs(o["diff"]) > rng)}
            r[f"vs {k} per seed"] = {s: boot(q - b, ALL) for s, b in seeds.items()}
json.dump(out, open("docs/tables/explore/tf-seed-compare.json", "w"), indent=1)

for n in ("1000", "10000", "100000"):
    c = out[n]
    for k in TF:
        print(f"{n} {k}: seeds {', '.join(f'{v:.4f}' for v in c[k]['seed_totals'].values())}; mean {c[k]['seed_mean']:.4f}; range {c[k]['seed_range']:.4f}; "
              f"retrieval {', '.join(f'{v:.3f}' for v in c[k]['retrieval_seed_totals'].values())}")
    for name in QLM[int(n)]:
        if name not in c:
            continue
        r = c[name]
        print(f"  {name}: select {r['select']:.4f}, retrieval {r['retrieval']:.4f}")
        for k in TF:
            v = r[f"vs {k} mean"]
            f_ = lambda x: f"{x['diff']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]"
            print(f"    - {k} mean: overall {f_(v['overall'])}; retrieval {f_(v['retrieval_eligible'])}; counts {v['counts_by_parity_rule']}; "
                  f"per seed {', '.join(f_(x) for x in r[f'vs {k} per seed'].values())}")
