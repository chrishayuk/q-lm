"""QLM-STRUCTURE-001 stage 1 (docs/qlm-structure-001-protocol.md): cross-fitted probability-space
mixtures of per-token predictions on the select split.

    python3 -I -u v6/structure001.py
Prototype status: analysis or report; cross-fitted probability-space mixtures of per-token predictions (not ported);
no qlm engine use.
"""
import collections, json, math, os

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(R)
SRC = {"S0": "runs/structure001/s0-100k.tok.npy", "S2": "runs/structure001/s2-100k.tok.npy",
       "F1": "runs/parity/fblock-F1-100k.tok.npy", "F3": "runs/parity/fblock-F3-100k-m2.tok.npy",
       "TF": "data/ts/llama-L1-sel-100000-s1.tok.npy"}
EXPECT = {"S0": 3.9832, "S2": 3.9558}
MIXES = [("S2", "F3"), ("S0", "F3"), ("S2", "F1"), ("S0", "S2"), ("F1", "F3"), ("S2", "TF")]
log = open("docs/tables/structure001.log", "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + "\n")


bits = {}
for k, p in SRC.items():
    b = np.load(p).astype(np.float64)
    b = -b if b.mean() < 0 else b  # FBLOCK and TF dumps hold log2 p; the lexical dumps hold bits
    assert len(b) == 25865 and np.all(np.isfinite(b)), k
    bits[k] = b
for k, v in EXPECT.items():
    assert abs(bits[k].mean() - v) < 1e-4, f"reproduction gate failed: {k} {bits[k].mean():.5f} vs {v}"
say("reproduction gate passed:", {k: round(bits[k].mean(), 5) for k in bits})

# select-split groups (as BLOCK-PARITY-001 / qexp)
dev = [l.split() for l in open("data/ts/dev.txt")]
story = [int(x) for x in open("data/ts/dev.txt.story")]
counts = collections.Counter(w for l in open("data/ts/train-100000.txt") for w in l.split())
rank = {w: i for i, (w, _) in enumerate(counts.most_common())}
pos, freq, elig, ts = [], [], [], []
for i in range(1000, 3000):
    s = dev[i] + ["END"]
    for t, w in enumerate(s):
        pos.append(t)
        r = rank.get(w)
        freq.append("END" if w == "END" else "top50" if r is not None and r < 50 else "51-500" if r is not None and r < 500 else "rarer")
        elig.append(w != "END" and w in s[:t])
        ts.append(story[i])
pos, freq, elig, ts = np.array(pos), np.array(freq), np.array(elig), np.array(ts)
band = np.select([pos <= 1, pos <= 4, pos <= 9], [0, 1, 2], 3)
BANDS = ["0-1", "2-4", "5-9", "10+"]
groups = {**{f"pos {b}": band == i for i, b in enumerate(BANDS)}, **{f"freq {k}": freq == k for k in ("top50", "51-500", "rarer", "END")},
          "retrieval-eligible": elig, "not eligible": ~elig}
us, sidx = np.unique(ts, return_inverse=True)
fold = (sidx % 2)  # story halves: even / odd index among sorted unique story ids
BOOT = np.random.default_rng(0).integers(0, len(us), size=(10000, len(us)))
scnt = np.bincount(sidx, minlength=len(us)).astype(float)


def contrast(a, b):
    d = a - b
    ssum = np.bincount(sidx, d, minlength=len(us))
    bs = ssum[BOOT].sum(1) / scnt[BOOT].sum(1)
    ci = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    return {"diff": float(d.mean()), "ci95": ci, "counts": bool((ci[0] > 0 or ci[1] < 0) and abs(d.mean()) >= 0.05),
            "by_group": {g: float(d[m].mean()) for g, m in groups.items()}}


def em(P, iters=500):
    """Mixture weights maximising mean log sum_k pi_k P[:, k] (P: target probabilities)."""
    pi = np.full(P.shape[1], 1.0 / P.shape[1])
    for _ in range(iters):
        r = P * pi
        r /= r.sum(1, keepdims=True)
        new = r.mean(0)
        if np.abs(new - pi).max() < 1e-12:
            break
        pi = new
    return pi


res = {"models": {k: {"bits": float(v.mean()), **{g: float(v[m].mean()) for g, m in groups.items()}} for k, v in bits.items()}, "mixtures": {}}
mixed = {}
for a, b in MIXES:
    P = np.stack([2.0 ** -bits[a], 2.0 ** -bits[b]], 1)
    out = np.zeros(len(P))
    weights = {}
    for f in (0, 1):
        for bi, bn in enumerate(BANDS):
            fit = (fold != f) & (band == bi)
            score = (fold == f) & (band == bi)
            pi = em(P[fit])
            weights[f"fold{f} {bn}"] = [float(x) for x in pi]
            out[score] = -np.log2(P[score] @ pi)
    name = f"M({a},{b})"
    mixed[name] = out
    best = a if bits[a].mean() <= bits[b].mean() else b
    res["mixtures"][name] = {"bits": float(out.mean()), "weights": weights, "better_component": best,
                             "vs_better": contrast(out, bits[best]), **{g: float(out[m].mean()) for g, m in groups.items()}}
    c = res["mixtures"][name]["vs_better"]
    say(f"{name:10s} {out.mean():.4f}  vs {best} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] counts {c['counts']}  "
        f"weight on {b} by band (fold0): " + " ".join(f"{bn} {weights[f'fold0 {bn}'][1]:.2f}" for bn in BANDS))
    say("           by group: " + " ".join(f"{g}={v:+.3f}" for g, v in c["by_group"].items()))
res["primary_vs_lexical_control"] = contrast(mixed["M(S2,F3)"], mixed["M(S0,S2)"])
res["primary_vs_transformer_reference"] = contrast(mixed["M(S2,F3)"], mixed["M(S2,TF)"])
p = res["primary_vs_lexical_control"]
say(f"M(S2,F3) - M(S0,S2): {p['diff']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] counts {p['counts']}")
first = res["mixtures"]["M(S2,F3)"]["vs_better"]["counts"] and res["mixtures"]["M(S2,F3)"]["vs_better"]["diff"] < 0
second = p["counts"] and p["diff"] < 0
res["reading"] = "complementary" if first and second else "partly complementary" if first else "not complementary at this resolution"
# descriptive only
res["descriptive"] = {"corr_S2_F3_bits": float(np.corrcoef(bits["S2"], bits["F3"])[0, 1]),
                      "share_F3_better_than_S2": float((bits["F3"] < bits["S2"]).mean()),
                      "oracle_min_S2_F3_unattainable": float(np.minimum(bits["S2"], bits["F3"]).mean())}
say("READING:", res["reading"], "| descriptive:", json.dumps(res["descriptive"]))
json.dump(res, open("docs/tables/structure001.json", "w"), indent=1)
say("written docs/tables/structure001.json")
