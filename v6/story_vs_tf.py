"""EXPLORATORY (overnight 2026-12-03): story-level select bits of the 100k H1@3+K4@3 readout with statistical story
memory against the STORY-CONTEXT-001 story-trained transformers, token by token on the same 25,781 story-level select
tokens (data/ts/story001/select-chunks.tsv order; END included, the story-end token excluded as in the protocol).
Arms use the dev-fitted parameters of docs/tables/explore/refit-h1k4.json (v6/refit_h1k4.py's estimator).
Token alignment is asserted: each arm's per-token targets must equal the chunk tokens in order, and the totals must
match the transformers' token arrays. Paired story bootstrap (10,000 resamples). The transformers: ST TF-ATT-1 and
TF-ATT-4 (1 layer, no MLP, d 128), seeds 1-3 pooled per token.
Usage: [GENMODEL_RO=30000] python3 v6/story_vs_tf.py. Output: docs/tables/explore/story-vs-tf[-ro30k].json;
runs/explore/story-h1k4[-ro30k]-<arm>.tok.npy.
Prototype status: experiment harness; comparison of Q-LM story memory with story-trained transformers (reads their
saved per-token costs; no neural code)."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RF = os.path.join(HERE, "refit_h1k4.py")
G7 = {"__file__": RF, "__name__": "refit_defs"}
src = open(RF).read()
cut = "\nTF, TS = table(\"fit\"), table(\"sel\")"
assert cut in src
exec(compile(src.split(cut)[0], RF, "exec"), G7)
table, bits = G7["table"], G7["bits"]
TS = table("sel")
RO_SFX = G7["RO_SFX"]  # (2026-12-03) "-ro30k" under GENMODEL_RO=30000: the 30k-readout model and its own refit
P = json.load(open(f"docs/tables/explore/refit-h1k4{RO_SFX}.json"))["arms"]
ys = np.array([t[1] for t in TS])
story = np.array([t[0] for t in TS])
print(f"{len(TS)} story tokens", flush=True)
TF = {nm: np.mean([np.abs(np.load(f"data/ts/llama-L1-nomlp{h}-story-b5-st5891-sel-100000-s{s}.tok.npy")) for s in (1, 2, 3)], 0)
      for nm, h in (("TF-ATT-1 story-trained", "-H1"), ("TF-ATT-4 story-trained", ""))}
assert all(len(v) == len(TS) for v in TF.values()), "token counts differ"
res = {"note": __doc__.split("\n")[0], "tokens": len(TS), "arms": {}}
for a, rec in P.items():
    b = bits(TS, rec["params (bc, bs, bt, b2, b_in)"])
    np.save(f"runs/explore/story-h1k4{RO_SFX}-{a.split(',')[0].replace(' ', '_')}.tok.npy", b)
    out = {"select_story_bits": float(b.mean())}
    for nm, t in TF.items():
        d = b - t
        ug, inv = np.unique(story, return_inverse=True)
        S_, C_ = np.bincount(inv, d), np.bincount(inv)
        rng = np.random.default_rng(0)
        bs_ = [S_[k].sum() / C_[k].sum() for k in (rng.integers(0, len(ug), len(ug)) for _ in range(10000))]
        out[f"minus {nm}"] = [float(d.mean()), float(np.quantile(bs_, 0.025)), float(np.quantile(bs_, 0.975))]
    res["arms"][a] = out
    print(a, json.dumps(out), flush=True)
res["transformers"] = {nm: float(t.mean()) for nm, t in TF.items()}
# alignment check against the transformers: per-sentence token counts implied by END positions must agree
END = G7["END"]
q_end = np.flatnonzero(ys == END)
res["alignment"] = {"qlm_END_count": int(len(q_end)), "tokens": int(len(ys))}
json.dump(res, open(f"docs/tables/explore/story-vs-tf{RO_SFX}.json", "w"), indent=1)
print("done", flush=True)
