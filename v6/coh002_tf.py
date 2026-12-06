"""EXPLORATORY (2026-12-06, QLM-COHERENCE-002): does the sentence model know its nonsense is nonsense?
Sentences of BND-004's best arm (H2xL+R + PQC, seed 301) split by the two blind readers: PASSED (before both readers'
first break) and NONSENSE (a first break both or either reader typed nonsense); plus real dev sentences (dev 2000-2299).
Each scored teacher-forced, alone, by the sentence model (H2xL+R, no story context) and by the external J1 judge.
If the model scores its nonsense like its passed sentences while J1 separates them, the model cannot tell (representation
or readout); if the model separates them too, the failure is in sampling."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.argv = [sys.argv[0]]
import storygen_score as S  # noqa: E402 (judges)
import gen003 as G3  # noqa: E402
vocab = open(os.path.join(G3.FRCK, "vocab.txt")).read().splitlines(); idx = {w: i for i, w in enumerate(vocab)}
B = "docs/stories/bnd-004/blind"
key = {k["id"]: k for k in json.load(open(f"{B}/key.json"))}
R = {x: {a["id"]: a for a in json.load(open(f"{B}/reader-{x}.json"))} for x in "AB"}
rows = {r["prompt_index"]: r for r in map(json.loads, open("docs/stories/bnd-001/LRQ-T06c0.jsonl")) if r["seed"] == 301}
grp = {"passed": [], "nonsense": []}
for s, k in key.items():
    if k["arm"] != "H2xL+R+PQC T0.6 c0":
        continue
    r = rows[k["prompt_index"]]
    fb = min(R[x][s]["first_break"] or 99 for x in "AB")
    grp["passed"] += [g for g in r["gen"][:fb - 1] if g]
    for x in "AB":
        if R[x][s]["type"] == "nonsense":
            grp["nonsense"].append(r["gen"][R[x][s]["first_break"] - 1]); break
dev = open("data/ts/dev.txt").read().split("\n")[2000:2300]
grp["real (dev)"] = [d.split() for d in dev if d]
th, W = G3.theta("H2xL+R"), G3.readout("H2xL+R")
out = {}
for name, ss in grp.items():
    seqs = [[idx.get(w, idx["<unk>"]) for w in s] + [G3.V] for s in ss]
    F = G3.frame(G3.pairs_safe(seqs), seqs, G3.pF)
    tb = G3.tok_bits(F, th, W)
    recs = [{"prompt": [], "cont": s, "stopped": "end"} for s in ss]
    j1 = S.g.j1_bits(S.g.j1_costs(S.judge, recs), recs)
    jb = sum(a for a, _ in j1) / sum(n for _, n in j1)
    out[name] = {"n": len(ss), "model_bits_per_token": float(tb.mean()), "J1_bits_per_token": float(jb),
                 "model_sentence_bits": float(np.mean([tb[o:o + len(q)].sum() for o, q in zip(np.cumsum([0] + [len(q) for q in seqs[:-1]]), seqs)]))}
    print(name, out[name], flush=True)
json.dump(out, open("docs/tables/explore/coherence-002-tf.json", "w"), indent=1)
