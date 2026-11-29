"""ATTENTION-LEARN-001: the registered attention statistics for every arm (U, S, L-S, L-U) on the
whole select split, by position band, through the engine. Also applies the strict admissibility
rule: an arm is read only if every step up to its chosen round is admissible.

    <qlm venv python> -E -P -u v6/attnlearn_stats.py
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qexp  # noqa: E402

e = qexp.Exp("10k", "attnlearn-10k-stats")
qlm = qexp.qlm
R = json.load(open("docs/tables/attnlearn-10k.json"))
OUT = "runs/attnlearn/10k"
m0 = qlm.BlockModel("ckpt/fblock-F1-10k")
Q1 = 17
models = {"U": qlm.BlockModel("ckpt/fblock-F1-10k-att-uniform"), "S": qlm.BlockModel("ckpt/fblock-F1-10k-att-soft2t")}
strict = {}
for arm, a in R["arms"].items():
    ch = a["chosen_round"]
    ok = ch is not None and all(o in ("early stopping", "convergence") for r in a["rounds"][:ch] for o in r["outcomes"])
    strict[arm] = {"chosen_round": ch, "readable_under_strict_rule": bool(ok)}
    if ch is None:
        continue
    p = np.load(f"{OUT}/{arm}-round{ch}-params.npy")
    models[arm] = m0.with_attention({"selection": "all", "weighting": "softmax", "temp": 1.0}).with_relevance(
        np.ascontiguousarray(p[:Q1 * Q1].reshape(Q1, Q1)), [float(x) for x in p[Q1 * Q1:]])
band = lambda t: "2-4" if t <= 4 else "5-9" if t <= 9 else "10+"
out = {"strict_admissibility": strict, "stats": {}}
for name, mm in models.items():
    st = {b: {"n": 0, "entropy_bits": 0.0, "effective_reads": 0.0, "max_weight": 0.0, "candidates": 0.0} for b in ("2-4", "5-9", "10+")}
    for s in e.sel:
        for t, p in enumerate(mm.attention(s)):
            if len(p["route"]) < 2:
                continue
            d = st[band(t)]
            d["n"] += 1
            d["entropy_bits"] += p["entropy_bits"]
            d["effective_reads"] += p["effective_reads"]
            d["max_weight"] += max(w for _, w in p["route"])
            d["candidates"] += len(p["candidates"])
    for d in st.values():
        n = d.pop("n")
        for k in d:
            d[k] /= n
        d["positions"] = n
    out["stats"][name] = st
    e.log(f"{name:4s} " + "  ".join(f"{b}: eff {d['effective_reads']:.2f} of {d['candidates']:.1f}, H {d['entropy_bits']:.2f}, max {d['max_weight']:.2f}" for b, d in st.items()))
for arm in ("L-S", "L-U"):
    if arm in R["arms"] and "bb" in R["arms"][arm]:
        e.log(f"{arm} learned band biases (distance <=1, <=3, <=7, more): {[round(x, 3) for x in R['arms'][arm]['bb']]}")
e.log("strict admissibility: " + json.dumps(strict))
json.dump(out, open("docs/tables/attnlearn-10k-stats.json", "w"), indent=1)
e.log("written docs/tables/attnlearn-10k-stats.json")
