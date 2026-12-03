"""WG-003 parity: composite.py's full-distribution conjunction component (WGConjComp) must give the
same observed-token probabilities as the experiment's decoder (v4/conj.py, learned_backoff) on the
selection stories, and its distributions must sum to 1.

    python3 -I tools/check_conj_parity.py SEL_DIR N OPS U       e.g. data/ts-sel 10000 w:w:succ c
Prototype status: experiment harness; parity check: v2/composite.py's conjunction component against v4/conj.py; no
qlm engine use.
"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
d, n, ops, u = sys.argv[1:5]
os.environ["NO_GATE"] = "1"
# 1. the experiment's probabilities (conj.py's definitions, its counts on the decoder stories)
sys.argv = ["conj.py", d, n, f"{d}/base-{n}.dump", ops]
src = open(os.path.join(here, "..", "v4", "conj.py")).read()
C = {"__file__": os.path.join(here, "..", "v4", "conj.py"), "__name__": "parity"}
exec(compile(src[: src.index("t0 = time.time()")], "conj.py", "exec"), C)
Cn, Nn = C["counts"]()
name = f"j:{u}:{C['P']}"
ref = {}
for key, tok, st in C["walk"](C["sel"][:12], C["sel_rows"]):
    pu = C["p_uni"](tok)
    ref[key] = C["learned_backoff"](Cn, Nn, name, C["P"], st[name], tok, pu) if st else pu
# 2. composite.py's component, built by composite itself
sys.argv = ["composite.py", d, n, "--arm", "A", "--story", f"wgconj={ops}/{u}"]
g = {"__name__": "parity", "__file__": os.path.join(here, "..", "v2", "composite.py")}
sys.path.insert(0, os.path.join(here, "..", "v2"))
src = open(os.path.join(here, "..", "v2", "composite.py")).read()
exec(compile(src[: src.index("learn_secs = time.time() - t_learn")], "composite.py", "exec"), g)
m = [x for x in g["models"] if type(x).__name__ == "WGConjComp"][0]
worst, worst_sum, cnt = 0.0, 0.0, 0
V, END = g["V"], g["END"]
for i in sorted({k[0] for k in ref}):
    ps = m.probs_ctx(g["dev"][i], i)
    for t, p in enumerate(ps):
        if (i, t) in ref:
            worst = max(worst, abs(p - ref[(i, t)]) / ref[(i, t)])
            cnt += 1
    for t in range(0, len(g["dev"][i]) + 1, 3):  # normalisation at every third prefix
        dd = m.dist(m.context(i) + [g["wid"][x] for x in g["dev"][i][:t]])
        tot = sum(dd.get(w, dd["__rest__"] * m.base.p_uni(w)) for w in list(range(V)) + [END])
        worst_sum = max(worst_sum, abs(tot - 1))
print(f"parity over {cnt} selection tokens: worst relative difference {worst:.1e}; worst |sum - 1| {worst_sum:.1e}")
sys.exit(0 if worst < 1e-9 and worst_sum < 1e-9 else 1)
