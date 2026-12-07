"""In-distribution check for QLM-BND-008: fresh stories from the TRAINING templates (v6/synth_bind.py, another seed);
the final word against its foil (the other entity's object or place), through an engine candidate. Twins exchange answer
and foil. Usage: python3 v6/synth_check.py SPEC [N]"""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_candidate as EC  # noqa: E402
import synth_bind as SB  # noqa: E402

M, eng, _ = EC.build(sys.argv[1])
if os.environ.get("SYNTH_V2"):
    SB.use_v2()
n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
rng = np.random.default_rng(99)
acc = {0: [], 1: [], 2: []}
for _ in range(n):
    a, b = rng.choice(SB.NAMES, 2, replace=False)
    x, y = rng.choice(SB.OBJECTS, 2, replace=False)
    p, q = rng.choice(SB.PLACES, 2, replace=False)
    g, lk, m1, m2, sty, cr = ("got", "liked", "walked", "ran", "was happy at", "picked up") if not SB.V2 else (
        str(rng.choice(SB.GET)), str(rng.choice(SB.LIKE)), str(rng.choice(SB.MOVE)), str(rng.choice(SB.MOVE)),
        str(rng.choice(SB.STAY)), str(rng.choice(SB.CARRY)))
    items = [(0, [f"{a} {g} a {x} .", f"{b} {g} a {y} ."], f"{a} {lk} the", x, y),
             (1, [f"{a} {m1} to the {p} .", f"{b} {m2} to the {q} ."], f"{a} {sty} the", p, q),
             (2, [f"{a} {cr} the {x} .", f"{b} {m2} to the {q} .", f"{a} {m1} to the {p} ."], f"the {x} was in the", p, q)]
    for kind, ctx, pre, ans, foil in items:
        for swap in (False, True):
            sw = {ans: foil, foil: ans}
            c = [" ".join(sw.get(w, w) for w in s.split()) for s in ctx] if swap else ctx
            gold, other = (foil, ans) if swap else (ans, foil)
            s = eng.story_session(256, None)
            for sent in c:
                for w in sent.split():
                    s.push_unscored(M.index[w])
                s.push_unscored(M.END)
            for w in pre.split():
                s.push_unscored(M.index[w])
            lp = np.asarray(s.next_log_probs())
            acc[kind].append(lp[M.index[gold]] - lp[M.index[other]])
for k, name in ((0, "own"), (1, "loc"), (2, "chain")):
    m = np.array(acc[k])
    print(os.path.basename(sys.argv[1]), f"in-dist {name}", round(float((m > 0).mean()), 3), round(float(m.mean()), 2))
