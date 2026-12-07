"""Dev diagnostic (ARCH-017): bAbI "where" tasks 1-3 from the VALIDATION split (disjoint from the test split BENCH scores),
forced choice among the six locations by the next-token log-prob, in BENCH's prompt format. 200 items per task.
    python3 v6/babidev.py ARM=SPEC ..."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lamdev as LD
LOC = ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"]
rows = [json.loads(l) for l in open(os.path.expanduser("~/chris-source/qlm-bench-artifacts/babi-where-valid.jsonl"))]
by = {t: [r for r in rows if r["task"] == t][:200] for t in (1, 2, 3)}
for arm in sys.argv[1:]:
    name, spec = arm.split("=", 1); be = LD.load(spec); M = be.model if hasattr(be, "model") else be.inner.model
    ids = [M.index[w] for w in LOC]; res = {}
    for t, rs in by.items():
        a = []
        for r in rs:
            s = be.session(4096)
            for x in be.encode(f"Passage: {r['passage']}Question: {r['question']}\nAnswer:"):
                s.push_unscored(x)
            lp = np.asarray(s.next_log_probs()); a.append(LOC[int(np.argmax(lp[ids]))] == r["answer"])
        res[t] = np.mean(a)
    print(name, " ".join(f"task{t} {v:.3f}" for t, v in res.items()), flush=True)
