"""Parity fixtures for the engine port of the second ARCH window's mechanisms.

For fixed documents (the first 4 held-out TinyStories dev stories, line >= 3000 of data/ts/dev.txt), this records each
mechanism's next-token log-probabilities at fixed positions: the top 20 ids and values, plus the log-probability of the
realised next token. A Rust port must reproduce them to within 1e-4 (with the same engine below it).

Arms (each stacked on the one before, as in the candidate):
- engine: dv3-ro100k-engine (the reference below every mechanism);
- kn5: + KN5 log-linear memory (w 0.3);
- read: engine + gated two-read entity copy (no memory);
- stack: the scoring candidate stack5-h2g2;
- rep: stack5-h2g2-gen + no-repeat (generation setting).

Usage: python3 v6/port_fixtures.py OUT.json
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import lamdev as LD  # noqa: E402

C = "docs/tables/explore/candidates"
ARMS = {"engine": f"{C}/dv3-ro100k-engine.json", "kn5": f"{C}/kn5ll-w0.3.json", "read": f"{C}/ekv-zs-sharp-h2g2.json",
        "stack": f"{C}/stack5-h2g2.json", "rep": f"{C}/h2g2-rep4-gen.json"}
POSITIONS = (5, 20, 40, 60, 80)


def docs(n=4):
    """The first n held-out dev stories (as the held-out TinyStories evaluation assembles them)."""
    lines = open(os.path.join(ROOT, "data/ts/dev.txt")).read().splitlines()
    sid = [int(x) for x in open(os.path.join(ROOT, "data/ts/dev.txt.story"))]
    st = {}
    for i, (s, line) in enumerate(zip(sid, lines)):
        st.setdefault(s, []).append((i, line))
    return [" ".join(line for _, line in v) + " ." for v in st.values() if v[0][0] >= 3000][:n]


def main(out_path):
    os.chdir(ROOT)
    texts = docs()
    res = {"documents_sha256": [hashlib.sha256(t.encode()).hexdigest()[:16] for t in texts], "positions": POSITIONS,
           "arms": {}}
    for name, spec in ARMS.items():
        be = LD.load(spec)
        rows = []
        for d, t in enumerate(texts):
            ids = be.encode(t)
            s = be.session(len(ids) + 2)
            for i, tok in enumerate(ids):
                if i in POSITIONS:
                    lp = np.asarray(s.next_log_probs())
                    top = np.argsort(-lp)[:20]
                    rows.append({"doc": d, "pos": i, "next": int(tok), "lp_next": round(float(lp[tok]), 6),
                                 "top_ids": top.tolist(), "top_lp": [round(float(lp[j]), 6) for j in top]})
                s.push_unscored(tok)
        res["arms"][name] = {"spec": spec, "spec_sha256": hashlib.sha256(open(spec, "rb").read()).hexdigest()[:16],
                             "checkpoint_id": be.checkpoint_id, "rows": rows}
        print(name, len(rows), "rows")
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
