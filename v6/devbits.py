"""Development bits per token on TinyStories v2 dev stories (validation 0-999), whole stories in order, any backend.
    python3 v6/devbits.py N_STORIES ARM=SPEC ...     (stories 0..N-1 of the dev split; a development measure)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lamdev as LD
import pre01 as P
n = int(sys.argv[1]); st = P.stories()[:n]
for arm in sys.argv[2:]:
    name, spec = arm.split("=", 1); be = LD.load(spec); tot, cnt = 0.0, 0
    for s in st:
        ids = be.encode(" ".join(s)); ses = be.session(len(ids) + 2)
        for x in ids:
            tot -= float(np.asarray(ses.next_log_probs())[x]); ses.push_unscored(x); cnt += 1
    print(f"{name:14s} dev bits/token {tot / cnt / np.log(2):.4f}  ppl {np.exp(tot / cnt):.2f}  ({cnt} tokens)", flush=True)
