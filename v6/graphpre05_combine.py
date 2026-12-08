"""GRAPH-PRE-05b: does the transition score add to the language model's own score? score = LM + alpha * cos, where LM
is the model's npmi (or raw) for the candidate and cos the transition operator's similarity (v6/graphpre05.py, per
item). alpha is chosen on item set 1 (grid, 4-way accuracy) and reported on item set 2 (disjoint stories), against
alpha = 0. LM files: gmscore jsonl (numpy base) and pre01 engine jsonl (cr1-em), joined by (story, t).
    python3 v6/graphpre05_combine.py OP LMNAME=ARM:S1.jsonl:S2.jsonl ...   (OP: STATE, SAMESTORY, POSITION, ...)"""
import json, os, sys
import numpy as np

KINDS = ("TRUE", "LATER", "PAST", "OTHER")
GRID = [0.0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 1e5]


def load(path, arm=None, ctx="orig"):
    out = {}
    for l in open(path):
        r = json.loads(l)
        if (arm is None or r.get("arm") == arm) and r.get("ctx", ctx) == ctx:
            out[(r["story"], r["t"])] = r
    return out


def rates(m):
    m = np.asarray(m)
    return {"4way": float((m.argmax(1) == 0).mean()), **{f">{k}": float((m[:, 0] > m[:, i]).mean()) for i, k in enumerate(KINDS) if i}}


def join(tr, lm, op, key):
    ks = [k for k in tr if k in lm]
    return np.array([lm[k][key] for k in ks]), np.array([tr[k][op] for k in ks])


if __name__ == "__main__":
    op = sys.argv[1]
    T = {s: load(f"{os.environ.get('GP_OUT', 'runs/graphpre')}/pre05-s{s}.jsonl") for s in (1, 2)}
    for spec in sys.argv[2:]:
        name, rest = spec.split("=", 1); arm, f1, f2 = rest.split(":")
        L = {1: load(f1, arm), 2: load(f2, arm)}
        for key in ("npmi", "raw"):
            l1, c1 = join(T[1], L[1], op, key); l2, c2 = join(T[2], L[2], op, key)
            acc = [rates(l1 + a * c1)["4way"] for a in GRID]
            a = GRID[int(np.argmax(acc))]
            b, c = rates(l2), rates(l2 + a * c2)
            print(f"{name:6s} {key:4s} {op:9s} alpha {a:>5} (set 1, n {len(l1)}) | set 2 (n {len(l2)}) LM: " +
                  " ".join(f"{k} {v:.3f}" for k, v in b.items()) + " | LM+op: " + " ".join(f"{k} {v:.3f}" for k, v in c.items()), flush=True)
