"""EXPLORATORY (2026-12-07, QLM-ARCH): stories from eptr-backend arms (v6/eptr_backend.py) on fresh development prompts,
with gen_candidates.py's sampling (T 0.6, top-p 0.8, 8 sentences including the prompt, 160 tokens, seed 701).
    python3 v6/gen_eptr.py --rows 128:224 --out docs/stories/arch-1207 --arm NAME=SPEC.json [--arm ...]
Writes OUT/NAME.json and OUT/NAME.jsonl (one story per line, for v6/blind.py) and OUT/diversity.json."""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lamdev as LD  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arm", action="append", required=True)
ap.add_argument("--rows", default="128:224")
ap.add_argument("--prompts", default=os.path.expanduser("~/chris-source/training-corpus/pretrain/data/devprompts-v1/prompts.tsv"))
ap.add_argument("--T", type=float, default=0.6), ap.add_argument("--top_p", type=float, default=0.8)
ap.add_argument("--sentences", type=int, default=8), ap.add_argument("--tokens", type=int, default=160)
ap.add_argument("--seed", type=int, default=701), ap.add_argument("--out", required=True)
A = ap.parse_args()
a, b = map(int, A.rows.split(":"))
rows = [l.rstrip("\n").split("\t") for l in open(A.prompts) if not l.startswith("#")]
rows = [r for r in rows if a <= int(r[0]) < b and r[3] == "1"]
os.makedirs(A.out, exist_ok=True)


def sample(lp, rng):
    z = lp / A.T
    p = np.exp(z - z.max())
    p /= p.sum()
    o = np.argsort(-p)
    keep = o[:int(np.searchsorted(np.cumsum(p[o]), A.top_p)) + 1]
    return int(rng.choice(keep, p=p[keep] / p[keep].sum()))


res = {}
for arm in A.arm:
    name, spec = arm.split("=", 1)
    be = LD.load(spec)
    M = (be.inner.model if hasattr(be, "inner") else be.model)
    rng = np.random.default_rng(A.seed)
    out = []
    for r in rows:
        s = be.session(A.tokens + 64)
        for w in r[4].split():
            s.push_unscored(M.index.get(w, be.unk))
        s.push_unscored(be.END)
        sents, cur, n, k = [r[4]], [], 0, 1
        while k < A.sentences and n < A.tokens:
            t = sample(np.asarray(s.next_log_probs()), rng)
            s.push_unscored(t)
            n += 1
            if t == be.END:
                sents.append(" ".join(cur))
                cur, k = [], k + 1
            else:
                cur.append(M.word(t))
        if cur:
            sents.append(" ".join(cur))
        out.append({"row": int(r[0]), "story": sents})
    json.dump({"arm": name, "spec": spec, "checkpoint_id": be.checkpoint_id, "T": A.T, "top_p": A.top_p, "seed": A.seed,
               "stories": out}, open(os.path.join(A.out, name + ".json"), "w"), indent=1)
    with open(os.path.join(A.out, name + ".jsonl"), "w") as fh:
        for st in out:
            fh.write(json.dumps({"prompt": st["story"][0], "sentences": st["story"][1:], "row": st["row"], "seed": A.seed}) + "\n")
    toks = [w for st in out for s_ in st["story"][1:] for w in s_.split()]
    bi = list(zip(toks, toks[1:]))
    ss = [s_ for st in out for s_ in st["story"][1:]]
    res[name] = {"stories": len(out), "tokens": len(toks), "distinct2": len(set(bi)) / max(1, len(bi)),
                 "repeated_sentence_share": 1 - len(set(ss)) / max(1, len(ss))}
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(os.path.join(A.out, "diversity.json"), "w"), indent=1)
