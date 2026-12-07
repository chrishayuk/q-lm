"""EXPLORATORY (2026-12-07 overnight): stories from engine candidates and checkpoints on fresh development prompts, for
blind reading and diversity measures. Sampling: temperature T, nucleus top_p, over the story session's next-token
distribution (story memory and opening prior of the model included), up to --sentences sentences or --tokens tokens.

    python3 v6/gen_candidates.py --rows 64:128 --out docs/stories/overnight-1207 \
        --model g3H2xL=ckpt/...-g3H2xL --model dv3=spec:docs/tables/explore/candidates/dv3-engine.json ...
Prompts: training-corpus pretrain/data/devprompts-v1/prompts.tsv (distinct rows only); log the rows used in
pretrain/releases/devprompts-v1-use.tsv. Prototype status: evaluation only."""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--model", action="append", required=True, help="NAME=ckpt_dir or NAME=spec:SPEC.json")
ap.add_argument("--rows", default="64:128")
ap.add_argument("--prompts", default=os.path.expanduser("~/chris-source/training-corpus/pretrain/data/devprompts-v1/prompts.tsv"))
ap.add_argument("--T", type=float, default=0.6)
ap.add_argument("--top_p", type=float, default=0.8)
ap.add_argument("--sentences", type=int, default=8)
ap.add_argument("--tokens", type=int, default=160)
ap.add_argument("--seed", type=int, default=701)
ap.add_argument("--story", default='{"in_sentence": 6.0, "cache_content": 0.0}', help="story-memory coefficients for generation (BND-005's setting; {} keeps the scoring ones)")
ap.add_argument("--out", required=True)
A = ap.parse_args()

import qlm  # noqa: E402
import engine_candidate as EC  # noqa: E402

a, b = map(int, A.rows.split(":"))
rows = [l.rstrip("\n").split("\t") for l in open(A.prompts) if not l.startswith("#")]
rows = [r for r in rows if a <= int(r[0]) < b and r[3] == "1"]
os.makedirs(os.path.join(ROOT, A.out), exist_ok=True)


def load(spec):
    name, src = spec.split("=", 1)
    if src.startswith("spec:"):
        M, eng, _ = EC.build(src[5:])
    else:
        M = qlm.load(os.path.join(ROOT, src), offline=True)
        eng = M.engine
    st = json.loads(A.story)
    if st:
        eng = eng.with_story_params(**st)
    return name, M, eng


def sample(lp, rng):
    z = lp / A.T
    p = np.exp(z - z.max())
    p /= p.sum()
    o = np.argsort(-p)
    c = np.cumsum(p[o])
    keep = o[:int(np.searchsorted(c, A.top_p)) + 1]
    q = p[keep] / p[keep].sum()
    return int(rng.choice(keep, p=q))


def story(M, eng, prompt, rng):
    s = eng.story_session(A.tokens + 64, None)
    words = prompt.split()
    for w in words:
        s.push_unscored(M.index.get(w, M.index.get("<unk>")))
    s.push_unscored(M.END)
    out, sents, n = [], 1, 0
    cur = []
    while sents < A.sentences and n < A.tokens:
        t = sample(np.asarray(s.next_log_probs()), rng)
        s.push_unscored(t)
        n += 1
        if t == M.END:
            out.append(" ".join(cur))
            cur, sents = [], sents + 1
        else:
            cur.append(M.word(t))
    if cur:
        out.append(" ".join(cur))
    return [prompt] + out


res = {}
for spec in A.model:
    name, M, eng = load(spec)
    rng = np.random.default_rng(A.seed)
    stories = [{"row": int(r[0]), "story": story(M, eng, r[4], rng)} for r in rows]
    json.dump({"model": spec, "story_params": A.story, "T": A.T, "top_p": A.top_p, "seed": A.seed, "stories": stories},
              open(os.path.join(ROOT, A.out, f"{name}.json"), "w"), indent=1)
    toks = [w for st in stories for s_ in st["story"][1:] for w in s_.split()]
    bi = list(zip(toks, toks[1:]))
    sents = [s_ for st in stories for s_ in st["story"][1:]]
    res[name] = {"stories": len(stories), "tokens": len(toks), "distinct2": len(set(bi)) / max(1, len(bi)),
                 "repeated_sentence_share": 1 - len(set(sents)) / max(1, len(sents))}
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(os.path.join(ROOT, A.out, "diversity.json"), "w"), indent=1)
