"""ARCH-D generation check (2026-12-08, exploratory): the same prompts and draws for every arm, sampled from the numpy
GenModel (base) / archd.GenModel2 (second block). Prompts: the first 3 sentences of development stories outside both
PRE-01 item sets (seed 3). Sampling: temperature 1, nucleus 0.9, one uniform per token from rng([seed, prompt]);
6 sentences (a sentence is closed at END or 30 tokens).
Measures (automatic; no narrative rule): exact restatement (a generated sentence equal to an earlier story sentence),
near-restatement (content-word Jaccard >= 0.6 with an earlier sentence), cap hits.
    python3 v6/archgen.py N NAME=STATE ...            -> runs/archd/gen-NAME.jsonl
The GPT-2 judge (evaluation tool) is run separately by v6/archgen_judge.py on the jsonl files."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pre01 as P
import gmscore as GM  # noqa: E402  (imports gen003: changes directory to the repository root)
import core  # noqa: E402

G3 = GM.G3
FUNC = set("the a an and to was he she it they of in his her said is with on for that had were at you i but so be not "
           "very then one day their them we me my up all too could would did do saw went time , . ! ? \" '".split())


def prompts(n):
    used = {it["story"] for it in P.items(400, 1)}
    os.environ["PRE01_FRESH"] = "1"; used |= {it["story"] for it in P.items(400, 2)}; os.environ.pop("PRE01_FRESH")
    st = P._stories(); rng = np.random.default_rng(3); out = []
    for si in rng.permutation(len(st)):
        if int(si) in used:
            continue
        ctx = st[si][:3]
        if all(all(w in core.wid for w in s.split()) for s in ctx):
            out.append((int(si), ctx))
        if len(out) == n:
            break
    return out


def sample(gm, ctx, seed, pi, nsent=6, cap=30, top_p=0.9):
    rng = np.random.default_rng([seed, pi]); gm.reset()
    for s in ctx:
        gm.push(GM.ids(s))
    out, caps = [], 0
    for _ in range(nsent):
        seq = []
        while True:
            z = gm.logits(seq); z = z - z.max(); p = np.exp(z); p /= p.sum()
            o = np.argsort(-p); c = np.cumsum(p[o]); keep = o[:int(np.searchsorted(c, top_p)) + 1]
            q = p[keep] / p[keep].sum(); x = int(keep[np.searchsorted(np.cumsum(q), rng.random())])
            if x == G3.V or len(seq) >= cap:
                caps += len(seq) >= cap and x != G3.V
                break
            seq.append(x)
        gm.push(seq); out.append(" ".join(core.vocab[i] for i in seq))
    return out, caps


def measures(ctx, gen):
    def cw(s):
        return {w for w in s.split() if w not in FUNC}
    exact = near = 0
    for i, s in enumerate(gen):
        prev = list(ctx) + gen[:i]
        exact += s in prev
        a = cw(s)
        near += any(a and len(a & cw(p)) / max(1, len(a | cw(p))) >= 0.6 for p in prev)
    return exact, near


if __name__ == "__main__":
    n = int(sys.argv[1]); ps = prompts(n)
    for arm in sys.argv[2:]:
        name, state = arm.split("=", 1); sc = GM.Scorer(state); tot = np.zeros(3); k = 0
        with open(f"runs/archd/gen-{name}.jsonl", "w") as f:
            for pi, (si, ctx) in enumerate(ps):
                gen, caps = sample(sc.gm, ctx, 1, pi)
                e, nr = measures(ctx, gen); tot += (e, nr, caps); k += len(gen)
                f.write(json.dumps({"arm": name, "story": si, "prompt": ctx, "gen": gen, "exact": e, "near": nr, "caps": caps}) + "\n")
        print(f"{name:8s} sentences {k}: exact restatement {tot[0] / k:.3f} near {tot[1] / k:.3f} caps {tot[2] / k:.3f}", flush=True)
