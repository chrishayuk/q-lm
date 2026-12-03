"""Where do generated sentences break? (BLOCK-001 / LINGUISTIC-001 diagnostic.)

For each generated sequence, the 4-layer judge (llama-100000-s1) scores every token; a token
costing more than BREAK bits is a break.
- break rate per token and the share of sequences with any break;
- for every token, and for breaks, whether the 4-gram ending at it occurs in the training
  sentences: locally seen windows with globally implausible continuations mean stitching;
- the most frequent break contexts.

    .venv-gpt2/bin/python -E -P tools/gen_breaks.py dev:1000 FILE [FILE ...]   (dev:K = K real held-out sentences)
Prototype status: comparator or judge (neural, evaluation only); Llama judge: break marks in generated sentences; no
qlm engine use.
"""
import collections, json, math, os, re, sys

import torch
from transformers import LlamaConfig, LlamaForCausalLM

BREAK = 12.0
d = "data/ts"
vocab = ["<PAD>", "<S>", "END"] + [w for w in open(f"{d}/vocab.txt").read().split() if w != "END"]
index = {w: i for i, w in enumerate(vocab)}
cfg = LlamaConfig(**{k: v for k, v in json.load(open(f"{d}/llama-100000-s1/config.json")).items() if k not in ("architectures", "transformers_version", "model_type")})
judge = LlamaForCausalLM(cfg)
st = torch.load(f"{d}/llama-100000-s1.pt", map_location="cpu")
judge.load_state_dict({k[3:] if k.startswith("hf.") else k: v for k, v in st.items()})
judge.eval()
grams, ctx3 = set(), set()
for l in open(f"{d}/train.txt").read().split("\n")[:100000]:
    w = ["<s>"] * 3 + l.split() + ["END"]
    for i in range(3, len(w)):
        grams.add(tuple(w[i - 3:i + 1]))
        ctx3.add(tuple(w[i - 3:i]))
THRESHOLDS = (8.0, 10.0, 12.0, 14.0)
DEV = "--dev" in sys.argv
DUMP = sys.argv[sys.argv.index("--dump") + 1] if "--dump" in sys.argv else None  # per-token records, one JSONL per input


def seqs(path):
    if path.startswith("dev:"):
        k = int(path[4:])
        return [l.split() for l in open(f"{d}/dev.txt").read().split("\n")[1000:1000 + k]]
    text = open(path).read()
    if "## story" in text:
        return [p.strip().split() for p in re.split(r"\n## story \d+\n", text)[1:] if p.strip()]
    return [l.split() for l in text.split("\n") if l.strip()]


print("Context novelty: whether the 3 words before a token occur as a trigram in the first 100,000 training sentences (decided before the token, so the token cannot affect it).")
print("A break: a token costing more than T bits under the 4-layer judge. Rates: breaks per token, in novel and in familiar contexts, at each threshold T.")
print("set | sequences | tokens | novel contexts | " + " | ".join(f"T={t:g}: all, novel ctx, familiar ctx" for t in THRESHOLDS))
for f in [a for i, a in enumerate(sys.argv[1:], 1) if a not in ("--dev", "--dump") and sys.argv[i - 1] != "--dump"]:
    dump_f = open(f"{DUMP}/{os.path.basename(f)}.tokens.jsonl", "w") if DUMP else None
    ss = seqs(f)
    rows = []  # (bits, context novel)
    per_seq = []  # per sequence: (novel tokens, novel breaks at 12 bits) for the bootstrap
    for s in ss:
        start = len(rows)
        ids = [1] + [index.get(w, 0) for w in s] + [2]
        if 0 in ids[1:-1]:
            continue
        with torch.no_grad():
            lg = judge(input_ids=torch.tensor([ids[:-1]])).logits[0]
            lg[:, 0] = -1e30
            lg[:, 1] = -1e30
            lp = torch.log_softmax(lg, -1)
        words = ["<s>"] * 3 + s + ["END"]
        for t, y in enumerate(ids[1:]):
            rows.append((-lp[t, y].item() / math.log(2), tuple(words[t:t + 3]) not in ctx3))
            if dump_f:
                dump_f.write(json.dumps({"seq": len(per_seq), "t": t, "bits": round(rows[-1][0], 4), "novel": rows[-1][1]}) + "\n")
        mine = rows[start:]
        per_seq.append((sum(n for _, n in mine), sum(n and b > 12.0 for b, n in mine)))
    nov = [b for b, n in rows if n]
    fam = [b for b, n in rows if not n]
    cells = []
    for th in THRESHOLDS:
        r = lambda xs: sum(x > th for x in xs) / max(len(xs), 1)
        cells.append(f"{r([b for b, _ in rows]):.3f}, {r(nov):.3f}, {r(fam):.3f}")
    name = f"real held-out sentences ({f[4:]})" if f.startswith("dev:") else f.split("/")[-1]
    import random as _r
    g = _r.Random(1)
    boots = []
    for _ in range(1000):
        smp = [per_seq[g.randrange(len(per_seq))] for _ in per_seq]
        boots.append(sum(b for _, b in smp) / max(sum(nv for nv, _ in smp), 1))
    boots.sort()
    ci = f"novel-context breaks at 12 bits: {sum(b for _, b in per_seq) / max(sum(nv for nv, _ in per_seq), 1):.3f} [95% {boots[25]:.3f}, {boots[974]:.3f}] (bootstrap over sequences)"
    print(f"{name} | {len(ss)} | {len(rows)} | {len(nov) / len(rows):.2f} | " + " | ".join(cells) + f" | {ci}")
