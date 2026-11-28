"""Where do generated sentences break? (BLOCK-001 / LINGUISTIC-001 diagnostic.)

For each generated sequence, the 4-layer judge (llama-100000-s1) scores every token; a token
costing more than BREAK bits is a break.
- break rate per token and the share of sequences with any break;
- for every token, and for breaks, whether the 4-gram ending at it occurs in the training
  sentences: locally seen windows with globally implausible continuations mean stitching;
- the most frequent break contexts.

    .venv-gpt2/bin/python -E -P tools/gen_breaks.py FILE [FILE ...]
"""
import collections, json, math, re, sys

import torch
from transformers import LlamaConfig, LlamaForCausalLM

BREAK = 12.0
d = "data-ts"
vocab = ["<PAD>", "<S>", "END"] + [w for w in open(f"{d}/vocab.txt").read().split() if w != "END"]
index = {w: i for i, w in enumerate(vocab)}
cfg = LlamaConfig(**{k: v for k, v in json.load(open(f"{d}/llama-100000-s1/config.json")).items() if k not in ("architectures", "transformers_version", "model_type")})
judge = LlamaForCausalLM(cfg)
st = torch.load(f"{d}/llama-100000-s1.pt", map_location="cpu")
judge.load_state_dict({k[3:] if k.startswith("hf.") else k: v for k, v in st.items()})
judge.eval()
grams = set()
for l in open(f"{d}/train.txt").read().split("\n")[:100000]:
    w = ["<s>"] * 3 + l.split() + ["END"]
    for i in range(3, len(w)):
        grams.add(tuple(w[i - 3:i + 1]))


def seqs(path):
    text = open(path).read()
    if "## story" in text:
        return [p.strip().split() for p in re.split(r"\n## story \d+\n", text)[1:] if p.strip()]
    return [l.split() for l in text.split("\n") if l.strip()]


print(f"break: a token costing more than {BREAK} bits under the 4-layer judge; seen: the 4-gram ending at the token occurs in the first 100,000 training sentences")
print("file | sequences | tokens | break rate per token | sequences with a break | 4-grams seen (all tokens) | 4-grams seen (at breaks) | first break position (median)")
for f in sys.argv[1:]:
    ss = seqs(f)
    ntok = nb = seq_b = seen_all = seen_b = 0
    firsts, ctx = [], collections.Counter()
    for s in ss:
        ids = [1] + [index.get(w, 0) for w in s] + [2]
        if 0 in ids[1:-1]:
            continue
        with torch.no_grad():
            lg = judge(input_ids=torch.tensor([ids[:-1]])).logits[0]
            lg[:, 0] = -1e30
            lg[:, 1] = -1e30
            lp = torch.log_softmax(lg, -1)
        words = ["<s>"] * 3 + s + ["END"]
        first = None
        for t, y in enumerate(ids[1:]):
            b = -lp[t, y].item() / math.log(2)
            g = tuple(words[t:t + 4])
            ntok += 1
            seen_all += g in grams
            if b > BREAK:
                nb += 1
                seen_b += g in grams
                ctx[" ".join(words[t + 1:t + 3]) + " >> " + words[t + 3]] += 1
                first = t if first is None else first
        if first is not None:
            seq_b += 1
            firsts.append(first)
    firsts.sort()
    print(f"{f.split('/')[-1]} | {len(ss)} | {ntok} | {nb / ntok:.3f} | {seq_b / len(ss):.2f} | {seen_all / ntok:.2f} | {seen_b / max(nb, 1):.2f} | {firsts[len(firsts) // 2] if firsts else '-'}")
    print("   most frequent break contexts: " + "; ".join(f"{c} ({n})" for c, n in ctx.most_common(6)))
