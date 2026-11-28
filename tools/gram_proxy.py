"""Generated sentence quality proxy (WORKING-GRAPH-001 revision 1; BLOCK-001).

Each generated sentence is scored by an independent judge: the sentence-level Llama trained on
100,000 TinyStories sentences (data-ts/llama-100000-s1, its best weights in the .pt). The
measure is the judge's mean bits per token over the sentence, END included. Lower means more
like TinyStories. It measures typicality, not grammaticality, and can reward repetitive or
simple sentences, so it is read beside real held-out sentences, by length, and with blind
reading.

Reported per file:
- every sentence is counted;
- incomplete sentences (40 tokens without an end) and unscorable ones (a word outside the
  vocabulary) are reported, not dropped;
- results are given by length band.

`--dev K` adds K real held-out sentences (development 1000 onward) as a reference.

Inputs: generate.py outputs ("## story k" sections; each sentence split on . ! ?) or plain
sample files (one sentence per line, as transformer/train.py writes).

    .venv-gpt2/bin/python -E -P tools/gram_proxy.py DIR FILE [FILE ...]
"""
import json, math, re, sys

import torch
from transformers import LlamaConfig, LlamaForCausalLM

d = sys.argv[1]
vocab = ["<PAD>", "<S>", "END"] + [w for w in open(f"{d}/vocab.txt").read().split() if w != "END"]
index = {w: i for i, w in enumerate(vocab)}
PAD, BOS, EOS = 0, 1, 2
cfg = LlamaConfig(**{k: v for k, v in json.load(open(f"{d}/llama-100000-s1/config.json")).items() if k not in ("architectures", "transformers_version", "model_type")})
judge = LlamaForCausalLM(cfg)
st = torch.load(f"{d}/llama-100000-s1.pt", map_location="cpu")
judge.load_state_dict({k[3:] if k.startswith("hf.") else k: v for k, v in st.items()})
judge.eval()


def sentences(path):
    text = open(path).read()
    if "## story" in text:
        out = []
        for part in re.split(r"\n## story \d+\n", text)[1:]:
            out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", part.strip()) if s.strip()]
        return out
    return [l.strip() for l in text.split("\n") if l.strip()]


def bits(words):
    ids = [BOS] + [index.get(w, PAD) for w in words] + [EOS]
    if PAD in ids[1:-1]:
        return None
    with torch.no_grad():
        lg = judge(input_ids=torch.tensor([ids[:-1]])).logits[0]
        lg[:, PAD] = float("-inf")
        lg[:, BOS] = float("-inf")
        lp = torch.log_softmax(lg, -1)
    return -sum(lp[t, y].item() for t, y in enumerate(ids[1:])) / len(ids[1:]) / math.log(2)


files = [a for a in sys.argv[2:] if a != "--dev" and not (sys.argv[sys.argv.index(a) - 1] == "--dev" if a in sys.argv[1:] else False)]
sets = [(f.split("/")[-1], [s.split() for s in sentences(f)]) for f in files if not f.isdigit()]
if "--dev" in sys.argv:
    k = int(sys.argv[sys.argv.index("--dev") + 1])
    dev = [l.split() for l in open(f"{d}/dev.txt")][1000:1000 + k]
    sets.insert(0, (f"real held-out sentences (dev 1000-{999 + k})", dev))
band = lambda n: "1-5" if n <= 5 else "6-10" if n <= 10 else "11-20" if n <= 20 else "21+"
print("set | sentences | incomplete (40 tokens, no end) | unscorable | mean words | proxy bits/token mean | median | by length band (mean bits, count)")
for name, ss in sets:
    inc = sum(len(s) >= 40 for s in ss)
    scored = [(s, bits(s)) for s in ss]
    b = [x for _, x in scored if x is not None]
    uns = sum(x is None for _, x in scored)
    if not b:
        print(f"{name} | {len(ss)} | {inc} | {uns} | - | - | - | -")
        continue
    sb = sorted(b)
    bands = {}
    for s, x in scored:
        if x is not None:
            bands.setdefault(band(len(s)), []).append(x)
    bt = "; ".join(f"{k_}: {sum(v) / len(v):.2f} ({len(v)})" for k_, v in sorted(bands.items(), key=lambda kv: int(kv[0].split("-")[0].rstrip("+"))))
    print(f"{name} | {len(ss)} | {inc} | {uns} | {sum(map(len, ss)) / len(ss):.1f} | {sum(b) / len(b):.3f} | {sb[len(sb) // 2]:.3f} | {bt}")
