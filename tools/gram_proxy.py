"""Generated sentence quality proxy (WORKING-GRAPH-001 revision 1; BLOCK-001).

Each generated sentence is scored by an independent judge: the sentence-level Llama trained on
100,000 TinyStories sentences (data-ts/llama-100000-s1, its best weights in the .pt). The
measure is the judge's mean bits per token over the sentence, END included. Lower means more
like TinyStories. It measures typicality, not grammaticality, and can reward repetitive or
simple sentences, so it is read beside real held-out sentences, by length, and with blind
reading.

Reported per file:
- every sentence is counted;
- sentences the generator stopped at its 40-token cap (from its sidecar; guessed from length,
  and labelled as a guess, where there is none) and unscorable ones are reported, not dropped;
- the per-sentence mean and the token-weighted mean are reported separately;
- diversity: distinct sentences and distinct bigrams (a high score from repeated safe
  sentences shows up there);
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
    """With a termination sidecar (generate.py --out), each generated sequence is scored whole:
    one --sentences 1 story is one sequence, ended by the model's END or the cap. Without one,
    sentences are split on . ! ? (and the count can differ from the requests)."""
    text = open(path).read()
    meta = path.rsplit(".", 1)[0] + ".meta.jsonl"
    if "## story" in text:
        try:
            rows = [json.loads(l) for l in open(meta)]
        except OSError:
            rows = None
        if rows and all(r["sentence"] == 1 for r in rows):
            return [part.strip() for part in re.split(r"\n## story \d+\n", text)[1:]]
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


def stopped_at_cap(path):
    """Sentences the generator stopped at its 40-token cap, from its sidecar (generate.py --out
    writes PREFIX-toppX.meta.jsonl). None if there is no sidecar."""
    meta = path.rsplit(".", 1)[0] + ".meta.jsonl"
    try:
        return sum(json.loads(l)["stopped"] == "cap" for l in open(meta))
    except OSError:
        return None


def diversity(ss):
    sent = {" ".join(s) for s in ss}
    bigrams = [tuple(s[i:i + 2]) for s in ss for i in range(len(s) - 1)]
    return len(sent) / max(len(ss), 1), len(set(bigrams)) / max(len(bigrams), 1)


files = [a for a in sys.argv[2:] if a != "--dev" and not (sys.argv[sys.argv.index(a) - 1] == "--dev" if a in sys.argv[1:] else False)]
sets = [(f.split("/")[-1], [s.split() for s in sentences(f)], stopped_at_cap(f)) for f in files if not f.isdigit()]
if "--dev" in sys.argv:
    k = int(sys.argv[sys.argv.index("--dev") + 1])
    dev = [l.split() for l in open(f"{d}/dev.txt")][1000:1000 + k]
    sets.insert(0, (f"real held-out sentences (dev 1000-{999 + k})", dev, 0))
band = lambda n: "1-5" if n <= 5 else "6-10" if n <= 10 else "11-20" if n <= 20 else "21+"
print("set | sentences | stopped at the cap | unscorable | mean words | proxy bits/token: per-sentence mean, token-weighted, median | distinct sentences, distinct bigrams | by length band (per-sentence mean, count)")
for name, ss, cap in sets:
    capt = str(cap) if cap is not None else f"{sum(len(s) >= 40 for s in ss)} (guessed: 40+ tokens; no sidecar)"
    scored = [(s, bits(s)) for s in ss]
    b = [x for _, x in scored if x is not None]
    uns = sum(x is None for _, x in scored)
    ds, db = diversity(ss)
    if not b:
        print(f"{name} | {len(ss)} | {capt} | {uns} | - | - | {ds:.2f}, {db:.2f} | -")
        continue
    sb = sorted(b)
    tw = sum(x * (len(s) + 1) for s, x in scored if x is not None) / sum(len(s) + 1 for s, x in scored if x is not None)
    bands = {}
    for s, x in scored:
        if x is not None:
            bands.setdefault(band(len(s)), []).append(x)
    bt = "; ".join(f"{k_}: {sum(v) / len(v):.2f} ({len(v)})" for k_, v in sorted(bands.items(), key=lambda kv: int(kv[0].split("-")[0].rstrip("+"))))
    print(f"{name} | {len(ss)} | {capt} | {uns} | {sum(map(len, ss)) / len(ss):.1f} | {sum(b) / len(b):.3f}, {tw:.3f}, {sb[len(sb) // 2]:.3f} | {ds:.2f}, {db:.2f} | {bt}")
