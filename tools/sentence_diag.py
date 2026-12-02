"""Where inside a sentence does Q-LM lose to the transformer? (P2 diagnostic, not a registered test.)

Per-token bits on the development select split (rows 1000-2999) for:
- Q-LM, from a `composite.py --dump` (its full mixture's probability of each token);
- the sentence-level Llama baseline (`transformer/train.py`, its best weights in
  DIR/llama-N-s1.pt), which sees each sentence alone, with no story context.
Each is broken down by position in sentence, target frequency band, and whether the target
word already occurred earlier in the story (Q-LM's story components can use that; the
sentence-level transformer cannot).

    python3 -I tools/sentence_diag.py DIR N QLM_DUMP
Prototype status: comparator or judge (neural, evaluation only); per-token Q-LM against a sentence-level Llama
baseline; no qlm engine use.
"""
import collections, json, math, os, sys

import torch
from transformers import LlamaConfig, LlamaForCausalLM

d, n, dump = sys.argv[1], int(sys.argv[2]), sys.argv[3]
dev = [l.split() for l in open(f"{d}/dev.txt")]
sid = [int(x) for x in open(f"{d}/dev.txt.story")]
rows = range(1000, 3000)

q = {}
for line in open(dump):
    i, t, p = line.split()
    q[(int(i), int(t))] = -math.log2(float(p))

vocab = ["<PAD>", "<S>", "END"] + [w for w in open(f"{d}/vocab.txt").read().split() if w != "END"]
index = {w: i for i, w in enumerate(vocab)}
PAD, BOS, EOS = 0, 1, 2
cfg = LlamaConfig(**{k: v for k, v in json.load(open(f"{d}/llama-{n}-s1/config.json")).items() if k not in ("architectures", "transformers_version", "model_type")})
model = LlamaForCausalLM(cfg)
state = torch.load(f"{d}/llama-{n}-s1.pt", map_location="cpu")
model.load_state_dict({k[3:] if k.startswith("hf.") else k: v for k, v in state.items()})
model.eval()
lam = {}
with torch.no_grad():
    for i in rows:
        ids = [BOS] + [index[w] for w in dev[i]] + [EOS]
        logits = model(input_ids=torch.tensor([ids[:-1]])).logits[0]
        logits[:, PAD] = float("-inf")
        logits[:, BOS] = float("-inf")
        lp = torch.log_softmax(logits, -1)
        for t, y in enumerate(ids[1:]):
            lam[(i, t)] = -lp[t, y].item() / math.log(2)

freq = collections.Counter(w for l in open(f"{d}/train.txt").read().split("\n")[:n] for w in l.split())
rank = {w: r for r, (w, _) in enumerate(freq.most_common())}
band = lambda w: "END" if w == "END" else "top 50" if rank.get(w, 10**9) < 50 else "51-500" if rank.get(w, 10**9) < 500 else "501+"
pos = lambda t: str(t) if t < 5 else "5-9" if t < 10 else "10+"
groups = collections.defaultdict(lambda: collections.defaultdict(list))
for i in rows:
    seen = set()
    j = i - 1
    while j >= 0 and sid[j] == sid[i]:
        seen |= set(dev[j])
        j -= 1
    words = dev[i] + ["END"]
    for t, w in enumerate(words):
        if (i, t) not in q:
            continue
        rec = (q[(i, t)], lam[(i, t)])
        groups["all"]["all"].append(rec)
        groups["position"][pos(t)].append(rec)
        groups["target frequency"][band(w)].append(rec)
        groups["target earlier in story"]["yes" if w in seen or w in words[:t] else "no"].append(rec)
tot_gap = sum(a - b for a, b in groups["all"]["all"])
print(f"{d} n={n}: Q-LM {dump.split('/')[-1]} against llama-{n}-s1 (sentence-level), select split, {len(groups['all']['all'])} tokens")
print("group | value | tokens | share | Q-LM bits | Llama bits | gap (Q-LM - Llama) | share of total gap")
for g, vals in groups.items():
    order = sorted(vals, key=lambda k: (len(k) > 2, k))
    for k in order:
        r = vals[k]
        qa, la = sum(a for a, _ in r) / len(r), sum(b for _, b in r) / len(r)
        gap = sum(a - b for a, b in r)
        print(f"{g} | {k} | {len(r)} | {len(r) / len(groups['all']['all']):.1%} | {qa:.3f} | {la:.3f} | {qa - la:+.3f} | {gap / tot_gap:.1%}")
