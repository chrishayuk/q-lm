"""QLM-LINGUISTIC-001: score the minimal pairs (data/ts-mp/pairs.jsonl) by each model's own
sentence probability (log2, END included).
- Q-LM: from a composite.py --dump over data/ts-mp (rows given in pairs.jsonl).
- Llama models: DIR/<name>.pt, trained by transformer/train.py; ablated ones are rebuilt with
  zero modules where they were trained without them.

Reports per phenomenon (accuracy: the grammatical member more probable; mean margin in bits),
and agreement accuracy by dependency distance.

    .venv-gpt2/bin/python -E -P tools/mp_score.py qlm:NAME=DUMP ... llama:NAME ...
Prototype status: comparator or judge (neural, evaluation only); minimal-pair scoring; Llama models are comparators;
no qlm engine use.
"""
import collections, json, math, sys

pairs = [json.loads(l) for l in open("data/ts-mp/pairs.jsonl")]
models = sys.argv[1:]
results = {}


def from_dump(path):
    lp = collections.defaultdict(float)
    for line in open(path):
        i, t, p = line.split()
        lp[int(i)] += math.log2(float(p))
    return lambda p: (lp[p["good_row"]], lp[p["bad_row"]])


def from_llama(name):
    import torch, torch.nn as nn
    from transformers import LlamaConfig, LlamaForCausalLM

    d = "data/ts"
    vocab = ["<PAD>", "<S>", "END"] + [w for w in open(f"{d}/vocab.txt").read().split() if w != "END"]
    index = {w: i for i, w in enumerate(vocab)}

    class ZA(nn.Module):
        def forward(self, hidden_states, *a, **k):
            return torch.zeros_like(hidden_states), None

    class ZM(nn.Module):
        def forward(self, x):
            return torch.zeros_like(x)

    cfg = LlamaConfig(**{k: v for k, v in json.load(open(f"{d}/{name}/config.json")).items() if k not in ("architectures", "transformers_version", "model_type")})
    m = LlamaForCausalLM(cfg)
    ab = "attn" if "-noattn-" in name else "mlp" if "-nomlp-" in name else None
    for layer in m.model.layers:
        if ab == "attn":
            layer.self_attn = ZA()
        if ab == "mlp":
            layer.mlp = ZM()
    st = torch.load(f"{d}/{name}.pt", map_location="cpu")
    m.load_state_dict({k[3:] if k.startswith("hf.") else k: v for k, v in st.items()}, strict=ab is None)
    m.eval()

    def lp(s):
        ids = [1] + [index[w] for w in s.split()] + [2]
        with torch.no_grad():
            lg = m(input_ids=torch.tensor([ids[:-1]])).logits[0]
            lg[:, 0] = -1e30
            lg[:, 1] = -1e30
            l = torch.log_softmax(lg, -1)
        return sum(l[t, y].item() for t, y in enumerate(ids[1:])) / math.log(2)

    return lambda p: (lp(p["good"]), lp(p["bad"]))


for spec in models:
    kind, rest = spec.split(":", 1)
    if kind == "qlm":
        nm, path = rest.split("=", 1)
        f = from_dump(path)
    else:
        nm = rest
        f = from_llama(rest)
    results[nm] = [f(p) for p in pairs]

kinds = list(dict.fromkeys(p["kind"] for p in pairs))
print("accuracy (grammatical member more probable) and mean margin in bits, per phenomenon")
print("model | " + " | ".join(f"{k} ({sum(p['kind'] == k for p in pairs)})" for k in kinds) + " | all")
for nm, r in results.items():
    cells = []
    for k in kinds:
        ix = [i for i, p in enumerate(pairs) if p["kind"] == k]
        acc = sum(r[i][0] > r[i][1] for i in ix) / len(ix)
        mar = sum(r[i][0] - r[i][1] for i in ix) / len(ix)
        cells.append(f"{acc:.0%} ({mar:+.1f})")
    acc = sum(g > b for g, b in r) / len(r)
    print(f"{nm} | " + " | ".join(cells) + f" | {acc:.0%}")
print("\nagreement accuracy by dependency distance (words between subject and verb, distractor of opposite number at 4 and 9)")
print("model | " + " | ".join(f"distance {d}" for d in (1, 4, 9)))
for nm, r in results.items():
    cells = []
    for dist in (1, 4, 9):
        ix = [i for i, p in enumerate(pairs) if p["kind"].startswith("agreement") and p["distance"] == dist]
        cells.append(f"{sum(r[i][0] > r[i][1] for i in ix) / len(ix):.0%}")
    print(f"{nm} | " + " | ".join(cells))
