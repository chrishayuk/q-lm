"""Inference-time ablations of a trained Llama baseline (BLOCK-001: dissecting the working block).

Loads DIR/llama-L{L}-{N}-s1 (its best weights) and evaluates, with every layer's attention or
FFN replaced by zero output at inference (no retraining):
- select-split bits per token (development 1000 to 2999), by position in sentence;
- 300 unrestricted samples (seed 1), written as `<model>-inf-<variant>.samples` for
  tools/gram_proxy.py.
Training-time ablations (models trained without attention or FFN) answer a different question;
they come from transformer/train.py with ABLATE.

    .venv-gpt2/bin/python -E -P tools/tf_ablate.py DIR N LAYERS
Prototype status: comparator or judge (neural, evaluation only); inference-time ablations of a trained Llama
baseline; no qlm engine use.
"""
import json, math, sys

import torch
import torch.nn as nn
from transformers import LlamaConfig, LlamaForCausalLM

d, n, L = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
name = f"{d}/llama{'' if L == 4 else f'-L{L}'}-{n}-s1"
vocab = ["<PAD>", "<S>", "END"] + [w for w in open(f"{d}/vocab.txt").read().split() if w != "END"]
index = {w: i for i, w in enumerate(vocab)}
PAD, BOS, EOS = 0, 1, 2
dev = [l.split() for l in open(f"{d}/dev.txt")]


def load():
    cfg = LlamaConfig(**{k: v for k, v in json.load(open(f"{name}/config.json")).items() if k not in ("architectures", "transformers_version", "model_type")})
    m = LlamaForCausalLM(cfg)
    st = torch.load(f"{name}.pt", map_location="cpu")
    m.load_state_dict({k[3:] if k.startswith("hf.") else k: v for k, v in st.items()})
    return m.eval()


class ZeroAttn(nn.Module):
    def forward(self, hidden_states, *a, **k):
        return torch.zeros_like(hidden_states), None


class ZeroMLP(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


def logits(m, ids):
    lg = m(input_ids=torch.tensor([ids])).logits[0]
    lg[:, PAD] = float("-inf")
    lg[:, BOS] = float("-inf")
    return lg


print(f"{name}: inference-time ablations (select split, 1000-2999; 300 samples each)")
print("variant | bits/token all | by position: 0, 1, 2-4, 5-9, 10+")
for variant in ("full", "no-attention", "no-ffn"):
    m = load()
    for layer in m.model.layers:
        if variant == "no-attention":
            layer.self_attn = ZeroAttn()
        elif variant == "no-ffn":
            layer.mlp = ZeroMLP()
    tot, cnt = 0.0, 0
    by = {}
    with torch.no_grad():
        for i in range(1000, 3000):
            ids = [BOS] + [index[w] for w in dev[i]] + [EOS]
            lp = torch.log_softmax(logits(m, ids[:-1]), -1)
            for t, y in enumerate(ids[1:]):
                b = -lp[t, y].item() / math.log(2)
                tot += b
                cnt += 1
                k = "0" if t == 0 else "1" if t == 1 else "2-4" if t <= 4 else "5-9" if t <= 9 else "10+"
                e = by.setdefault(k, [0.0, 0])
                e[0] += b
                e[1] += 1
        gen = torch.Generator().manual_seed(1)
        samples = []
        for _ in range(300):
            ids = [BOS]
            while len(ids) < 200:
                nxt = torch.multinomial(torch.softmax(logits(m, ids)[-1], -1), 1, generator=gen).item()
                if nxt == EOS:
                    break
                ids.append(nxt)
            samples.append(" ".join(vocab[i] for i in ids[1:]))
    out = f"{name}-inf-{variant}.samples"
    open(out, "w").write("\n".join(samples) + "\n")
    print(f"{variant} | {tot / cnt:.4f} | " + ", ".join(f"{by[k][0] / by[k][1]:.3f}" for k in ("0", "1", "2-4", "5-9", "10+")) + f" | samples: {out}")
