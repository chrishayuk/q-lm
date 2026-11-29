"""ATTENTION-GAP-001: export a trained one-layer, one-head attention-only transformer's attention
(llama arm, ABLATE=mlp, HEADS=1) for every predicted position, qualified first against the run's
own per-token select dump.

    .venv-gpt2/bin/python -u transformer/attn_dump.py DIR N SEED OUT.npz

Positions: the input is [<S>, w_0 .. w_{L-1}] and the targets are [w_0 .. w_{L-1}, END]. Query
position p predicts target p. Keys are input positions 0..p: 0 is <S>; k >= 1 is word k-1 (word p-1
is the current word).

For each split (train-N, dev 0-999, select dev 1000-2999), stored in sentence order:
- ptr: offsets into the flat arrays, one per predicted position;
- w: attention weights over keys 0..p.
"""
import math, os, sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

DIR, N, SEED, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
D, MAX_LEN = 128, 256
vocab = ["<PAD>", "<S>", "END"] + [w for w in open(f"{DIR}/vocab.txt").read().split() if w != "END"]
index = {w: i for i, w in enumerate(vocab)}
PAD, BOS, EOS = 0, 1, 2
torch.set_grad_enabled(False)


class ZeroMLP(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


cfg = LlamaConfig(vocab_size=len(vocab), hidden_size=D, intermediate_size=4 * D, num_hidden_layers=1, num_attention_heads=1,
                  num_key_value_heads=1, max_position_embeddings=MAX_LEN, tie_word_embeddings=True, attention_dropout=0.0,
                  bos_token_id=BOS, eos_token_id=EOS, pad_token_id=PAD, attn_implementation="eager")
hf = LlamaForCausalLM(cfg)
for layer in hf.model.layers:
    layer.mlp = ZeroMLP()
name = f"{DIR}/llama-L1-nomlp-H1-sel-{N}-s{SEED}"
sd = torch.load(f"{name}.pt", map_location="cpu")
missing, unexpected = hf.load_state_dict({k[3:]: v for k, v in sd.items()}, strict=False)
assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
hf.eval()


def run(sent):
    ids = torch.tensor([[BOS] + [index[w] for w in sent]])
    out = hf(input_ids=ids, output_attentions=True)
    logits = out.logits[0].double()
    logits[:, PAD] = float("-inf")
    logits[:, BOS] = float("-inf")
    tgt = [index[w] for w in sent] + [EOS]
    lp = torch.log_softmax(logits, -1)[torch.arange(len(tgt)), tgt]
    att = out.attentions[0][0, 0].double()  # (T, T), lower triangular
    return lp.numpy() / math.log(2), att.numpy()


def read(path):
    return [l.split() for l in open(path)]


dev = read(f"{DIR}/dev.txt")
train = read(f"{DIR}/train.txt")[:N]
# qualification: the select split reproduces the run's own per-token dump
ref = np.load(f"{name}.tok.npy")
mine = np.concatenate([run(dev[i])[0] for i in range(1000, 3000)])
gap = float(np.abs(mine - ref).max())
print(f"qualification: {len(mine)} select tokens, {-mine.mean():.6f} bits vs the run's dump {-ref.mean():.6f}; max per-token gap {gap:.1e}")
assert len(mine) == len(ref) and gap < 1e-3, "attention model does not reproduce the trained run"
out = {"qualification_max_gap": gap}
for split, sents in (("train", train), ("fit", dev[:1000]), ("sel", dev[1000:3000])):
    ptr, w = [0], []
    for s in sents:
        _, att = run(s)
        for p in range(len(s) + 1):
            w.extend(att[p, : p + 1])
            ptr.append(len(w))
    out[f"{split}_ptr"], out[f"{split}_w"] = np.array(ptr), np.array(w)
    print(f"{split}: {len(sents)} sentences, {len(ptr) - 1} positions")
np.savez_compressed(OUT, **out)
print(f"saved {OUT}")
