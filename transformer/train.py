"""A small decoder-only transformer trained on sentences of the language of
Colmerauer's grammar, given nothing but the sentences and the vocabulary.

    python3 transformer/train.py data/base 1000 6000 1   # data/base/train-1000.txt, 6,000 steps, seed 1

Writes, for training size N and seed S:
- data/base/transformer-N-sS.bits: bits per token (END included) on the development,
  deeper and deeper-with-corpus-words sentences, the most a next-token
  distribution strays from summing to 1, then key=value notes;
- data/base/transformer-N-sS.samples: 300 sampled sentences, one per line;
- data/base/transformer-N-sS.curve: "step bits" on 2,000 development sentences,
  every 250 steps;
- data/base/transformer-N-sS.pt: the kept weights, for transformer/bench.py.
`qlm report data` reads and judges them.

With ARCH=ablate, one code path for the architecture ablation, switched by
POS (learned | rope), NORM (layer | rms), FFN (gelu | swiglu) and TIE (0 | 1).
The gated feed-forward has width 341 to match the parameters of the
ungated one at 512. Files are named abl-TAG-N-sS: TAG is base, or the
changes joined by "+" (rope, rms, swiglu, tie).

With ARCH=llama, the same for LlamaForCausalLM (RMSNorm, rotary positions,
gated SiLU feed-forward of width 512, tied embeddings), which LARQL's
VINDEX3 admits.

With ARCH=gpt2, the model is Hugging Face's GPT2LMHeadModel at the same
size (4 layers, width 128, 4 heads; tied input and output embeddings, no
dropout), trained identically. Its files are named gpt2-N-sS, and it is
also saved as a Hugging Face checkpoint with a word-level tokenizer in
DIR/gpt2-N-sS/, for LARQL. PAD and the start token are never
predicted: their logits are removed before every probability.

With STORY=1 (STORY-CONTEXT-001; default off, EVAL=select only), sequences are the story chunks
of DIR/story001/ (v6/story001.py data): START before each sentence, END and a story-end token
as targets (the story-end token is a target only, excluded from every bits figure), the
holdback drawn by story, and select is the 121 story-level select stories, with bits by
sentence index in the .bits notes. BATCH (default 64) sets the sequences per step. Both are
named in the output when not default ("-story", "-bN").
"""
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

DIR, N = sys.argv[1], int(sys.argv[2])
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1
BATCH = int(os.environ.get("BATCH", 64))  # sequences per step (default 64, every earlier result)
D, LAYERS, HEADS = int(os.environ.get("WIDTH", 128)), int(os.environ.get("LAYERS", 4)), int(os.environ.get("HEADS", 4))  # LAYERS: the depth control (default 4, all results so far); WIDTH, HEADS (BLOCK-PARITY-001; defaults 128, 4 keep every earlier result)
EVAL = os.environ.get("EVAL", "all")  # "all": the whole of dev.txt (every earlier result); "select": dev 1000-2999 only, with a per-token dump (BLOCK-PARITY-001)
NOHOLD = os.environ.get("NOHOLD", "0") == "1"  # train on all N for exactly STEPS steps, no holdback, no early stopping (BLOCK-PARITY-001 control)
STORY = os.environ.get("STORY", "0") == "1"  # STORY-CONTEXT-001 ST: sequences are story chunks from DIR/story001/ (v6/story001.py data); default off
MAX_LEN = 256
SAMPLES = 300

random.seed(SEED)
torch.manual_seed(SEED)
device = "mps" if torch.backends.mps.is_available() else "cpu"


def read(path):
    with open(path) as f:
        return [line.rstrip("\n").split("\t")[-1].split() for line in f if line.strip()]


vocab = ["<PAD>", "<S>", "END"] + [w for w in open(f"{DIR}/vocab.txt").read().split() if w != "END"]
if STORY:
    vocab.append("<STORY_END>")  # ST: the story-end token, a target only, excluded from every bits figure
index = {w: i for i, w in enumerate(vocab)}
PAD, BOS, EOS = 0, 1, 2
SEND = index.get("<STORY_END>", -1)  # -1: no story-end token (default)

train_all = read(f"{DIR}/train-{N}.txt")
held = read(f"{DIR}/dev.txt")  # development sentences
if EVAL == "select":
    held = held[1000:3000]  # the select split only: no other development rows are read
deep = read(f"{DIR}/deep.txt")
deep_seen = read(f"{DIR}/deep-seen.txt")
curve_set = held[:2000]

# A tenth of the training sentences (at least ten) choose when to stop.
random.shuffle(train_all)
k = 0 if NOHOLD else (max(10, len(train_all) // 10) if len(train_all) > 20 else 0)
valid, train = (train_all[:k], train_all[k:]) if k else (train_all, train_all)
if STORY:  # STORY-CONTEXT-001 ST (docs/qlm-story-context-001-protocol.md, section 1)
    assert EVAL == "select" and not NOHOLD, "ST mode scores the story-level select chunks, with the story holdback"

    def read_chunks(path, sents):
        """(story, inputs, targets, sentence index in the story per target; 0 for story-end): START before
        each sentence, never END, as in S; the story-end target follows the last END with START as input."""
        out = []
        for line in open(path):
            if line.startswith("#"):
                continue
            story, first, n, k0, se, _ = map(int, line.split("\t"))
            x, y, si = [], [], []
            for k, s in enumerate(sents[first : first + n]):
                ids = [index[w] for w in s]
                x, y, si = x + [BOS] + ids, y + ids + [EOS], si + [k0 + k + 1] * (len(s) + 1)
            if se:
                x, y, si = x + [BOS], y + [SEND], si + [0]
            out.append((story, x[:MAX_LEN], y[:MAX_LEN], si[:MAX_LEN]))
        return out

    train_chunks = read_chunks(f"{DIR}/story001/train-{N}-chunks.tsv", read(f"{DIR}/train-{N}.txt"))
    held = read_chunks(f"{DIR}/story001/select-chunks.tsv", read(f"{DIR}/dev.txt"))  # the 121 story-level select stories
    curve_set = held[:2000]
    stories = sorted({c[0] for c in train_chunks})
    random.shuffle(stories)  # the holdback is drawn by story: a tenth of the stories (at least ten)
    hold = set(stories[: max(10, len(stories) // 10)])
    valid, train = [c for c in train_chunks if c[0] in hold], [c for c in train_chunks if c[0] not in hold]
    # structural checks (STORY-CONTEXT-001 step 3): START before every sentence and never END as an input;
    # targets with story-end removed are exactly the sentences' words and END in order; holdback by story
    for path, sents_, chs in ((f"{DIR}/story001/train-{N}-chunks.tsv", read(f"{DIR}/train-{N}.txt"), train_chunks),
                              (f"{DIR}/story001/select-chunks.tsv", read(f"{DIR}/dev.txt"), held)):
        rows = [list(map(int, l.split("\t"))) for l in open(path) if not l.startswith("#")]
        for (story, first, n, _, se, tr), (_, x, y, si) in zip(rows, chs):
            assert len(x) == len(y) == len(si) <= MAX_LEN and x[0] == BOS and EOS not in x and SEND not in x
            assert all(x[p] == BOS for p in range(1, len(y)) if y[p - 1] == EOS), "START must follow every END"
            assert all(x[p] == y[p - 1] for p in range(1, len(y)) if y[p - 1] != EOS), "inputs are the previous target"
            want = [index[w] for s_ in sents_[first : first + n] for w in s_ + ["END"]]
            assert tr or [t for t in y if t != SEND] == want, "targets are the chunk's words and ENDs"
            assert y.count(SEND) == se and (not se or (y[-1] == SEND and x[-1] == BOS)), "story-end: last, START as input"
    assert not ({c[0] for c in valid} & {c[0] for c in train}) and len(valid) + len(train) == len(train_chunks), "holdback by story"
    assert sum(sum(1 for t in c[2] if t != SEND) for c in held) == 25781, "the story-level select tokens"
    print(f"ST checks passed: {len(train_chunks)} chunks ({len(train)} train, {len(valid)} holdback from {len(hold)} stories), {len(held)} select chunks")


def encode(s):
    return [BOS] + [index[w] for w in s] + [EOS]


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(len(vocab), D)
        self.pos = nn.Embedding(MAX_LEN, D)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.ln = nn.LayerNorm(D)
        self.out = nn.Linear(D, len(vocab))

    def forward(self, ids):
        t = ids.shape[1]
        mask = torch.triu(torch.full((t, t), float("-inf"), device=ids.device), 1)
        x = self.tok(ids) + self.pos(torch.arange(t, device=ids.device))
        for b in self.blocks:
            x = b(x, mask)
        return self.out(self.ln(x))


ARCH = os.environ.get("ARCH", "transformer")
if ARCH == "gpt2":
    from transformers import GPT2Config, GPT2LMHeadModel

    class Model(nn.Module):  # noqa: F811 (replaces the model above)
        def __init__(self):
            super().__init__()
            cfg = GPT2Config(
                vocab_size=len(vocab), n_positions=MAX_LEN, n_embd=D, n_layer=LAYERS, n_head=HEADS,
                resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, bos_token_id=BOS, eos_token_id=EOS,
                pad_token_id=PAD,
            )
            self.hf = GPT2LMHeadModel(cfg)

        def forward(self, ids):
            return self.hf(input_ids=ids).logits
elif ARCH == "ablate":
    POS, NORM, FFN = os.environ.get("POS", "learned"), os.environ.get("NORM", "layer"), os.environ.get("FFN", "gelu")
    TIE = os.environ.get("TIE", "0") == "1"
    changes = [c for c, on in [("rope", POS == "rope"), ("rms", NORM == "rms"), ("swiglu", FFN == "swiglu"), ("tie", TIE)] if on]
    ARCH = "abl-" + ("+".join(changes) or "base")
    HD = D // HEADS

    def norm():
        return nn.RMSNorm(D) if NORM == "rms" else nn.LayerNorm(D)

    def rope(x):  # x: (batch, heads, time, head dim)
        t = x.shape[2]
        inv = 1.0 / (10000 ** (torch.arange(0, HD, 2, device=x.device).float() / HD))
        ang = torch.arange(t, device=x.device).float()[:, None] * inv[None]
        cos, sin = ang.cos(), ang.sin()
        a, b = x[..., : HD // 2], x[..., HD // 2 :]
        return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv, self.o = nn.Linear(D, 3 * D), nn.Linear(D, D)

        def forward(self, x):
            b, t, _ = x.shape
            q, k, v = self.qkv(x).view(b, t, 3, HEADS, HD).permute(2, 0, 3, 1, 4)
            if POS == "rope":
                q, k = rope(q), rope(k)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.o(y.transpose(1, 2).reshape(b, t, D))

    class Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            if FFN == "swiglu":
                self.g, self.u, self.d = nn.Linear(D, 341), nn.Linear(D, 341), nn.Linear(341, D)
            else:
                self.u, self.d = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)

        def forward(self, x):
            return self.d(F.silu(self.g(x)) * self.u(x)) if FFN == "swiglu" else self.d(F.gelu(self.u(x)))

    class AblBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1, self.n2, self.attn, self.mlp = norm(), norm(), Attn(), Mlp()

        def forward(self, x):
            x = x + self.attn(self.n1(x))
            return x + self.mlp(self.n2(x))

    class Model(nn.Module):  # noqa: F811 (replaces the model above)
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(len(vocab), D)
            self.pos = nn.Embedding(MAX_LEN, D) if POS == "learned" else None
            self.blocks = nn.ModuleList(AblBlock() for _ in range(LAYERS))
            self.ln = norm()
            self.out = None if TIE else nn.Linear(D, len(vocab))

        def forward(self, ids):
            x = self.tok(ids)
            if self.pos is not None:
                x = x + self.pos(torch.arange(ids.shape[1], device=ids.device))
            for b in self.blocks:
                x = b(x)
            x = self.ln(x)
            return x @ self.tok.weight.T if self.out is None else self.out(x)

elif ARCH == "mistralw":
    # The Llama arm's shape with a sliding attention window (Mistral). With
    # LAYERS layers and window W, each position sees LAYERS * (W - 1)
    # earlier tokens: W = 2 and 4 layers give exactly the 4 previous
    # tokens, a 5-gram's context, as a trained control for long context.
    from transformers import MistralConfig, MistralForCausalLM

    W = int(os.environ.get("WINDOW", "2"))
    ARCH = f"mistralw{W}"

    class Model(nn.Module):  # noqa: F811 (replaces the model above)
        def __init__(self):
            super().__init__()
            cfg = MistralConfig(
                vocab_size=len(vocab), hidden_size=D, intermediate_size=4 * D, num_hidden_layers=LAYERS,
                num_attention_heads=HEADS, num_key_value_heads=HEADS, max_position_embeddings=MAX_LEN,
                tie_word_embeddings=True, sliding_window=W, bos_token_id=BOS, eos_token_id=EOS, pad_token_id=PAD,
            )
            self.hf = MistralForCausalLM(cfg)

        def forward(self, ids):
            return self.hf(input_ids=ids).logits

elif ARCH == "llama":
    from transformers import LlamaConfig, LlamaForCausalLM

    class Model(nn.Module):  # noqa: F811 (replaces the model above)
        def __init__(self):
            super().__init__()
            cfg = LlamaConfig(
                vocab_size=len(vocab), hidden_size=D, intermediate_size=4 * D, num_hidden_layers=LAYERS,
                num_attention_heads=HEADS, num_key_value_heads=HEADS, max_position_embeddings=MAX_LEN,
                tie_word_embeddings=True, attention_dropout=0.0, bos_token_id=BOS, eos_token_id=EOS,
                pad_token_id=PAD,
            )
            self.hf = LlamaForCausalLM(cfg)

        def forward(self, ids):
            return self.hf(input_ids=ids).logits


def batches(sentences, size, shuffle):
    order = list(range(len(sentences)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), size):
        if STORY:  # chunks: inputs and targets are not one shifted sequence (START replaces END as input)
            xs, ys = [sentences[j][1] for j in order[i : i + size]], [sentences[j][2] for j in order[i : i + size]]
            L = max(len(s) for s in xs)
            yield (torch.tensor([s + [PAD] * (L - len(s)) for s in xs], device=device),
                   torch.tensor([s + [PAD] * (L - len(s)) for s in ys], device=device))
            continue
        seqs = [encode(sentences[j]) for j in order[i : i + size]]
        L = max(len(s) for s in seqs)
        ids = torch.tensor([s + [PAD] * (L - len(s)) for s in seqs], device=device)
        yield ids[:, :-1], ids[:, 1:]


def predict(model, x):
    """Logits over the tokens that can follow: never PAD or the start."""
    logits = model(x)
    logits[..., PAD] = float("-inf")
    logits[..., BOS] = float("-inf")
    return logits


def bits_per_token(model, sentences):
    model.eval()
    total, tokens = 0.0, 0
    with torch.no_grad():
        for x, y in batches(sentences, 256, False):
            if STORY:
                y = y.masked_fill(y == SEND, PAD)  # the story-end token is excluded from every bits figure
            logits = predict(model, x)
            nll = F.cross_entropy(logits.reshape(-1, len(vocab)), y.reshape(-1), ignore_index=PAD, reduction="sum")
            total += nll.item()
            tokens += (y != PAD).sum().item()
    model.train()
    return total / tokens / math.log(2)


model = Model().to(device)
ABLATE = os.environ.get("ABLATE", "")  # training-time ablation (llama arm): "attn" (FFN-only blocks) or "mlp" (attention-only blocks)
if ABLATE:
    assert ARCH == "llama", "ABLATE is for the llama arm"

    class _ZeroAttn(nn.Module):
        def forward(self, hidden_states, *a, **k):
            return torch.zeros_like(hidden_states), None

    class _ZeroMLP(nn.Module):
        def forward(self, x):
            return torch.zeros_like(x)

    for layer in model.hf.model.layers:
        if ABLATE == "attn":
            layer.self_attn = _ZeroAttn()
        elif ABLATE == "mlp":
            layer.mlp = _ZeroMLP()
        else:
            raise SystemExit(f"unknown ABLATE {ABLATE!r}")
    model = model.to(device)
params = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
start = time.time()
best, best_state, step = float("inf"), None, 0
curve = []
presented = {"targets": 0, "targets_no_story_end": 0, "with_padding": 0}  # ST: the tokens presented (protocol section 2)
while step < STEPS:
    for x, y in batches(train, BATCH, True):
        if STORY:
            presented["targets"] += (y != PAD).sum().item()
            presented["targets_no_story_end"] += ((y != PAD) & (y != SEND)).sum().item()
            presented["with_padding"] += y.numel()
        loss = F.cross_entropy(model(x).reshape(-1, len(vocab)), y.reshape(-1), ignore_index=PAD)
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % 250 == 0:
            curve.append((step, bits_per_token(model, curve_set)))
        if (step % 200 == 0 or step == STEPS) and not NOHOLD:
            v = bits_per_token(model, valid)
            if v < best:
                best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
        if step >= STEPS:
            break
secs = time.time() - start
if NOHOLD:
    best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}  # the final state: no early stopping
model.load_state_dict(best_state)

_t_eval = time.time()
h = bits_per_token(model, held)
eval_tps = (sum(len(c[2]) for c in held) if STORY else sum(len(x) + 1 for x in held)) / max(time.time() - _t_eval, 1e-9)  # select-split scoring throughput, tokens/s
# the deeper sets are not read in parity mode (EVAL=select)
d, ds = (float("nan"), float("nan")) if EVAL == "select" else (bits_per_token(model, deep), bits_per_token(model, deep_seen))

# How far each next-token distribution strays from summing to 1, over the
# prefixes of 50 held-out and 50 deeper sentences.
model.eval()
worst = 0.0
with torch.no_grad():
    for x, _ in batches(held[:50] if STORY else held[:50] + deep[:50], 100, False):
        z = F.softmax(predict(model, x).float().cpu().double(), -1).sum(-1)
        worst = max(worst, (z - 1).abs().max().item())

gen = torch.Generator(device="cpu").manual_seed(SEED)
model.eval()
samples = []
with torch.no_grad():
    for _ in range(SAMPLES):
        ids = [BOS]
        while len(ids) < 200:
            logits = predict(model, torch.tensor([ids], device=device))[0, -1].float().cpu()
            nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=gen).item()
            if nxt == EOS or nxt == SEND:
                break
            ids.append(nxt)
        samples.append(" ".join(vocab[i] for i in ids[1:]))

tags = ('' if LAYERS == 4 else f'-L{LAYERS}') + (f'-no{ABLATE}' if ABLATE else '') + ('' if HEADS == 4 else f'-H{HEADS}') + ('-story' if STORY else '') + ('' if BATCH == 64 else f'-b{BATCH}') + ('' if D == 128 else f'-w{D}') + ('-nohold' if NOHOLD else '') + ('' if STEPS == 6000 else f'-st{STEPS}') + ('-sel' if EVAL == 'select' else '')
name = f"{DIR}/{ARCH}{tags}-{N}-s{SEED}"  # every non-default setting in the name
if ARCH in ("gpt2", "llama") or ARCH.startswith("mistralw"):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    model.hf.save_pretrained(name)
    # pretraining_tp is a training-time knob, inert at 1; VINDEX3 refuses
    # config keys it does not read, so it is left out.
    import json

    cfg = json.load(open(f"{name}/config.json"))
    cfg.pop("pretraining_tp", None)
    json.dump(cfg, open(f"{name}/config.json", "w"), indent=2)
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="<PAD>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<S>", eos_token="END", pad_token="<PAD>", unk_token="<PAD>").save_pretrained(name)
if EVAL == "select":  # per-token log2 probabilities on the select split, in corpus order (END included)
    import numpy as np

    model.eval()
    dump = []
    with torch.no_grad():
        for x, y in batches(held, 256, False):
            lp = F.log_softmax(predict(model, x).float().cpu().double(), -1).gather(-1, y.cpu().unsqueeze(-1)).squeeze(-1) / math.log(2)
            for row, yy in zip(lp.cpu().numpy(), y.cpu().numpy()):
                dump.append(row[(yy != PAD) & (yy != SEND)])  # ST: story-end excluded
    dump = np.concatenate(dump)
    dump_gap = abs(-dump.mean() - h)  # float64 dump against the float32 cross-entropy total
    assert dump_gap < 1e-4, (float(-dump.mean()), h)
    print(f"per-token dump: {len(dump)} tokens, {-dump.mean():.6f} bits (float32 total {h:.6f}; gap {dump_gap:.1e})")
    np.save(f"{name}.tok.npy", dump)
    if STORY:  # bits by sentence index within the story (1, 2, 3-5, 6+)
        si = np.concatenate([np.array(c[3]) for c in held])
        si = si[si > 0]
        assert len(si) == len(dump)
        by_index = {g: float(-dump[m].mean()) for g, m in (("1", si == 1), ("2", si == 2), ("3-5", (si >= 3) & (si <= 5)), ("6+", si >= 6))}
        print("bits by sentence index: " + ", ".join(f"{g} {b:.4f}" for g, b in by_index.items()))
with open(f"{name}.bits", "w") as f:
    extra = f" heads={HEADS} width={D} layers={LAYERS} ablate={ABLATE or 'none'} nohold={int(NOHOLD)} eval={EVAL} train_sentences={len(train)} holdback={len(valid) if not NOHOLD else 0} presentations={STEPS * BATCH} eval_tokens_per_sec={eval_tps:.0f} train_softmax=all_classes eval_softmax=pad_and_start_masked" if EVAL == "select" else ""
    if STORY:
        extra += (f" story=1 batch={BATCH} train_chunks={len(train)} holdback_chunks={len(valid)} holdback_stories={len(hold)} select_chunks={len(held)}"
                  f" presented_targets={presented['targets']} presented_targets_no_story_end={presented['targets_no_story_end']} presented_with_padding={presented['with_padding']}"
                  f" story_end=target_only_excluded_from_bits bits_by_sentence_index=" + ",".join(f"{g}:{b:.6f}" for g, b in by_index.items()))
    f.write(f"{h} {d} {ds} {worst} params={params} steps={STEPS} seed={SEED} train_secs={secs:.0f} device={device}{extra}\n")
with open(f"{name}.samples", "w") as f:
    f.write("\n".join(samples) + "\n")
torch.save({k: t.cpu() for k, t in best_state.items()}, f"{name}.pt")
with open(f"{name}.curve", "w") as f:
    f.write("".join(f"{s} {b}\n" for s, b in curve))
print(f"{name}: held {h:.4f} deeper {d:.4f} deeper-seen {ds:.4f} bits/token; {params} parameters; {secs:.0f} s on {device}")
