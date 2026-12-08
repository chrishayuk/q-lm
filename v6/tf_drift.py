"""EXP-DRIFT control (2026-12-08 night; EVALUATION ONLY: the matched story transformer, a neural comparator). The same
fresh stories and protocol as v6/diag_gen.py drift: prompt = true sentences 1-2, the transformer generates sentences 3-6
freely (T = 1), and the bits/token (words only; the transformer does not score END) of the TRUE sentence k are compared
under TRUE / FREE / ANCHOR context. If a perfect-but-different story explains QLM's FREE - TRUE gap, the transformer
shows a comparable gap; if QLM's grows faster, its own context contaminates it more.
    q-lm .venv-gpt2 python v6/tf_drift.py CKPT_DIR OUT.jsonl"""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); os.chdir(ROOT)
sys.modules["torchvision"] = None
D, OUT = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0]]
import pre01_tfm as PT  # noqa: E402

tf = PT.TF(D); m = tf.m; idx = tf.idx; inv = {v: k for k, v in idx.items()}
EOS = tf.tok.eos_token_id


def stories():  # diag_gen.stories() without the engine: the same filter on the QLM vocabulary
    voc = set(open("data/ts/vocab.txt").read().split())
    lines = open("data/ts/dev.txt").read().split("\n")[11000:13000]
    sid = [int(x) for x in open("data/ts/dev.txt.story")][11000:13000]
    out, cur, last = [], [], None
    for l, s in zip(lines, sid):
        if s != last and cur:
            out.append(cur); cur = []
        last = s
        if l.split() and all(w in voc for w in l.split()):
            cur.append(l)
    if cur:
        out.append(cur)
    return [s for s in out if s and len(s) >= 5]


def bits(ctx, sent):
    return -tf.lp(ctx, sent) / np.log(2) / len(sent.split())


def generate(ctx, rng):
    x = [t for s in ctx for t in [PT.BOS] + tf.ids(s)] + [PT.BOS]; out = []
    for _ in range(40):
        with torch.no_grad():
            lg = m(torch.tensor([x[-256:]])).logits[0, -1].double()
        lg[PT.PAD] = -1e9
        p = torch.softmax(lg, -1).numpy()
        t = int(min(np.searchsorted(np.cumsum(p), rng.random()), len(p) - 1))
        if t in (PT.BOS, EOS):
            break
        x.append(t); out.append(inv.get(t, ""))
    return " ".join(out)


with open(OUT, "w") as f:
    S = [s for s in stories()[:60] if len(s) >= 7]
    for si, st in enumerate(S):
        rng = np.random.default_rng([si, 1]); gen = list(st[:2])
        for k in range(2, 6):
            gen.append(generate(gen, rng) or ".")
        for k in range(2, 7):
            rec = {"story": si, "k": k + 1, "TRUE": bits(st[:k], st[k]), "FREE": bits(gen[:k], st[k])}
            if k >= 3:
                rec["ANCHOR"] = bits(gen[:k - 1] + [st[k - 1]], st[k])
            f.write(json.dumps(rec) + "\n")
print("done")
