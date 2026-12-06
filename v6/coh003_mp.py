"""EXPLORATORY (2026-12-06, QLM-COHERENCE-003): does the sentence model prefer valid language to corrupted language?

COHERENCE-002 found the model gives its own generated nonsense fewer bits than real sentences. Generated text is drawn
from the model's own distribution, so that alone does not show a systematic preference for nonsense. Matched pairs do:
  (a) the QLM-LINGUISTIC-001 minimal pairs (data/ts-mp/pairs.jsonl: agreement, has/have, pronoun case, verb form);
  (b) real dev sentences (dev 2000-2499, never used for fitting) against generic corruptions of themselves:
      swap    two adjacent words exchanged
      delete  one word removed
      shuffle the words of a window of 4 permuted
      replace one content word replaced by a word of similar training frequency (drawn at a fixed seed)
A pair is CORRECT when the model gives the valid sentence the higher total log-probability (END included). Models: the
sentence model H2xL+R, and H2xL+R + the INT block (no story context: the history read is empty). No fitting.
Usage: QLM_REPR=<engine> python3 v6/coh003_mp.py
Prototype status: evaluation only."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen003 as G3  # noqa: E402
import block2 as K2  # noqa: E402

D, V = G3.D, G3.V
vocab = open(os.path.join(G3.FRCK, "vocab.txt")).read().splitlines()
index = {w: i for i, w in enumerate(vocab)}
UNK = index.get("<unk>")
TH, W = G3.theta("H2xL+R"), G3.readout("H2xL+R")
NORM = np.load("runs/explore/blk001-norm.npz")
XI = K2.unpack("INT", np.load("runs/explore/blk001-INT.npy"))


def logp(words):
    """Total log2-probability of the sentence (END included) under both models."""
    seq = [index.get(w, UNK) for w in words] + [V]
    F = G3.frame(G3.pairs_safe([seq]), [seq], G3.pF)
    X = G3.X_of(F, TH)
    out = []
    for blk in (False, True):
        X2 = X.copy()
        if blk:
            S = (X - NORM["mu"]) / NORM["sd"]
            X2[:, :K2.DO] += ((S @ XI["P"]) * (S @ XI["R"])) @ XI["O"]
        Z = X2 @ W[:-1] + W[-1]
        Z -= Z.max(1, keepdims=True)
        out.append(float((Z[np.arange(len(seq)), seq] - np.log(np.exp(Z).sum(1))).sum() / np.log(2)))
    return out


def main():
    res = {"note": __doc__.split("\n")[0], "minimal_pairs": {}, "corruptions": {}}
    acc = {}
    for l in open("data/ts-mp/pairs.jsonl"):
        p = json.loads(l)
        g, b = logp(p["good"].split()), logp(p["bad"].split())
        acc.setdefault(p["kind"], []).append([g[0] > b[0], g[1] > b[1], g[0] - b[0], g[1] - b[1]])
    for k, v in acc.items():
        a = np.array(v, dtype=float)
        res["minimal_pairs"][k] = {"pairs": len(v), "correct_base": a[:, 0].mean(), "correct_INT": a[:, 1].mean(),
                                   "margin_bits_base": a[:, 2].mean(), "margin_bits_INT": a[:, 3].mean()}
    allp = np.array([x for v in acc.values() for x in v], dtype=float)
    res["minimal_pairs"]["ALL"] = {"pairs": len(allp), "correct_base": allp[:, 0].mean(), "correct_INT": allp[:, 1].mean(),
                                   "margin_bits_base": allp[:, 2].mean(), "margin_bits_INT": allp[:, 3].mean()}
    counts = np.zeros(len(vocab))
    for l in open("data/ts/train-100000.txt"):
        for w in l.split():
            if w in index:
                counts[index[w]] += 1
    order = np.argsort(-counts)
    rank = np.empty(len(vocab), dtype=int)
    rank[order] = np.arange(len(vocab))
    top = set(order[:150].tolist())
    rng = np.random.default_rng(7)
    dev = [l.split() for l in open("data/ts/dev.txt").read().splitlines()[2000:2500]]
    dev = [s for s in dev if 6 <= len(s) <= 25]
    acc = {k: [] for k in ("swap", "delete", "shuffle", "replace")}
    for s in dev:
        g = logp(s)
        n = len(s) - 1  # keep the final punctuation in place
        i = int(rng.integers(0, n - 1))
        cands = {"swap": s[:i] + [s[i + 1], s[i]] + s[i + 2:] if s[i] != s[i + 1] else None,
                 "delete": s[:i] + s[i + 1:]}
        j = int(rng.integers(0, n - 3))
        perm = list(rng.permutation(4))
        cands["shuffle"] = s[:j] + [s[j + k] for k in perm] + s[j + 4:] if perm != [0, 1, 2, 3] and len(set(s[j:j + 4])) > 1 else None
        cidx = [k for k in range(n) if s[k] in index and index[s[k]] not in top and s[k].isalpha()]
        if cidx:
            k = int(rng.choice(cidx))
            r0 = rank[index[s[k]]]
            alt = [int(order[r]) for r in range(max(150, r0 - 20), min(len(vocab), r0 + 21)) if order[r] != index[s[k]] and vocab[order[r]].isalpha()]
            cands["replace"] = s[:k] + [vocab[int(rng.choice(alt))]] + s[k + 1:]
        for name, c in cands.items():
            if c is None or c == s:
                continue
            b = logp(c)
            # per-token margin as well: deletion shortens the sentence, which favours it in total log-probability
            acc[name].append([g[0] > b[0], g[1] > b[1], g[0] / (len(s) + 1) > b[0] / (len(c) + 1), g[1] / (len(s) + 1) > b[1] / (len(c) + 1), g[0] - b[0], g[1] - b[1]])
    for k, v in acc.items():
        a = np.array(v, dtype=float)
        res["corruptions"][k] = {"pairs": len(v), "correct_base": a[:, 0].mean(), "correct_INT": a[:, 1].mean(),
                                 "correct_per_token_base": a[:, 2].mean(), "correct_per_token_INT": a[:, 3].mean(),
                                 "margin_bits_base": a[:, 4].mean(), "margin_bits_INT": a[:, 5].mean()}
    json.dump(res, open("docs/tables/explore/coherence-003-mp.json", "w"), indent=1)
    for sec in ("minimal_pairs", "corruptions"):
        for k, v in res[sec].items():
            print(sec, k, json.dumps({a: round(b, 3) for a, b in v.items()}), flush=True)


main()
