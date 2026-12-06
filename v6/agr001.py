"""EXPLORATORY (2026-12-06, QLM-AGR-001): why does the sentence model fail agreement across intervening words?

COHERENCE-003: adjacent agreement 92% correct; with a prepositional-phrase distractor ("the dog near the trees is/are
happy") 0%; across a relative clause 50%. Here, at the verb's position of every QLM-LINGUISTIC-001 agreement pair
(data/ts-mp/pairs.jsonl), with the sentence model H2xL+R and the INT block (blk001-INT), no story context:
  A  DECOMPOSITION. The readout is linear in the state x = [e(cur) | r | H1 | K4] (+ INT's output on [e(cur) | r]), so
     the logit difference (correct verb - wrong verb) is an exact sum of one term per block.
  B  ADDRESSING. The read's weight (head 1, FR's attention; head 2, the local head) on the subject noun, on the distractor
     noun and elsewhere.
  C  PROBE. Is the SUBJECT's number linearly available at the verb's position, in each block and in the whole state?
     Ridge classifier, trained on the pairs of five subject nouns, tested on the other five (so it cannot memorise nouns).
     The distractor's number is probed the same way.
  D  INTERVENTION (activation patching). Each sentence has a counterpart with the subject's number flipped and
     everything else equal. Patching one block of the state from the counterpart into the sentence, how far does the
     logit difference move towards the counterpart's (the share of the total effect of the subject's number carried by
     that block)? The same for the distractor's number (counterpart: the distractor noun's number flipped).
No grammar is given to any model here: templates and number labels are measurement only. No fitting of any Q-LM part.
Usage: QLM_REPR=<engine> python3 v6/agr001.py
Prototype status: evaluation only (controlled minimal pairs and causal interventions)."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen003 as G3  # noqa: E402
import block2 as K2  # noqa: E402

D, V = G3.D, G3.V
vocab = open(os.path.join(G3.FRCK, "vocab.txt")).read().splitlines()
index = {w: i for i, w in enumerate(vocab)}
TH, W = G3.theta("H2xL+R"), G3.readout("H2xL+R")
NORM = np.load("runs/explore/blk001-norm.npz")
XI = K2.unpack("INT", np.load("runs/explore/blk001-INT.npy"))
SG2PL = dict([("dog", "dogs"), ("cat", "cats"), ("bird", "birds"), ("boy", "boys"), ("girl", "girls"), ("bunny", "bunnies"),
              ("friend", "friends"), ("kid", "kids"), ("duck", "ducks"), ("frog", "frogs"), ("tree", "trees"), ("flower", "flowers"),
              ("child", "children"), ("park", "parks"), ("garden", "gardens")])
PL2SG = {v: k for k, v in SG2PL.items()}
FLIP = {**SG2PL, **PL2SG}
VERB = {"is": "are", "are": "is", "was": "were", "were": "was", "has": "have", "have": "has"}
BLOCKS = {"e(cur)": slice(0, D), "r": slice(D, 2 * D), "H1": slice(2 * D, 2 * D + 32), "K4": slice(2 * D + 32, 2 * D + 64)}
KINDS = ("agreement, adjacent", "agreement, prepositional phrase (distractor)", "agreement, relative clause (distractor)", "has / have")


def at_verb(words, t):
    """The state at the verb's position (before INT), and the read weights of heads 1 and 2 over the earlier tokens."""
    seq = [index[w] for w in words] + [V]
    F = G3.frame(G3.pairs_safe([seq]), [seq], G3.pF)
    x = G3.X_of(F, TH)[t]
    d = F["d"]
    m = d["pos"] == t
    al2, _ = G3.attend_np(d, *G3.split(G3.p_head2(G3.pF)))
    cand = F["kn"][m] - 1  # the candidate's token index in the sentence
    w1, w2 = np.zeros(len(words)), np.zeros(len(words))
    np.add.at(w1, cand, F["al"][m])
    np.add.at(w2, cand, al2[m])
    return x, w1, w2


def int_out(x):
    s = (x - NORM["mu"]) / NORM["sd"]
    return ((s @ XI["P"]) * (s @ XI["R"])) @ XI["O"]


def diff(x, good, bad, blk=True):
    dw = W[:-1, good] - W[:-1, bad]
    z = float(x @ dw) + float(W[-1, good] - W[-1, bad])
    return z + (float(int_out(x) @ dw[:K2.DO]) if blk else 0.0)


def probe(X, y, noun_group):
    """Ridge classifier of a binary label, trained on noun group 0, tested on group 1, and the reverse; mean accuracy."""
    acc = []
    for g in (0, 1):
        tr, te = noun_group == g, noun_group != g
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = np.hstack([(X[tr] - mu) / sd, np.ones((tr.sum(), 1))])
        w = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ (2.0 * y[tr] - 1))
        acc.append(float((((np.hstack([(X[te] - mu) / sd, np.ones((te.sum(), 1))]) @ w) > 0) == y[te]).mean()))
    return float(np.mean(acc))


def main():
    res = {"note": __doc__.split("\n")[0], "kinds": {}}
    nouns = sorted(SG2PL)[:0] or ["dog", "cat", "bird", "boy", "girl", "bunny", "friend", "kid", "duck", "frog"]
    group = {n: i % 2 for i, n in enumerate(nouns)}
    by = {k: [] for k in KINDS}
    for l in open("data/ts-mp/pairs.jsonl"):
        p = json.loads(l)
        if p["kind"] in by:
            by[p["kind"]].append(p)
    for kind, ps in by.items():
        rows = []
        for p in ps:
            g, b = p["good"].split(), p["bad"].split()
            t = next(i for i in range(len(g)) if g[i] != b[i])
            subj = g[1]
            sg = PL2SG.get(subj, subj)
            if sg not in group or any(w not in index for w in g + b):
                continue
            dis = [i for i in range(2, t) if g[i] in FLIP]  # distractor nouns between the subject and the verb
            x, w1, w2 = at_verb(g, t)
            gi, bi = index[g[t]], index[b[t]]
            dw = W[:-1, gi] - W[:-1, bi]
            o = int_out(x)
            rec = {"correct_base": diff(x, gi, bi, False) > 0, "correct_INT": diff(x, gi, bi) > 0, "margin_INT": diff(x, gi, bi),
                   "terms": {**{k: float(x[s] @ dw[s]) for k, s in BLOCKS.items()}, "INT": float(o @ dw[:K2.DO]), "bias": float(W[-1, gi] - W[-1, bi])},
                   "w1": [float(w1[1]), float(sum(w1[i] for i in dis)), float(w1.sum() - w1[1] - sum(w1[i] for i in dis))],
                   "w2": [float(w2[1]), float(sum(w2[i] for i in dis)), float(w2.sum() - w2[1] - sum(w2[i] for i in dis))],
                   "x": x, "xo": np.r_[x[:K2.DO] + o, x[K2.DO:]], "subj_pl": subj in PL2SG, "group": group[sg],
                   "dis_pl": (g[dis[-1]] in PL2SG) if dis else None}
            # counterpart: the subject's number flipped (the verb pair's roles then swap)
            cs = g[:1] + [FLIP[subj]] + g[2:]
            if all(w in index for w in cs):
                xc = at_verb(cs, t)[0]
                tot = diff(xc, gi, bi) - diff(x, gi, bi)
                rec["patch_subject"] = {"total": tot}
                for k, s in BLOCKS.items():
                    xp = x.copy()
                    xp[s] = xc[s]
                    rec["patch_subject"][k] = diff(xp, gi, bi) - diff(x, gi, bi)
            if dis and FLIP[g[dis[-1]]] in index:
                cd = list(g)
                cd[dis[-1]] = FLIP[g[dis[-1]]]
                xc = at_verb(cd, t)[0]
                tot = diff(xc, gi, bi) - diff(x, gi, bi)
                rec["patch_distractor"] = {"total": tot}
                for k, s in BLOCKS.items():
                    xp = x.copy()
                    xp[s] = xc[s]
                    rec["patch_distractor"][k] = diff(xp, gi, bi) - diff(x, gi, bi)
            rows.append(rec)
        if not rows:
            continue
        X, XO = np.array([r["x"] for r in rows]), np.array([r["xo"] for r in rows])
        ys, grp = np.array([r["subj_pl"] for r in rows]), np.array([r["group"] for r in rows])
        out = {"pairs": len(rows), "correct_base": float(np.mean([r["correct_base"] for r in rows])), "correct_INT": float(np.mean([r["correct_INT"] for r in rows])),
               "margin_nats_INT": float(np.mean([r["margin_INT"] for r in rows])),
               "A_terms_of_the_margin_nats": {k: float(np.mean([r["terms"][k] for r in rows])) for k in rows[0]["terms"]},
               "B_read_weight_subject_distractor_other": {"head1": np.mean([r["w1"] for r in rows], 0).round(3).tolist(), "head2": np.mean([r["w2"] for r in rows], 0).round(3).tolist()},
               "C_probe_subject_number": {**{k: probe(X[:, s], ys, grp) for k, s in BLOCKS.items()}, "whole state": probe(X, ys, grp), "state after INT": probe(XO, ys, grp)}}
        if rows[0]["dis_pl"] is not None:
            yd = np.array([r["dis_pl"] for r in rows])
            out["C_probe_distractor_number"] = {**{k: probe(X[:, s], yd, grp) for k, s in BLOCKS.items()}, "whole state": probe(X, yd, grp)}
        for key in ("patch_subject", "patch_distractor"):
            rr = [r[key] for r in rows if key in r]
            if rr:
                out["D_" + key + "_nats"] = {k: float(np.mean([abs(r[k]) if k == "total" else r[k] * np.sign(r["total"]) for r in rr])) for k in rr[0]}
        res["kinds"][kind] = out
        print(kind, json.dumps(out), flush=True)
    json.dump(res, open("docs/tables/explore/agr001.json", "w"), indent=1)


main()
