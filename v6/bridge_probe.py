"""SEMANTIC-BRIDGE-001 part 2 (EXPLORATORY): small ROLE / REL / BIND probes over frozen 10k (and 100k) features.

Probe = logistic regression (C = 1) on standardised features: low capacity, no hidden layer. Probe accuracy is
decodability of a label from a frozen representation in held-out templates or with held-out names; it is not
reasoning, and a probe can succeed from a lexical shortcut, so every probe has lexical and static controls.

Synthetic sentences (data-ts token format; every word is in the base vocabulary; names and objects from mid's
mathstories lists; templates written here, so the analyst wrote both sides).

REL-obj  "who is the second-mentioned entity?": in a transfer sentence, is the SECOND name the source (giver) or the
         recipient? Source-second templates: took/got/bought/grabbed/received ... from, was given ... by;
         recipient-second: gave/brought/handed/threw/passed ... to, shared ... with, gave B n O.
         Representations at the second name (causal: everything they see is the prefix up to and including it):
           E10 / E100 name     static embedding of the name (control: identical for both labels, so chance)
           K2 name             static role of the name (control, chance by construction)
           H1 name             HMM forward posterior after the name given the prefix, projected by P
           read name           10k engine attention read at the state whose current token is the name (prefix)
           prefix-E10          mean static embedding of the prefix words before the name (static-context control)
           prefix-bow          word identities of the prefix (lexical control)
REL-sent the same label stated about the FIRST name ("is the first name the giver?"), from sentence-level features:
           mean E10, mean K2, mean H1, H1 at the final token, read at the final state, bag of words.
         Evaluation for REL: leave-one-template-out (each template is the test set once, trained on all others) with
         disjoint train/test names; mean accuracy over templates, and per template.
BIND-pron "{a} and {b} went to the park , and {p} found {n} {o} ." with names of different gender; which name
         does the pronoun refer to (the one of matching gender)? Each candidate name is scored by a probe over the
         explicit element-wise product rep(pronoun) * rep(name) (+ a first/second position indicator); the higher
         score wins. Train names and test names are disjoint, so a lexical name x pronoun conjunction cannot
         transfer. Representations: E10, E100, K2, H1 (occurrence, at each mention), read at the pronoun.
         Controls: position only; lexical name-identity x pronoun conjunctions.
    OMP_NUM_THREADS=1 nice -n 10 python3 v6/bridge_probe.py OUT.json
Prototype status: analysis or report; logistic probes over frozen features (evaluation only); no qlm engine use.
"""
import json, os, random, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bridge  # noqa: E402  (chdir to repo root, loads mid modules)
from learn import Base  # noqa: E402
import mathstories as ms  # noqa: E402

SRC2 = ["{b} took {n} {o} from {a} .", "{b} got {n} {o} from {a} .", "{b} was given {n} {o} by {a} .",
        "{b} bought {n} {o} from {a} .", "{b} grabbed {n} {o} from {a} .", "{b} received {n} {o} from {a} ."]
REC2 = ["{a} gave {n} {o} to {b} .", "{a} gave {b} {n} {o} .", "{a} brought {n} {o} to {b} .",
        "{a} handed {n} {o} to {b} .", "{a} threw {n} {o} to {b} .", "{a} shared {n} {o} with {b} .",
        "{a} passed {n} {o} to {b} ."]
FEM = ["lily", "mia", "sue", "lucy", "anna", "sara", "emma", "zoe", "amy", "kate"]
MAS = ["tom", "sam", "ben", "max", "tim", "jack", "jake", "bob"]
F_TR, F_TE = FEM[:5], FEM[5:]
M_TR, M_TE = MAS[:5], MAS[5:]
NUMS = ["2", "3", "4", "5", "6", "two", "three", "four", "five"]


def lr_acc(Xtr, ytr, Xte, yte, C=1.0):
    from sklearn.linear_model import LogisticRegression
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    m = LogisticRegression(C=C, max_iter=3000).fit((Xtr - mu) / sd, ytr)
    return m, mu, sd, float((m.predict((Xte - mu) / sd) == yte).mean())


def main():
    out = sys.argv[1]
    rng = random.Random("bridge-probe")
    b10 = Base(bridge.B10_PATH, expect=bridge.B10_ID)
    b100 = Base()
    roles = bridge.Roles()
    states = bridge.States(b10)
    vocab_idx = b10.idx
    allv = sorted(vocab_idx, key=vocab_idx.get)

    def evec(b, w):
        return b.vec(w) if b.has(w) else np.zeros(b.E.shape[1])

    def read_at(unit, j):  # attention read at the state whose current token is token j (reads tokens before j)
        st = states.run(unit)
        return st[j + 1, st.shape[1] // 2:]

    def bow(words):
        v = np.zeros(len(allv))
        for w in words:
            if w in vocab_idx:
                v[vocab_idx[w]] += 1
        return v

    res = {"note": __doc__.split("\n")[0], "base10": b10.id, "base100": b100.id}
    # ---------------------------------------------------------------- REL
    tmpls = [(t, 1) for t in SRC2] + [(t, 0) for t in REC2]  # label 1: the second-mentioned name is the source
    data = []
    for ti, (t, lab) in enumerate(tmpls):
        for split, names in (("tr", F_TR + M_TR), ("te", F_TE + M_TE)):
            for _ in range(60):
                a, b = rng.sample(names, 2)
                s = t.format(a=a, b=b, n=rng.choice(NUMS), o=rng.choice(ms.OBJS_TRAIN + ms.OBJS_HELD))
                toks = s.split()
                first = min(i for i, w in enumerate(toks) if w in (a, b))
                second = max(i for i, w in enumerate(toks) if w in (a, b))
                data.append(dict(t=ti, split=split, y=lab, unit=s, toks=toks, i1=first, i2=second))
    obj_reps = {
        "constant (no features)": lambda d: np.zeros(1),
        "E10 name": lambda d: evec(b10, d["toks"][d["i2"]]),
        "E100 name": lambda d: evec(b100, d["toks"][d["i2"]]),
        "K2 name": lambda d: roles.K2P[roles.wid[d["toks"][d["i2"]]]],
        "H1 name": lambda d: roles.h1(d["unit"])[d["i2"]],
        "read name": lambda d: read_at(d["unit"], d["i2"]),
        "H1+read name": lambda d: np.concatenate([roles.h1(d["unit"])[d["i2"]], read_at(d["unit"], d["i2"])]),
        "prefix-E10": lambda d: np.mean([evec(b10, w) for w in d["toks"][:d["i2"]]], 0),
        "prefix-E100": lambda d: np.mean([evec(b100, w) for w in d["toks"][:d["i2"]]], 0),
        "prefix-bow": lambda d: bow(d["toks"][:d["i2"]]),
    }
    sent_reps = {
        "constant (no features)": lambda d: np.zeros(1),
        "mean E10": lambda d: np.mean([evec(b10, w) for w in d["toks"]], 0),
        "mean E100": lambda d: np.mean([evec(b100, w) for w in d["toks"]], 0),
        "mean K2": lambda d: np.mean([roles.K2P[roles.wid.get(w, roles.wid["3"])] for w in d["toks"]], 0),
        "mean H1": lambda d: roles.h1(d["unit"]).mean(0),
        "H1 final": lambda d: roles.h1(d["unit"])[-1],
        "read final": lambda d: states.read_at(d["unit"], "End"),
        "E10+H1 at names": lambda d: np.concatenate([np.mean([evec(b10, w) for w in d["toks"]], 0),
                                                     roles.h1(d["unit"])[d["i1"]], roles.h1(d["unit"])[d["i2"]]]),
        "bow": lambda d: bow(d["toks"]),
    }
    for task, reps in (("REL-obj", obj_reps), ("REL-sent", sent_reps)):
        R = {}
        for name, f in reps.items():
            X = np.stack([f(d) for d in data])
            y = np.array([d["y"] for d in data]); T = np.array([d["t"] for d in data])
            tr_ = np.array([d["split"] == "tr" for d in data])
            per = {}
            for ti in range(len(tmpls)):
                trm, tem = tr_ & (T != ti), ~tr_ & (T == ti)
                per[tmpls[ti][0]] = lr_acc(X[trm], y[trm], X[tem], y[tem])[3]
            # in-template (iid) presence: train names / test names, all templates in both
            iid = lr_acc(X[tr_], y[tr_], X[~tr_], y[~tr_])[3]
            R[name] = dict(loto=float(np.mean(list(per.values()))), iid_heldnames=iid, per_template=per)
            print(f"{task:9s} {name:16s} LOTO {R[name]['loto']:.3f}  iid {iid:.3f}  " +
                  " ".join(f"{v:.2f}" for v in per.values()), flush=True)
        res[task] = R
    res["REL_templates"] = [t for t, _ in tmpls]
    # ---------------------------------------------------------------- BIND-pron
    btm = ["{a} and {b} went to the park , and {p} found {n} {o} .",
           "{a} and {b} played in the garden . then {p} found {n} {o} .",
           "{a} saw {b} at school , and {p} had {n} {o} .",
           "{a} met {b} , and {p} picked {n} {o} ."]
    bdata = []
    for split, F, M in (("tr", F_TR, M_TR), ("te", F_TE, M_TE)):
        for _ in range(300):
            f, m = rng.choice(F), rng.choice(M)
            ref_f = rng.random() < 0.5  # pronoun refers to the female name
            a, b = (f, m) if rng.random() < 0.5 else (m, f)
            p = "she" if ref_f else "he"
            tm = rng.choice(btm)
            s = tm.format(a=a, b=b, p=p, n=rng.choice(NUMS), o=rng.choice(ms.OBJS_TRAIN))
            toks = s.split()
            ia, ib, ip = toks.index(a), toks.index(b), toks.index(p)
            tgt = f if ref_f else m
            bdata.append(dict(split=split, unit=s, toks=toks, cands=[ia, ib], ip=ip, y=0 if tgt == a else 1))

    def pair_feats(d, rep):
        out = []
        for k, ic in enumerate(d["cands"]):
            v = rep(d, ic) * rep(d, d["ip"]) if rep is not None else np.zeros(1)
            out.append(np.concatenate([v, [k]]))
        return out

    brep = {
        "position only": None,
        "E10": lambda d, i: evec(b10, d["toks"][i]),
        "E100": lambda d, i: evec(b100, d["toks"][i]),
        "K2": lambda d, i: roles.K2P[roles.wid[d["toks"][i]]],
        "H1": lambda d, i: roles.h1(d["unit"])[i],
        "lexical name x pronoun": "lex",
    }
    B = {}
    for name, rep in brep.items():
        def fe(d):
            if rep == "lex":  # one-hot name identity, signed by pronoun: a conjunction feature, no base
                out = []
                for k, ic in enumerate(d["cands"]):
                    v = np.zeros(len(FEM + MAS) + 1)
                    v[(FEM + MAS).index(d["toks"][ic])] = 1 if d["toks"][d["ip"]] == "she" else -1
                    v[-1] = k
                    out.append(v)
                return out
            return pair_feats(d, rep)
        Xtr, ytr = [], []
        for d in bdata:
            if d["split"] == "tr":
                f2 = fe(d)
                for k in (0, 1):
                    Xtr.append(f2[k]); ytr.append(int(d["y"] == k))
        Xtr, ytr = np.array(Xtr), np.array(ytr)
        from sklearn.linear_model import LogisticRegression
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        mdl = LogisticRegression(C=1.0, max_iter=3000).fit((Xtr - mu) / sd, ytr)
        acc = {}
        for split in ("tr", "te"):
            ok = []
            for d in bdata:
                if d["split"] != split:
                    continue
                sc = mdl.decision_function((np.array(fe(d)) - mu) / sd)
                ok.append(int(np.argmax(sc)) == d["y"])
            acc[split] = float(np.mean(ok))
        B[name] = dict(train_names=acc["tr"], held_names=acc["te"])
        print(f"BIND-pron {name:22s} train-names {acc['tr']:.3f} held-names {acc['te']:.3f}", flush=True)
    # read at the pronoun (attention over the prefix): candidate = attention-read similarity to each name embedding
    B["read@pron . E10(name) (no fit)"] = {}
    for split in ("tr", "te"):
        ok = []
        for d in bdata:
            if d["split"] != split:
                continue
            r = read_at(d["unit"], d["ip"])
            sc = [float(r @ evec(b10, d["toks"][i])) for i in d["cands"]]
            ok.append(int(np.argmax(sc)) == d["y"])
        B["read@pron . E10(name) (no fit)"][{"tr": "train_names", "te": "held_names"}[split]] = float(np.mean(ok))
    print("BIND-pron read@pron.E10(name):", B["read@pron . E10(name) (no fit)"], flush=True)
    res["BIND-pron"] = B
    res["BIND_templates"] = btm
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
