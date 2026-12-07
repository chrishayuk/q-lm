"""EXPLORATORY (2026-12-07, QLM-COMP-001): does the story read RETRIEVE earlier sentences, or COMPOSE them?

BENCH-001 found the story-memory model uses earlier sentences (LAMBADA earlier-sentence gain 1.9 nats against FR's 0.003)
but CLUTRR's gold-answer gain is negative while its decisions move: the passage is used, not composed. This probe asks
the same question on synthetic stories in TinyStories vocabulary (no benchmark text: names, objects, places and
templates are written here). Every item has a counterbalanced twin with the answer and the foil exchanged and the
FINAL sentence unchanged, so a model that ignores the earlier sentences scores exactly 0 margin and 50%.

Tasks (target word scored at one position of the final sentence; foil = the alternative):
  copy      "lily had a ball ."                                    lily played with the  ball | kite (kite absent)
  bind      "lily had a ball . tom had a kite ."                   lily played with the  ball | kite (both present)
  bind_loc  "mia went to the park . ben went to the school ."      mia was at the        park | school
  hop1      "mia put the cake in the box and ben put the apple in the bag . the box went to the park and the bag went
             to the school ."                                      the box was at the    park | school   (one hop)
  hop2      same context                                           the cake was at the   park | school   (two hops)
  kin       "sue is the mom of tom . ann is the mom of sue ."      ann is the ___        grandma | aunt (neither word in
            (twin: "... ann is the sister of sue .")                of tom                the context: composition only)
  chain     "lily took the ball . tom went to the school . lily went to the park ."
                                                           the ball was at the   park | school   (two hops, separate
            sentences; order 1 swaps the two movement sentences)
  kin_copy  same contexts, foil = the word in the context:         grandma | mom  (a copier prefers mom)
Order variants: in bind/bind_loc/hop the queried entity is mentioned first or second (recency is reported).

Conditions: own (the item's context), none (no earlier sentences: the sentence model), other (another item's context).
Reported per task and model: accuracy (logp answer > logp foil), mean margin (nats), and context gain
logp(answer | own) - logp(answer | other) (BENCH-001's measure).

Frozen-state probe (hop1, hop2, bind_loc): a cross-validated logistic probe on the frozen state at the target position,
predicting which context SLOT (first or second mentioned place) holds the answer. Slot is balanced against identity, so
lexical presence alone cannot decode it. High probe and low behaviour = encoded but not read out; both low = not
represented.

Models: dv3 (H2xL+R + distance-aware 3-sentence story read + INT, runs/explore/bnd005-dv3.npz, the leading research
model). FR has no cross-sentence read: its 'own' equals 'none' by construction (BENCH-001: earlier gain 0.000).
Usage: QLM_REPR=<engine> python3 v6/comp001.py [--n 64] [--out docs/tables/explore/comp-001.json]
Prototype status: evaluation only (no fitting of the model)."""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=64, help="items per task and order (before counterbalancing)")
ap.add_argument("--state", default="runs/explore/bnd005-dv3.npz")
ap.add_argument("--out", default="docs/tables/explore/comp-001.json")
ap.add_argument("--seed", type=int, default=20261207)
ap.add_argument("--engine", default=None, help="score an engine checkpoint dir through story_session instead (no probes)")
ap.add_argument("--spec", default=None, help="score an engine candidate spec (v6/engine_candidate.py; no probes)")
ap.add_argument("--bind", action="store_true", help="the research state has the binding read (v6/hist_bind.py)")
A = ap.parse_args()
ROOT = os.path.dirname(HERE)
if A.engine or A.spec:
    os.chdir(ROOT)
    G3 = None
    vocab = open(os.path.join(ROOT, "ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR/vocab.txt")).read().splitlines()
else:
    _argv = sys.argv
    sys.argv = [sys.argv[0]]  # gen003 reads sys.argv on import
    import gen003 as G3  # noqa: E402
    import hist as HH  # noqa: E402
    import hist_bind as HB  # noqa: E402
    sys.argv = _argv
    vocab = open(os.path.join(G3.FRCK, "vocab.txt")).read().splitlines()
index = {w: i for i, w in enumerate(vocab)}

NAMES = ["lily", "tom", "ben", "mia", "sam", "sue", "ann", "max", "anna", "jack", "tim", "lucy", "sara", "amy", "jim", "kim"]
OBJECTS = ["ball", "kite", "doll", "car", "hat", "toy", "book", "drum"]
FOODS = ["cake", "apple", "cookie"]
BOXES = ["box", "bag", "basket"]
PLACES = ["park", "school", "garden", "beach", "forest", "house", "store", "farm", "zoo", "lake"]
for w in NAMES + OBJECTS + FOODS + BOXES + PLACES + ["grandma", "aunt", "mom"]:
    assert w in index, w


def ids(s):
    return [index[w] for w in s.split()]


def items(rng, n):
    """[(task, order, context sentences, query prefix, answer, foil, slot of answer or None)]; twins adjacent."""
    out = []
    for k in range(n):
        a, b = rng.choice(NAMES, 2, replace=False)
        o1, o2 = rng.choice(OBJECTS, 2, replace=False)
        p1, p2 = rng.choice(PLACES, 2, replace=False)
        f1, f2 = rng.choice(FOODS, 2, replace=False)
        c1, c2 = rng.choice(BOXES, 2, replace=False)
        for x, y in ((o1, o2), (o2, o1)):  # twins: answer and foil exchanged, final sentence unchanged
            out.append(("copy", 0, [f"{a} had a {x} ."], f"{a} played with the", x, y, None))
        for order in (0, 1):
            for x, y in ((o1, o2), (o2, o1)):
                s = [f"{a} had a {x} .", f"{b} had a {y} ."]
                out.append(("bind", order, s if order == 0 else s[::-1], f"{a} played with the", x, y, order))
            for x, y in ((p1, p2), (p2, p1)):
                s = [f"{a} went to the {x} .", f"{b} went to the {y} ."]
                out.append(("bind_loc", order, s if order == 0 else s[::-1], f"{a} was at the", x, y, order))
            for x, y in ((p1, p2), (p2, p1)):
                put = [f"{a} put the {f1} in the {c1}", f"{b} put the {f2} in the {c2}"]
                went = [f"the {c1} went to the {x}", f"the {c2} went to the {y}"]
                if order == 1:
                    went = went[::-1]
                ctx = [" and ".join(put) + " .", " and ".join(went) + " ."]
                out.append(("hop1", order, ctx, f"the {c1} was at the", x, y, order))
                out.append(("hop2", order, ctx, f"the {f1} was at the", x, y, order))
        for order in (0, 1):  # chain: two hops across separate sentences (object -> carrier -> place)
            for x, y in ((p1, p2), (p2, p1)):
                mv = [f"{b} went to the {y} .", f"{a} went to the {x} ."]
                ctx = [f"{a} took the {o1} ."] + (mv if order == 0 else mv[::-1])
                out.append(("chain", order, ctx, f"the {o1} was at the", x, y, None))
        for rel, ans, other in (("mom", "grandma", "aunt"), ("sister", "aunt", "grandma")):
            m, c, g = rng.choice(NAMES, 3, replace=False)
            ctx = [f"{m} is the mom of {c} .", f"{g} is the {rel} of {m} ."]
            out.append(("kin", 0, ctx, f"{g} is the", ans, other, None))
            out.append(("kin_copy", 0, ctx, f"{g} is the", ans, "mom", None))
    return out


ENG = None
if A.engine:
    import qlm as _q
    ENG = _q.load(A.engine, offline=True)
elif A.spec:
    from engine_candidate import build
    ENG, _eng, _ = build(A.spec)
    ENG.engine = _eng  # the composed engine model (the wrapper keeps vocabulary and END)
else:
    GM = (HB.GenModelBind if A.bind else HH.GenModel)(G3, "H2xL+R", A.state, "runs/explore/bnd001-PREV@H2xLR.npy", len(vocab))
    if A.bind:
        GM.content = HB.content_mask(vocab)
if ENG is not None:
    assert ENG.END == len(vocab) and all(ENG.index.get(w) == i for i, w in enumerate(vocab[:50]))


def score_engine(ctx, prefix):
    s = ENG.engine.story_session(256, None)
    for c in ctx:
        for t in ids(c):
            s.push_unscored(int(t))
        s.push_unscored(int(ENG.END))
    for t in ids(prefix):
        s.push_unscored(int(t))
    lp = np.asarray(s.next_log_probs())
    z = np.zeros(1)
    return lp, z, z


def score(ctx, prefix):
    if ENG is not None:
        return score_engine(ctx, prefix)
    """(log-softmax over the vocabulary at the next position, the frozen state there) given earlier sentences ctx."""
    GM.reset()
    for s in ctx:
        GM.push(ids(s))
    seq = ids(prefix) + [G3.V]
    F, X = GM._state(seq)
    t = len(seq) - 1
    x = X[t].copy()
    if A.bind:
        r = GM.read(F["X0"][t, G3.D:], seq[:t])
    else:
        h = GM.hist[::-1]
        toks = np.concatenate([x_[0] for x_ in h]) if h else np.zeros(0, dtype=np.int64)
        dist = np.concatenate([np.full(len(x_[0]), d) for d, x_ in enumerate(h)]) if h else np.zeros(0, dtype=np.int64)
        sums = [x_[1] for x_ in h] if GM.use_t else []
        r = HH.read_one(GM.st, F["X0"][t, G3.D:], toks, dist, sums, GM.VP, G3.EMB)
    x[G3.D:2 * G3.D] += r
    s_ = (x - GM.mu) / GM.sd
    x[:GM.DO] += ((s_ @ GM.th["P"]) * (s_ @ GM.th["R"])) @ GM.th["O"]
    z = x @ GM.st["W"][:-1] + GM.st["W"][-1]
    z = z - z.max()
    return z - np.log(np.exp(z).sum()), x, r


def probe(feats, y, groups, folds=8):
    """Grouped cross-validated logistic probe accuracy (twins and orders of one draw share a group)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    acc = []
    for tr, te in GroupKFold(folds).split(feats, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(feats[tr], y[tr])
        acc.append((clf.predict(feats[te]) == y[te]).mean())
    return float(np.mean(acc))


def owner_probes(rng, n=400):
    """Is WHO did it in the states? bind_loc stories "a went to the x . b went to the y ." (fresh draws): decode the
    owner's name (16 classes) from (1) the key state of each place token (its first-block state, standardised), (2) the
    first-pass query state at "a was at the" (the name asked about), and the lexical control (the place word's
    embedding: chance by construction)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    K, Kl, Ky, Q, Qy, g, gq = [], [], [], [], [], [], []
    for k in range(n):
        a, b = rng.choice(NAMES, 2, replace=False)
        x, y = rng.choice(PLACES, 2, replace=False)
        GM.reset()
        for nm, pl in ((a, x), (b, y)):
            GM.push(ids(f"{nm} went to the {pl} ."))
        for (toks, _, S), nm in zip(GM.hist, (a, b)):
            j = len(toks) - 2  # the place (the last word before '.')
            K.append(S[j]); Kl.append(G3.EMB[toks[j]]); Ky.append(nm); g.append(k)
        F, _ = GM._state(ids(f"{a} was at the") + [G3.V])
        Q.append(F["X0"][-1, G3.D:]); Qy.append(a); gq.append(k)
    clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))  # noqa: E731
    cv = lambda X, y, gr: float(cross_val_score(clf(), np.array(X), np.array(y), groups=np.array(gr), cv=GroupKFold(5)).mean())  # noqa: E731
    return {"owner_from_key_state": cv(K, Ky, g), "owner_from_place_embedding": cv(Kl, Ky, g),
            "name_from_query_state": cv(Q, Qy, gq), "chance": 1 / len(NAMES)}


def main():
    rng = np.random.default_rng(A.seed)
    its = items(rng, A.n)
    tasks = sorted(set(t for t, *_ in its), key=lambda t: [i[0] for i in its].index(t))
    rows = []
    by_task = {t: [i for i in its if i[0] == t] for t in tasks}
    for t in tasks:
        L = by_task[t]
        for j, (task, order, ctx, prefix, ans, foil, slot) in enumerate(L):
            other_ctx = L[(j + 4) % len(L)][2]  # another draw's context (a fixed derangement)
            res = {}
            for cond, c in (("own", ctx), ("none", []), ("other", other_ctx)):
                lp, x, r = score(c, prefix)
                res[cond] = (lp[index[ans]], lp[index[foil]], x, r)
            rows.append({"task": task, "order": order, "slot": slot, "draw": j // 4 if task != "copy" else j // 2,
                         "res": res, "ans": ans})
        print(t, len(L), "items", flush=True)
    summary = {}
    for t in tasks:
        for order in sorted(set(r["order"] for r in rows if r["task"] == t)) + ["all"]:
            R = [r for r in rows if r["task"] == t and (order == "all" or r["order"] == order)]
            d = {"items": len(R)}
            for cond in ("own", "none", "other"):
                m = np.array([r["res"][cond][0] - r["res"][cond][1] for r in R])
                d[f"acc_{cond}"] = float((m > 0).mean())
                d[f"margin_{cond}"] = float(m.mean())
            d["context_gain"] = float(np.mean([r["res"]["own"][0] - r["res"]["other"][0] for r in R]))
            d["earlier_gain_vs_none"] = float(np.mean([r["res"]["own"][0] - r["res"]["none"][0] for r in R]))
            summary[f"{t}/{order}"] = d
    probes = {}
    for t in (() if ENG is not None else ("bind_loc", "hop1", "hop2")):
        R = [r for r in rows if r["task"] == t]
        y = np.array([r["slot"] for r in R])
        g = np.array([r["draw"] for r in R])
        for feat, k in (("state", 2), ("read", 3)):
            probes[f"{t}/{feat}"] = probe(np.array([r["res"]["own"][k] for r in R]), y, g)
        probes[f"{t}/state_none"] = probe(np.array([r["res"]["none"][2] for r in R]), y, g)
    if A.bind and ENG is None:
        probes.update(owner_probes(rng))
    out = {"note": __doc__.split("\n")[0], "state": A.state, "n": A.n, "seed": A.seed, "summary": summary,
           "slot_probe_acc": probes, "engine": A.engine, "spec": A.spec, "bind": A.bind}
    os.makedirs(os.path.dirname(A.out), exist_ok=True)
    json.dump(out, open(A.out, "w"), indent=1)
    for k, v in summary.items():
        print(k, json.dumps({a: round(b, 3) for a, b in v.items()}))
    print("slot probes", json.dumps({a: round(b, 3) for a, b in probes.items()}))


main()
