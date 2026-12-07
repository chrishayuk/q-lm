"""ARCH-038: the state read's mixture weight fitted by maximum likelihood (EM) against the model's own predictions.

The count estimate lam(ctx) = hits / n (ARCH-034) treats every re-mention as evidence for reading, including those the
model already predicts. Here, for each context key, lam maximises sum_t log((1 - lam) p_model(t) + lam p_state(t)) over
the positions of a pre-training subset where the state offered values (EM: lam <- mean responsibility of the state
component), shrunk towards the count estimate with `a` pseudo-positions. Stored as stats["lam_em"]; StateBackend uses
it when the spec has "lam_em": true.
    python3 v6/state_em.py SPEC OUT.pkl N_STORY_LINES N_QA_DOCS QA_FULL.txt"""
import collections
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def main(spec, out, n_lines, n_qa, qa_full, a=10.0, iters=30):
    import lamdev as LD
    be = LD.load(spec)
    st = be.stats
    lines = open(os.path.join(ROOT, "data/ts/train.txt")).read().splitlines()
    sid = [int(x) for x in open(os.path.join(ROOT, "data/ts/train.txt.story"))]
    lo = 200000  # a range disjoint from the first 120,000 lines the counts came from
    docs = collections.OrderedDict()
    for s_, line in zip(sid[lo:lo + n_lines], lines[lo:lo + n_lines]):
        docs.setdefault(s_, []).append(line)
    docs = list(docs.values())
    qa, cur = [], []
    for line in open(qa_full):
        cur.append(line.strip())
        if line.startswith(("answer :", "a :")):
            qa.append(cur); cur = []
        elif len(cur) > 1 and cur[-2].endswith("?"):
            cur = []
    docs += qa[-n_qa:]  # the last QA documents (later stories than most counted ones)
    rec = collections.defaultdict(list)  # key -> [(p_model(t), p_state(t))]
    for d in docs:
        s = be.session(4096)
        for line in d:
            for t in be.encode(line.lower()) + [be.END]:
                wt = s._weights()
                if wt:
                    lpm = np.asarray(s.inner.next_log_probs())
                    k = s.key()
                    ids = np.fromiter(wt.keys(), int); w = np.fromiter(wt.values(), float)
                    keep = ids < len(lpm); ids, w = ids[keep], w[keep]
                    cc = st["cls"].get((k, s.prev_q)) or st["cls"].get((k, None)) or {}
                    tot = sum(cc.values())
                    pc = np.array([(cc.get(int(be.cls[i]), 0) + 1.0 / be.n_cls) / (tot + 1.0) for i in ids])
                    ps = w * pc
                    if ps.sum() > 0:
                        ps = ps / ps.sum()
                        pst = float(ps[ids == t].sum()) if t in wt else 0.0
                        rec[k].append((float(np.exp(lpm[t])), pst))
                s.push_unscored(t)
    lam_em = {}
    for k, v in rec.items():
        pm, ps = np.array(v).T
        n, hit = st["n"].get(k, 0), st["hit"].get(k, 0)
        l0 = (hit + be.lam_a) / (n + be.lam_a + be.lam_b)
        lam = l0
        for _ in range(iters):
            r = lam * ps / np.maximum((1 - lam) * pm + lam * ps, 1e-300)
            lam = (r.sum() + a * l0) / (len(r) + a)
        lam_em[k] = float(lam)
    st = dict(st); st["lam_em"] = lam_em
    pickle.dump(st, open(out, "wb"))
    l0s = [((st["hit"].get(k, 0) + be.lam_a) / (st["n"].get(k, 0) + be.lam_a + be.lam_b), lam_em[k], len(rec[k])) for k in rec]
    w = np.array([x[2] for x in l0s]); print("keys", len(rec), "positions", int(w.sum()),
                                           "weighted mean lam: count", float(np.average([x[0] for x in l0s], weights=w)),
                                           "em", float(np.average([x[1] for x in l0s], weights=w)))
    ix = be.model.index
    for a_, b_ in (("answer", ":"), ("a", ":"), ("put", "the"), ("with", "the"), ("to", "the"), ("and", "the")):
        k = (ix.get(a_, -1), ix.get(b_, -1))
        print(a_, b_, "count", round((st["hit"].get(k, 0) + be.lam_a) / (st["n"].get(k, 0) + be.lam_a + be.lam_b), 3),
              "em", round(lam_em.get(k, float("nan")), 3), "n", len(rec.get(k, [])))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
