"""Session 003, MID-EVALUATE pilot: a learned evaluator of whole computational trajectories,
replacing the hand-set assumption penalty and answer-determinacy rule.

Training never sees a test family. Per partition, the TRAINING families are split in half (A, B).
A frame classifier fitted on A-family stories decodes B-family stories (phrasings it has not seen),
giving beams whose members are labelled correct (counterfactual-state-equivalent to gold) or not.
A logistic evaluator is fitted on those beams. At test time it reranks the beam of the main
classifier (fitted on all training families, as in run003).

Trajectory features (all generic; no story-type rules):
  total and minimum candidate log-probability; candidate ranks used; number of unknowns posited;
  answer determined / unknown; pending constraints; and counts of (operation, did-it-posit-an-unknown)
  over the trajectory's steps.

    python3 mid/rerank003.py OUT.json [--start 2 --partitions 8 --reps 4 --C 0.1]
Design history (all labelled in the report): v1 pointwise and v2 pairwise single-split were tried on
partitions 0-1; the final v3 (pooled inner splits, C=0.1) is scored only on partitions 2-9.
"""
import argparse, json, os, random, sys, time
from collections import Counter
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from families import gen, partition  # noqa: E402
from learn import Arm, Base, gold_entities, gold_frames  # noqa: E402
import worlds as W  # noqa: E402

K = 8


def inner_split(fams, part, rep=0):
    rng = random.Random(f"inner:{part}:{rep}")
    A, B = ({}, {}), ({}, {})
    for i in (0, 1):
        for k, f in fams[i].items():
            f = f[:]; rng.shuffle(f)
            if len(f) == 1:
                A[i][k] = B[i][k] = f
            else:
                h = len(f) // 2; A[i][k], B[i][k] = f[:h], f[h:]
    return A, B


def feats(w, R, qv):
    f = Counter()
    f["logp"] = w.score
    lps = []
    ww = W.World()
    for fs, (emap, qmap, cands) in zip(w.frames, R):
        names = [c for c, _ in cands]
        rk = names.index(fs) if fs in names else 99
        lps.append(dict(cands).get(fs, -30))
        f[f"rank{min(rk, 3)}"] += 1
        a0 = ww.assume
        for d, op, args in W.bind(json.loads(fs), emap, qmap, qv):
            try:
                ww.step(d, op, args, True)
            except Exception:
                pass
        f[f"op:{json.loads(fs)[0][1] if json.loads(fs) else 'none'}|posit={ww.assume > a0}"] += 1
    f["minlp"] = min(lps) if lps else 0
    f["assume"] = w.assume
    a = w.answer()
    f["ans_unknown"] = a == "unknown"; f["ans_none"] = a is None
    f["pending"] = len(w.pending)
    return dict(f)


def label(p, w, R, qv):
    ge = gold_entities([p]); gf = gold_frames(p, lambda t: t in ge)
    g = [x[3] for x in gf]
    if w.frames == g:
        return 1
    if p["answer"] == "contradiction":
        return 0
    rng = random.Random("cf:" + "\n".join(p["units"]))
    qsets = [qv] + [{k: v + rng.randint(1, 7) for k, v in qv.items()} for _ in range(3)]
    gm, pm = [(x[1], x[2]) for x in gf], [(e, q) for e, q, _ in R]
    return int(all(W.states(g, gm, q) == W.states(w.frames, pm, q) for q in qsets))


def beams(arm, probs):
    out = []
    for p in probs:
        R, qv = W.ranked(arm, p)
        out.append((p, R, qv, W.decode(R, qv, mode="beam", K=K, want_beam=True)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--partitions", type=int, default=8)
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--C", type=float, default=0.1)
    a = ap.parse_args()
    base = Base(); res = dict(base=base.id, argv=sys.argv, rows=[]); t0 = time.time()
    for part in range(a.start, a.start + a.partitions):
        tr, te = partition(part)
        wtr, wte = W.world_partition(part, tr, te)
        X, y, groups = [], [], []
        for rep in range(a.reps):  # several inner splits, so the evaluator sees many error patterns
            A, B = inner_split(wtr, part, rep)
            armA = Arm("emb", base).fit(W.gen_worlds(A, 1000, f"rr-A:{part}:{rep}"))
            for p, R, qv, bm in beams(armA, W.gen_worlds(B, 400, f"rr-B:{part}:{rep}")):
                fs = [feats(w, R, qv) for w in bm]; ls = [label(p, w, R, qv) for w in bm]
                X += fs; y += ls; groups.append((fs, ls))
        dv = DictVectorizer().fit(X)
        # pairwise (within-beam) ranking: correct minus incorrect member of the same beam
        D, t = [], []
        for fs, ls in groups:
            V = dv.transform(fs).toarray()
            for i, li in enumerate(ls):
                for j, lj in enumerate(ls):
                    if li == 1 and lj == 0:
                        D.append(V[i] - V[j]); t.append(1); D.append(V[j] - V[i]); t.append(0)
        ev = LogisticRegression(C=a.C, max_iter=2000, fit_intercept=False).fit(np.array(D), t)
        # main classifier and test sets exactly as in run003
        pool = W.gen_worlds(wtr, 1000, f"w-train:{part}")
        excl = frozenset("\n".join(p["lines"]) for p in pool)
        arm = Arm("emb", base).fit(pool)
        old_pool = gen(tr, 1000, f"fam-train:{part}")
        tests = dict(new_heldfam=W.gen_worlds(wte, 400, f"w-test:{part}", excl),
                     old_heldfam=gen(te, 400, f"fam-test:{part}", frozenset("\n".join(p["lines"]) for p in old_pool)))
        row = dict(partition=part, train_beams=len(y), train_pos=sum(y), train_pairs=len(t) // 2, weights=dict(zip(dv.get_feature_names_out(), ev.coef_[0].round(3).tolist())))
        for split, probs in tests.items():
            c = Counter(); n = len(probs)
            for p, R, qv, bm in beams(arm, probs):
                if not bm:
                    c["empty"] += 1; c["top_ok"] += p["answer"] == "contradiction"; c["ev_ok"] += p["answer"] == "contradiction"
                    continue
                top = bm[0]
                pr = dv.transform([feats(w, R, qv) for w in bm]).toarray() @ ev.coef_[0]
                best = bm[int(np.argmax(pr))]
                labs = [label(p, w, R, qv) for w in bm]
                c["alive"] += any(labs)
                c["top_eq"] += labs[0]; c["ev_eq"] += labs[int(np.argmax(pr))]
                c["top_ok"] += top.answer() == p["answer"]; c["ev_ok"] += best.answer() == p["answer"]
                c["unk_gold"] += p["answer"] == "unknown"
                c["top_unk_hit"] += top.answer() == "unknown" == p["answer"]; c["ev_unk_hit"] += best.answer() == "unknown" == p["answer"]
                c["top_unk_pred"] += top.answer() == "unknown"; c["ev_unk_pred"] += best.answer() == "unknown"
            row[split] = {k: v / n for k, v in c.items()} | {"n": n}
        res["rows"].append(row)
        print(f"partition {part} {time.time() - t0:.0f}s", {s: (round(row[s]["top_eq"], 3), round(row[s]["ev_eq"], 3), round(row[s]["alive"], 3)) for s in tests}, flush=True)
        json.dump(res, open(a.out, "w"), indent=0)


if __name__ == "__main__":
    main()
