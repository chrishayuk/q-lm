"""GROUND-001 development: the penalty chosen per arm, size and seed, by leaving whole templates out INSIDE the n training examples
(3 groups; no label outside the n is used; ties go to the larger penalty). Then refitted on all n. Same data as ground001 v0.
    QLM_SYNTH=... G001_SEEDS=... python3 mid/ground001_cv.py OUT.json"""
import json, os, random, sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import numpy as np
import ground001 as G
GRID = [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
ARMS = ["words+match", "shufbase+match", "oldbase+match", "base+match", "embonly+match"]


def cv(rows_s, kinds, b, run, seed):
    texts = sorted({s["text"] for s in rows_s})
    random.Random(f"g001:cv:{seed}").shuffle(texts)
    grp = {t: i % 3 for i, t in enumerate(texts)}
    score = np.zeros(len(GRID))
    for k in range(3):
        a, v = [s for s in rows_s if grp[s["text"]] != k], [s for s in rows_s if grp[s["text"]] == k]
        if not a or not v:
            continue
        S, Q, names = G.featurise(a, kinds, b)
        ra, norm = G.assemble(a, S, Q, run)
        S2, Q2, _ = G.featurise(v, kinds, b, names)
        rv, _ = G.assemble(v, S2, Q2, run, norm)
        m = G.Model(S.shape[1] + 1, len(next(iter(Q[0].values()))))
        for i, lam in enumerate(GRID):
            score[i] += m.test(m.fit(ra, lam), rv)["e2e"] * len(v)
    return GRID[max(range(len(GRID)), key=lambda i: (round(score[i], 6), GRID[i]))], (score / len(rows_s)).round(3).tolist()


out, run = sys.argv[1], G.executor()
P = "ckpt/ctx100k-H1@3+K4@3"
bases = {"base": G.Base(P), "shuf": G.Base(P, 1), "old": G.Base("ckpt/day-100k-BC-pen"), "emb": G.Base(P, emb=True)}
res = dict(argv=sys.argv, grid=GRID, rows=[])
for seed in [int(x) for x in os.environ.get("G001_SEEDS", "100").split(",")]:
    r, TT = random.Random(f"g001:{seed}"), G.folds(seed)
    train = [G.story(r, "train", TT) for _ in range(max(G.SIZES))]
    tests = {k: [G.story(random.Random(f"g001:{seed}:{k}:{i}"), k, TT) for i in range(300)] for k in ("G0", "G1", "G2", "G3")}
    for arm in ARMS:
        kinds = G.ARMS[arm]
        b = bases["shuf" if "shuf" in arm else "emb" if "emb" in arm else "old" if "old" in arm else "base"] if "base" in kinds else None
        for n in G.SIZES:
            t0 = time.time()
            lam, sc = cv(train[:n], kinds, b, run, seed)
            S, Q, names = G.featurise(train[:n], kinds, b)
            rows, norm = G.assemble(train[:n], S, Q, run)
            m = G.Model(S.shape[1] + 1, len(next(iter(Q[0].values()))))
            w = m.fit(rows, lam)
            rec = dict(seed=seed, arm=arm, n=n, lam=lam, cv=sc, splits={})
            for k, v in tests.items():
                S2, Q2, _ = G.featurise(v, kinds, b, names)
                rec["splits"][k] = m.test(w, G.assemble(v, S2, Q2, run, norm)[0])
            rec["secs"] = round(time.time() - t0, 1)
            res["rows"].append(rec)
            print(seed, arm, n, lam, {k: x["e2e"] for k, x in rec["splits"].items()}, rec["secs"], flush=True)
            json.dump(res, open(out, "w"), indent=1)
