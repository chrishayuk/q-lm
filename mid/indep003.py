"""Session 003: score the sealed, independently authored stories (docs/mid/indep/stories-v1.jsonl).

Answer accuracy only: the stories carry no gold traces. Classifiers are trained on 1,000 generated
stories using ALL phrasing families (no held-out split: these stories are the held-out set).
lambda is chosen on generated dev stories, never on these. Run once; do not tune on the result.

    python3 mid/indep003.py OUT.json
"""
import hashlib, json, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from families import gen, pools  # noqa: E402
from learn import Arm, Base  # noqa: E402
import worlds as W  # noqa: E402

SEALED = "634184712cfdb28fe45e8886c80f1c51997522744545772030731e88236ebb72"
LAMS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]


def main():
    out = sys.argv[1]
    path = os.path.join(HERE, "..", "docs", "mid", "indep", "stories-v1.jsonl")
    raw = open(path, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == SEALED, "story file changed since sealing"
    stories = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    for s in stories:
        s["units"] = [" ".join(u.split()) for u in s["lines"]]
    base = Base()
    ev, qs = pools()
    fams = ({**ev, "now": W.NOW}, {**qs, "first": W.FIRST})
    pool = W.gen_worlds(fams, 1000, "indep-train")
    excl = frozenset("\n".join(p["lines"]) for p in pool)
    dev = W.gen_worlds(fams, 300, "indep-dev", excl)
    old_pool = gen((ev, qs), 1000, "indep-oldtrain")
    res = dict(base=base.id, sealed=SEALED, rows=[])
    arms = {}
    for clf in ("emb", "slots"):
        arm = Arm(clf, base).fit(pool)
        Rdev = [W.ranked(arm, p) for p in dev]
        lam_dev = {}
        for lam in LAMS:
            ok = 0
            for p, (R, qv) in zip(dev, Rdev):
                ok += W.decode(R, qv, mode="beam", K=8, lam=lam)["answer"] == p["answer"]
            lam_dev[lam] = ok / len(dev)
        lam = max(LAMS, key=lambda l: (lam_dev[l], -l))
        res[f"lam_{clf}"], res[f"lam_dev_{clf}"] = lam, lam_dev
        cfgs = {"hard": dict(mode="hard"), "greedy-sym": dict(mode="greedy"), "beam-sym": dict(mode="beam", K=8),
                "beam-det": dict(mode="beam", K=8, det=True), "beam-pen": dict(mode="beam", K=8, lam=lam)}
        for name, cfg in cfgs.items():
            if clf == "slots" and name not in ("hard", "beam-pen"):
                continue
            arms[f"{clf}:{name}"] = (arm, cfg)
    arms["emb:hard-old"] = (Arm("emb", base).fit(old_pool), dict(mode="hard"))
    for name, (arm, cfg) in arms.items():
        by = defaultdict(lambda: [0, 0])
        preds = []
        for s in stories:
            R, qv = W.ranked(arm, s)
            r = W.decode(R, qv, **cfg)
            ok = r["answer"] == s["answer"]
            by[s["category"]][0] += ok; by[s["category"]][1] += 1
            by["ALL"][0] += ok; by["ALL"][1] += 1
            preds.append(dict(id=s["id"], ans=r["answer"], ok=ok))
        res["rows"].append(dict(arm=name, acc={k: v[0] / v[1] for k, v in by.items()},
                                n={k: v[1] for k, v in by.items()}, preds=preds))
        print(name, {k: round(v[0] / v[1], 3) for k, v in by.items()}, flush=True)
    json.dump(res, open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
