"""MID-SEMANTIC-001 / MID-BIND-001: factored events (type, direction, source) against indivisible
frames, on the same leave-families-out partitions as session 001 §2.7 (mid/families.py).
    python3 mid/factored.py OUT.json [--partitions 16] [--sizes 100,1000]
"""
import argparse, json, os, sys, time
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from learn import Arm, Base, CheckedArm, FacArm, factorise, gold_entities, gold_frames  # noqa: E402
from run001 import evaluate  # noqa: E402
from families import gen, partition, pools  # noqa: E402


def factor_acc(arm, problems):
    """Per-factor accuracy on held-out sentences, scored only where the gold factor exists and the
    learner's entity detection matches gold (so the abstraction is the same)."""
    c = Counter()
    for p in problems:
        r = arm.solve(p)
        ge = gold_entities([p]); gold = gold_frames(p, lambda t: t in ge)
        for g, e, fr in zip(gold, r["ents"], r["frames"]):
            if sorted(g[1]) != e:
                continue
            gf = factorise(g[3])
            pf = factorise(fr)
            c["type_n"] += 1; c["type_ok"] += gf["type"] == pf["type"]
            if "dir" in gf:
                c["dir_n"] += 1; c["dir_ok"] += pf.get("dir") == gf["dir"] and pf["type"] in ("change", "compare")
                c["dir_given_type_n"] += pf["type"] == gf["type"]
                c["dir_given_type_ok"] += pf["type"] == gf["type"] and pf.get("dir") == gf["dir"]
            if "src" in gf:
                c["src_n"] += 1; c["src_given_type_n"] += pf["type"] == gf["type"]
                c["src_given_type_ok"] += pf["type"] == gf["type"] and pf.get("src") == gf["src"]
    out = {}
    for k in ("type", "dir", "dir_given_type", "src_given_type"):
        if c[k + "_n"]:
            out[k] = c[k + "_ok"] / c[k + "_n"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--partitions", type=int, default=16)
    ap.add_argument("--sizes", default="100,1000")
    ap.add_argument("--arms", default="emb,fac-emb,lr,fac-lr")
    ap.add_argument("--test-n", type=int, default=400)
    ap.add_argument("--base", default="", help="another checkpoint dir (base-quality probe)")
    ap.add_argument("--trainfam", action="store_true", help="score stories in the TRAINED families instead")
    a = ap.parse_args()
    base = Base(a.base, expect=json.load(open(os.path.join(a.base, "manifest.json")))["checkpoint_id"]) if a.base else Base()
    res = dict(base=base.id, argv=sys.argv, rows=[])
    t0 = time.time()
    for part in range(a.partitions):
        tr, te = partition(part)
        pool = gen(tr, 1000, f"fam-train:{part}")
        test = gen(tr if a.trainfam else te, a.test_n, f"fam-iid:{part}" if a.trainfam else f"fam-test:{part}",
                   frozenset("\n".join(p["lines"]) for p in pool))
        for n in [int(x) for x in a.sizes.split(",")]:
            for kind in a.arms.split(","):
                cls = FacArm if kind.startswith("fac") else CheckedArm if kind.endswith("+chk") else Arm
                arm = cls(kind, base).fit(pool[:n])
                m = evaluate(arm, test)
                m.update(factor_acc(arm, test))
                m.update(arm=kind, n=n, partition=part, split="trainfam" if a.trainfam else "heldfam")
                res["rows"].append(m)
        print(f"partition {part} {time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(a.out, "w"), indent=0)


if __name__ == "__main__":
    main()
