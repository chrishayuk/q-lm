"""Leave-families-out phrasing evaluation (session 001, 21:25Z).

Every phrasing ("family") of every event and question kind, pooled from T (train and held), T2 and
T3. For each of P random partitions, each kind's families are split in half: training stories use
only the train half, test stories only the other half. Arms are scored per partition, and arm
differences are paired by partition, so the spread reflects which phrasings happen to be held out.

All families were seen by the analyst before this design (caveat in the report).
    python3 mid/families.py OUT.json [--partitions 10] [--sizes 100,250] [--arms ...]
"""
import argparse, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mathstories as ms  # noqa: E402
from learn import Arm, Base  # noqa: E402
from run001 import evaluate  # noqa: E402


def pools():
    ev = {k: list(dict.fromkeys(ms.T[k][0] + ms.T[k][1] + ms.T2.get(k, []) + ms.T3.get(k, []))) for k in ms.T}
    qs = {k: list(dict.fromkeys(ms.Q[k][0] + ms.Q[k][1] + ms.Q2.get(k, []) + ms.Q3.get(k, []))) for k in ms.Q}
    return ev, qs


def partition(seed):
    ev, qs = pools()
    rng = random.Random(f"families:{seed}")
    tr, te = ({}, {}), ({}, {})
    for i, pool in enumerate((ev, qs)):
        for k, fams in pool.items():
            f = fams[:]; rng.shuffle(f)
            h = (len(f) + 1) // 2
            tr[i][k], te[i][k] = f[:h], f[h:]
    return tr, te


def gen(fams, n, tag, exclude=frozenset()):
    """Stories using only the given families (via the generator's template override)."""
    ev, qs = fams
    old = ms.Builder.tmpl

    def tmpl(self, table, kind):
        return self.rng.choice((ev if table is ms.T else qs)[kind])
    ms.Builder.tmpl = tmpl
    try:
        cfg = dict(ms.BASE)
        rng = random.Random(tag)
        out, seen = [], set(exclude)
        while len(out) < n:
            lines, units, evs, P = ms.make_problem(rng, cfg)
            text = "\n".join(lines)
            if text in seen:
                continue
            _, ans = ms.simulate(evs)
            if ans is None or ans < 0 or ans.denominator != 1:
                continue
            _, inter = ms.simulate_states(evs)
            if any(v.denominator != 1 for st in inter for v in st.values()):
                continue
            qsv = ms.quantities(lines)
            assert ms.run_program(P, [q["value"] for q in qsv]) == ans
            seen.add(text)
            out.append(dict(lines=lines, units=units, step_unit=list(P.unit), quantities=qsv,
                            program=[[d, op, [list(x) for x in args]] for d, op, args in P], answer=str(ans)))
        return out
    finally:
        ms.Builder.tmpl = old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--partitions", type=int, default=10)
    ap.add_argument("--sizes", default="100,250")
    ap.add_argument("--arms", default="nb,nb+base,lr,lr+base,emb,ctx,read")
    ap.add_argument("--test-n", type=int, default=400)
    ap.add_argument("--base", default="", help="another checkpoint dir (base-quality probe)")
    a = ap.parse_args()
    if a.base:
        base = Base(a.base, expect=json.load(open(os.path.join(a.base, "manifest.json")))["checkpoint_id"])
    else:
        base = Base()
    ev, qs = pools()
    res = dict(base=base.id, base_path=a.base or "ckpt/day-100k-BC-pen", families={**{k: len(v) for k, v in ev.items()}, **{"Q:" + k: len(v) for k, v in qs.items()}},
               argv=sys.argv, rows=[])
    t0 = time.time()
    for part in range(a.partitions):
        tr, te = partition(part)
        pool = gen(tr, 1000, f"fam-train:{part}")
        test = gen(te, a.test_n, f"fam-test:{part}", frozenset("\n".join(p["lines"]) for p in pool))
        iid = gen(tr, a.test_n, f"fam-iid:{part}", frozenset("\n".join(p["lines"]) for p in pool))
        for n in [int(x) for x in a.sizes.split(",")]:
            sub = pool[:n]
            for kind in a.arms.split(","):
                arm = Arm(kind, base).fit(sub)
                for name, t in (("heldfam", test), ("trainfam", iid)):
                    m = evaluate(arm, t); m.update(arm=kind, n=n, partition=part, split=name)
                    res["rows"].append(m)
        print(f"partition {part} {time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(a.out, "w"), indent=0)


if __name__ == "__main__":
    main()
