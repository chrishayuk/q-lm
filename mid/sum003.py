"""Summarise mid/run003.py output.   python3 mid/sum003.py runs/mid/s003/main.json"""
import json, random, sys
from collections import defaultdict

ARMS = ["hard-old", "hard", "greedy-sym", "beam-sym", "beam-det", "beam-pen"]


def boot(D, B=4000):
    rng = random.Random(0); n = len(D)
    bs = sorted(sum(rng.choice(D) for _ in D) / n for _ in range(B))
    return sum(D) / n, bs[int(.025 * B)], bs[int(.975 * B)], sum(d > 0 for d in D), sum(d < 0 for d in D)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    R = json.load(open(sys.argv[1]))["rows"]
    groups = defaultdict(list)
    for r in R:
        groups[(r["clf"], r["split"])].append(r)
    for (clf, split), rows in sorted(groups.items()):
        P = len(rows)
        print(f"\n=== clf={clf} split={split} partitions={P} lam chosen={[r['lam'] for r in rows]}")
        print(f"{'arm':12s} {'acc':>6s} {'trace':>6s} {'eq1':>6s} {'eqcf':>6s} {'raweq':>6s} {'alive':>6s} {'unkP':>6s} {'unkR':>6s} {'conR':>6s} {'exp':>7s} {'ms':>6s}")
        for a in ARMS:
            if a not in rows[0]:
                continue
            g = lambda k: mean([r[a][k] for r in rows])
            print(f"{a:12s} {g('acc'):6.3f} {g('trace'):6.3f} {g('eq1trace'):6.3f} {g('eqtrace'):6.3f} {g('raw_eq'):6.3f} {g('gold_alive_not_chosen'):6.3f} "
                  f"{mean([r[a]['unknown']['precision'] for r in rows]):6.3f} {mean([r[a]['unknown']['recall'] for r in rows]):6.3f} "
                  f"{mean([r[a]['contradiction']['recall'] for r in rows]):6.3f} {g('expansions'):7.1f} {g('cpu_ms'):6.2f}")
        scen = sorted(rows[0]["hard"]["by_scen"])
        print("by scenario (state-equivalent trace / acc):")
        for a in ARMS:
            if a not in rows[0]:
                continue
            cells = []
            for s in scen:
                t = mean([r[a]["by_scen"].get(s, {}).get("eqtrace") for r in rows])
                c = mean([r[a]["by_scen"].get(s, {}).get("acc") for r in rows])
                cells.append(f"{s} {t:.2f}/{c:.2f}")
            print(f"  {a:12s} " + "  ".join(cells))
        for a, b, k in [("beam-pen", "hard", "eqtrace"), ("beam-pen", "hard", "acc"), ("greedy-sym", "hard", "eqtrace"),
                        ("beam-sym", "greedy-sym", "eqtrace"), ("beam-det", "beam-sym", "eqtrace"), ("beam-pen", "beam-sym", "eqtrace"),
                        ("hard", "hard-old", "eqtrace"), ("beam-pen", "hard-old", "eqtrace")]:
            if a in rows[0] and b in rows[0]:
                m, lo, hi, w, l = boot([r[a][k] - r[b][k] for r in rows])
                print(f"  {a} - {b} [{k}]: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  up {w}/{P}, down {l}/{P}")
        tk = rows[0]["topk"]
        print("per-sentence gold-frame recall in classifier top-k:")
        for sub in ("all", "ent_ok"):
            print(f"  {sub:7s} " + "  ".join(f"@{k} {mean([r['topk'].get(sub, {}).get(str(k)) for r in rows]):.3f}" for k in (1, 2, 4, 8, 16)))
        print(f"  share of sentences with correct entity detection {mean([r['topk']['ent_ok_share'] for r in rows]):.3f}")
        print("beam-pen by width K: eq-trace / gold sequence alive in final beam / expansions / ms")
        print("  " + "  ".join(f"K={k} {mean([r[f'pen@{k}']['eqtrace'] for r in rows]):.3f}/{mean([r[f'pen@{k}']['gold_in_beam'] for r in rows]):.3f}/"
                              f"{mean([r[f'pen@{k}']['expansions'] for r in rows]):.0f}/{mean([r[f'pen@{k}']['cpu_ms'] for r in rows]):.1f}"
                              for k in (1, 2, 4, 8, 16)))
        print("DIAGNOSTIC lambda sensitivity on this split (not used for selection), trace:")
        print("  " + "  ".join(f"{l}: {mean([r[f'diag_lam{l}']['eqtrace'] for r in rows]):.3f}" for l in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)))


if __name__ == "__main__":
    main()
