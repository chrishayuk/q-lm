"""Session 003 harness: possible-worlds decoding on leave-families-out partitions.

    python3 mid/run003.py OUT.json [--partitions 8] [--n 1000] [--test-n 400] [--clf emb]

Per partition: the session-001/002 family split for the old kinds, plus a split of the new "now"
and "at first" families (worlds.world_partition). The classifier is trained on 1,000 stories in the
training families with the scenario mix worlds.SCEN. lambda (assumption penalty) is chosen on a
dev set in the TRAINING families, never on the test sets.
"""
import argparse, json, os, random, sys, time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from families import gen, partition  # noqa: E402
from learn import Arm, Base, gold_entities, gold_frames  # noqa: E402
import worlds as W  # noqa: E402

LAMS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
KS = [1, 2, 4, 8, 16]


def gold_seq(p):
    ge = gold_entities([p])
    return [g[3] for g in gold_frames(p, lambda t: t in ge)]


def run_arm(arm, probs, cfg, Rs):
    rows = []
    for p, (R, qv) in zip(probs, Rs):
        g = gold_seq(p)
        t0 = time.process_time()
        r = W.decode(R, qv, gold=g, **cfg)
        ge = gold_entities([p])
        gf = gold_frames(p, lambda t: t in ge)
        gm, pm = [(x[1], x[2]) for x in gf], [(e, q) for e, q, _ in R]
        # equivalence: identical per-sentence states on the story's numbers (eq1) and also on three
        # counterfactual sets of numbers (eqv). Contradiction stories get no equivalence credit.
        rng = random.Random("cf:" + "\n".join(p["units"]))
        qsets = [qv] + [{k: v + rng.randint(1, 7) for k, v in qv.items()} for _ in range(3)]
        same = [r["frames"] is not None and W.states(g, gm, q) == W.states(r["frames"], pm, q) for q in qsets]
        eq1 = same[0] and p["answer"] != "contradiction"
        eqv = all(same) and p["answer"] != "contradiction"
        rows.append(dict(scen=p.get("scen", "old"), gold=p["answer"], ans=r["answer"],
                         ok=r["answer"] == p["answer"], trace=r["frames"] == g,
                         gib=r["gold_in_beam"], eqv=eqv, eq1=eq1, grank=r["gold_rank"], exp=r["expansions"], assume=r["assume"],
                         cpu=time.process_time() - t0))
    return rows


def summ(rows):
    n = len(rows)
    out = dict(n=n, acc=sum(r["ok"] for r in rows) / n, trace=sum(r["trace"] for r in rows) / n,
               rawt=sum(r["ok"] and not r["trace"] for r in rows) / n,
               eqtrace=sum(r["eqv"] for r in rows) / n, eq1trace=sum(r["eq1"] for r in rows) / n, raw_eq=sum(r["ok"] and not r["eqv"] for r in rows) / n,
               gold_alive_not_chosen=sum(r["gib"] and not r["trace"] for r in rows) / n,
               gold_in_beam=sum(r["gib"] for r in rows) / n,
               expansions=sum(r["exp"] for r in rows) / n, cpu_ms=1000 * sum(r["cpu"] for r in rows) / n)
    by = defaultdict(list)
    for r in rows:
        by[r["scen"]].append(r)
    out["by_scen"] = {k: dict(n=len(v), acc=sum(r["ok"] for r in v) / len(v), trace=sum(r["trace"] for r in v) / len(v),
                              eqtrace=sum(r["eqv"] for r in v) / len(v))
                      for k, v in by.items()}
    for lab in ("unknown", "contradiction"):
        pred = [r for r in rows if r["ans"] == lab]; gold = [r for r in rows if r["gold"] == lab]
        out[lab] = dict(pred=len(pred), gold=len(gold),
                        precision=sum(r["ok"] for r in pred) / len(pred) if pred else None,
                        recall=sum(r["ok"] for r in gold) / len(gold) if gold else None)
    return out


def topk(probs, Rs):
    """Per-sentence rank of the gold frame among the classifier's candidates; also restricted to
    sentences whose detected entities equal the gold ones (else slot names can differ)."""
    c = Counter(); n = Counter()
    for p, (R, _) in zip(probs, Rs):
        ge = gold_entities([p])
        gold = gold_frames(p, lambda t: t in ge)
        for (emap, qmap, cands), g in zip(R, gold):
            names = [f for f, _ in cands]
            rk = names.index(g[3]) + 1 if g[3] in names else 10 ** 6
            ent_ok = sorted(emap) == sorted(g[1])
            for sub in ("all", "ent_ok") if ent_ok else ("all",):
                n[sub] += 1
                for k in KS:
                    c[(sub, k)] += rk <= k
    return {sub: {k: c[(sub, k)] / n[sub] for k in KS} for sub in n} | {"ent_ok_share": n["ent_ok"] / n["all"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--partitions", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--test-n", type=int, default=400)
    ap.add_argument("--clfs", default="emb,slots")
    a = ap.parse_args()
    base = Base()
    res = dict(base=base.id, argv=sys.argv, rows=[])
    t0 = time.time()
    for part in range(a.start, a.start + a.partitions):
        tr, te = partition(part)
        wtr, wte = W.world_partition(part, tr, te)
        pool = W.gen_worlds(wtr, a.n, f"w-train:{part}")
        excl = frozenset("\n".join(p["lines"]) for p in pool)
        dev = W.gen_worlds(wtr, 200, f"w-dev:{part}", excl)
        tests = dict(
            new_heldfam=W.gen_worlds(wte, a.test_n, f"w-test:{part}", excl),
            new_trainfam=W.gen_worlds(wtr, a.test_n, f"w-iid:{part}", excl | frozenset("\n".join(p["lines"]) for p in dev)),
        )
        old_pool = gen(tr, 1000, f"fam-train:{part}")
        tests["old_heldfam"] = gen(te, a.test_n, f"fam-test:{part}", frozenset("\n".join(p["lines"]) for p in old_pool))
        old_arm = Arm("emb", base).fit(old_pool)
        for clf in a.clfs.split(","):
            arm = Arm(clf, base).fit(pool)
            Rdev = [W.ranked(arm, p) for p in dev]
            # lambda on dev (training families only): full-trace accuracy of beam-det
            lam_scores = {lam: summ(run_arm(arm, dev, dict(mode="beam", K=8, lam=lam), Rdev))["eqtrace"]
                          for lam in LAMS}
            lam = max(LAMS, key=lambda l: (lam_scores[l], -l))
            arms = {"hard": dict(mode="hard"), "greedy-sym": dict(mode="greedy"),
                    "beam-sym": dict(mode="beam", K=8), "beam-det": dict(mode="beam", K=8, det=True),
                    "beam-pen": dict(mode="beam", K=8, lam=lam)}
            for split, probs in tests.items():
                Rs = [W.ranked(arm, p) for p in probs]
                row = dict(partition=part, clf=clf, split=split, lam=lam, lam_dev=lam_scores, topk=topk(probs, Rs))
                for name, cfg in arms.items():
                    row[name] = summ(run_arm(arm, probs, cfg, Rs))
                for K in KS:  # candidate recall of the search: gold sequence alive in the final beam
                    s = summ(run_arm(arm, probs, dict(mode="beam", K=K, lam=lam), Rs))
                    row[f"pen@{K}"] = {k: s[k] for k in ("acc", "trace", "eqtrace", "gold_in_beam", "gold_alive_not_chosen", "expansions", "cpu_ms")}
                for l in LAMS:  # DIAGNOSTIC sensitivity on the test split; never used for selection
                    s = summ(run_arm(arm, probs, dict(mode="beam", K=8, lam=l), Rs))
                    row[f"diag_lam{l}"] = {k: s[k] for k in ("acc", "trace", "eqtrace")}
                if clf == "emb":  # session-002 system: classifier trained on the old pool, hard check
                    Ro = [W.ranked(old_arm, p) for p in probs]
                    row["hard-old"] = summ(run_arm(old_arm, probs, dict(mode="hard"), Ro))
                res["rows"].append(row)
        print(f"partition {part} {time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(a.out, "w"), indent=0)


if __name__ == "__main__":
    main()
