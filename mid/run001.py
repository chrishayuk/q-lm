"""QLM-MID-MATH-001 to 004: learning curves, generalisation splits, failure classes.

    python3 mid/run001.py data/mid/math001 OUT.json [--seeds 5] [--sizes 10,25,...] [--arms ...]
                                                     [--train train|train1] [--filter addsub]

Training stories are drawn (per seed) from train[:4000]; train[4000:] is dev, the only split used for
any choice. Held-out splits were sealed (docs/mid/tables/math001-data-manifest.json) before fitting.

Per problem:
  correct      exact answer (Fraction string equality)
  trace        every sentence's predicted frame equals its gold frame (with gold entity detection,
               this implies every intermediate state is exact)
  failure      first failing stage: entity (detected entities differ from gold), op (a sentence's
               multiset of operations is wrong), binding (operations right, operands or
               destinations wrong), exec (frames right but execution failed: should never happen)
Per sentence: frame accuracy, op accuracy, binding accuracy given correct ops.
"""
import argparse, hashlib, json, os, random, sys, time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from learn import Arm, Base, gold_entities, gold_frames, load  # noqa: E402

SPLITS = ["dev", "iid", "templates", "lexical", "depth", "distract", "rational",
          "numbers", "num1e3", "num1e6", "num1e12", "num1e30"]


def ops_of(fr):
    return sorted(op for _, op, _ in json.loads(fr))


def evaluate(arm, problems):
    n = len(problems)
    c = Counter()
    fails = Counter()
    for p in problems:
        r = arm.solve(p)
        ok = r["answer"] == p["answer"]
        c["correct"] += ok
        if arm.kind == "tok":
            continue
        gents = gold_entities([p])
        gold = gold_frames(p, lambda t: t in gents)
        ent_ok = all(sorted(g[1]) == e for g, e in zip(gold, r["ents"]))
        fr_ok = [g[3] == f for g, f in zip(gold, r["frames"])]
        op_ok = [ops_of(g[3]) == ops_of(f) for g, f in zip(gold, r["frames"])]
        c["units"] += len(gold); c["unit_frame"] += sum(fr_ok); c["unit_op"] += sum(op_ok)
        c["unit_op_ok_bind_ok"] += sum(a and b for a, b in zip(op_ok, fr_ok))
        trace = ent_ok and all(fr_ok)
        c["trace"] += trace
        if not ok or not trace:
            stage = ("entity" if not ent_ok else "op" if not all(op_ok) else
                     "binding" if not all(fr_ok) else "exec")
            fails[stage] += 1
        c["right_answer_wrong_trace"] += ok and not trace
    out = dict(n=n, acc=c["correct"] / n)
    if arm.kind != "tok":
        out.update(trace=c["trace"] / n, unit_frame=c["unit_frame"] / c["units"],
                   unit_op=c["unit_op"] / c["units"],
                   bind_given_op=c["unit_op_ok_bind_ok"] / max(1, c["unit_op"]),
                   right_answer_wrong_trace=c["right_answer_wrong_trace"] / n,
                   failures={k: v / n for k, v in fails.items()})
    return out


def addsub_only(p):
    return all(op in ("copy", "add", "sub") for _, op, _ in p["program"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--sizes", default="10,25,50,100,250,500,1000")
    ap.add_argument("--arms", default="oracle,nb,nb+base,lr,lr+base,tok")
    ap.add_argument("--train", default="train")
    ap.add_argument("--filter", default="")
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--eval-n", type=int, default=1000)
    ap.add_argument("--base", default="", help="another checkpoint dir, for the base-quality probe")
    a = ap.parse_args()
    if a.base:
        bid = json.load(open(os.path.join(a.base, "manifest.json")))["checkpoint_id"]
        base = Base(a.base, expect=bid)
    else:
        base = Base()
    pool_all = load(os.path.join(a.data, a.train + ".jsonl"))
    pool, dev = pool_all[:4000], pool_all[4000:]
    tests = {"dev": dev}
    for s in a.splits.split(","):
        if s != "dev":
            tests[s] = load(os.path.join(a.data, s + ".jsonl"))
    if a.filter == "addsub":
        # composition test: train on one-event add-only or sub-only stories; test on add/sub chains
        pool = [p for p in pool if addsub_only(p)]
        dev = [p for p in dev if addsub_only(p)]
        tests = {k: [p for p in v if addsub_only(p)] for k, v in tests.items()}
        tests["dev"] = dev
    tests = {k: v[: a.eval_n] for k, v in tests.items() if v}
    res = dict(base=base.id, data_manifest=hashlib.sha256(open(os.path.join(a.data, "manifest.json"), "rb").read()).hexdigest(),
               base_path=a.base or "ckpt/day-100k-BC-pen", train=a.train, filter=a.filter, pool=len(pool), split_sizes={k: len(v) for k, v in tests.items()},
               argv=sys.argv, rows=[])
    t0 = time.time()
    for n in [int(x) for x in a.sizes.split(",")]:
        for seed in range(a.seeds):
            sub = random.Random(f"{seed}:{n}").sample(pool, min(n, len(pool)))
            for kind in a.arms.split(","):
                arm = Arm(kind, base).fit(sub)
                for s, te in tests.items():
                    t1 = time.process_time()
                    m = evaluate(arm, te)
                    m.update(arm=kind, n=n, seed=seed, split=s, fit_cpu=arm.fit_cpu,
                             eval_cpu_per_problem=(time.process_time() - t1) / len(te),
                             train_frames=len(getattr(arm, "train_frames", ())))
                    res["rows"].append(m)
            print(f"n={n} seed={seed} {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(a.out, "w"), indent=0)


if __name__ == "__main__":
    main()
