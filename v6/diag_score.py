"""Score diagnostic items (v6/diag_items.py) with QLM backends through their story sessions (dv3c: the engine
candidate path; cr1-em: lamdev's backend), or with the matched transformer (--tf DIR, evaluation only; run with the
q-lm .venv-gpt2 python). Per item and candidate: the log-probability of the candidate's words given the context
sentences and the current sentence's prefix (identity), or of the whole sentence without context (syntax; END not
scored, so QLM and the transformer score the same words). "complete" items score only the final "." given the rest.
    python3 v6/diag_score.py ITEMS.jsonl OUT.jsonl NAME=SPEC ...        (QLM)
    PY_TF v6/diag_score.py ITEMS.jsonl OUT.jsonl --tf NAME=CKPT_DIR    (transformer)
Then: python3 v6/diag_score.py --report OUT.jsonl"""
import json, os, sys
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)


def qlm_scorer(spec):
    os.chdir(ROOT)
    if "engine" in os.path.basename(spec):
        import engine_candidate as EC
        B = EC.CandidateBackend(spec)
    else:
        import lamdev as LD
        B = LD.load(spec)

    def score(ctx, prefix, cand, tail=None):
        toks = []
        if ctx:
            toks = list(B.encode(" ".join(ctx))) + [B.END]
        pre = list(B.encode(prefix)) if prefix else []
        full = list(B.encode((prefix + " " + cand).strip()))
        n_c = len(full) - len(pre) if tail is None else tail
        s = B.session(len(toks) + len(full) + 4)
        for t in toks:
            s.push(t)
        lp = [s.push(t) for t in full]
        return float(sum(lp[-n_c:]))
    return score


def tf_scorer(d):
    sys.modules["torchvision"] = None
    import pre01_tfm as PT
    tf = PT.TF(d)

    def score(ctx, prefix, cand, tail=None):
        if tail is not None:  # the final word(s) given the rest of the sentence
            words = cand.split()
            return tf.lp(ctx, cand) - tf.lp(ctx, " ".join(words[:-tail]))
        return tf.lp(ctx, (prefix + " " + cand).strip()) - (tf.lp(ctx, prefix) if prefix else 0.0)
    return score


def run(items_path, out_path, arms, tf=False):
    items = [json.loads(l) for l in open(items_path)]
    with open(out_path, "a") as f:
        for arm in arms:
            name, spec = arm.split("=", 1)
            sc = tf_scorer(spec) if tf else qlm_scorer(spec)
            for i, it in enumerate(items):
                tail = 1 if it["family"] == "complete" else None
                lps = [sc(it["ctx"], it["prefix"], c, tail) for c in it["cands"]]
                f.write(json.dumps({"arm": name, "i": i, **{k: it[k] for k in ("exp", "family", "variant", "correct")},
                                    "pair": it.get("pair"), "query": it.get("query"), "orient": it.get("orient"),
                                    "cands": it["cands"], "lp": lps}) + "\n")
            print(f"{name}: {len(items)} items scored", flush=True)


def report(path):
    rows = [json.loads(l) for l in open(path)]
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        R = [r for r in rows if r["arm"] == arm]; out[arm] = {}
        for var in sorted({r["variant"] for r in R}, key=lambda v: (R[0]["exp"] != "identity", v)):
            V = [r for r in R if r["variant"] == var]
            m = np.array([r["lp"][r["correct"]] - r["lp"][1 - r["correct"]] for r in V])
            rec = {"n": len(V), "acc": float((m > 0).mean()), "margin": float(m.mean())}
            if V[0]["exp"] == "identity":
                pairs = defaultdict(list)
                for r, mm in zip(V, m):
                    pairs[r["pair"]].append((r, mm))
                pa, sens, first, last = [], [], [], []
                for p in pairs.values():
                    pa.append(all(mm > 0 for _, mm in p))
                    # sensitivity on the fixed orientation (orient[0] vs orient[1]): margin for the first entity's object
                    o = [(mm if r["query"] == "first" else -mm) for r, mm in p]
                    sens.append((o[0] - o[1]) / 2 if len(o) == 2 else np.nan)
                    for r, mm in p:
                        (first if r["query"] == "first" else last).append(mm > 0)
                rec.update(pair_acc=float(np.mean(pa)), sensitivity=float(np.nanmean(sens)),
                           acc_query_first=float(np.mean(first)), acc_query_last=float(np.mean(last)))
            out[arm][var] = rec
    for arm, d in out.items():
        print(f"== {arm}")
        for var, r in d.items():
            extra = (f" pair {r['pair_acc']:.2f} sens {r['sensitivity']:+.2f} (first {r['acc_query_first']:.2f}, last "
                     f"{r['acc_query_last']:.2f})") if "pair_acc" in r else ""
            print(f"  {var:10s} n {r['n']:3d} acc {r['acc']:.2f} margin {r['margin']:+.2f}{extra}")
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        res = report(sys.argv[2]); json.dump(res, open(sys.argv[2].replace(".jsonl", "-report.json"), "w"), indent=1)
    elif "--tf" in sys.argv:
        a = [x for x in sys.argv[3:] if x != "--tf"]; run(sys.argv[1], sys.argv[2], a, tf=True)
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3:])
