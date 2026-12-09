"""ORACLE-GEN analysis. Per story and arm, one continuation is selected by each rule; every selection is evaluated by
the HELD-OUT judge (GPT-2 medium, j_eval: nats/token, lower is better) beside its repeated-trigram rate (rep3).
Rules: random (expectation over the K), native (the arm's own log-prob per token), doc (cond - uncond log-prob per
token: support from the document), oracle (GPT-2 small, j_sel), and ceiling (j_eval itself: circular, labelled).
Paired story-level bootstrap 95% intervals. The degenerate check repeats the key comparisons on candidates with
rep3 <= 0.10 only, since LM judges reward repetition.
    python3 analyze.py judged.jsonl"""
import json, sys
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
stories = sorted({r["story"] for r in rows})
by = {(r["story"], r["arm"]): [] for r in rows}
for r in rows:
    by[(r["story"], r["arm"])].append(r)
rng = np.random.default_rng(0)


def ci(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return "n/a"
    bs = [rng.choice(x, len(x)).mean() for _ in range(4000)]
    return f"{x.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] (n={len(x)})"


RULES = {
    "native": lambda c: max(c, key=lambda r: r["lp"] / r["ntok"]),
    "doc": lambda c: max(c, key=lambda r: (r["lp"] - r["lp_uncond"]) / r["ntok"]),
    "oracle": lambda c: min(c, key=lambda r: r["j_sel"]),
    "ceiling": lambda c: min(c, key=lambda r: r["j_eval"]),
}


def select(arm, keep=lambda r: True):
    out = {}
    for s in stories:
        c = [r for r in by.get((s, arm), []) if r["j_eval"] is not None and keep(r)]
        if not c:
            continue
        out[(s, "random")] = {k: float(np.mean([r[k] for r in c])) for k in ("j_eval", "rep3", "len")}
        for name, f in RULES.items():
            out[(s, name)] = f(c)
    return out


def table(keep, title):
    print(f"\n== {title}")
    sel = {arm: select(arm, keep) for arm in ("qlm", "tf")}
    true = {s: by[(s, "true")][0] for s in stories}
    print(f"{'arm/rule':16s} {'j_eval':>7s} {'rep3':>6s} {'len':>5s} {'names_kept':>10s} stories")
    print(f"{'true':16s} {np.mean([true[s]['j_eval'] for s in stories]):7.3f} "
          f"{np.mean([true[s]['rep3'] for s in stories]):6.3f} {np.mean([true[s]['len'] for s in stories]):5.1f}")
    for arm in ("qlm", "tf"):
        for rule in ("random", "native", "doc", "oracle", "ceiling"):
            v = [sel[arm][(s, rule)] for s in stories if (s, rule) in sel[arm]]
            nk = [x.get("names_kept") for x in v if x.get("names_kept") is not None]
            print(f"{arm + '/' + rule:16s} {np.mean([x['j_eval'] for x in v]):7.3f} {np.mean([x['rep3'] for x in v]):6.3f} "
                  f"{np.mean([x['len'] for x in v]):5.1f} {(np.mean(nk) if nk else float('nan')):10.2f} {len(v)}")

    def d(a, ra, b, rb):
        return [sel[a][(s, ra)]["j_eval"] - sel[b][(s, rb)]["j_eval"] for s in stories
                if (s, ra) in sel[a] and (s, rb) in sel[b]]

    print("paired differences in j_eval (negative = first is better):")
    for lab, args in [("qlm oracle - qlm native  (selection headroom)", ("qlm", "oracle", "qlm", "native")),
                      ("qlm oracle - qlm random", ("qlm", "oracle", "qlm", "random")),
                      ("qlm native - qlm random  (does QLM's own ranking help?)", ("qlm", "native", "qlm", "random")),
                      ("qlm doc - qlm random     (does document support help?)", ("qlm", "doc", "qlm", "random")),
                      ("qlm oracle - tf random   (QLM best-of-K vs one TF sample)", ("qlm", "oracle", "tf", "random")),
                      ("qlm oracle - tf native", ("qlm", "oracle", "tf", "native")),
                      ("qlm random - tf random", ("qlm", "random", "tf", "random")),
                      ("tf oracle - tf native", ("tf", "oracle", "tf", "native"))]:
        print(f"  {lab:58s} {ci(d(*args))}")
    for arm in ("qlm", "tf"):
        rho_n, rho_d = [], []
        for s in stories:
            c = [r for r in by.get((s, arm), []) if r["j_eval"] is not None and keep(r)]
            if len(c) < 3:
                continue
            q = -np.array([r["j_eval"] for r in c])
            for score, acc in ((lambda r: r["lp"] / r["ntok"], rho_n), (lambda r: (r["lp"] - r["lp_uncond"]) / r["ntok"], rho_d)):
                a = np.array([score(r) for r in c])
                ra, rq = np.argsort(np.argsort(a)), np.argsort(np.argsort(q))
                if ra.std() > 0 and rq.std() > 0:
                    acc.append(float(np.corrcoef(ra, rq)[0, 1]))
        print(f"  {arm}: within-story Spearman(own score, judge quality): native {ci(rho_n)}; doc {ci(rho_d)}")
    tf_med = {s: np.median([r["j_eval"] for r in by.get((s, "tf"), [])]) for s in stories}
    beat = [sel["qlm"][(s, "oracle")]["j_eval"] < tf_med[s] for s in stories if (s, "oracle") in sel["qlm"]]
    print(f"  stories where QLM's oracle pick beats the TF median candidate: {np.mean(beat):.2f} ({sum(beat)}/{len(beat)})")


table(lambda r: True, "all candidates")
table(lambda r: r["rep3"] <= 0.10, "non-degenerate candidates only (rep3 <= 0.10)")
