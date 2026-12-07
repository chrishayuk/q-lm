"""GSM8K decomposition of a frozen candidate's outputs, corrected (consolidation checkpoint, 2026-12-07 evening).

Corrections against the earlier diagnostic (scratchpad gsmdiag.py):
1. Quantities are the operation read's own records (v6/numop.parse of the question frame as the read sees it: digits
   and numeral words), and a value mentioned more than once is ONE quantity. Reachability is reported both ways:
   distinct quantities (corrected) and every mention as a separate operand (the earlier count, which lets a repeated
   mention combine with itself, e.g. 5 + 5 from "5 ... 5").
2. One record per item (lm-eval writes one per answer filter: the earlier counts were doubled; rates unchanged).
   Correctness is the metric's own decision (flexible extract); "first number" figures use the first number.
3. "Grounded" is split by depth: a copied quantity (depth 0) is not a computation.
4. Each correct answer is classified by HOW the read reached it: the most probable derivation giving the generated
   value under the frozen selector, compared with the gold solution's annotated steps (<<a*b=c>>):
   copy (gold is a stated quantity); computed-as-gold (same operations over the same operand values); computed-other
   (a different derivation that happens to give the gold value: accidentally correct); not-from-read (the value has
   no derivation in the read's beam).
Aggregates only. Frozen outputs only; nothing here selects or fits anything.
    python3 tools/gsm_decompose.py SAMPLES.jsonl SELECTOR.npz [OUT.json]"""
import itertools
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "v6"))
import numop  # noqa: E402

NUM = re.compile(r"-?[\d,]*\.?\d+")
STEP = re.compile(r"<<([^=<>]+)=([^<>]+)>>")


def frame_text(question):
    import qlm
    ws = [w for w in qlm.tokenize(question.lower()) if w]
    return " ".join(ws)


def reach(vals, target, maxd=2):
    """Smallest depth at which target is reachable from vals with + - * / (each value used once), or None."""
    if any(abs(v - target) < 1e-6 for v in vals):
        return 0
    level = [tuple(vals)]
    for d in range(1, maxd + 1):
        nxt = set()
        for st in level:
            for i, j in itertools.combinations(range(len(st)), 2):
                rest = [st[k] for k in range(len(st)) if k not in (i, j)]
                a, b = st[i], st[j]
                for r in (a + b, a - b, b - a, a * b, a / b if b else None, b / a if a else None):
                    if r is None:
                        continue
                    if abs(r - target) < 1e-6:
                        return d
                    if d < maxd and abs(r) < 1e7:
                        nxt.add(tuple(sorted(rest + [round(r, 6)])))
        level = list(nxt)[:200000]
    return None


def derivations(doc, theta, W, beam=20, depth=2):
    """The read's derivations with structure, in numop.Doc.dist's order and scores: [(value, struct, prob)]."""
    R = doc.recs
    c0, d1 = doc.candidates()
    items = [(r["v"], ("rec", r["v"])) for r in R]
    k = 0
    struct1 = []
    for i, j in itertools.permutations(range(len(R)), 2):
        for op in numop.OPS:
            v = numop.apply(op, R[i]["v"], R[j]["v"])
            if v is None:
                continue
            struct1.append((op, ("rec", R[i]["v"]), ("rec", R[j]["v"])))
    assert len(struct1) == len(d1)
    items += [(d[0], s) for d, s in zip(d1, struct1)]
    prev, prevs = d1, struct1
    cands = list(c0) + [(v, f, dk) for v, f, dk, _, _ in d1]
    for level in range(2, depth + 1):
        sc = np.array([doc.score(theta, W, f, dk) for _, f, dk, _, _ in prev]) if prev else np.array([])
        nxt, nxs = [], []
        for ix in np.argsort(-sc, kind="stable")[:beam]:
            v1, _, _, used, _ = prev[ix]
            for kk, c in enumerate(R):
                if kk in used:
                    continue
                for op in numop.OPS:
                    for first in (True, False):
                        v = numop.apply(op, v1, c["v"]) if first else numop.apply(op, c["v"], v1)
                        if v is None or not math.isfinite(v) or abs(v) > 1e9:
                            continue
                        nxs.append((op, prevs[ix], ("rec", c["v"])) if first else (op, ("rec", c["v"]), prevs[ix]))
        ext = doc.extend(prev, theta, W, beam, level)
        assert len(ext) == len(nxs), (len(ext), len(nxs))
        items += [(e[0], s) for e, s in zip(ext, nxs)]
        cands += [(v, f, dk) for v, f, dk, _, _ in ext]
        prev, prevs = ext, nxs
    s = np.array([doc.score(theta, W, f, dk) for _, f, dk in cands])
    p = np.exp(s - s.max()); p /= p.sum()
    return [(v, st, float(q)) for (v, st), q in zip(items, p)]


def steps_of(struct):
    """Multiset of (op, sorted operand values, result) steps of a derivation (commutative ops sorted)."""
    if struct[0] == "rec":
        return []
    op, a, b = struct
    va, vb = value_of(a), value_of(b)
    k = tuple(sorted((round(va, 6), round(vb, 6)))) if op in "+*" else (round(va, 6), round(vb, 6))
    return steps_of(a) + steps_of(b) + [(op, k)]


def value_of(st):
    if st[0] == "rec":
        return st[1]
    return numop.apply(st[0], value_of(st[1]), value_of(st[2]))


def gold_steps(answer):
    out = []
    for expr, _ in STEP.findall(answer):
        m = re.fullmatch(r"\s*\$?(-?[\d.,]+)\s*([-+*/x])\s*\$?(-?[\d.,]+)\s*", expr)
        if not m:
            return None  # a step that is not one binary operation over two numbers
        a, op, b = float(m.group(1).replace(",", "")), m.group(2).replace("x", "*"), float(m.group(3).replace(",", ""))
        out.append((op, tuple(sorted((round(a, 6), round(b, 6)))) if op in "+*" else (round(a, 6), round(b, 6))))
    return out


def main(samples, selector, out=None):
    theta, W = numop.load_model(selector)
    rows = [json.loads(x) for x in open(samples)]
    # lm-eval writes one record per answer filter (strict-match, flexible-extract) with the same generation: counting
    # every record counts every item twice. One record per item: the flexible-extract one (the reported metric).
    rows = [r for r in rows if r.get("filter", "flexible-extract") == "flexible-extract"]
    assert len(rows) == len({r["doc_id"] for r in rows})
    c = {k: 0 for k in ("n", "reach2_distinct", "reach2_mentions", "gold_is_quantity", "number_generated",
                        "first_copy", "first_d1", "first_d2", "first_ungrounded", "correct",
                        "correct_copy", "correct_as_gold", "correct_other_route", "correct_not_from_read",
                        "correct_gold_steps_unparsed", "correct_first_number")}
    for r in rows:
        doc = r["doc"]
        gold = float(doc["answer"].split("####")[-1].replace(",", "").strip())
        gen = r["resps"][0][0] if isinstance(r["resps"][0], list) else r["resps"][0]
        d = numop.Doc(frame_text(doc["question"]))
        mentions = [x["v"] for x in d.recs]
        distinct = sorted(set(round(v, 6) for v in mentions))
        c["n"] += 1
        c["reach2_distinct"] += reach(distinct, gold) is not None
        c["reach2_mentions"] += reach(mentions, gold) is not None
        c["gold_is_quantity"] += reach(distinct, gold, 0) == 0
        g = [float(x.replace(",", "")) for x in NUM.findall(gen) if x.replace(",", "").replace(".", "").lstrip("-")]
        if not g:
            continue
        c["number_generated"] += 1
        dd = reach(distinct, g[0])
        c["first_copy" if dd == 0 else "first_d1" if dd == 1 else "first_d2" if dd == 2 else "first_ungrounded"] += 1
        if not r.get("exact_match"):  # the metric's own decision (flexible extract: the last number)
            continue
        c["correct"] += 1
        c["correct_first_number"] += abs(g[0] - gold) < 1e-6
        if reach(distinct, gold, 0) == 0:
            c["correct_copy"] += 1
            continue
        ders = [x for x in derivations(d, theta, W) if abs(x[0] - gold) < 1e-6]
        if not ders:
            c["correct_not_from_read"] += 1
            continue
        best = max(ders, key=lambda x: x[2])
        gs = gold_steps(doc["answer"])
        if gs is None:
            c["correct_gold_steps_unparsed"] += 1
        elif sorted(steps_of(best[1])) == sorted(gs):
            c["correct_as_gold"] += 1
        else:
            c["correct_other_route"] += 1
    n = c["n"]
    res = {"counts": c, "rates": {k: round(v / n, 4) for k, v in c.items() if k != "n"}}
    print(json.dumps(res, indent=1))
    if out:
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
