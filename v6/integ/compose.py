"""INTEG-002 arms C, D, E: the frozen pre-trained model reads the problem (numop quantity records = contextual state),
the frozen pre-trained selector (nr7-em's operation model, unchanged weights) scores capability applications over those
records, the bound acquired capabilities execute in the engine (bridge), results return to state as operands of further
calls (depth 2 = D, depth 3 = E). Arm C restricts the choice to applications whose capability sequence is the gold one
(oracle selection, learned grounding). Features and scores are numop's own (same feature functions, frozen theta, W);
only the executor differs, and every candidate carries its trace.
    python3 v6/integ/compose.py ARM N   (ARM: A D C E; A uses the supplied ALU)"""
import glob
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numop  # noqa: E402
from integ_bridge import Library, OPMAP  # noqa: E402

_h = numop._h
MODEL = os.path.join(os.path.dirname(os.path.dirname(HERE)), "runs/explore/arch045x-arch045-numC.npz")  # nr7-em's


class IDoc(numop.Doc):
    """numop.Doc whose candidates carry (capability, operand) traces and run through `execute`."""

    def __init__(self, text, execute):
        super().__init__(text)
        self.execute = execute

    def cands(self, theta, W, beam, depth):
        R = self.recs
        out = []
        for i, r in enumerate(R):
            f = [_h("d0"), _h("d0inq", r["s"] == self.qi), _h("d0ent", self.subj[r["s"]] == self.qent), _h("d0unit", r["unit"] == self.qu and self.qu != ""),
                 _h("d0word", r["word"])] + numop._ctx_feats("d0q", self.qwords) + numop.vfeats(r["v"], 0, len(R) - 1, len(self.sents) > 1)
            out.append((r["v"], f, [], (), f"R{i}={_fmt(r['v'])}"))
        d1 = []
        import itertools
        for i, k in itertools.permutations(range(len(R)), 2):
            a, b = R[i], R[k]
            for op in numop.OPS:
                v = self.execute(op, a["v"], b["v"])
                if v is None:
                    continue
                f = ([_h("d1"), _h("ord", op, i < k), _h("same", op, a["s"] == b["s"]),
                      _h("sament", op, self.subj[a["s"]] == self.subj[b["s"]])] + self.op_feats(op, "a", a["s"])
                     + self.op_feats(op, "b", b["s"]) + self.rec_feats(op, "a", a) + self.rec_feats(op, "b", b)
                     + numop.vfeats(v, 1, len(R) - 2, len(self.sents) > 1))
                dk = [(numop.BLOCK[op, "a"], a["s"]), (numop.BLOCK[op, "b"], b["s"]), (numop.BLOCK[op, "q"], "q")]
                tr = f"{OPMAP[op].split('.')[1]}({_fmt(a['v'])},{_fmt(b['v'])})={_fmt(v)}"
                d1.append((v, f, dk, {i, k}, max(a["s"], b["s"]), (op,), tr))
        out += [(v, f, dk, ops, tr) for v, f, dk, _, _, ops, tr in d1]
        prev = d1
        for level in range(2, depth + 1):
            if not prev:
                break
            sc = np.array([self.score(theta, W, f, dk) for _, f, dk, _, _, _, _ in prev])
            nxt = []
            for ix in np.argsort(-sc, kind="stable")[:beam]:
                v1, f1, dk1, used, s1, ops1, tr1 = prev[ix]
                for k, c in enumerate(R):
                    if k in used:
                        continue
                    for op in numop.OPS:
                        for first in (True, False):
                            v = self.execute(op, v1, c["v"]) if first else self.execute(op, c["v"], v1)
                            if v is None or not math.isfinite(v) or abs(v) > 1e9:
                                continue
                            role = "b" if first else "a"
                            f = (f1 + [_h("d%d" % level), _h("ord2", op, first, k > max(used))] + self.op_feats(op, role, c["s"])
                                 + self.rec_feats(op, role, c) + [_h("chain", op, s1 <= c["s"])]
                                 + numop.vfeats(v, level, len(R) - len(used) - 1, len(self.sents) > 1))
                            nm = OPMAP[op].split(".")[1]
                            tr = f"{tr1}; {nm}({'@' if first else _fmt(c['v'])},{_fmt(c['v']) if first else '@'})={_fmt(v)}"
                            nxt.append((v, f, dk1 + [(numop.BLOCK[op, role], c["s"])], used | {k}, max(s1, c["s"]), ops1 + (op,), tr))
            out += [(v, f, dk, ops, tr) for v, f, dk, _, _, ops, tr in nxt]
            prev = nxt
        return out


def _fmt(v):
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _leaves(tr):
    """Operand values the trace reads from the context (not intermediate results), as floats."""
    if "(" not in tr:
        return [float(tr.split("=")[1])]
    out = []
    for m in re.finditer(r"\(([^)]*)\)", tr):
        out += [float(x) for x in m.group(1).split(",") if x != "@"]
    return sorted(out)


def gold_nums(exprs, text):
    """Gold operands stated in the problem: numbers in the gold expressions that are not results of earlier steps."""
    res = set(); out = []
    for e, r in exprs:
        for x in re.findall(r"\d+(?:\.\d+)?", e):
            if float(x) not in res:
                out.append(float(x))
        try:
            res.add(float(r))
        except ValueError:
            pass
    return sorted(out)


def gold_ops(text):
    return sorted(re.findall(r"(?<=[\d\)\s])([+\-*/])(?=[\s\d\(])", text))


def items(n):
    import pandas as pd
    from datasets import load_dataset
    f = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--ChilleD--SVAMP/snapshots/*/data/train-*.parquet"))[0]
    sv = [("svamp-train", r.Body + " " + r.Question, float(r.Answer), gold_ops(r.Equation), gold_nums([(r.Equation, "x")], "")) for r in pd.read_parquet(f).itertuples()][:n]
    g = load_dataset("openai/gsm8k", "main", split="train", revision="740312add88f781978c0658806c59bc2815b9866").select(range(n))
    gs = []
    for r in g:
        st = [(a.replace(",", ""), b.replace(",", "")) for a, b in re.findall(r"<<([^=<>]+)=([^<>]+)>>", r["answer"])]
        gs.append(("gsm8k-train", r["question"], float(r["answer"].split("####")[-1].replace(",", "").strip()),
                   gold_ops(" ".join(a for a, _ in st)), gold_nums(st, r["question"])))
    return sv + gs


def main(arm, n, show=0):
    theta, W = numop.load_model(MODEL)
    lib = Library()
    execute = numop.apply if arm == "A" else (lambda o, a, b: lib.apply(o, a, b))
    depth = 3 if arm == "E" else 2
    res, shown = {}, 0
    for src, text, gold, gops, gnums in items(n):
        st = res.setdefault(src, [0, 0, 0])
        d = IDoc(text, execute)
        cs = d.cands(theta, W, 20, depth)
        if arm == "C":
            cs = [c for c in cs if sorted(c[3]) == gops]
        if arm == "G":
            cs = [c for c in cs if sorted(_leaves(c[4])) == gnums]
        st[0] += 1
        if not cs:
            continue
        s = np.array([d.score(theta, W, f, dk) for _, f, dk, _, _ in cs])
        p = np.exp(s - s.max()); p /= p.sum()
        agg = {}
        for c, q in zip(cs, p):
            agg[round(c[0], 6)] = agg.get(round(c[0], 6), 0) + q
        top = max(agg, key=agg.get)
        ok = abs(top - gold) < 1e-6
        st[1] += ok; st[2] += any(abs(c[0] - gold) < 1e-6 for c in cs)
        if show and ok and shown < show and len(cs[int(np.argmax(p))][3]) >= 2:
            print(f"[{src}] {text[:200]}\n   trace: {cs[int(np.argmax(p))][4]}   gold {gold:g}", flush=True); shown += 1
    for s, (k, ok, rc) in res.items():
        print(f"arm {arm} {s}: n {k} top1 {ok / k:.3f} reachable {rc / k:.3f}", flush=True)
    print("bridge", lib.stats, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(os.environ.get("SHOW", 0)))
