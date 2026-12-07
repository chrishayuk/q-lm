"""INTEG-002 arm M: the mid-trained grounding learner (MID-GROUND round 2, q-lm mid/ground004.py, unchanged) selecting and
binding capabilities over quantities READ BY THE PRE-TRAINED MODEL. Converts dev problems (SVAMP-train) to the learner's
item format: text = the pre-trained reader's tokens (numop), quantities = its quantity records (integers only), expression
from the gold equation only where its numbers map to those records (used for the expression metric, never for answers)."""
import ast, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numop
import pandas as pd

SYM = {ast.Add: "add", ast.Sub: "absdiff", ast.Mult: "mul", ast.Div: "div"}  # the learner's inventory: add mul absdiff max2 rem
f = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--ChilleD--SVAMP/snapshots/*/data/train-*.parquet"))[0]
out = open(sys.argv[1] + "/items.jsonl", "w"); n = kept = 0
for i, r in enumerate(pd.read_parquet(f).itertuples()):
    n += 1
    d = numop.Doc(r.Body + " " + r.Question)
    toks, base = [], []
    for s in d.sents:
        base.append(len(toks)); toks += s
    qs = [{"index": base[q["s"]] + q["j"], "word": toks[base[q["s"]] + q["j"]], "value": int(q["v"])} for q in d.recs if float(q["v"]).is_integer()]
    if len(qs) != len(d.recs) or len(qs) < 2:
        continue
    byv = {}
    for q in qs:
        byv.setdefault(q["value"], q["index"])
    def ex(nd):
        if isinstance(nd, ast.Expression): return ex(nd.body)
        if isinstance(nd, ast.Constant): return byv.get(int(nd.value)) if float(nd.value).is_integer() else None
        if isinstance(nd, ast.BinOp) and type(nd.op) in SYM:
            a, b = ex(nd.left), ex(nd.right)
            return None if a is None or b is None else [SYM[type(nd.op)], a, b]
        return None
    e = ex(ast.parse(r.Equation.strip(), mode="eval"))
    if e is None or not isinstance(e, list):
        continue
    outside = "div" in json.dumps(e)
    if outside:  # not in the learner's inventory: kept in the denominator with a placeholder expression (answers only)
        e = ["add", qs[0]["index"], qs[1]["index"]]
    kind = "single" if all(isinstance(x, int) for x in e[1:]) else "double"
    if kind == "double" and not (isinstance(e[1], list) ^ isinstance(e[2], list)):
        continue
    ans = float(r.Answer)
    if not ans.is_integer():
        continue
    kept += 1
    out.write(json.dumps({"id": f"svtr-{i}", "text": " ".join(toks), "kind": kind, "quantities": qs, "expression": e,
                          "answer": int(ans), "needed": sorted({x for x in json.dumps(e).replace("[", " ").replace("]", " ").replace(",", " ").split() if x.isdigit() for x in [int(x)]}), "steps": None}) + "\n")
print("svamp-train", n, "converted", kept)
