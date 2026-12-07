"""INTEG-002 arm B (diagnostic): oracle selection and grounding. Each dev problem's gold solution (GSM8K-train step
annotations, SVAMP-train equations) is executed ONLY through the acquired capabilities (bridge); the answer must equal
the gold answer. Compared with the same solutions under the supplied exact ALU. Dev splits only (TRAIN)."""
import ast
import glob
import os
import re
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from integ_bridge import Library  # noqa: E402

SYM = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


def run_expr(src, apply):
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            v = ev(n.operand); return None if v is None else -v
        if isinstance(n, ast.BinOp) and type(n.op) in SYM:
            a, b = ev(n.left), ev(n.right)
            return None if a is None or b is None else apply(SYM[type(n.op)], a, b)
        raise ValueError("unsupported")
    return ev(ast.parse(src, mode="eval"))


def supplied(op, a, b):
    a, b = Fraction(a), Fraction(b)
    return float({"+": a + b, "-": a - b, "*": a * b, "/": (a / b if b else None) or (Fraction(0) if b else None)}[op]) if not (op == "/" and b == 0) else None


def items():
    import pandas as pd
    f = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--ChilleD--SVAMP/snapshots/*/data/train-*.parquet"))[0]
    sv = [("svamp-train", [r.Equation], float(r.Answer)) for r in pd.read_parquet(f).itertuples()]
    from datasets import load_dataset
    g = load_dataset("openai/gsm8k", "main", split="train", revision="740312add88f781978c0658806c59bc2815b9866").select(range(1000))
    gs = []
    for r in g:
        steps = re.findall(r"<<([^=<>]+)=([^<>]+)>>", r["answer"])
        gs.append(("gsm8k-train", [s.replace(",", "") for s, _ in steps], float(r["answer"].split("####")[-1].replace(",", "").strip())))
    return sv + gs


def main():
    lib = Library()
    res = {}
    for src, exprs, gold in items():
        st = res.setdefault(src, {"n": 0, "alu": 0, "acq": 0, "refused_nonint": 0})
        st["n"] += 1
        ok = {}
        for name, ap in (("alu", supplied), ("acq", lambda o, a, b: lib.apply(o, a, b))):
            vals = {}
            try:
                for e in exprs:
                    e2 = e.replace("%", "/100").replace("x", "*").replace("$", "")
                    v = run_expr(e2.strip(), ap)
                    if v is None:
                        raise ValueError
                    vals[e] = v
                last = vals[exprs[-1]] if exprs else None
                ok[name] = last is not None and abs(last - gold) < 1e-6
            except (ValueError, SyntaxError, ZeroDivisionError, TypeError):
                ok[name] = False
        st["alu"] += ok["alu"]; st["acq"] += ok["acq"]
    for s, st in res.items():
        print(s, f"n {st['n']}  gold solution executes to the gold answer: supplied ALU {st['alu'] / st['n']:.3f}, "
                 f"acquired capabilities only {st['acq'] / st['n']:.3f}")
    print("bridge calls", lib.stats)


if __name__ == "__main__":
    main()
