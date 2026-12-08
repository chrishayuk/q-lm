"""INTEG-002 bridge: address -> bind -> execute -> return, between the pre-trained model's contextual state and the frozen
mid-trained capability library (v6/integ/library.py), executed by the Rust engine (qlm.call_operation).

Execution modes are labelled as the mid track requires: "acquired" (a library program ran in the engine and returned)
or "refused" (outside what the capability accepts: a non-integer or too-large argument, a spent step allowance, an
undefined result). Nothing falls back silently to native arithmetic: a caller that wants the supplied ALU for refused
calls must ask for it and the trace says "supplied".

The pre-trained operation symbols are bound to library capabilities by name: + add, - subtract, * multiply,
/ quotient guarded by remainder = 0 (a composition of two acquired capabilities: exact division only)."""
import json
import os

LIB = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runs/integ/lib-c001.json")
OPMAP = {"+": "arithmetic.add", "-": "arithmetic.subtract", "*": "arithmetic.multiply", "/": "arithmetic.quotient"}
WORK = 1 << 22
MAXARG = 10 ** 6


class Library:
    def __init__(self, path=LIB):
        import qlm
        self.call_operation = qlm.call_operation
        doc = json.load(open(path))
        self.caps = {k: json.dumps(v["operation"]) for k, v in doc["capabilities"].items()}
        self.memo = {}
        self.stats = {"acquired": 0, "refused": 0, "steps": 0}

    def call(self, name, args):
        """(value, mode, steps). value None when refused."""
        key = (name, tuple(args))
        if key in self.memo:
            return self.memo[key]
        out = (None, "refused", 0)
        # acquisition domain: MID-CURRICULUM-001 acquired every capability on non-negative integer examples; outside
        # it some programs halt with a wrong value (quotient on negatives, measured), so the bridge refuses there
        if all(isinstance(a, int) and 0 <= a <= MAXARG for a in args):
            try:
                r, steps, _ = self.call_operation(self.caps[name], list(args), WORK, result_bits=4096, work_bits=8192, store_bits=1 << 16)
                out = (r[0], "acquired", steps)
            except ValueError:
                pass
        self.memo[key] = out
        self.stats[out[1]] += 1; self.stats["steps"] += out[2]
        return out

    def apply(self, op, a, b, trace=None):
        """A pre-trained operation symbol executed by the bound acquired capability; None when refused."""
        ia, ib = _int(a), _int(b)
        if ia is None or ib is None:
            return None
        if op == "/":
            if ib == 0:
                return None
            r, m, _ = self.call("arithmetic.remainder", (ia, ib))
            if r != 0:
                return None
        v, m, s = self.call(OPMAP[op], (ia, ib))
        if trace is not None:
            trace.append((OPMAP[op], ia, ib, v, m, s))
        return None if v is None else float(v)


def _int(x):
    if isinstance(x, float) and x.is_integer():
        return int(x)
    if isinstance(x, int):
        return x
    return None
