"""A second interpreter of the same artifact, in numpy, written separately from the Rust one (numpy sums pairwise and through BLAS, so rounding differs).
usage: interp.py ARTIFACT INPUTS OUT [max_sequences]. Writes the same trace form."""
import json, os, sys
import numpy as np
np.seterr(divide="ignore", invalid="ignore")  # minus infinity for an empty class is part of the program
ART, INP, OUT = sys.argv[1:4]; M = json.load(open(f"{ART}/manifest.json")); P = M["program"]; D = P["definitions"]
assert all(M["numerics"][k] == "f64" for k in "storage decode compute accumulate state output".split())
ty = {"f64": np.float64, "i64": np.int64}
O = {n: np.fromfile(f"{ART}/payloads/{o['payload']}", "<" + o["dtype"][0] + "8").reshape(o["shape"]) for n, o in M["operands"].items()}
FN = {"neg": np.negative, "exp": np.exp, "log": np.log, "square": np.square, "sqrt": np.sqrt, "tanh": np.tanh}; AR = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "max": np.maximum, "min": np.minimum}
def select(v, st):
    k = np.flatnonzero(np.isfinite(v) & ((v > 0) if st["keep"] == "positive" else True)); sign = 1 if st["ties"] == "lowest_index" else -1
    return k[np.lexsort((sign * k, -v[k]))][:st.get("count")].astype(np.int64)
def group(v, k, st):
    assert k.min(initial=0) >= 0
    if st["func"] == "sum": return np.bincount(k, v, st["size"]).astype(np.float64)
    o = np.full(st["size"], -np.inf); np.maximum.at(o, k, v); return o
def block(body, s, path, R, seen):
    for st in body:
        a = [O[x[1:]] if x[0] == "@" else s[x] for x in st.get("in", [])]; op = st["op"]
        if op == "call":
            d = D[st["def"]]; q = dict(zip(d["params"], a)); block(d["body"], q, path + st.get("as", st["def"]) + "/", R, seen); out = [q[x] for x in d["returns"]]
        elif op == "clear": R[st["region"]] = initial(st["region"], P["regions"][st["region"]]); out = []
        elif op in ("write", "append"): R[st["region"]] = a[0] if op == "write" else np.concatenate([R[st["region"]], a[0][None]]); out = []
        else: out = [R[st["region"]] if op == "read" else np.array(st["value"], ty[st["dtype"]]) if op == "const" else np.take(a[0], a[1], st["axis"]) if op == "take" else np.einsum(st["spec"], *a) if op == "contract" else AR[op](*a) if op in AR
                     else FN[st["func"]](a[0]) if op == "map" else (np.sum if st["func"] == "sum" else lambda x, **k: np.max(x, initial=-np.inf, **k))(a[0], axis=-1, keepdims=st.get("keep", False)) if op == "reduce"
                     else np.searchsorted(st["edges"], a[0], "left") if op == "bucket" else select(a[0], st) if op == "select" else np.concatenate(a) if op == "concat" else group(a[0], a[1], st) if op == "group" else a[0].astype(ty[st["to"]]) if op == "cast" else np.int64(len(a[0])) if op == "length" else np.arange(a[0]) if op == "range"
                     else a[0].reshape(st["shape"]) if op == "reshape" else a[0].take(range(st["from"], st["to"]), st["axis"]) if op == "slice" else (_ for _ in ()).throw(ValueError(op))]
        for n, v in zip(st["let"] if "let" in st else [], out): s[n] = v; seen[path + n] = v
def initial(n, r): return np.zeros(r["shape"]) if r["init"] == "zeros" else np.empty([0] + r["shape"], ty[r["dtype"]]) if r["init"] == "empty" else O[r["init"]["operand"]]
def start(): return {n: initial(n, r) for n, r in P["regions"].items()}
ONLY = {e["input"]["only"]: k for k, e in P["entries"].items() if (e["input"] or {}).get("only") is not None}
os.makedirs(OUT, exist_ok=True); ix, bn = open(f"{OUT}/index.jsonl", "w"), open(f"{OUT}/data.bin", "wb")
for q, sq in enumerate(json.load(open(INP))["sequences"][:int(sys.argv[4]) if len(sys.argv) > 4 else None]):
    R = start()
    for t in range(len(sq["ids"])):
        e = P["entries"][ONLY.get(sq["ids"][t - 1], "step") if t else "begin"]; seen = {}; block(e["body"], {e["input"]["name"]: np.int64(sq["ids"][t - 1])} if t else {}, "", R, seen)
        for n, p in P["observe"].items():
            v = np.atleast_1d(seen[p]); i = v.dtype.kind == "i"; bn.write(v.astype("<i8" if i else "<f8").tobytes()); ix.write(json.dumps({"s": q, "t": t, "n": n, "d": "i64" if i else "f64", "c": v.size}, separators=(",", ":")) + "\n")
