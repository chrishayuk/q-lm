"""The exact-context memory of a checkpoint as a declared program. usage: export_exact.py CHECKPOINT OUT_DIR"""
import hashlib, json, os, sys
import numpy as np
from programs import s, call, const, define, FIND_ROWS
CK, OUT = sys.argv[1:3]; h = lambda b: hashlib.sha256(b).hexdigest(); raw = open(f"{CK}/manifest.json", "rb").read(); man = json.loads(raw); c = man["config"]["exact_memory"]
assert c["version"] == 1 and c["order"] == 5; N, B, V1 = c["order"], c["key_bits"], c["vocab"]; NONE = 2**B - 1; assert NONE >= V1  # an id no token has: a key that holds it matches no row
os.makedirs(f"{OUT}/payloads"); ops, src = {}, {}
def put(b): open(f"{OUT}/payloads/{h(b)}", "wb").write(b); return h(b)
for n, m in man["arrays"].items():
    if not n.startswith("exact_memory_"): continue
    assert h(open(f"{CK}/{m['file']}", "rb").read()) == m["sha256"]; a = np.load(f"{CK}/{m['file']}"); i = a.astype("<i8"); assert (i >= 0).all() and h(i.astype(a.dtype).tobytes()) == h(a.tobytes()), n
    k = n[13:]; ops[k] = {"dtype": "i64", "shape": list(i.shape), "payload": put(i.tobytes())}; src[n] = {"npy_sha256": m["sha256"], "data_sha256": h(a.tobytes()), "operand": k, "conversion": f"{m['dtype']} as i64"}
ops["no_token"] = {"dtype": "i64", "shape": [], "payload": put(np.int64(NONE).tobytes())}
voc = open(f"{CK}/{man['vocab']['file']}", "rb").read()
FIND = FIND_ROWS
MIX = define("p idx next count", [s("n", "take", "next", "idx", axis=0), s("ci", "take", "count", "idx", axis=0), s("c", "cast", "ci", to="f64"), const("D", c["discount"]), const("zero", "0.0"), const("one", "1.0"),
    s("total", "reduce", "c", func="sum", keep=True), s("T", "max", "total", "one"), s("known", "min", "total", "one"), s("unknown", "sub", "one", "known"), s("ti", "length", "idx"), s("types", "cast", "ti", to="f64"),
    s("cd", "sub", "c", "D"), s("kept", "max", "cd", "zero"), s("share", "div", "kept", "T"), s("direct", "group", "share", "n", func="sum", size=V1), s("dt", "mul", "types", "D"), s("back", "div", "dt", "T"), s("lower", "mul", "p", "back"),
    s("seen", "add", "lower", "direct"), s("a", "mul", "seen", "known"), s("b", "mul", "p", "unknown"), s("out", "add", "a", "b")], "out")
UNI = define("next count", [s("c", "cast", "count", to="f64"), const("floor", c["floor"]), s("n", "group", "c", "next", func="sum", size=V1), s("f", "add", "n", "floor"), s("z", "reduce", "f", func="sum", keep=True), s("p", "div", "f", "z")], "p")
tab = [f"{k}_{o}" for o in range(2, N + 1) for k in ("ctx", "next", "count")]
body = [call("p1", "unigram", "next_1", "count_1"), const("B", 2**B, "i64")]; key = "t1"
for L in range(1, N):  # the oldest token is highest: key(L) = key(L - 1) + t_L * 2^(B (L - 1))
    if L > 1: body += [const(f"u{L}", 2**(B * (L - 1)), "i64"), s(f"m{L}", "mul", f"t{L}", f"u{L}"), s(f"k{L}", "add", key, f"m{L}")]; key = f"k{L}"
    body += [call(f"rows{L}", "find", f"ctx_{L+1}", key, label=f"find{L}"), call(f"p{L+1}", "interpolate", f"p{L}", f"rows{L}", f"next_{L+1}", f"count_{L+1}", label=f"order{L+1}")]
body = [x for x in body if x["let"] != ["B"]]; T = [f"t{L}" for L in range(1, N)]
D = {"find": FIND, "interpolate": MIX, "unigram": UNI, "predict": define(" ".join(T + ["next_1", "count_1"] + tab), body, f"p{N}")}
arg = ["@" + x for x in ["next_1", "count_1"] + tab]; read = lambda o: [s(o + str(L), "read", region=f"last{L}") for L in range(1, N)]
prog = {"regions": {f"last{L}": {"dtype": "i64", "shape": [], "growth": "fixed", "init": {"operand": "no_token"}, "reset": "sequence"} for L in range(1, N)}, "definitions": D, "entries": {
    "begin": {"input": None, "returns": ["p"], "body": read("t") + [call("p", "predict", *T, *arg)]},
    "step": {"input": {"name": "token", "below": V1}, "returns": ["p"], "body": read("o") + [s("", "write", "token" if L == 1 else f"o{L-1}", region=f"last{L}") for L in range(1, N)] + [call("p", "predict", "token", *[f"o{L}" for L in range(1, N - 1)], *arg)]}},
    "observe": {"p": "p", **{f"rows{L}": f"predict/rows{L}" for L in range(1, N)}}}
M = {"format": "qlm-portable-experiment/0", "notice": "Experimental research artifact. Not a VINDEX3 container.", "source": {"format": man["format"], "checkpoint_id": man["checkpoint_id"], "manifest_sha256": h(raw), "arrays": src, "vocab_sha256": man["vocab"]["sha256"],
        "scope": "the exact-context memory alone; not the base model, and not their mixture", "made_here": {"no_token": "an id no token has, for a history that has not begun"}},
     "numerics": {**{k: "f64" for k in "storage decode compute accumulate state output".split()}, "order": "ascending", "authority": "native qlm e955b97, ExactMemory::dist", "tolerance": "1e-12"},
     "vocabulary": {"payload": put(voc), "size": man["vocab"]["size"], "unit": "word", "end": V1 - 1}, "operands": ops, "carried": {"ctx_1": "order 1 has no context: every key is 0"}, "program": prog}
json.dump(M, open(f"{OUT}/manifest.json", "w"), indent=1); print(len(ops), "operands", sum(o["shape"][0] if o["shape"] else 1 for o in ops.values()), "integers")
