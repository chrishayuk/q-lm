"""QLM-VINDEX-003 stage E: 001's candidate (the base) and 002's exact memory as one program, mixed as the engine's exact stage mixes them.
usage: compose_exact.py BASE_ARTIFACT EXACT_ARTIFACT CHECKPOINT OUT_DIR [CONTROL]
CONTROL: exchanged (k_base and w exchanged), no_prefix (the history starts empty), product (k_base = 1). The settings are the checkpoint's own."""
import hashlib, json, os, shutil, sys
from programs import s, call, const, define

BASE, EXACT, CK, OUT = sys.argv[1:5]; CONTROL = sys.argv[5] if len(sys.argv) > 5 else None
h = lambda b: hashlib.sha256(b).hexdigest()
b, x = (json.load(open(f"{d}/manifest.json")) for d in (BASE, EXACT))
raw = open(f"{CK}/manifest.json", "rb").read(); man = json.loads(raw)
mix, comp = man["config"]["mixture"]["exact"], man["config"]["composition"]
assert mix["kind"] == "log_linear" and b["source"]["checkpoint_id"] == x["source"]["checkpoint_id"] == man["checkpoint_id"]
k_base, w, floor, prefix = mix["k_base"], mix["w"], mix["floor"], comp["exact_prefix"]
assert len(prefix) == 1, prefix  # one token of prefix: the first history slot
if CONTROL == "exchanged": k_base, w = w, k_base
if CONTROL == "product": k_base = "1"

# the exact side, every name prefixed
X = lambda n: "x_" + n
xp = x["program"]; defs = set(xp["definitions"]); regions = set(xp["regions"])
def rename(stmt, local):
    t = dict(stmt)
    t["let"] = [X(n) if local else n for n in stmt.get("let", [])]
    if "in" in stmt:
        t["in"] = ["@x." + a[1:] if a.startswith("@") else (X(a) if local and a != "token" else a) for a in stmt["in"]]
    if stmt["op"] == "call":
        t["def"] = X(stmt["def"])
    if "region" in stmt:
        t["region"] = X(stmt["region"])
    return t
xdefs = {X(n): {**d, "body": [rename(st, False) for st in d["body"]]} for n, d in xp["definitions"].items()}
xreg = {X(n): dict(r) for n, r in xp["regions"].items()}
for r in xreg.values():
    if isinstance(r["init"], dict): r["init"] = {"operand": "x." + r["init"]["operand"]}
if CONTROL != "no_prefix": xreg[X("last1")]["init"] = {"operand": "x.prefix"}
xops = {"x." + n: o for n, o in x["operands"].items()}
os.makedirs(f"{OUT}/payloads")
def put(data): open(f"{OUT}/payloads/{h(data)}", "wb").write(data); return h(data)
import numpy as np
if CONTROL != "no_prefix": xops["x.prefix"] = {"dtype": "i64", "shape": [], "payload": put(np.int64(prefix[0]).tobytes())}

# the mix, in the engine's order: k_base * lp + w * ln(max(p, floor)), then z - (top + ln(sum(exp(z - top))))
MIX = define("lp p", [const("k", k_base), const("w", w), const("floor", floor), s("a", "mul", "k", "lp"), s("pf", "max", "p", "floor"), s("lg", "map", "pf", func="log"),
    s("bw", "mul", "w", "lg"), s("z", "add", "a", "bw"), s("top", "reduce", "z", func="max", keep=True), s("d", "sub", "z", "top"), s("e", "map", "d", func="exp"),
    s("sum", "reduce", "e", func="sum", keep=True), s("l", "map", "sum", func="log"), s("lz", "add", "top", "l"), s("q", "sub", "z", "lz")], "q")

bp = b["program"]; assert not (set(bp["definitions"]) & set(xdefs)) and not (set(bp["regions"]) & set(xreg)) and "mix" not in bp["definitions"]
entries = {}
for name, e in bp["entries"].items():
    xe = xp["entries"]["begin" if name == "begin" else "step"]
    body = e["body"] + [rename(st, True) for st in xe["body"]] + [call("q", "mix", "logp", X(xe["returns"][-1]))]
    entries[name] = {"input": e["input"], "returns": e["returns"] + ["q"], "body": body}
observe = {("base_logp" if k == "logp" else k): v for k, v in bp["observe"].items()} | {"exact_p": X("p"), "logp": "q"}
prog = {"regions": bp["regions"] | xreg, "definitions": bp["definitions"] | xdefs | {"mix": MIX}, "entries": entries, "observe": observe}

for d in (BASE, EXACT):
    for f in os.listdir(f"{d}/payloads"): shutil.copyfile(f"{d}/payloads/{f}", f"{OUT}/payloads/{f}")
M = {"format": b["format"], "notice": b["notice"],
     "source": {"format": man["format"], "checkpoint_id": man["checkpoint_id"], "manifest_sha256": h(raw), "base": b["source"], "exact": x["source"],
                "scope": "DEL1N cut at its exact stage: the base and the exact memory, log-linear; not the mask, slots, spelling or numeric read",
                "settings": {"k_base": k_base, "w": w, "floor": floor, "prefix": prefix, "control": CONTROL}},
     "numerics": {**b["numerics"], "authority": "native qlm e955b97, ComposedSession cut at exact_log_linear"},
     "vocabulary": b["vocabulary"], "operands": b["operands"] | xops, "carried": b["carried"] | {"x." + k: v for k, v in x["carried"].items()}, "program": prog}
json.dump(M, open(f"{OUT}/manifest.json", "w"), indent=1)
print(len(M["operands"]), "operands,", len(prog["definitions"]), "definitions,", "settings", M["source"]["settings"])
