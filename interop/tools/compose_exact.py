"""QLM-VINDEX-003 stage E: 001's candidate (the base) and 002's exact memory as one program, mixed as the engine's exact stage mixes them.
usage: compose_exact.py BASE_ARTIFACT EXACT_ARTIFACT CHECKPOINT OUT_DIR [mask] [CONTROL]
CONTROL: exchanged (k_base and w exchanged), no_prefix (the history starts empty), product (k_base = 1); with mask (stage F, 3b):
g_exchanged, always (active from the start), unseen ("pushed" ignored). The settings are the checkpoint's own."""
import hashlib, json, os, shutil, sys
from programs import s, call, const, define

BASE, EXACT, CK, OUT = sys.argv[1:5]; SLOTS = "slots" in sys.argv[5:]; MASK = SLOTS or "mask" in sys.argv[5:]
CONTROL = next((a for a in sys.argv[5:] if a not in ("mask", "slots")), None)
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
# fitted parameters are operands (stage H): a refit changes data, not the definitions
pops = {}
def scalar(name, v, origin):
    pops[name] = {"dtype": "f64", "shape": [], "payload": put(np.float64(float(v)).tobytes())}; psrc[name] = origin
psrc = {}
scalar("mix.k", k_base, "config.mixture.exact.k_base"); scalar("mix.w", w, "config.mixture.exact.w"); scalar("mix.floor", floor, "config.mixture.exact.floor")
if CONTROL != "no_prefix": xops["x.prefix"] = {"dtype": "i64", "shape": [], "payload": put(np.int64(prefix[0]).tobytes())}

# the mix, in the engine's order: k_base * lp + w * ln(max(p, floor)), then z - (top + ln(sum(exp(z - top))))
MIX = define("lp p k w floor", [s("a", "mul", "k", "lp"), s("pf", "max", "p", "floor"), s("lg", "map", "pf", func="log"),
    s("bw", "mul", "w", "lg"), s("z", "add", "a", "bw"), s("top", "reduce", "z", func="max", keep=True), s("d", "sub", "z", "top"), s("e", "map", "d", func="exp"),
    s("sum", "reduce", "e", func="sum", keep=True), s("l", "map", "sum", func="log"), s("lz", "add", "top", "l"), s("q", "sub", "z", "lz")], "q")

bp = b["program"]; assert not (set(bp["definitions"]) & set(xdefs)) and not (set(bp["regions"]) & set(xreg)) and "mix" not in bp["definitions"]
entries = {}
for name, e in bp["entries"].items():
    xe = xp["entries"]["begin" if name == "begin" else "step"]
    body = e["body"] + [rename(st, True) for st in xe["body"]] + [call("q", "mix", "logp", X(xe["returns"][-1]), "@mix.k", "@mix.w", "@mix.floor")]
    entries[name] = {"input": e["input"], "returns": e["returns"] + ["q"], "body": body}
observe = {("base_logp" if k == "logp" else k): v for k, v in bp["observe"].items()} | {"exact_p": X("p"), "logp": "q"}
prog = {"regions": bp["regions"] | xreg, "definitions": bp["definitions"] | xdefs | {"mix": MIX}, "entries": entries, "observe": observe}
mops, msrc = {}, {}
if MASK:  # stage F: the checkpoint's mask term, after the exact stage
    term = man["config"]["mixture"]["mask_terms"]; assert len(term) == 1; term = term[0]; END = b["vocabulary"]["end"]; assert term["after_end"] == END
    gu, gs = term["g_unseen"], term["g_seen"]
    if CONTROL == "g_exchanged": gu, gs = gs, gu
    ma = man["arrays"]["mixture_mask_0"]; mb = open(f"{CK}/{ma['file']}", "rb").read(); assert h(mb) == ma["sha256"]; mk = np.load(f"{CK}/{ma['file']}")
    mi = mk.astype("<i8"); assert set(np.unique(mi)) <= {0, 1} and (mi.astype(mk.dtype) == mk).all() and len(mi) == END + 1
    mops["m.mask"] = {"dtype": "i64", "shape": [len(mi)], "payload": put(mi.tobytes())}; msrc["mixture_mask_0"] = {"npy_sha256": ma["sha256"], "operand": "m.mask", "conversion": "u1 as i64"}
    scalar("m.g_unseen", gu, "config.mixture.mask_terms[0].g_unseen"); scalar("m.g_seen", gs, "config.mixture.mask_terms[0].g_seen")
    prog["definitions"]["mask_term"] = define("lp seen mask gu gs", [s("mf", "cast", "mask", to="f64"), const("one", "1.0"), s("ns", "sub", "one", "seen"),
        s("a1", "mul", "mf", "ns"), s("t1", "mul", "a1", "gu"), s("a2", "mul", "mf", "seen"), s("t2", "mul", "a2", "gs"), s("terms", "add", "t1", "t2"), s("out", "add", "lp", "terms"),
        s("top", "reduce", "out", func="max", keep=True), s("d", "sub", "out", "top"), s("e", "map", "d", func="exp"), s("sum", "reduce", "e", func="sum", keep=True),
        s("l", "map", "sum", func="log"), s("lz", "add", "top", "l"), s("r", "sub", "out", "lz")], "r")
    prog["regions"]["m_seen"] = {"dtype": "f64", "shape": [len(mi)], "growth": "fixed", "init": "zeros", "reset": "sequence"}
    for name, e in prog["entries"].items():
        if e["input"] is None: e["body"] += [s("m_now", "read", region="m_seen")]
        else: e["body"] += [s("m_old", "read", region="m_seen"), const("m_one", "1.0"), s("m_ones", "reshape", "m_one", shape=[1]), s("m_tok", "reshape", "token", shape=[1]),
                            s("m_hot", "group", "m_ones", "m_tok", func="sum", size=len(mi)), s("m_now", "max", "m_old", "m_hot"), s("", "write", "m_now", region="m_seen")]
        seen = "m_now"
        if CONTROL == "unseen": e["body"] += [s("m_none", "sub", "m_now", "m_now")]; seen = "m_none"
        e["body"] += [call("m_r", "mask_term", "q", seen, "@m.mask", "@m.g_unseen", "@m.g_seen"), const("m_1", "1.0")]
        if CONTROL == "always": e["body"] += [const("m_active", "1.0")]
        else: e["body"] += [const("m_end", END, "i64"), s("m_active", "take", "m_now", "m_end", axis=0)]
        e["body"] += [s("m_not", "sub", "m_1", "m_active"), s("m_p1", "mul", "m_active", "m_r"), s("m_p2", "mul", "m_not", "q"), s("f", "add", "m_p1", "m_p2")]
        e["returns"] = e["returns"] + ["f"]
    prog["observe"] |= {"exact_logp": "q", "logp": "f"}
gops, gsrc = {}, {}
if SLOTS:  # stage G: the checkpoint's slot stage, after the mask (3c)
    import slots_program
    def arr(name):
        a = man["arrays"][name]; raw_a = open(f"{CK}/{a['file']}", "rb").read(); assert h(raw_a) == a["sha256"], name; return np.load(f"{CK}/{a['file']}")
    V_ = b["vocabulary"]["size"] + 1; C_ = man["config"]["slots"]["read"]["n_classes"]
    gdefs, gregs, gops, gsrc, push, apply = slots_program.build(man, arr, put, V_, C_, END)
    ctl = {"refuse": {"conflict": "refuse"}, "no_reverse": {"no_reverse": True}, "no_hop": {"no_hop": True}, "no_cond": {"no_cond": True}, None: {}}[CONTROL]
    if CONTROL == "no_hop": gops["g.rho"] = {"dtype": "f64", "shape": [], "payload": put(np.float64(0.0).tobytes())}  # an operand edit, the definition unchanged
    prog["definitions"] |= gdefs; prog["regions"] |= gregs
    for name, e in prog["entries"].items():
        if e["input"] is not None: e["body"] += push(e["input"].get("only") == END, ctl)
        e["body"] += apply("f", ctl); e["returns"] = e["returns"] + ["g_out"]
    prog["observe"] |= {"mask_logp": "f", "logp": "g_out"}

for d in (BASE, EXACT):
    for f in os.listdir(f"{d}/payloads"): shutil.copyfile(f"{d}/payloads/{f}", f"{OUT}/payloads/{f}")
M = {"format": b["format"], "notice": b["notice"],
     "source": {"format": man["format"], "checkpoint_id": man["checkpoint_id"], "manifest_sha256": h(raw), "base": b["source"], "exact": x["source"],
                "scope": ("DEL1N cut at its slots (3c): base, exact memory, mask term, slot memory and its learned read; not spelling or numeric read" if SLOTS else "DEL1N cut at its mask evidence: base, exact memory, mask term; not slots, spelling or numeric read" if MASK else "DEL1N cut at its exact stage: the base and the exact memory, log-linear; not the mask, slots, spelling or numeric read"),
                "settings": {"parameters": psrc} | ({"slots": {"config": man["config"]["slots"], "rules": man["config"]["composition"]["slot_rules"], "operands": gsrc}} if SLOTS else {}) | {"k_base": k_base, "w": w, "floor": floor, "prefix": prefix, "control": CONTROL} | ({"mask": {"g_unseen": gu, "g_seen": gs, "after_end": END}, "arrays": msrc} if MASK else {})},
     "numerics": {**b["numerics"], "authority": "native qlm e955b97, ComposedSession cut at exact_log_linear"},
     "vocabulary": b["vocabulary"], "operands": b["operands"] | xops | mops | gops | pops, "carried": b["carried"] | {"x." + k: v for k, v in x["carried"].items()}, "program": prog}
json.dump(M, open(f"{OUT}/manifest.json", "w"), indent=1)
print(len(M["operands"]), "operands,", len(prog["definitions"]), "definitions,", "settings", M["source"]["settings"])
