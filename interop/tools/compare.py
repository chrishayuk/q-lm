"""Gates G2 to G4 on two traces. usage: compare.py REFERENCE PORTABLE [changes_answers.json] [--bits]. Non-finite values fail."""
import json, sys, collections
import numpy as np
args = [a for a in sys.argv[1:] if not a.startswith("--")]; BITS = "--bits" in sys.argv
def load(d):
    b = np.fromfile(f"{d}/data.bin", "<u8"); o = 0; r = {}
    for l in open(f"{d}/index.jsonl"):
        e = json.loads(l); x = b[o:o + e["c"]]; o += e["c"]; k = (e["s"], e["t"], e["n"]); assert k not in r, k; r[k] = x.view("<i8" if e["d"] == "i64" else "<f8")
    assert o == len(b); return r
R, P = load(args[0]), load(args[1]); st = collections.defaultdict(lambda: dict(n=0, values=0, worst=0.0, bits=0, shape=0, order=0)); top1 = 0; bad = 0
missing = sorted({k[2] for k in R} ^ {k[2] for k in P}); keys = [k for k in R if k in P]; lost = len(R) + len(P) - 2 * len(keys)
for k in keys:
    a, b, s = R[k], P[k], st[k[2]]; s["n"] += 1; s["values"] += len(a)
    if len(a) != len(b) or a.dtype != b.dtype: s["shape"] += 1; continue
    if a.dtype.kind == "i": s["order"] += int((a != b).any()); continue
    if not len(a): continue
    if k[2] != "scores" and not (np.isfinite(a).all() and np.isfinite(b).all()): bad += 1; continue
    s["worst"] = max(s["worst"], float(np.abs(a - b).max())); s["bits"] += int((a.view("<u8") != b.view("<u8")).sum())
    if k[2] == "logp": top1 += int(a.argmax() != b.argmax())
G2 = not missing and not lost and all(s["order"] == 0 and s["shape"] == 0 for s in st.values()); G3 = G2 and not bad and all(s["worst"] <= 1e-12 for s in st.values())
for n, s in sorted(st.items()): print(f"  {n:10} positions {s['n']:5} values {s['values']:9} different choices {s['order']:4} shape {s['shape']:4} max |diff| {s['worst']:.2e} values with other bits {s['bits']}")
print(f"  stages on one side only {missing}; records on one side only {lost}; non-finite records {bad}; top-1 differences {top1}")
res = dict(G2=G2, G3=G3)
if BITS: res["G5"] = G2 and not bad and all(s["bits"] == 0 for s in st.values())
if len(args) > 2:
    E = json.load(open(f"{args[0]}/expected.json")); A = json.load(open(args[2])); C = json.load(open(f"{args[0]}/changes.json")); f = lambda v: np.array([int(x, 16) for x in v], "<u8").view("<f8")
    assert len(E) == len(A) == len(C); kinds = collections.defaultdict(lambda: [0, 0.0, []])
    for e, a, c in zip(E, A, C):
        base = np.array([R[(c["seq"], t, "logp")][y] for t, y in enumerate(INP[c["seq"]])]) if (INP := globals().get("INP") or [q["ids"] for q in json.load(open(next(x[9:] for x in sys.argv if x.startswith("--inputs=")))) ["sequences"]]) else None
        e, a = f(e), f(a); k = kinds[c["label"].split("@")[0]]; d = np.abs(e - a).max(); k[0] += 1; k[1] = max(k[1], float(d) if np.isfinite(d) else np.inf); k[2].append(float(np.abs(e - base).max()))
    for n, (c, w, ef) in kinds.items(): print(f"  change {n:13} {c:4} max |diff| {w:.2e}; effect median {np.median(ef):.3f}, none in {sum(x == 0 for x in ef)}")
    res["G4"] = all(w <= 1e-11 for _, w, _ in kinds.values())
print("  " + "  ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in res.items()))
