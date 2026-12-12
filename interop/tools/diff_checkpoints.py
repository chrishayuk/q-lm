"""What differs between two QLM checkpoints, from their manifests alone. usage: diff_checkpoints.py A B [--json]
Reads no arrays and runs nothing: equality of an array is equality of its recorded hash. It says what changed, not what the change does, and not that parts can be exchanged."""
import json, sys
A, B = (json.load(open(f"{p}/manifest.json")) for p in [x for x in sys.argv[1:] if x != "--json"]); a, b = A["arrays"], B["arrays"]; ca, cb = A["config"], B["config"]
assert all("sha256" in m for m in (*a.values(), *b.values())), "an array without a recorded hash"
h = lambda m: m["sha256"]; same = [k for k in a if k in b and h(a[k]) == h(b[k])]; diff = [k for k in a if k in b and h(a[k]) != h(b[k])]
cfg = {k: "only in B" if k not in ca else "only in A" if k not in cb else "differs" for k in sorted(ca.keys() | cb.keys()) if ca.get(k) != cb.get(k)}
if "--json" in sys.argv:
    part = lambda m, k: {"sha256": m[k]["sha256"], "shape": m[k].get("shape"), "dtype": m[k].get("dtype")}
    print(json.dumps({"form": "qlm-checkpoint-diff/1", "a": A.get("checkpoint_id"), "b": B.get("checkpoint_id"), "same_vocab": A.get("vocab") == B.get("vocab"), "arrays": {"same": sorted(same), "differ": {k: {"a": part(a, k), "b": part(b, k)} for k in sorted(diff)}, "only_a": {k: part(a, k) for k in sorted(a.keys() - b.keys())}, "only_b": {k: part(b, k) for k in sorted(b.keys() - a.keys())}}, "config": cfg}, indent=1)); sys.exit()
print("vocabulary:", "same" if A.get("vocab") == B.get("vocab") else "DIFFERS"); print(f"arrays: {len(same)} same, {len(diff)} different, {len(a.keys() - b.keys())} only in A, {len(b.keys() - a.keys())} only in B")
for k in sorted(diff): print("  differs", k, a[k].get("shape"), "->", b[k].get("shape"))
for t, x, y in (("only in A", a, b), ("only in B", b, a)):
    for k in sorted(x.keys() - y.keys()): print(" ", t, k, x[k].get("shape"))
for k, v in cfg.items(): print("config", k, v)
