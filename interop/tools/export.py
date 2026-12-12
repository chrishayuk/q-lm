"""QLM checkpoint -> experimental portable artifact. usage: export.py CHECKPOINT OUT_DIR (the id is added by `portable seal`)"""
import hashlib, json, os, sys
import numpy as np
import programs as P
CK, OUT = sys.argv[1:3]; h = lambda b: hashlib.sha256(b).hexdigest()
raw = open(f"{CK}/manifest.json", "rb").read(); man = json.loads(raw); c = man["config"]
assert man["format"] == "qlm-fblock-checkpoint" and set(c.get("requires", [])) in (set(), {"story/1", "story-opening/1", "values/1", "heads/1", "context-value/1"}), c.get("requires")
STORY = "story" in c; INTS = {"story_classes", "story_signed_indices", "story_trigger_indices"}
os.makedirs(f"{OUT}/payloads"); ops, src = {}, {}
def put(b): open(f"{OUT}/payloads/{h(b)}", "wb").write(b); return h(b)
for n, m in man["arrays"].items():
    b = open(f"{CK}/{m['file']}", "rb").read(); assert h(b) == m["sha256"], n
    a = np.load(f"{CK}/{m['file']}"); assert a.dtype == np.dtype("<f8") and a.flags.c_contiguous, n
    if n in INTS or n.endswith("_indptr"):  # integers the checkpoint stores as f64; the conversion must rebuild the source exactly
        i = a.astype("<i8"); assert (i == a).all(), n
        if n.endswith("_indptr"): k, i = n[:-6] + "row", np.repeat(np.arange(len(a) - 1, dtype="<i8"), np.diff(i)); back = np.concatenate([[0], np.cumsum(np.bincount(i, minlength=len(a) - 1))]); rule = "row offsets as one row index per entry, i64"
        else: k, back, rule = n, i, "f64 integers as i64"
        assert h(back.astype("<f8").tobytes()) == h(a.tobytes()), n
        ops[k] = {"dtype": "i64", "shape": list(i.shape), "payload": put(i.tobytes())}; src[n] = {"npy_sha256": m["sha256"], "data_sha256": h(a.tobytes()), "operand": k, "conversion": rule}; continue
    ops[n] = {"dtype": "f64", "shape": list(a.shape), "payload": put(a.tobytes())}; src[n] = {"npy_sha256": m["sha256"]}
voc = open(f"{CK}/{man['vocab']['file']}", "rb").read(); assert h(voc) == man["vocab"]["sha256"]; V = man["vocab"]["size"]
carried = {"a_map": "baseline map, a fitting artefact; native inference does not read it"}
if c["arm"] == "F1":
    assert c["attention"] == {"selection": "all", "temp": "1.0", "weighting": "softmax"} and [r["kind"] for r in c["roles"]] == ["occurrence", "attended"] and c["bands"] == [1, 3, 7]
    if STORY:
        zero = {"selection": "all", "temp": "1.0", "weighting": "softmax"}
        assert len(c["heads"]) == 1 and c["heads"][0]["attention"] == zero and c["heads"][0]["prefix"] == "head2" and "head2_context" not in ops and c["story"]["version"] == c["story_opening"]["version"] == 1 and c["story"]["classes"] == 64
        prog = P.story(V, ops["h1_pi"]["shape"][0], c["story"]["params"], c["story_opening"]["weight"])
    else: prog = P.fr(V, ops["h1_pi"]["shape"][0])
else:
    assert c["arm"] == "F3" and "attention" not in c and "roles" not in c and c["memory_semantics"] == 2 and "qb" not in ops and c["bands"] == [1, 3, 7]
    prog = P.f3(V, c["top"], c["soft"]); carried["key_counts"] = "training support of each memory key; checked on load by native qlm, not used in prediction"
M = {"format": "qlm-portable-experiment/0", "notice": "Experimental research artifact. Not a VINDEX3 container.",
     "source": {"format": man["format"], "checkpoint_id": man["checkpoint_id"], "manifest_sha256": h(raw), "arrays": src, "vocab_sha256": man["vocab"]["sha256"]},
     "numerics": {**{k: "f64" for k in "storage decode compute accumulate state output".split()}, "order": "ascending", "authority": "native qlm e955b97, " + ("StorySession" if STORY else "Model::run"), "tolerance": "1e-12"},
     "vocabulary": {"payload": put(voc), "size": V, "unit": "word", "end": V, "start": V + 1}, "operands": ops, "carried": carried, "program": prog}
json.dump(M, open(f"{OUT}/manifest.json", "w"), indent=1); print(len(ops), "operands;", sum(os.path.getsize(f"{OUT}/payloads/{f}") for f in os.listdir(f"{OUT}/payloads")), "bytes")
