"""INTEG-002: the frozen mid-trained capability library, exported unchanged from MID-CURRICULUM-001.

Source: training-corpus experiments/curriculum001/runs/main.json (engine qlm-synth-stages-caedca2). A capability's
program is the first qualified one among its arms A, B, D (never C), as that run promoted it; its operation entry is
built by that run's own `operation()` (interface: inputs r1.., output r0, call steps 6 + 4/unit, max 2^14).
Nothing is re-acquired, edited or re-implemented here.
    python3 v6/integ/library.py export OUT.json
    python3 v6/integ/library.py check LIB.json      (bridge parity: qlm.call_operation against the corpus references)"""
import hashlib
import json
import os
import random
import sys

TC = os.path.expanduser("~/chris-source/training-corpus")
RUN = os.path.join(TC, "experiments/curriculum001")
sys.path.insert(0, RUN); sys.path.insert(0, os.path.join(TC, "midtrain"))


def export(out):
    import run as C  # the mid side's own promotion code
    from midcorpus.registry import load
    src = os.path.join(RUN, "runs/main.json")
    d = json.load(open(src))
    tasks = load()
    rows = {}
    for r in d["rows"]:
        if r["kind"] == "capability" and r["arm"] in "ABD" and C.qualified(r):
            rows.setdefault(r["task"], {})[r["arm"]] = r
    lib = {}
    for name, arms in sorted(rows.items()):
        r = next(arms[a] for a in "ABD" if a in arms)
        t = tasks[name]
        if any(x not in ("int", "bool") for x in t.types[:-1] if isinstance(x, str)) and False:
            continue
        lib[name] = {"operation": C.operation(r["program"], t), "arm": r["arm"], "types": [str(x) for x in t.types],
                     "extrap": r["extrap"], "called": r["called"]}
    doc = {"source": src, "source_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(),
           "engine": d["engine"], "capabilities": lib}
    json.dump(doc, open(out, "w"), indent=1, sort_keys=True)
    print(len(lib), "capabilities:", " ".join(sorted(lib)))


def check(path, n=200):
    import qlm
    from midcorpus.registry import load
    tasks = load()
    lib = json.load(open(path))["capabilities"]
    rng = random.Random(0)
    for name, c in sorted(lib.items()):
        t = tasks[name]
        if c["operation"]["interface"]["memory"] != "none":
            print(f"{name:28s} skipped (reads memory)"); continue
        k = len(c["operation"]["interface"]["inputs"]); ok = tot = 0; why = {}
        ptypes = [str(x) for x in t.types[:k]] if len(t.types) > k else [str(x) for x in t.types]
        for _ in range(n):
            args = [rng.randint(0, 1) if "bool" in (ptypes[j] if j < len(ptypes) else "") else rng.randint(-6, 12) for j in range(k)]
            try:
                ref = t.fn(*args)
            except Exception:
                continue
            tot += 1
            try:
                out, steps, allow = qlm.call_operation(json.dumps(c["operation"]), args, 1 << 22, result_bits=4096, work_bits=8192, store_bits=1 << 16)
                if out[0] == (int(ref) if isinstance(ref, bool) else ref):
                    ok += 1
                else:
                    why["WRONG"] = why.get("WRONG", 0) + 1
            except ValueError as e:
                kind = str(e).split("(")[0].split("{")[0].strip()[:40]
                why[kind] = why.get(kind, 0) + 1
        print(f"{name:28s} types {ptypes} {ok}/{tot} exact; not exact: {why or 'none'}")


if __name__ == "__main__":
    {"export": export, "check": check}[sys.argv[1]](sys.argv[2])
