"""QLM-BLOCK-PARITY-001: build and seal confirm5 (TinyStories validation stories FIRST..LAST-1).

Runs tools/ts_prep.py for the range, then the pre-registered contamination check: a confirm5
story whose exact text (whitespace-stripped) appears among the TinyStories training stories, or
validation stories 0..FIRST-1, is listed for exclusion. Writes data-ts-c5/SEALED.json with
the range, sentence and story counts, excluded story ids, and sha256 of every file. The
sentences themselves are never printed or scored here.

    <python with pyarrow> -I tools/c5_seal.py PARQUET_DIR [FIRST LAST]
Prototype status: data preparation; builds and seals confirm5; no qlm engine use.
"""
import glob, hashlib, json, os, subprocess, sys, time

import pyarrow.parquet as pq

pdir = sys.argv[1]
first, last = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (3000, 4000)
out_dir = "data-ts-c5"
out = os.path.join(out_dir, "confirm5.txt")
if os.path.exists(os.path.join(out_dir, "SEALED.json")):
    sys.exit("confirm5 is already sealed")
os.makedirs(out_dir, exist_ok=True)
subprocess.run([sys.executable, "-I", "tools/ts_prep.py", pdir, "validation", str(first), str(last), out], check=True)


def texts(split):
    t = []
    for f in sorted(glob.glob(f"{pdir}/{split}-*.parquet")):
        t += pq.read_table(f, columns=["text"]).column("text").to_pylist()
    return t


h = lambda s: hashlib.sha256(s.strip().encode()).hexdigest()
val = texts("validation")
assert len(val) >= last, f"validation has {len(val)} stories"
mine = {k: h(val[k]) for k in range(first, last)}
seen = {h(x) for x in val[:first]}
for x in texts("train"):
    seen.add(h(x))
excluded = sorted(k for k, v in mine.items() if v in seen)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
ids = [int(x) for x in open(out + ".story")]
rec = {"split": "confirm5", "source": "TinyStories validation", "stories": [first, last], "prepared_by": "tools/ts_prep.py",
       "sentences": len(ids), "stories_with_sentences": len(set(ids)), "excluded_exact_duplicate_stories": excluded,
       "excluded_sentences": sum(1 for i in ids if i in set(excluded)), "validation_stories_total": len(val),
       "files": {os.path.basename(out): sha(out), os.path.basename(out) + ".story": sha(out + ".story"), "vocab.txt (data-ts)": sha("data-ts/vocab.txt")},
       "sealed": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rule": "not opened or scored until QLM-BLOCK-PARITY-001 step 7"}
with open(os.path.join(out_dir, "SEALED.json"), "w") as f:
    json.dump(rec, f, indent=1)
for p in (out, out + ".story"):
    os.chmod(p, 0o444)
print(json.dumps({k: v for k, v in rec.items() if k != "excluded_exact_duplicate_stories"} | {"excluded_stories": len(excluded)}))
