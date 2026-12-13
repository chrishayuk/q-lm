"""A trace restricted to some stages, for comparing with a reference that records only those. usage: only.py TRACE OUT STAGE..."""
import json, os, sys
src, out, keep = sys.argv[1], sys.argv[2], set(sys.argv[3:]); os.makedirs(out)
data = open(f"{src}/data.bin", "rb").read(); o = 0; idx, chunks = [], []
for l in open(f"{src}/index.jsonl"):
    e = json.loads(l); n = e["c"] * 8
    if e["n"] in keep: idx.append(l); chunks.append(data[o:o + n])
    o += n
assert o == len(data)
open(f"{out}/data.bin", "wb").write(b"".join(chunks)); open(f"{out}/index.jsonl", "w").write("".join(idx)); print(len(idx), "records kept")
