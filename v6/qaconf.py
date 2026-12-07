"""ARCH confirmation (2026-12-07 13:47 window): generative QA on HELD-OUT stories (devprompts-v2 rows >= 400, TinyStories
validation 11,000-11,999, disjoint from training and from the generation prompts) in a HELD-OUT frame
("Passage: ...Question: ...?\\nAnswer:", BENCH's bAbI frame, never in the QA component). Questions: v6/qacorpus.py's
generator on those stories (--full). Greedy generation and literal exact match as v6/babigen.py.
    python3 v6/qaconf.py DOCS.txt ARM=SPEC ..."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lamdev as LD
from babigen import generate

docs, cur = [], []
for line in open(sys.argv[1]):
    line = line.strip(); cur.append(line)
    if line.startswith(("answer :", "a :")):
        docs.append(cur); cur = []
    elif len(cur) > 1 and cur[-2].endswith("?"):
        cur = []
items = []
for d in [d for d in docs if len(d) >= 3 and " : " in d[-2]]:
    q = d[-2].split(" : ", 1)[1].replace(" ?", "?"); a = d[-1].split(" : ", 1)[1]
    kind = "where" if q.startswith("where") else "feel" if q.startswith("how") else "who" if q.startswith("who") else "what"
    items.append(("".join(s + "\n" for s in d[:-2]), q[0].upper() + q[1:], a, kind))
for arm in sys.argv[2:]:
    name, spec = arm.split("=", 1); be = LD.load(spec); hit = {}
    for p, q, a, k in items:
        g = generate(be, f"Passage: {p}Question: {q}\nAnswer:")
        hit.setdefault(k, []).append(g == " " + a)
    tot = sum(sum(v) for v in hit.values()) / len(items)
    print(name, f"n {len(items)} all {tot:.3f}", {k: f"{sum(v) / len(v):.2f}/{len(v)}" for k, v in hit.items()}, flush=True)
