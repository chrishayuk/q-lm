"""S2-joint coverage (plan revision 2): for each token of generated sequences, what the block's
attention found, joined with the judge's break marks (tools/gen_breaks.py --dump).

Per token: the context's novelty, the number of reads, their total weight (alpha), and whether any
read's evidence supports the generated token (C2[(a, b)][y] > 0). Reported for novel and familiar
contexts, and for break and non-break tokens.

    <qlm venv python> -E -P v5/s2_coverage.py DIR N ARM SEQUENCES.txt TOKENS.jsonl
Prototype status: analysis or report; what S2-joint's attention found, joined with judge break marks; no qlm engine
use.
"""
import collections, json, os, re, sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "v2"))
sys.path.insert(0, here)
import core, s2joint  # noqa: E402

d, n, arm, seqf, tokf = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
s2joint.EMBED = sys.argv[6] if len(sys.argv) > 6 else None  # the emb arms' embedding .npz
core.setup(d, n)
hard, C, _ = core.learn(np.arange(core.V), 256, 1)
uni = collections.Counter(w for s in core.enc for w in s + [core.END])
N = sum(uni.values())
p_uni = lambda w: (uni[w] + 0.01) / (N + 0.01 * (core.V + 1))  # composite's Model(None, enc).p_uni
blk = s2joint.Block(core.enc, core.V, arm, hard, p_uni, core.wid)
text = open(seqf).read()
seqs = [x.strip().split() for x in re.split(r"\n## story \d+\n", text)[1:] if x.strip()]
toks = [json.loads(l) for l in open(tokf)]
by = collections.defaultdict(lambda: [0, 0, 0.0, 0, 0])  # tokens, with a read, total mass, reads, supported
for r in toks:
    s = seqs[r["seq"]]
    ids = [core.wid[w] for w in s] + [core.END]
    t = r["t"]
    prefix, y = ids[:t], ids[t]
    a, reads = blk.reads(prefix)
    if getattr(blk, "multi", False):  # several heads: coverage counts a read from any of them
        reads = [(w_, b) for r in reads for b, w_ in r]
    elif blk.native:
        reads = [(w_, b) for b, w_ in reads]
    supported = any(blk.s2.C2[(a, b)].get(y, 0) > 0 for _, b in reads)
    for key in (("novel" if r["novel"] else "familiar"), ("novel, break" if r["novel"] and r["bits"] > 12 else "novel, no break" if r["novel"] else "familiar, " + ("break" if r["bits"] > 12 else "no break"))):
        e = by[key]
        e[0] += 1
        e[1] += bool(reads)
        e[2] += sum(w_ for w_, _ in reads)
        e[3] += len(reads)
        e[4] += supported
print(f"{os.path.basename(seqf)} ({arm}): addressing coverage by context")
print("group | tokens | with any read | mean reads | mean attention mass | a read supports the generated token")
for k in ("novel", "familiar", "novel, break", "novel, no break", "familiar, break", "familiar, no break"):
    e = by[k]
    if e[0]:
        print(f"{k} | {e[0]} | {e[1] / e[0]:.1%} | {e[3] / e[0]:.2f} | {e[2] / e[0]:.3f} | {e[4] / e[0]:.1%}")
