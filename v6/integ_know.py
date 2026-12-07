"""INTEG-001 knowledge capability: implicit quantities retrieved from an associative fact memory.

Memory. Read from a plain-text fact corpus (v6/integ_facts.txt, authored general knowledge: units of time, length,
mass, volume, money, counts of parts; written without reading benchmark items). For every fact sentence, every number
in it and every unordered pair of its content words is counted. A pair's constant is the number it co-occurs with,
kept only when it is consistent (purity >= 0.75 over at least 2 sentences). This is a co-occurrence associative memory:
nothing is a parsing rule for a unit.

Retrieval. When a document contains both words of a pair (in any sentences), the constant becomes an extra quantity
record (flag "know", sentence = where the later of the two words occurs) that the operation selector can use like a
stated quantity. The selector learns, from data, when a retrieved constant takes part in the computation; the features
add the record's provenance (know / stated) to the operation features.

    python3 v6/integ_know.py build FACTS.txt OUT.json
    python3 v6/integ_know.py train MEM.json CORPUS.jsonl OUT.npz [--d3]
    python3 v6/integ_know.py eval MODEL.npz MEM.json SRC... (env DEPTH)"""
import collections
import itertools
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numop  # noqa: E402

STOP = numop.FUNC | {"there", "in", "one", "every", "each", "per", "makes", "make", "equal", "equals", "same", "as",
                     "than", "how", "many", "much", "all", "its", "their", "this", "that", "into", "from", "about"}


def content(ws):
    return [w for w in ws if w.isalpha() and w not in STOP and numop.numval(w) is None]


def stem(w):
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def build(facts, out):
    cnt = collections.defaultdict(collections.Counter)
    for line in open(facts):
        line = line.strip().lower()
        if not line or line.startswith("#"):
            continue
        toks = numop.TOK.findall(line)
        nums = [numop.numval(t) for t in toks if numop.numval(t) is not None and t not in ("one", "a")]
        ws = sorted({stem(w) for w in content(toks)})
        for v in nums:
            for p in itertools.combinations(ws, 2):
                cnt[p][v] += 1
    mem = {}
    for p, c in cnt.items():
        v, k = c.most_common(1)[0]
        tot = sum(c.values())
        if k >= 2 and k / tot >= 0.75:
            mem["|".join(p)] = v
    json.dump(mem, open(out, "w"), indent=0, sort_keys=True)
    print(len(mem), "pairs")


class KDoc(numop.Doc):
    def __init__(self, text, mem):
        super().__init__(text)
        where = {}
        for si, s in enumerate(self.sents):
            for w in s:
                where[stem(w)] = si
        stated = {r["v"] for r in self.recs}
        added = {}
        for key, v in mem.items():
            a, b = key.split("|")
            if a in where and b in where and v not in stated and v not in added:
                added[v] = max(where[a], where[b])
        for v, si in sorted(added.items()):
            self.recs.append({"v": float(v), "s": si, "j": -1, "unit": "", "word": False, "know": True})

    def rec_feats(self, op, role, r):
        return super().rec_feats(op, role, r) + [numop._h("know", op, role, bool(r.get("know")))]


def _patch(mem):
    """numop.train / evaluate construct numop.Doc; route them through KDoc with this memory."""
    numop.Doc = lambda text: KDoc(text, mem)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2], sys.argv[3])
    elif cmd == "train":
        mem = json.load(open(sys.argv[2]))
        _patch(mem)
        numop.train(sys.argv[3], sys.argv[4], depth=3 if "--d3" in sys.argv else 2)
    elif cmd == "eval":
        mem = json.load(open(sys.argv[3]))
        _patch(mem)
        for s in sys.argv[4:]:
            numop.evaluate(sys.argv[2], s, depth=int(os.environ.get("DEPTH", 2)))
