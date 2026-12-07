"""INTEG-001: the mid-training corpora as training language for the pre-training operation selector (v6/numop.py).
Sources (no benchmark data; q-lm data/mid/public is never read):
  numC   the pre-training side's authored quantitative corpus (runs/explore/arch045-numC-train.jsonl)
  auth   the mid track's multi-author grounding stories: data/mid/authored/{a,b,e} + dev-authored (f is held out for dev)
  m001   the mid track's MATH-001 generated stories (data/mid/math001/train.jsonl), depth <= 3
  mcl    MidCorpus v0.2 learner language renderings with a scalar numeric answer
    python3 v6/integ_corpus.py OUT.jsonl SOURCES(comma) [CAP_PER_SOURCE]"""
import json
import os
import random
import sys

QLM = os.path.expanduser("~/chris-source/esoteric/q-lm/data/mid")
MC = os.path.expanduser("~/chris-source/training-corpus/midtrain/data/v0.2/learner/language.jsonl")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


def source(name):
    if name == "numC":
        for d in map(json.loads, open(os.path.join(ROOT, "runs/explore/arch045-numC-train.jsonl"))):
            yield d["text"], float(d["answer"])
    elif name == "auth":
        for s in ("authored/a", "authored/b", "authored/e", "dev-authored"):
            for d in map(json.loads, open(os.path.join(QLM, s, "items.jsonl"))):
                if num(d["answer"]) is not None:
                    yield d["text"], num(d["answer"])
    elif name == "authf":
        for d in map(json.loads, open(os.path.join(QLM, "authored/f/items.jsonl"))):
            if num(d["answer"]) is not None:
                yield d["text"], num(d["answer"])
    elif name == "m001":
        for d in map(json.loads, open(os.path.join(QLM, "math001/train.jsonl"))):
            if d["depth"] <= 3 and num(d["answer"]) is not None:
                yield " ".join(d["lines"]), num(d["answer"])
    elif name == "mcl":
        for d in map(json.loads, open(MC)):
            a = d["answer"]
            if isinstance(a, (int, float)) and not isinstance(a, bool):
                yield d["text"], float(a)


if __name__ == "__main__":
    out, srcs = sys.argv[1], sys.argv[2].split(",")
    cap = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
    rows = []
    for s in srcs:
        xs = list(source(s)); random.Random(0).shuffle(xs)
        rows += xs[:cap]; print(s, len(xs[:cap]))
    random.Random(1).shuffle(rows)
    with open(out, "w") as f:
        for t, a in rows:
            f.write(json.dumps({"text": t, "answer": a}) + "\n")
