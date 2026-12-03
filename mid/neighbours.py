"""Nearest training-vocabulary words, in a base's `ein` space, of the words only held-out phrasings use."""
import json, sys, os, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learn import Base, load
path = sys.argv[1]
man = json.load(open(os.path.join(path, "manifest.json")))
b = Base(path, expect=man["checkpoint_id"])
pool = load("data/mid/math001/train.jsonl")[:4000]
seen = sorted(set(t for p in pool for u in p["units"] for t in u.split() if b.has(t)))
import numpy as np
M = np.stack([b.vec(w) for w in seen])
for w in sys.argv[2].split(","):
    if not b.has(w):
        print(w, "not in base"); continue
    s = M @ b.vec(w); o = np.argsort(-s)[:5]
    print(f"{w:8s}", "  ".join(f"{seen[i]}({s[i]:.2f})" for i in o))
