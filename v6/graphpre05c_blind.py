"""GRAPH-PRE-05C blind reading: pairwise, anonymised, order randomised. Each item: a prompt (3 sentences) and two
6-sentence continuations X and Y from two arms; the reader answers which better CONTINUES the story (sensible new
developments that follow from what came before; penalise both restatement and drift to unrelated content), or "tie".
  pack   PAIRS N SEED -> runs/graphpre/blind/packet.md (what readers see) and key.json (never shown to readers)
         PAIRS: comma-separated armA:armB (e.g. cond:cond-doc,incr:incr-doc,cond:base)
  score  ANSWERS.json ... -> per pair of arms: wins, ties, losses (key applied), agreement between readers
    python3 v6/graphpre05c_blind.py pack cond:cond-doc,incr:incr-doc,cond:base 30 7"""
import json, os, sys
import numpy as np

D = "runs/graphpre/blind"


def load(arm):
    return {r["story"]: r for r in map(json.loads, open(f"runs/graphpre/gen-{arm}.jsonl"))}


def pack(pairs, n, seed):
    os.makedirs(D, exist_ok=True); rng = np.random.default_rng(seed)
    items, key = [], []
    for a, b in (p.split(":") for p in pairs.split(",")):
        A, B = load(a), load(b); stories = sorted(set(A) & set(B))
        for s in rng.choice(stories, min(n, len(stories)), replace=False).tolist():
            flip = bool(rng.integers(2)); x, y = (b, a) if flip else (a, b)
            items.append({"prompt": A[s]["prompt"], "X": load_cached(x)[s]["gen"], "Y": load_cached(y)[s]["gen"]})
            key.append({"X": x, "Y": y, "story": s, "pair": f"{a}:{b}"})
    order = rng.permutation(len(items))
    items = [items[i] for i in order]; key = [key[i] for i in order]
    with open(f"{D}/packet.md", "w") as f:
        f.write("# Blind reading\n\nFor each item: read the story opening, then continuations X and Y (lower-cased, "
                "tokenised text from small models; ignore spacing and punctuation artefacts). Decide which continuation "
                "better CONTINUES THIS STORY: sensible new developments that follow from the opening and from each "
                "other. Penalise restating what was already said, and penalise drifting to unrelated characters or "
                "events. If they are equally good or equally bad, answer tie.\n\n")
        for i, it in enumerate(items):
            f.write(f"## Item {i + 1}\n\n**Opening:** {' '.join(it['prompt'])}\n\n**X:** {' '.join(it['X'])}\n\n"
                    f"**Y:** {' '.join(it['Y'])}\n\n")
    os.makedirs("runs/graphpre/blindkey", exist_ok=True); json.dump(key, open("runs/graphpre/blindkey/key.json", "w"), indent=1)
    print(f"{len(items)} items -> {D}/packet.md (key runs/graphpre/blindkey/key.json)")


_cache = {}


def load_cached(arm):
    if arm not in _cache:
        _cache[arm] = load(arm)
    return _cache[arm]


def score(files):
    key = json.load(open("runs/graphpre/blindkey/key.json")); res = {}; per_reader = []
    for f in files:
        ans = json.load(open(f)); per_reader.append(ans)
        for i, k in enumerate(key):
            a, b = k["pair"].split(":"); v = ans[str(i + 1)].strip().upper()
            win = None if v == "TIE" else (k[v] == a)
            r = res.setdefault(k["pair"], [0, 0, 0])
            r[0 if win is True else 2 if win is False else 1] += 1
    for p, (w, t, l) in res.items():
        print(f"{p:18s} first arm wins {w}, ties {t}, losses {l}  (win rate excl. ties {w / max(w + l, 1):.2f})")
    if len(per_reader) > 1:
        same = np.mean([per_reader[0][str(i + 1)].upper() == per_reader[1][str(i + 1)].upper() for i in range(len(key))])
        print(f"agreement between readers 1 and 2: {same:.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        pack(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        score(sys.argv[2:])
