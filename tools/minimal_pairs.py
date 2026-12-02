"""QLM-LINGUISTIC-001 minimal pairs (docs/qlm-linguistic-001-plan.md): deterministic templates,
TinyStories vocabulary only. Writes data-ts-mp/pairs.jsonl (one pair per line) and lays out
data-ts-mp/ so composite.py scores the pair sentences:
- dev 0-999: real development sentences (they fit the mixture weights, as usual);
- dev 1000-: the pair sentences (correct, then incorrect, for each pair), in the scored rows;
- then real development sentences up to 7,500 lines (the admission gate samples 3000-7000).

    python3 -I tools/minimal_pairs.py
Prototype status: data preparation; minimal-pair templates and data-ts-mp layout; no qlm engine use.
"""
import itertools, json, os

NOUNS = [("dog", "dogs"), ("cat", "cats"), ("bird", "birds"), ("boy", "boys"), ("girl", "girls"),
         ("bunny", "bunnies"), ("friend", "friends"), ("kid", "kids"), ("duck", "ducks"), ("frog", "frogs")]
ADJ = ["happy", "sad", "hungry", "tired", "big", "small"]
OBJ = ["ball", "toy", "book", "cake", "hat"]
VERBS = [("play", "played"), ("jump", "jumped"), ("run", "ran"), ("eat", "ate"), ("help", "helped"),
         ("dance", "danced"), ("sing", "sang"), ("swim", "swam")]
DISTRACT_PL = ["trees", "flowers", "children"]
DISTRACT_SG = ["tree", "park", "garden"]

pairs = []


def add(kind, dist, good, bad):
    pairs.append({"kind": kind, "distance": dist, "good": good, "bad": bad})


for (sg, pl), adj in itertools.product(NOUNS, ADJ):
    for be_sg, be_pl in (("is", "are"), ("was", "were")):
        add("agreement, adjacent", 1, f"the {sg} {be_sg} {adj} .", f"the {sg} {be_pl} {adj} .")
        add("agreement, adjacent", 1, f"the {pl} {be_pl} {adj} .", f"the {pl} {be_sg} {adj} .")
for i, ((sg, pl), adj) in enumerate(itertools.product(NOUNS, ADJ)):
    dpl, dsg = DISTRACT_PL[i % 3], DISTRACT_SG[i % 3]
    add("agreement, prepositional phrase (distractor)", 4, f"the {sg} near the {dpl} is {adj} .", f"the {sg} near the {dpl} are {adj} .")
    add("agreement, prepositional phrase (distractor)", 4, f"the {pl} near the {dsg} are {adj} .", f"the {pl} near the {dsg} is {adj} .")
for i, ((sg, pl), adj) in enumerate(itertools.product(NOUNS, ADJ)):
    osg, opl = NOUNS[(i + 3) % len(NOUNS)]
    add("agreement, relative clause (distractor)", 9, f"the {sg} that played with the {opl} in the garden is {adj} .",
        f"the {sg} that played with the {opl} in the garden are {adj} .")
    add("agreement, relative clause (distractor)", 9, f"the {pl} that played with the {osg} in the garden are {adj} .",
        f"the {pl} that played with the {osg} in the garden is {adj} .")
for (sg, pl), obj in itertools.product(NOUNS, OBJ):
    add("has / have", 1, f"the {sg} has a {obj} .", f"the {sg} have a {obj} .")
    add("has / have", 1, f"the {pl} have a {obj} .", f"the {pl} has a {obj} .")
for subj, (base, past) in itertools.product(["she", "he", "they", "the girl", "the boy"], VERBS):
    add("verb form after wanted to", 1, f"{subj} wanted to {base} .", f"{subj} wanted to {past} .")
for subj, (obj_pron, subj_pron), obj in itertools.product(["he", "she", "mom", "the boy", "the girl"], [("her", "she"), ("him", "he")], OBJ):
    add("pronoun case after gave", 1, f"{subj} gave {obj_pron} a {obj} .", f"{subj} gave {subj_pron} a {obj} .")

vocab = set(open("data-ts/vocab.txt").read().split())
for p in pairs:
    for s in (p["good"], p["bad"]):
        bad = [w for w in s.split() if w not in vocab]
        assert not bad, (s, bad)
        assert len(p["good"].split()) == len(p["bad"].split())
assert 2 * len(pairs) <= 2000, "the pair sentences must fit in the scored rows (1000-2999)"

os.makedirs("data-ts-mp/v2", exist_ok=True)
for f in ("vocab.txt", "train.txt", "train.txt.story"):
    if not os.path.exists(f"data-ts-mp/{f}"):
        os.symlink(f"../data-ts/{f}", f"data-ts-mp/{f}")
dev = open("data-ts/dev.txt").read().split("\n")
lines = dev[:1000] + [s for p in pairs for s in (p["good"], p["bad"])]
lines += dev[1000:1000 + (7500 - len(lines))]
open("data-ts-mp/dev.txt", "w").write("\n".join(lines) + "\n")
open("data-ts-mp/dev.txt.story", "w").write("\n".join(str(-(i + 1)) for i in range(len(lines))) + "\n")
with open("data-ts-mp/pairs.jsonl", "w") as f:
    for k, p in enumerate(pairs):
        p["good_row"], p["bad_row"] = 1000 + 2 * k, 1001 + 2 * k
        f.write(json.dumps(p) + "\n")
from collections import Counter
print(f"{len(pairs)} pairs: " + ", ".join(f"{k} {v}" for k, v in Counter(p['kind'] for p in pairs).items()))
