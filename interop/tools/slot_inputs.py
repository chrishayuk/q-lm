"""Authored probe inputs for QLM-VINDEX-003 stage G-b: spans with the label token, the question token and pronouns, so the slot stage's
condition path and label rules run. Qualification probes only, never training text. usage: slot_inputs.py CHECKPOINT OUT.json"""
import json, sys
CK, OUT = sys.argv[1:3]
words = open(f"{CK}/vocab.txt").read().split("\n"); ids = {w: i for i, w in enumerate(words) if w}
END = 8525
TEXTS = [
    "mary went to the kitchen . she took the apple . where is mary ? answer : kitchen .",
    "name : tom . tom has a red ball . he gave it to sue . who has the ball ?",
    "she smiled . lily was happy . lily went to the garden . where did lily go ?",
    "the dog ran to the park . it saw a cat . where is the dog ? the dog is in the park .",
    "question : where did ben go ? ben went to the shop . he bought some bread .",
    "what did tom find ? answer : tom found a box . it was big .",
    "anna has a cat . the cat is small . what does anna have ? anna has a cat . where is the cat ?",
    "place : school . sam went to school . he met his friend . who did sam meet ?",
]
seqs = []
for t in TEXTS:
    out = []
    for w in t.split():
        if w not in ids: sys.exit(f"not in the vocabulary: {w!r}")
        out.append(ids[w])
        if w in (".", "?"): out.append(END)
    seqs.append({"kind": "authored-slot-probe", "ids": out})
json.dump({"end": END, "sequences": seqs}, open(OUT, "w"))
n = sum(len(q["ids"]) for q in seqs); flat = [t for q in seqs for t in q["ids"]]
print(f"{len(seqs)} streams, {n} positions; ':' {flat.count(21)}, '?' {flat.count(23)}, pronouns {sum(flat.count(p) for p in [3246, 6392, 3635, 7498, 3339, 3304, 7489])}, END {flat.count(END)}")
