"""The frozen input set: token ids, one list per sequence (END last). usage: inputs.py VOCAB OUT"""
import json, random, sys
voc = open(sys.argv[1]).read().split("\n")[:-1]; ix = {w: i for i, w in enumerate(voc)}; END = len(voc)
txt = ["the dog wanted to play with the cat .", "once upon a time there was a little girl named lily .",
       "she was sad because she lost her red ball in the park .",
       "the boy and the girl went to the store and the boy bought a big cake for the girl .",
       "the cat saw the dog and the dog saw the cat .", "he said he was happy .", "yes .",
       "one day the little bird wanted to fly but it was too small to fly ."]
S = []
for t in txt:
    miss = [w for w in t.split() if w not in ix]; assert not miss, miss
    S.append(("authored", [ix[w] for w in t.split()] + [END]))
r = random.Random(20261212)
for n in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 17, 20, 24, 28, 33, 38, 44, 50, 57, 64, 72, 80]:
    S.append(("random", [r.randrange(END) for _ in range(n)] + [END]))
w = [ix[x] for x in ("the", "dog", "cat", ".", "ball", "she", "was", "a")]
for s in ([w[0]] * 20, [w[1]] * 20, [w[0], w[1]] * 15, [w[1], w[2], w[4]] * 12, w[:5] * 8, [w[0]] * 9 + [w[1]] * 9, w * 5, [w[5]] + [w[6]] * 25):
    S.append(("ties", s + [END]))
json.dump({"end": END, "sequences": [{"kind": k, "ids": s} for k, s in S]}, open(sys.argv[2], "w"))
print(len(S), "sequences", sum(len(s) for _, s in S), "positions")
