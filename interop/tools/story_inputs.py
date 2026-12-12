"""Constructed stories: token ids, END closing every sentence, one list per story. usage: story_inputs.py INPUTS OUT (the authored sentences are those of INPUTS)"""
import json, random, sys
I = json.load(open(sys.argv[1])); END = I["end"]; A = [q["ids"][:-1] for q in I["sequences"] if q["kind"] == "authored"]; r = random.Random(20261213)
T = [[A[i] for i in o] for o in ([1, 0, 2], [1, 2, 4, 3], [7, 5, 6, 5], [6, 6, 6, 6, 6], [4, 4, 4], [3, 0, 1, 2, 7], [5, 2], [2, 2, 5, 1])]
S = [("authored", t) for t in T] + [("random", [[r.randrange(END) for _ in range(r.randrange(1, 14))] for _ in range(k)]) for k in (2, 3, 5, 8)]
S += [("ties", [[A[0][0]] * 9, [A[0][0], A[0][1]] * 5, [A[0][1]] * 7]), ("empty", [[], A[0], [], [], A[2], A[5]]), ("empty", [[], []]), ("empty", [A[6], [], A[6]])]
json.dump({"end": END, "sequences": [{"kind": k, "ids": [x for s in t for x in s + [END]]} for k, t in S]}, open(sys.argv[2], "w"))
print(len(S), "stories", sum(len(s) + 1 for _, t in S for s in t), "positions")
