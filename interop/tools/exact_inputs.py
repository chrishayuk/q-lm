"""usage: exact_inputs.py STORY_INPUTS OUT"""
import json, sys
I = json.load(open(sys.argv[1])); Q = I["sequences"]; n = {"authored": 8, "random": 2, "ties": 0, "empty": 3}; out = []
for q in Q:
    if n[q["kind"]]: n[q["kind"]] -= 1; out.append(q)
json.dump({"end": I["end"], "sequences": out}, open(sys.argv[2], "w")); print(len(out), "streams", sum(len(q["ids"]) for q in out), "positions")
