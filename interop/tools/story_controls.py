"""Story programs that must fail the gates. usage: story_controls.py ARTIFACT OUT_DIR (unsealed)"""
import copy, json, os, sys
ART, OUT = sys.argv[1:3]; M0 = json.load(open(f"{ART}/manifest.json")); M0.pop("id")
def out(name, edit):
    d = f"{OUT}/{name}"; os.makedirs(d); os.symlink(os.path.abspath(f"{ART}/payloads"), f"{d}/payloads"); M = copy.deepcopy(M0); edit(M["program"]); json.dump(M, open(f"{d}/manifest.json", "w"))
def opening_everywhere(P):
    b = P["entries"]["step"]["body"]; i = next(i for i, x in enumerate(b) if x.get("def") == "correct"); b[i]["let"] = ["l"]; b.insert(i + 1, {"let": ["logp"], "op": "call", "def": "opening", "in": ["l", "@story_opening"]})
def not_cleared(P): e = P["entries"]["sentence_end"]; e["body"] = [x for x in e["body"] if x["op"] != "clear"]
def heads_exchanged(P):
    for x in P["definitions"]["block"]["body"]:
        if x.get("def") == "route": x["in"] = ["scores" if x["in"] == ["scores2"] else "scores2"]
    b = P["definitions"]["block"]["body"]; i = next(i for i, x in enumerate(b) if x.get("as") == "route1"); r = b.pop(i); j = next(i for i, x in enumerate(b) if x.get("as") == "address2"); b.insert(j + 1, r)
def no_redistribution(P):
    d = P["definitions"]["correct"]; d["body"] = [x for x in d["body"] if x.get("def") != "redistribute"]; d["returns"] = ["l"]; del P["definitions"]["redistribute"], P["definitions"]["class_total"]
out("opening-everywhere", opening_everywhere); out("sentence-not-cleared", not_cleared); out("heads-exchanged", heads_exchanged); out("no-redistribution", no_redistribution)
