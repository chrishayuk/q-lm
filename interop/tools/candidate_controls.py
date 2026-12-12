"""Controls of protocol amendment 2. usage: candidate_controls.py ARTIFACT OUT_DIR (unsealed)"""
import copy, json, os, sys
ART, OUT = sys.argv[1:3]; M0 = json.load(open(f"{ART}/manifest.json")); M0.pop("id")
def out(name, edit):
    d = f"{OUT}/{name}"; os.makedirs(d); os.symlink(os.path.abspath(f"{ART}/payloads"), f"{d}/payloads"); M = copy.deepcopy(M0); edit(M); json.dump(M, open(f"{d}/manifest.json", "w"))
D = lambda M: M["program"]["definitions"]
def window(M): next(x for x in D(M)["recent_read"]["body"] if x["op"] == "bucket")["edges"] = [0, 2]
def reversed_maps(M):  # distance d takes the map of 4 - d
    b = D(M)["recent_read"]["body"]; i = next(i for i, x in enumerate(b) if x["let"] == ["map"]); b[i]["in"] = ["maps", "ri"]
    b[i:i] = [{"let": ["last"], "op": "const", "dtype": "i64", "value": "2"}, {"let": ["ri"], "op": "sub", "in": ["last", "di"]}]
def no_interaction(M):  # its output multiplied by nothing: the products are subtracted from themselves
    b = D(M)["interact"]["body"]; i = next(i for i, x in enumerate(b) if x["let"] == ["ab"]); b[i] = {"let": ["ab0"], "op": "mul", "in": ["a", "b"]}; b.insert(i + 1, {"let": ["ab"], "op": "sub", "in": ["ab0", "ab0"]})
def old_readout(M):
    for e in M["program"]["entries"].values():
        for x in e["body"]: x.update({"in": ["@w" if a == "@readout_refit_w" else a for a in x["in"]]} if "in" in x else {})
    del M["carried"]["w"]; M["carried"]["readout_refit_w"] = "control"
out("window-of-two", window); out("maps-reversed", reversed_maps); out("no-interaction", no_interaction); out("original-readout", old_readout)
