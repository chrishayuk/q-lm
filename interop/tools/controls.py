"""Programs that must fail the gates. usage: controls.py ARTIFACT OUT_DIR -> one artifact per control (unsealed)"""
import copy, hashlib, json, os, shutil, sys
import numpy as np
ART, OUT = sys.argv[1:3]; M0 = json.load(open(f"{ART}/manifest.json")); M0.pop("id")
def out(name, edit, f32=False):
    d = f"{OUT}/{name}"; os.makedirs(f"{d}/payloads"); M = copy.deepcopy(M0)
    for o in M["operands"].values():
        b = open(f"{ART}/payloads/{o['payload']}", "rb").read()
        if f32: b = np.frombuffer(b, "<f8").astype("<f4").astype("<f8").tobytes(); o["payload"] = hashlib.sha256(b).hexdigest()
        open(f"{d}/payloads/{o['payload']}", "wb").write(b)
    shutil.copy(f"{ART}/payloads/{M['vocabulary']['payload']}", f"{d}/payloads/"); edit(M); json.dump(M, open(f"{d}/manifest.json", "w"))
def current_too(M):  # append before predicting instead of after
    b = M["program"]["entries"]["step"]["body"]; a = b.pop(); i = next(i for i, x in enumerate(b) if x["op"] == "read" and x["region"] == "history"); b.insert(i, a)
D = lambda M: M["program"]["definitions"]
def ties(M): next(x for x in D(M)["route"]["body"] if x["op"] == "select")["ties"] = "highest_index"
def uniform(M):  # the kept scores replaced by equal ones: every candidate weighs the same
    b = D(M)["route"]["body"]; i = next(i for i, x in enumerate(b) if x["op"] == "take")
    later = [{**x, "in": ["equal" if y == "v" else y for y in x["in"]]} if "in" in x else x for x in b[i + 1:]]
    b[i + 1:] = [{"let": ["zero"], "op": "sub", "in": ["v", "v"]}, {"let": ["equal"], "op": "map", "func": "exp", "in": ["zero"]}] + later
out("current-word-too", current_too); out("ties-reversed", ties); out("f32-operands", lambda M: None, f32=True); out("uniform-weights", uniform)
