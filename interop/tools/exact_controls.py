"""Controls of protocol amendment 3. usage: exact_controls.py ARTIFACT OUT_DIR (unsealed)"""
import copy, json, os, sys
ART, OUT = sys.argv[1:3]; M0 = json.load(open(f"{ART}/manifest.json")); M0.pop("id")
def out(name, edit):
    d = f"{OUT}/{name}"; os.makedirs(d); os.symlink(os.path.abspath(f"{ART}/payloads"), f"{d}/payloads"); M = copy.deepcopy(M0); edit(M["program"]["definitions"]); json.dump(M, open(f"{d}/manifest.json", "w"))
def packed_backwards(D):  # length 2: newest highest
    b = D["predict"]["body"]; m = next(x for x in b if x["let"] == ["m2"]); k = next(x for x in b if x["let"] == ["k2"]); m["in"] = ["t1", "u2"]; k["in"] = ["t2", "m2"]
def zero_mass(D): D["interpolate"]["returns"] = ["a"]
def discount(D): next(x for x in D["interpolate"]["body"] if x["let"] == ["D"])["value"] = "0.7"
out("packed-backwards", packed_backwards); out("unknown-is-zero", zero_mass); out("discount-0.7", discount)
