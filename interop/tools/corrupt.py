"""G6: every corruption is refused, each for its own reason. usage: corrupt.py PORTABLE_BIN ARTIFACT SCRATCH
Edits to a manifest are re-sealed (a consistent id), except where the id itself is what is tested: the check behind the seal must catch them."""
import copy, json, os, shutil, subprocess, sys
BIN, ART, T = sys.argv[1:4]; M0 = json.load(open(f"{ART}/manifest.json")); shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
def case(name, want, edit=None, files=None, seal=True):
    d = f"{T}/c"; shutil.rmtree(d, ignore_errors=True); os.makedirs(f"{d}/payloads")
    for f in os.listdir(f"{ART}/payloads"): os.link(f"{ART}/payloads/{f}", f"{d}/payloads/{f}")
    M = copy.deepcopy(M0)
    if edit: edit(M)
    json.dump(M, open(f"{d}/manifest.json", "w"))
    if edit and seal:
        r = subprocess.run([BIN, "seal", f"{d}/manifest.json"], capture_output=True, text=True)
        if r.returncode: return done(name, want, r)
    if files: files(d)
    return done(name, want, subprocess.run([BIN, "inspect", d], capture_output=True, text=True))
bad = 0; n = 0
def done(name, want, r):
    global bad, n; n += 1; e = r.stderr.strip(); ok = (r.returncode != 0 and want in e) if want else r.returncode == 0; bad += not ok
    print("ok  " if ok else "BAD ", name, "->", (e or "admitted")[:170])
def rewrite(d, pid, f):
    p = f"{d}/payloads/{pid}"; b = bytearray(open(p, "rb").read()); os.unlink(p)  # unlink: the original is hard-linked
    b = f(b)
    if b is not None: open(p, "wb").write(b)
def flip(b): b[len(b) // 2] ^= 1; return b
case("unchanged", "")
for o, v in list(M0["operands"].items()): case(f"flipped bit in {o}", "does not match its SHA-256", files=lambda d, p=v["payload"]: rewrite(d, p, flip))
one = next(iter(sorted(set(M0["operands"]) - set(M0["carried"])))); pay = M0["operands"][one]["payload"]; carried = next(iter(M0["carried"])); D = M0["program"]["definitions"]
case("truncated payload", "does not match its SHA-256", files=lambda d: rewrite(d, pay, lambda b: b[:-8])); case("missing payload", "No such file", files=lambda d: rewrite(d, pay, lambda b: None))
case("edited vocabulary", "does not match its SHA-256", files=lambda d: rewrite(d, M0["vocabulary"]["payload"], lambda b: b.replace(b"a", b"b", 1)))
case("edited manifest, old id", "does not match its id", lambda M: M["vocabulary"].update(end=3), seal=False); case("no id", "has no id", lambda M: M.pop("id"), seal=False)
case("another format version", "is not qlm-portable-experiment/0", lambda M: M.update(format="qlm-portable-experiment/1")); case("notice removed", "notice", lambda M: M.update(notice="A VINDEX3 container."))
case("unknown field: manifest", "unknown field", lambda M: M.update(hint=1)); case("unknown field: operand", "unknown field", lambda M: M["operands"][one].update(hint=1)); case("unknown field: region", "unknown field", lambda M: M["program"]["regions"]["history"].update(hint=1))
body = lambda M: M["program"]["definitions"]["weighted_read"]["body"]
case("unknown field: operation", "unknown field", lambda M: body(M)[0].update(hint=1)); case("unknown operation", "unknown variant", lambda M: body(M)[0].update(op="fblock"))
case("unknown entry", "is not defined", lambda M: M["program"]["entries"].update(extra=M["program"]["entries"]["step"])); case("unknown reset rule", "reset", lambda M: M["program"]["regions"]["history"].update(reset="story"))
case("undeclared operand used", "is not declared", lambda M: M["operands"].pop(one)); case("operand unaccounted for", "neither read by the program nor listed", lambda M: M["carried"].pop(carried))
case("carried operand that is used", "listed as carried, but", lambda M: M["carried"].update({one: "not needed"})); case("carried operand not declared", "is not declared", lambda M: M["carried"].update(ghost="x"))
case("unused definition", "never called", lambda M: M["program"]["definitions"].update(ghost=D["weighted_read"]))
case("wrong shape, same size", "statement", lambda M: M["operands"]["eq1"].update(shape=M["operands"]["eq1"]["shape"][::-1])); case("wrong size", "bytes, not", lambda M: M["operands"]["a_map"].update(shape=[65, 63]))
case("f32 operand under an f64 contract", "must be written as a cast", lambda M: M["operands"][one].update(dtype="f32"))
case("f32 and f64 mixed without a cast", "must be written as a cast", lambda M: next(x for x in M["program"]["definitions"]["readout"]["body"] if x["op"] == "const").update(dtype="f32"))
case("integer used as a real", "integer where a real", lambda M: next(x for x in M["program"]["definitions"]["weighted_read"]["body"] if x["op"] == "contract").update({"in": ["nodes", "rows"]}))
case("undefined name", "is not defined", lambda M: body(M)[0].update({"in": ["nothing", "idx"]})); case("name defined twice", "defined twice", lambda M: body(M)[1].update({"let": ["nodes"]}))
case("definition that calls itself", "too deeply", lambda M: body(M).insert(0, {"let": ["z"], "op": "call", "def": "weighted_read", "in": ["table", "history", "idx", "w"]}))
case("definition reaching an operand directly", "must be a parameter", lambda M: body(M)[0].update({"in": ["@eq1", "idx"]}))
case("state never written", "never written", lambda M: M["program"]["entries"]["step"]["body"].pop()); case("observed stage that does not exist", "no value at", lambda M: M["program"]["observe"].update(ghost="predict/ghost"))
case("not a number", "is not a", lambda M: next(x for x in M["program"]["definitions"]["readout"]["body"] if x["op"] == "const").update(value="NaN"))
assert json.load(open(f"{ART}/manifest.json")) == M0; shutil.rmtree(T); print(f"G6 {'PASS' if not bad else 'FAIL'}: {n - 1} corruptions, {bad} wrong outcomes"); sys.exit(bool(bad))
