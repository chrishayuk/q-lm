"""B4 and B5: what each command that can open a container does with an index 5 container.
usage: surfaces.py LARQL VINDEX SERVER CONTAINER ORDINARY SCRATCH OUT.json     (a missing binary is "-")
ORDINARY is a container the same binaries do understand: a command that also fails there proves nothing about version 5, and is marked.
Each command runs on its own copy, with its own HOME, no network, and no writes outside SCRATCH. A copy that a command changed is reported."""
import hashlib, json, os, re, shutil, subprocess, sys
L, V, S, NEW, OLD, T, OUT = sys.argv[1:8]; T = os.path.realpath(T); shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
open(f"{T}/w.sb", "w").write(f'(version 1)(allow default)(deny network-outbound (remote ip))(deny file-write*)(allow file-write* (subpath "{T}") (literal "/dev/null") (literal "/dev/tty") (literal "/dev/dtracehelper"))')
open(f"{T}/prompts.txt", "w").write("the cat\n"); open(f"{T}/corpus.txt", "w").write("the cat sat on the mat\n")
lql = lambda *s: [L, "lql", " ".join(s)]; C = "{C}"; O = "{O}"; use = f'USE "{C}";'
CASES = {  # reading
 "vindex3 inspect": [L, "vindex3", "inspect", C], "vindex3 inspect --verify": [L, "vindex3", "inspect", "--verify", C], "vindex3 references": [L, "vindex3", "references", C], "vindex3 ops": [L, "vindex3", "ops", C],
 "vindex3 exec": [L, "vindex3", "exec", C, "--tokens", "1,2,3"], "vindex3 observe": [L, "vindex3", "observe", C, "--record", f"{O}/r", "--tokens", "1,2"], "vindex3 sensitivity": [L, "vindex3", "sensitivity", C, "--output", f"{O}/s"],
 "vindex3 token-bank export": [L, "vindex3", "token-bank", "export", C, "--prompts", f"{T}/prompts.txt", "--output", f"{O}/b"],
 "run": [L, "run", C, "the cat", "--max-tokens", "2"], "show": [L, "show", C], "verify": [L, "verify", C], "diag": [L, "diag", C], "bench": [L, "bench", C, "--tokens", "2"], "accuracy": [L, "accuracy", C], "shannon score": [L, "shannon", "score", C, "--corpus", f"{T}/corpus.txt"],
 "shannon layer-dump": [L, "shannon", "layer-dump", C, "--out", f"{O}/d", "--corpus", f"{T}/corpus.txt"], "publish --dry-run": [L, "publish", C, "--repo", "nobody/nothing", "--dry-run"],
 "lql USE": lql(use), "lql STATS": lql(use, "STATS;"), "lql SHOW COMPONENTS": lql(use, "SHOW COMPONENTS;"), "lql SHOW TENSORS": lql(use, "SHOW TENSORS;"), "lql INFER": lql(use, 'INFER "the cat" TOP 1;'), "lql DIFF": lql(f'DIFF "{C}" "{C}";'),
 "vindex inspect": [V, "inspect", C], "vindex representations": [V, "representations", C], "vindex layers": [V, "layers", C], "vindex precision": [V, "precision", C], "vindex verify": [V, "verify", C], "vindex describe": [V, "describe", C, "operands"], "vindex diff": [V, "diff", C, "F64", "F32", "operands"],
 "server": [S, "--port", "0", C],
 # moving or listing
 "link": [L, "link", C], "link, then list": None,
 # writing
 "vindex3 represent": [L, "vindex3", "represent", C, "--output", f"{O}/w"], "vindex3 references --declare": [L, "vindex3", "references", "--declare", C], "compile": [L, "compile", "--base", C, "--output", f"{O}/w"], "slice": [L, "slice", C, "--output", f"{O}/w", "--preset", "browse"],
 "convert vindex-to-gguf": [L, "convert", "vindex-to-gguf", C, f"{O}/w.gguf"], "convert quantize fp4": [L, "convert", "quantize", "fp4", "--input", C, "--output", f"{O}/w"], "lql COMPACT": lql(use, f'COMPACT INTO VINDEX "{O}/w";'), "lql COMPILE": lql(use, f'COMPILE CURRENT INTO VINDEX "{O}/w";'),
 "vindex represent": [V, "represent", C, f"{O}/w"], "vindex export": [V, "export", C, f"{O}/w.gguf"]}
def state(d): return {os.path.relpath(os.path.join(r, f), d): hashlib.sha256(open(os.path.join(r, f), "rb").read()).hexdigest() for r, _, fs in os.walk(d) for f in fs}
def go(args, src, name):
    d = f"{T}/run"; shutil.rmtree(d, ignore_errors=True); os.makedirs(f"{d}/home"); os.makedirs(f"{d}/out"); c = f"{d}/model.vindex"; subprocess.run(["cp", "-cR", src, c], check=True); before = state(c) if src == NEW else 0
    env = {"HOME": f"{d}/home", "HF_HOME": f"{d}/home/hf", "PATH": os.environ["PATH"], "TMPDIR": d, "RAYON_NUM_THREADS": "1"}
    def call(a):
        a = [x.replace("{C}", c).replace("{O}", f"{d}/out") for x in a]
        try: r = subprocess.run(["sandbox-exec", "-f", f"{T}/w.sb", *a], capture_output=True, text=True, env=env, timeout=40, stdin=subprocess.DEVNULL); return r.returncode, r.stdout + r.stderr
        except subprocess.TimeoutExpired as e: return "still running after 40 s", (e.stdout or b"").decode() + (e.stderr or b"").decode()
    if args is None: call([L, "link", c]); code, text = call([L, "list"])
    else: code, text = call(args)
    return dict(code=code, text=text.replace(d, "").strip(), changed=src == NEW and state(c) != before, wrote=sorted(os.listdir(f"{d}/out")))
rows = {}; NAMES = re.compile(r"(declares )?version[ :=]*(Some\()?5\b|index version 5")
for name, args in CASES.items():
    if args and args[0] == "-": continue
    new, old = go(args, NEW, name), go(args, OLD, name); refused = new["code"] not in (0, "still running after 40 s")
    kind = "refused, names the version" if refused and NAMES.search(new["text"]) else "refused, another reason" if refused else "SUCCEEDED" if new["code"] == 0 else "KEEPS RUNNING"
    if "panicked" in new["text"]: kind = "PANICKED"
    if refused and old["code"] not in (0, "still running after 40 s"): kind += " (also fails on an ordinary container)"
    if new["changed"]: kind += "; CHANGED THE CONTAINER"
    if new["wrote"]: kind += f"; wrote {new['wrote']}"
    rows[name] = dict(kind=kind, new=new, old=old); print(f"{name:30} {kind}\n{'':33}{new['text'].splitlines()[-1][:170] if new['text'] else ''}")
json.dump(rows, open(OUT, "w"), indent=1)
