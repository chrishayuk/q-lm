"""AGENTS.md audit aid: no module on a Q-LM model path imports a neural-network framework or loads neural weights.
Framework independence does NOT establish architectural compliance (see AGENTS.md); this only catches dependencies.
Model path: v5/hmm.py, v6/ (except the listed comparator/judge scripts), and the engine's Rust crates.
Usage: python3 tools/check_arch.py [engine_dir]; exits 1 on a violation.
Also checks that every v5/, v6/ and tools/ Python file's module docstring has a `Prototype status:` line
(AGENTS.md, code placement; inventory: docs/architecture/prototype-inventory.md).
Prototype status: analysis or report; audit: neural dependencies on the model path; prototype-status tags; no qlm
engine use."""
import ast, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(os.environ.get("QLM_ENGINE", "~/chris-source/qlm"))
# neural comparators and external judges (allowed to use neural frameworks; never feed Q-LM models)
COMPARATORS = {"v6/gen001.py", "v6/gen_temp.py", "v6/story001.py", "v6/parity_analysis.py", "v6/gen_night.py", "v6/tf_temp.py", "v6/story_gen_night.py", "v6/tf_cache_night.py", "v6/tf_trigger_night.py", "v6/gen_bind_score.py", "v6/gen_bind_tf.py", "v6/tf_memory_h1k4.py"}  # parity_analysis: reads transformer .pt sizes for the comparison
PY = re.compile(r"^\s*(import|from)\s+(torch|jax|flax|tensorflow|keras|transformers|sentence_transformers)\b|torch\.load|\.pt[\"']", re.M)
RS = re.compile(r"\b(tch|candle[_-]\w*|burn|tensorflow|ort|onnxruntime|tract[_-]\w*)\b\s*=")
bad = []
for d in ("v5", "v6"):
    for f in sorted(os.listdir(os.path.join(ROOT, d))):
        rel = f"{d}/{f}"
        if f.endswith(".py") and rel not in COMPARATORS and PY.search(open(os.path.join(ROOT, rel)).read()):
            bad.append(rel)
if os.path.isdir(ENGINE):
    for dp, _, fs in os.walk(ENGINE):
        if "target" in dp.split(os.sep) or ".git" in dp:
            continue
        for f in fs:
            if f == "Cargo.toml" and RS.search(open(os.path.join(dp, f)).read()):
                bad.append(os.path.relpath(os.path.join(dp, f), ENGINE))
print("neural dependencies on the Q-LM model path:", bad or "none")
# every prototype, harness, analysis, comparator and utility names its role and engine module (AGENTS.md)
TAG = re.compile(r"^Prototype status: ", re.M)
untagged = []
for d in ("v5", "v6", "tools"):
    for f in sorted(os.listdir(os.path.join(ROOT, d))):
        if f.endswith(".py"):
            doc = ast.get_docstring(ast.parse(open(os.path.join(ROOT, d, f)).read()), clean=False)
            if not doc or not TAG.search(doc):
                untagged.append(f"{d}/{f}")
print("Python files without a 'Prototype status:' line in the module docstring:", untagged or "none")
sys.exit(1 if bad or untagged else 0)
