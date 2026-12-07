"""Dev diagnostic (ARCH-033): GENERATIVE bAbI on the validation split (disjoint from the test split BENCH scores), with
BENCH's prompt, greedy decoding and stop strings ("\\n", "Passage:"), replicating qlm_bench.lm.BackendLM.generate.
Reports exact match against " answer" (literal, as the harness compares) and stripped, plus the first generations.
    python3 v6/babigen.py ARM=SPEC ... [--tasks 1,2,3] [--n 100]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lamdev as LD
args = [a for a in sys.argv[1:] if "=" in a and not a.startswith("--")]
n = int(dict(a.split("=") for a in sys.argv[1:] if a.startswith("--n=")).get("--n", 100))
src = os.path.expanduser("~/chris-source/qlm-bench-artifacts/babi-where-valid.jsonl")
rows = [json.loads(l) for l in open(src)] if __name__ == "__main__" else []
by = {t: [r for r in rows if r["task"] == t][:n] for t in (1, 2, 3)}
UNTIL = ["\n", "Passage:"]


def generate(be, ctx_text, max_gen=16):
    ctx = be.encode(ctx_text)
    stops = [x for x in (be.encode(u) for u in UNTIL) if x]
    s = be.session(len(ctx) + max_gen + 1)
    for t in ctx:
        s.push_unscored(t)
    gen = []
    for _ in range(max_gen):
        t = int(np.argmax(s.next_log_probs())); gen.append(t); s.push_unscored(t)
        hit = next((x for x in stops if gen[-len(x):] == x), None)
        if hit:
            gen = gen[:-len(hit)]; break
        if any(u in be.decode(gen) for u in UNTIL):
            break
    a, b = be.decode(list(ctx)), be.decode(list(ctx) + gen)  # as qlm_bench.lm.BackendLM.continuation_text
    text = b[len(a):] if b.startswith(a) else be.decode(gen)
    for u in UNTIL:
        text = text.split(u)[0]
    return text


if __name__ != "__main__":
    args = []
for arm in args:
    name, spec = arm.split("=", 1); be = LD.load(spec); res = {}; ex = []
    for t, rs in by.items():
        lit = strip = 0
        for r in rs:
            g = generate(be, f"Passage: {r['passage']}Question: {r['question']}\nAnswer:")
            lit += g == " " + r["answer"]; strip += g.strip().lower() == r["answer"].lower()
            if len(ex) < 6:
                ex.append((r["answer"], g))
        res[t] = (lit / len(rs), strip / len(rs))
    print(name, " ".join(f"task{t} lit {a:.3f} strip {b:.3f}" for t, (a, b) in res.items()), "|", ex, flush=True)
