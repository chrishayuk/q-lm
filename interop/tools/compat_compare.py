"""B1 and B2: are the two builds' facts the same? usage: compat_compare.py BASE.json BRANCH.json. Also runs its own controls."""
import copy, json, sys
def diff(a, b): return [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
A, B = (json.load(open(p)) for p in sys.argv[1:3]); d = diff(A, B)
print(len(A), "facts,", sum("/file/" in k for k in A), "files,", sum("values" in v for v in A.values()), "executions; different:", len(d)); [print("  ", k, A.get(k), B.get(k)) for k in d[:20]]
refused = {k: v for k, v in A.items() if v.startswith(("refused", "open", "panicked"))}; print(len(refused), "refusals on both:"); [print("  ", k, v[:140]) for k, v in refused.items()]
for what, pick in (("a changed file", "/file/"), ("a changed logit", "/stepped")):
    c = copy.deepcopy(B); k = next(k for k in c if pick in k and not c[k].startswith("refused")); c[k] = c[k][:-1] + ("0" if c[k][-1] != "0" else "1"); assert diff(A, c) != d, what; print("control noticed:", what, "in", k)
print("B1 B2", "PASS" if not d else "FAIL"); sys.exit(bool(d))
