"""Dev binding probe (ARCH-005's items: LOC, CARRY, ATTR, UPD; dev pools and templates) for any backend spec."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lamdev as LD
bes = [(a.split("=", 1)[0], LD.load(a.split("=", 1)[1])) for a in sys.argv[1:]]  # engines first (research qlm shadows)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "arch005.py")).read()
ns = {"__name__": "x", "__file__": "v6/arch005.py"}
exec(src.split("be0 = EptrBackend")[0], ns)
items = ns["probe_items"]()
for name, be in bes:
    M = be.model if hasattr(be, "model") else be.inner.model
    res = {}
    for cls, ctx, prefix, ans, foil in items:
        ids = be.encode(" ".join(ctx) + " " + prefix); s = be.session(len(ids) + 2)
        for t in ids:
            s.push_unscored(t)
        lp = s.next_log_probs(); res.setdefault(cls, []).append(lp[M.index[ans]] - lp[M.index[foil]] > 0)
    print(name, {c: round(float(np.mean(v)), 3) for c, v in res.items()}, flush=True)
