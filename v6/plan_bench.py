"""EXPLORATORY (2026-12-06): the engine's compiled read plan (BlockModel.read_plan, qlm branch engine/heads-context)
for cooperative fitting of read parameters, on the H2xL engine checkpoint. Checks: plan states and credit equal uncached
native execution bit for bit (BlockModel.states, read_grads) and the numpy research model (v6/gen003.py) to 1e-12.
Times one objective evaluation (states + readout credit + read-parameter credit): plan vs uncached native vs numpy
(precomputed sparse operators), on dev 0-999 and the 30k training sentences; records load average and memory.
Usage: QLM_REPR=<engine with read_plan> python3 v6/plan_bench.py [--train]"""
import json, os, sys, time, resource

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))
TRAIN = "--train" in sys.argv  # read before gen003's import, which rewrites sys.argv
import storygen as sg  # noqa: E402
import gen003 as G3  # noqa: E402

D = G3.D
m = sg.qlm.BlockModel(sg.FRS + "-open-g3H2xL")
th = G3.theta("H2xL")
W = np.ascontiguousarray(G3.WF)
out = {"load_average_at_start": os.getloadavg(), "cpus": os.cpu_count()}
splits = [("dev0-999", G3.F_fit, G3.SRC["fit"])] + ([("train30k", G3.F_ro, G3.SRC["ro"])] if TRAIN else [])
for name, Ff, src in splits:
    seqs = [list(map(int, s)) for s in src]
    r = {"positions": int(sum(map(len, seqs)))}
    t0 = time.time()
    plan = m.read_plan(seqs)
    r["compile_s"] = time.time() - t0
    r["plan_bytes"] = plan.bytes

    def credit(X, y):
        f, g = G3.qlm.linear_nll_grad_input(np.ascontiguousarray(X), np.asarray(y), W, 0, 2 * D)
        return f, np.ascontiguousarray(np.asarray(g)[:, D:])

    def ev_plan():
        X, y = plan.states(m)
        f, g = credit(X, y)
        return np.asarray(X), plan.grads(m, g)

    def ev_native():
        X, y = m.states(seqs)
        f, g = credit(X, y)
        return np.asarray(X), m.read_grads(seqs, g)

    F = Ff()

    def ev_numpy():
        X = G3.X_of(F, th)
        f, g = credit(X, F["y"])
        return X, {"values": F["A"].T @ g, "context": F["HCX"].T @ g, "heads": [{"values": F["A2"].T @ g}]}

    res = {}
    for k, fn in (("plan", ev_plan), ("native_uncached", ev_native), ("numpy_sparse", ev_numpy)):
        ts = []
        for _ in range(3):
            t0 = time.time()
            res[k] = fn()
            ts.append(time.time() - t0)
        r[f"{k}_s_per_eval"] = min(ts)
    (Xp, Gp), (Xn, Gn), (Xr, Gr) = res["plan"], res["native_uncached"], res["numpy_sparse"]
    r["plan_vs_native_bitwise"] = bool(np.array_equal(Xp, Xn) and all(np.array_equal(np.asarray(Gp[k]), np.asarray(Gn[k])) for k in ("values", "context"))
                                       and np.array_equal(np.asarray(Gp["heads"][0]["values"]), np.asarray(Gn["heads"][0]["values"])))
    rel = lambda a, b: float(np.abs(np.asarray(a) - np.asarray(b)).max() / max(1e-300, np.abs(np.asarray(b)).max()))  # noqa: E731
    r["plan_vs_numpy"] = {"states_max_abs": float(np.abs(Xp - Xr).max()), "values": rel(Gp["values"], Gr["values"]),
                          "context": rel(Gp["context"], Gr["context"]), "head2_values": rel(Gp["heads"][0]["values"], Gr["heads"][0]["values"])}
    assert r["plan_vs_native_bitwise"], r
    assert r["plan_vs_numpy"]["states_max_abs"] < 1e-9 and max(v for k, v in r["plan_vs_numpy"].items() if k != "states_max_abs") < 1e-9, r
    out[name] = r
    print(name, json.dumps(r), flush=True)
out["load_average_at_end"] = os.getloadavg()
out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
tag = "-".join(n for n, _, _ in splits)
json.dump(out, open(f"docs/tables/explore/plan-bench-{tag}.json", "w"), indent=1)
