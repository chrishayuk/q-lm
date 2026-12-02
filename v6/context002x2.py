"""CONTEXT-001 stage 2 and the 2x2 with REPRESENTATION-001 (docs/qlm-context-001-protocol.md).

    <qlm venv python> -E -P -u v6/context002x2.py SIZE static          # refits of static-value configs
    <qlm venv python> -E -P -u v6/context002x2.py SIZE learned LAMBDA   # L4 and LA, then the 2x2

Every cell gets the same readout refit (FBLOCK's ML rule from the checkpoint's W, early stopping
on dev 0-999). Frozen and refitted scores are both reported; the 2x2 readings use the refits.
Prototype status: experiment harness; CONTEXT-001 stage 2 x REPRESENTATION-001; uses qlm-block::model,
qlm-block::fit::values.
"""
import json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qexp  # noqa: E402

SIZE, PART = sys.argv[1], sys.argv[2]
e = qexp.Exp(SIZE, f"context002x2-{SIZE}")
qlm = qexp.qlm
m0 = qlm.BlockModel(f"ckpt/fblock-F1-{SIZE}")
OUT = f"runs/context002/{SIZE}"
os.makedirs(OUT, exist_ok=True)
V0 = np.ascontiguousarray(m0.value_table())
e.log(f"=== CONTEXT-001 stage 2 / 2x2, {SIZE}, part {PART}, at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; {m0.id}")
frozen = json.load(open(f"docs/tables/context001-{SIZE}.json"))["arms"]
SETTINGS = {"top1": dict(top=1), "top4": dict(top=4), "top8": dict(top=8), "top16": dict(top=16), "top-all": dict(top=-1),
            "window4": dict(window=4), "window8": dict(window=8), "window16": dict(window=16)}


def cell(name, m):
    tf, rf = e.score(m)
    mr, rec = e.refit_readout(m, name)
    tr, rr = e.score(mr)
    np.save(f"{OUT}/{name}-frozen.tok.npy", tf)
    np.save(f"{OUT}/{name}-refit.tok.npy", tr)
    np.save(f"{OUT}/{name}-W.npy", mr.readout())
    out = {"frozen": e.breakdown(tf), "refit": e.breakdown(tr), "refit_record": rec, "read_stats": rr, "dev_fit_refit": rec["dev_fit_bits"]}
    e.log(f"{name:10s} frozen {tf.mean():.4f}  refit {tr.mean():.4f}  (dev 0-999 {rec['dev_fit_start']:.4f} -> {rec['dev_fit_bits']:.4f})  "
          f"reads/pos {rr['reads']:.2f} mass {rr['mass']:.3f}")
    return out


path = f"docs/tables/context002x2-{SIZE}.json"
res = json.load(open(path)) if os.path.exists(path) else {"size": SIZE, "checkpoint": m0.id, "cells": {}}
if PART == "static":
    top4_dev = frozen["top4"]["dev_fit_bits"]
    names = ["top4", "top16", "top-all"] + [k for k in SETTINGS if k not in ("top4", "top16", "top-all") and frozen[k]["dev_fit_bits"] <= top4_dev + 0.05]
    e.log(f"refit configurations (protocol rule: top4, top16, top-all, and any within 0.05 dev bits of top4 frozen): {names}")
    for k in names:
        res["cells"][k] = {"values": "static", **cell(k, m0.with_reads(**SETTINGS[k]))}
    t4 = np.load(f"{OUT}/top4-refit.tok.npy")
    res["stage2_contrasts"] = {f"{k} - top4 (refit)": e.contrast(np.load(f"{OUT}/{k}-refit.tok.npy"), t4) for k in names if k != "top4"}
    for k, c in res["stage2_contrasts"].items():
        e.log(f"{k:24s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] counts {c['counts']}  "
              f"pos 5-9 {c['by_group']['pos 5-9']:+.3f} 10+ {c['by_group']['pos 10+']:+.3f}")
else:
    lam = float(sys.argv[3])
    rep = json.load(open(f"docs/tables/rep001-{SIZE}.json"))
    l4name = rep["chosen"]
    assert rep["walks"][l4name]["lambda"] == lam, "L4 uses REP-001A's chosen lambda"
    V4 = np.load(f"runs/rep001/{SIZE}/{l4name}.npy")
    # LA: the same walk rule against the all-positive-read routes
    mA = m0.with_reads(top=-1)
    g = qlm.ReadGraph(mA, e.train)
    v, f_prev, traj = V0.copy(), None, []
    f_prev = g.objective(v, V0, lam)[0]
    for k in range(1, 9):
        ts = time.time()
        v, st = g.sweep(v, V0, lam, method="lbfgs", tol=1e-6, max_steps=30, memory=8, cache_mb=1024.0)
        f = g.objective(v, V0, lam)[0]
        rel = (f_prev - f) / abs(f_prev)
        traj.append({"sweep": k, "F": f, "rel_decrease": rel, "dev_fit_bits": e.bits(mA.with_values(v), e.fit), "seconds": time.time() - ts})
        e.log(f"  LA walk sweep {k}: F/pos {f / g.n / math.log(2):.4f} (rel {rel:.1e}); dev 0-999 {traj[-1]['dev_fit_bits']:.4f}; {time.time() - ts:.0f}s")
        f_prev = f
        if rel < 1e-5:
            break
    np.save(f"{OUT}/LA-V.npy", v)
    res["LA_walk"] = {"lambda": lam, "graph_reads": g.nnz, "trajectory": traj,
                      "table": qexp.provenance(f"{OUT}/LA-V.npy", m0.id, kind="value table", method="graph walk, all positive reads", lam=lam)}
    res["cells"]["L4"] = {"values": l4name, **cell("L4", m0.with_values(np.ascontiguousarray(V4)))}
    res["cells"]["LA"] = {"values": "LA walk", **cell("LA", mA.with_values(np.ascontiguousarray(v)))}
    T = {"S4": np.load(f"{OUT}/top4-refit.tok.npy"), "SA": np.load(f"{OUT}/top-all-refit.tok.npy"),
         "L4": np.load(f"{OUT}/L4-refit.tok.npy"), "LA": np.load(f"{OUT}/LA-refit.tok.npy")}
    res["two_by_two"] = {"select_refit": {k: float(x.mean()) for k, x in T.items()},
                         **{f"{a} - {b}": e.contrast(T[a], T[b]) for a, b in (("SA", "S4"), ("L4", "S4"), ("LA", "S4"), ("LA", "SA"), ("LA", "L4"))},
                         "interaction (LA-SA)-(L4-S4)": e.contrast(T["LA"] - T["SA"] - T["L4"] + T["S4"], np.zeros_like(T["S4"]))}
    for k, c in res["two_by_two"].items():
        if k != "select_refit":
            e.log(f"{k:28s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] counts {c['counts']}  "
                  f"pos 5-9 {c['by_group']['pos 5-9']:+.3f} 10+ {c['by_group']['pos 10+']:+.3f}")
    e.log("2x2 select (refit):", json.dumps(res["two_by_two"]["select_refit"]))
json.dump(res, open(path, "w"), indent=1)
e.log(f"written {path}")
