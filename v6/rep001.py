"""QLM-REPRESENTATION-001A (revision 1, docs/qlm-representation-001-protocol.md): a small 1k
feasibility run. Learned F1 value tables by graph walk, with addressing, routes and readout frozen.

    <qlm venv python> -E -P -u v6/rep001.py SIZE      # 1k (10k only after 1k reports)

Arms:
- K0: unchanged;
- R3-lam1, R3-lam10: the graph walk;
- K1: the chosen walk's changes permuted among the moved rows;
- REF: joint L-BFGS at the chosen lambda. A separate identity: never substituted for R3.

Each walk sweep is scored on dev 0-999 and on select. The trajectory is reported; every choice is
made on dev 0-999 only.
Prototype status: experiment harness; REPRESENTATION-001A: value tables by graph walk (qlm-block::fit::values); uses
qlm-block::model, qlm-block::fit::values.
"""
import json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qexp  # noqa: E402

SIZE = sys.argv[1]
LAMS = [1.0, 10.0]
WALK = dict(method="lbfgs", tol=1e-6, max_steps=30, memory=8, cache_mb=1024.0)
MAX_SWEEPS, SWEEP_RTOL = 8, 1e-5
REF = dict(tol=1e-4, max_steps=1500, memory=20)
e = qexp.Exp(SIZE, f"rep001-{SIZE}")
qlm = qexp.qlm
m0 = qlm.BlockModel(f"ckpt/fblock-F1-{SIZE}")
OUT = f"runs/rep001/{SIZE}"
os.makedirs(OUT, exist_ok=True)
V0 = np.ascontiguousarray(m0.value_table())
e.log(f"=== REP-001A revision 1, {SIZE}, at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; {m0.id}; engine {qlm.__file__}")
t = time.time()
g = qlm.ReadGraph(m0, e.train)
cc = np.array(g.consumer_counts())
res = {"size": SIZE, "checkpoint": m0.id, "graph": {"positions": g.n, "reads": g.nnz, "rows_read": int((cc > 0).sum()), "max_consumers": int(cc.max()),
                                                     "classes": len(g.class_sizes())}, "walk_settings": WALK, "max_sweeps": MAX_SWEEPS, "sweep_rtol": SWEEP_RTOL}
e.log(f"read graph: {res['graph']}, {time.time() - t:.1f}s")
OBJ_WORK = {"positions": g.n, "products": 2 * g.n}  # one full objective evaluation
tok = {}
tok["K0"], rd = e.score(m0)
res["K0"] = {"select": e.breakdown(tok["K0"]), "dev_fit_bits": e.bits(m0, e.fit)}
e.log(f"K0: select {tok['K0'].mean():.4f}, dev 0-999 {res['K0']['dev_fit_bits']:.4f}")


def add(w, x):
    for k in ("positions", "products", "updates", "hessians", "evals"):
        w[k] = w.get(k, 0) + x.get(k, 0)


walks = {}
for lam in LAMS:
    name = f"R3-lam{lam:g}"
    v = V0.copy()
    f_prev = g.objective(v, V0, lam)[0]
    work, traj, t0 = {}, [], time.time()
    add(work, OBJ_WORK)
    for k in range(1, MAX_SWEEPS + 1):
        ts = time.time()
        v, st = g.sweep(v, V0, lam, **WALK)
        add(work, st)
        f = g.objective(v, V0, lam)[0]
        add(work, OBJ_WORK)
        mv = m0.with_values(v)
        dfit, sel = e.bits(mv, e.fit), e.bits(mv, e.sel)
        rel = (f_prev - f) / abs(f_prev)
        traj.append({"sweep": k, "F": f, "train_bits_per_pos_incl_penalty": f / g.n / math.log(2), "rel_decrease": rel, "dev_fit_bits": dfit, "select_bits": sel,
                     "rows": st["rows"], "converged": st["converged"], "stalled": st["stalled"], "at_budget": st["max_steps"],
                     "max_grad_norm": st["max_grad_norm"], "seconds": time.time() - ts})
        e.log(f"  {name} sweep {k}: F/pos {f / g.n / math.log(2):.4f} bits (rel decrease {rel:.1e}); dev 0-999 {dfit:.4f}; select {sel:.4f}; "
              f"rows conv {st['converged']} stalled {st['stalled']} at-budget {st['max_steps']} max|g| {st['max_grad_norm']:.1e}; {time.time() - ts:.0f}s")
        assert f <= f_prev * (1 + 1e-12), "a sweep increased F"
        f_prev = f
        if rel < SWEEP_RTOL:
            break
    path = f"{OUT}/{name}.npy"
    np.save(path, v)
    walks[name] = {"lambda": lam, "F": f_prev, "trajectory": traj, "work": work, "seconds": time.time() - t0,
                   "table": qexp.provenance(path, m0.id, kind="value table", method="graph walk (row L-BFGS sweeps)", lam=lam, sweeps=len(traj),
                                            train_sha256=__import__("hashlib").sha256(open(f"data-ts/train-{e.n}.txt", "rb").read()).hexdigest()),
                   "dev_fit_bits": traj[-1]["dev_fit_bits"]}
res["walks"] = walks
chosen = min(walks, key=lambda k: (round(walks[k]["dev_fit_bits"], 6), -walks[k]["lambda"]))
lam = walks[chosen]["lambda"]
res["chosen"] = chosen
e.log(f"chosen on dev 0-999: {chosen}")
V = np.load(f"{OUT}/{chosen}.npy")
for k in walks:
    tok[k], rd = e.score(m0.with_values(np.load(f"{OUT}/{k}.npy")))
    walks[k]["select"], walks[k]["read_stats"] = e.breakdown(tok[k]), rd

# REF: joint L-BFGS at the chosen lambda (separate identity)
t0 = time.time()
vr, sr = g.joint_lbfgs(V0.copy(), V0, lam, **REF)
fr = g.objective(vr, V0, lam)[0]
np.save(f"{OUT}/REF.npy", vr)
ref_conv = sr["status"] == "Converged" or (sr["status"] == "Stalled" and sr["grad_norm"] < 10 * REF["tol"])
gap = (walks[chosen]["F"] - fr) / abs(fr)
if not ref_conv:
    verdict = "reference not converged: no optimum claim"
elif abs(gap) <= 1e-5:
    verdict = "walk reached the joint optimum (within 1e-5)"
else:
    verdict = f"walk {gap:+.2e} relative from the converged joint optimum"
res["REF"] = {"F": fr, "walk_F": walks[chosen]["F"], "rel_gap": gap, "reference_converged": bool(ref_conv), "verdict": verdict,
              "max_abs_dV": float(np.abs(V - vr).max()), "seconds": time.time() - t0, **sr,
              "table": qexp.provenance(f"{OUT}/REF.npy", m0.id, kind="value table", method="joint L-BFGS", lam=lam)}
tok["REF"], rd = e.score(m0.with_values(vr))
res["REF"]["select"], res["REF"]["dev_fit_bits"] = e.breakdown(tok["REF"]), e.bits(m0.with_values(vr), e.fit)
e.log(f"REF: F {fr:.4f} vs walk {walks[chosen]['F']:.4f} (rel {gap:+.2e}); {sr}; {verdict}; select {tok['REF'].mean():.4f}")

# K1: the chosen walk's changes permuted among the moved rows
moved = np.where(np.abs(V - V0).max(1) > 0)[0]
VK1 = V0.copy()
VK1[moved] = V0[moved] + (V - V0)[np.random.default_rng(0).permutation(moved)]
tok["K1"], _ = e.score(m0.with_values(VK1))
res["K1"] = {"select": e.breakdown(tok["K1"]), "moved_rows": int(len(moved))}
dv = np.linalg.norm(V - V0, axis=1)
bands = {"1-9": (cc >= 1) & (cc < 10), "10-99": (cc >= 10) & (cc < 100), "100-999": (cc >= 100) & (cc < 1000), "1000+": cc >= 1000}
res["delta_norm_by_consumers"] = {k: {"rows": int(b.sum()), "mean_dV": float(dv[b].mean()), "mean_v0": float(np.linalg.norm(V0[b], axis=1).mean())}
                                  for k, b in bands.items() if b.any()}
for k in tok:
    np.save(f"{OUT}/{k}.tok.npy", tok[k])
res["contrasts"] = {f"{k} - K0": e.contrast(tok[k], tok["K0"]) for k in list(walks) + ["REF", "K1"]}
r3, k1 = res["contrasts"][f"{chosen} - K0"]["diff"], res["contrasts"]["K1 - K0"]["diff"]
res["token_specific"] = not (np.sign(k1) == np.sign(r3) and abs(k1) >= 0.5 * abs(r3))
for k, c in res["contrasts"].items():
    e.log(f"{k:16s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] counts {c['counts']}  "
          + " ".join(f"{g_}={v_:+.3f}" for g_, v_ in c["by_group"].items()))
e.log(f"token-specific: {res['token_specific']}; |dV| by consumers {json.dumps(res['delta_norm_by_consumers'])}")
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(res, open(f"docs/tables/rep001-{SIZE}.json", "w"), indent=1)
e.log(f"written docs/tables/rep001-{SIZE}.json")
