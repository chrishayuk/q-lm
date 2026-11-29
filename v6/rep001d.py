"""QLM-REPRESENTATION-001D (docs/qlm-representation-001-protocol.md, revision 2): shared corrections
over learned lexical classes, by the same graph walk. Addressing, routes and readout are frozen.

    <qlm venv python> -E -P -u v6/rep001d.py SIZE

Arms (value v_j):
- K0: e_j (unchanged F1);
- R6-lam{1,10}: e_j + u_c(j), with c the learned class (S0's classes: v2/core.learn, 256 classes,
  seed 1, learned from train-N);
- R6-perm: the same at R6's chosen lambda, over a random class map that keeps the class sizes
  (is it the learned classes or any sharing?);
- R7: R6 chosen, then token corrections delta_j at lambda 10 anchored at e_j + u_c(j);
- R8: four class systems (seeds 1-4), e_j + sum_s u^s_{c_s(j)}, one block pass each in seed order,
  at R6's chosen lambda.

Every choice is on dev 0-999; select is written to the results file and printed only at the end.
"""
import json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qexp  # noqa: E402

SIZE = sys.argv[1]
e = qexp.Exp(SIZE, f"rep001d-{SIZE}")
qlm, core = qexp.qlm, qexp.core
m0 = qlm.BlockModel(f"ckpt/fblock-F1-{SIZE}")
OUT = f"runs/rep001d/{SIZE}"
os.makedirs(OUT, exist_ok=True)
E0 = np.ascontiguousarray(m0.value_table())
ROWS, D = E0.shape
WALK = dict(method="lbfgs", tol=1e-6, max_steps=30, memory=8, cache_mb=1024.0)
MAX_SWEEPS, RTOL = 8, 1e-5
e.log(f"=== REP-001D {SIZE} at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; {m0.id}; engine {qlm.__file__}")
V = len(core.vocab)
assert ROWS == V + 2, (ROWS, V)  # words, END, START


def class_map(seed):
    hard, C, _ = core.learn(np.arange(V), 256, seed)  # C = unseen words
    return np.concatenate([hard, [C + 1, C + 2]]).astype(int), C + 3


def walk(m, row_of, k, lam, tag):
    """Shared corrections U (k x d) for model m's current value table; returns (U, record)."""
    g = qlm.ReadGraph(m, e.train, row_of=[int(x) for x in row_of], fixed=True)
    zero = np.zeros((k, D))
    u, f_prev, traj = zero.copy(), g.objective(zero, zero, lam)[0], []
    for s in range(1, MAX_SWEEPS + 1):
        ts = time.time()
        u, st = g.sweep(u, zero, lam, **WALK)
        f = g.objective(u, zero, lam)[0]
        vals = np.ascontiguousarray(m.value_table() + u[row_of])
        dfit = e.bits(m.with_values(vals), e.fit)
        rel = (f_prev - f) / abs(f_prev)
        traj.append({"sweep": s, "F": f, "rel_decrease": rel, "dev_fit_bits": dfit, "rows": st["rows"], "stalled": st["stalled"], "seconds": time.time() - ts})
        e.log(f"  {tag} sweep {s}: F/pos {f / g.n / math.log(2):.4f} (rel {rel:.1e}); dev 0-999 {dfit:.4f}; rows {st['rows']} stalled {st['stalled']}; {time.time() - ts:.0f}s")
        f_prev = f
        if rel < RTOL:
            break
    return u, {"lambda": lam, "classes": k, "graph_reads": g.nnz, "trajectory": traj}


res = {"size": SIZE, "checkpoint": m0.id, "arms": {}}
tok = {"K0": e.score(m0)[0]}
res["arms"]["K0"] = {"dev_fit_bits": e.bits(m0, e.fit)}
e.log(f"K0: dev 0-999 {res['arms']['K0']['dev_fit_bits']:.4f}")
maps = {s: class_map(s) for s in (1, 2, 3, 4)}
for s, (mp, k) in maps.items():
    e.log(f"class system seed {s}: {k} rows (256 classes + unseen + END + START)")
vals = {}
for lam in (1.0, 10.0):
    name = f"R6-lam{lam:g}"
    mp, k = maps[1]
    u, rec = walk(m0, mp, k, lam, name)
    vals[name] = np.ascontiguousarray(E0 + u[mp])
    rec["dev_fit_bits"] = rec["trajectory"][-1]["dev_fit_bits"]
    res["arms"][name] = rec
chosen = min(("R6-lam1", "R6-lam10"), key=lambda n: (round(res["arms"][n]["dev_fit_bits"], 6), -res["arms"][n]["lambda"]))
lam = res["arms"][chosen]["lambda"]
res["chosen_R6"] = chosen
e.log(f"chosen on dev 0-999: {chosen}")
# R6-perm: a random class map with the same class sizes (seen words only; END and START keep their rows)
mp, k = maps[1]
perm = mp.copy()
seen_idx = np.flatnonzero(mp[:V] < k - 3)
perm[seen_idx] = np.random.default_rng(0).permutation(mp[seen_idx])
u, rec = walk(m0, perm, k, lam, "R6-perm")
vals["R6-perm"] = np.ascontiguousarray(E0 + u[perm])
rec["dev_fit_bits"] = rec["trajectory"][-1]["dev_fit_bits"]
res["arms"]["R6-perm"] = rec
# R7: token corrections on top of the chosen R6, at lambda 10, anchored at e + u_c
m6 = m0.with_values(vals[chosen])
g = qlm.ReadGraph(m6, e.train)
anchor = vals[chosen]
v, f_prev, traj = anchor.copy(), None, []
f_prev = g.objective(v, anchor, 10.0)[0]
for s in range(1, MAX_SWEEPS + 1):
    v, st = g.sweep(v, anchor, 10.0, **WALK)
    f = g.objective(v, anchor, 10.0)[0]
    rel = (f_prev - f) / abs(f_prev)
    traj.append({"sweep": s, "F": f, "rel_decrease": rel, "dev_fit_bits": e.bits(m0.with_values(v), e.fit)})
    e.log(f"  R7 sweep {s}: rel {rel:.1e}; dev 0-999 {traj[-1]['dev_fit_bits']:.4f}")
    f_prev = f
    if rel < RTOL:
        break
vals["R7"] = np.ascontiguousarray(v)
res["arms"]["R7"] = {"lambda_delta": 10.0, "base": chosen, "trajectory": traj, "dev_fit_bits": traj[-1]["dev_fit_bits"]}
# R8: four class systems, one block pass each (seed order), at the chosen lambda
m8, blocks = m0, []
for s in (1, 2, 3, 4):
    mp, k = maps[s]
    u, rec = walk(m8, mp, k, lam, f"R8 system {s}")
    m8 = m8.with_values(np.ascontiguousarray(m8.value_table() + u[mp]))
    blocks.append(rec)
vals["R8"] = np.ascontiguousarray(m8.value_table())
res["arms"]["R8"] = {"lambda": lam, "blocks": blocks, "dev_fit_bits": e.bits(m8, e.fit)}
# scoring (select printed only here, after every choice)
for name, vv in vals.items():
    path = f"{OUT}/{name}.npy"
    np.save(path, vv)
    res["arms"][name]["table"] = qexp.provenance(path, m0.id, kind="value table", arm=name)
    tok[name] = e.score(m0.with_values(vv))[0]
for name, t in tok.items():
    np.save(f"{OUT}/{name}.tok.npy", t)
    res["arms"][name]["select"] = e.breakdown(t)
res["contrasts"] = {f"{k} - K0": e.contrast(tok[k], tok["K0"]) for k in tok if k != "K0"}
res["contrasts"]["R6 chosen - R6-perm"] = e.contrast(tok[chosen], tok["R6-perm"])
for k, c in res["contrasts"].items():
    e.log(f"{k:22s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] counts {c['counts']}  "
          + " ".join(f"{g_}={v_:+.3f}" for g_, v_ in c["by_group"].items()))
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(res, open(f"docs/tables/rep001d-{SIZE}.json", "w"), indent=1)
e.log(f"written docs/tables/rep001d-{SIZE}.json")
