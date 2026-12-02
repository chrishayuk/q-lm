"""Fit FBLOCK once (v6/fblock.py's own code, executed up to the end of learning) and save it as an
immutable checkpoint (v6/ckpt.py), so experiments can share one exact base.

    <qlm venv python> -E -P -u v6/fblock_ckpt.py OUT DIR N --arm F1|F3 --embed EMB.npz --readout ml [--qualify-engine K] [fblock options]

--qualify-engine K: in the same process, load the checkpoint into the qlm engine (qlm.BlockModel)
and compare it with this fitted model's own functions on dev 1000-(1000+K): read routes (nodes
exact), states, memory selections (exact), log-probabilities, and select-split bits (dev
1000-2999). For memory-dependent values the reference's own floor is measured (its distance form
against an exact (u - k)^2 evaluation) and the tolerance is max(1e-12, 10x floor), as in the
engine's parity contract.
Prototype status: experiment harness; fits v6/fblock.py once and checkpoints it; --qualify-engine; uses
qlm-block::model.
"""
import json, math, os, sys, time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import ckpt  # noqa: E402

out, argv = sys.argv[1], sys.argv[2:]
QK = 0
if "--qualify-engine" in argv:
    i = argv.index("--qualify-engine")
    QK = int(argv[i + 1])
    del argv[i:i + 2]
sys.argv = [os.path.join(here, "fblock.py")] + argv
src = open(os.path.join(here, "fblock.py")).read()
G = {"__name__": "fblock_ckpt", "__file__": os.path.join(here, "fblock.py")}
exec(compile(src[: src.index("t_learn = time.time()")], "fblock.py", "exec"), G)
cid = ckpt.from_fblock(G, out, argv, here)
G["log"](f"checkpoint {out}: id {cid}")


def qualify(G, path, k):
    import qlm
    log = G["log"]
    t0 = time.time()
    m = qlm.BlockModel(path)
    t_load = time.time() - t0
    wid, dev, END, W, TOP = G["wid"], G["dev"], G["END"], G["W_ml"], G["TOP"]
    d, use_att, use_ffn = G["d"], G["USE_ATT"], G["USE_FFN"]
    rel = lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(1.0, np.abs(np.asarray(b))))) if np.size(a) else 0.0
    worst = dict(state=0.0, logp=0.0, memory_weight=0.0)
    mism = dict(routes=0, memory_keys=0)
    floor = 0.0
    v2 = G.get("MEMSEM", 1) == 2

    def ref_routes(seq):
        L = len(seq)
        cur = G["cur_of"](seq)
        S = (G["Eq1"][cur] @ G["M"]) @ G["Eq1"][seq].T
        tt, jj = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
        S = S + G["bb"][G["band"](tt - 1 - jj)]
        return [[j for _, j in sorted([(-S[t, j], j) for j in range(t - 1) if S[t, j] > 0])[:TOP]] if t >= 2 else [] for t in range(L)]

    for i in range(1000, 1000 + k):
        s = [wid[w] for w in dev[i]] + [END]
        seq = np.array(s)
        X = G["states_batch"](seq)
        z = X @ W[:-1] + W[-1]
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        o = m.run(s)
        if use_att:
            mism["routes"] += sum(1 for a_, b_ in zip(o["routes"], ref_routes(seq)) if [j for j, _ in a_] != b_)
        worst["state"] = max(worst["state"], rel(o["states"], X))
        worst["logp"] = max(worst["logp"], rel(o["logp"], lp[np.arange(len(s)), seq]))
        if use_ffn:
            u = X[:, : 2 * d] if use_att else X[:, :d]
            keys, vals, tau, SOFT = G["keys"], G["vals"], G["tau"], G["SOFT"]
            if v2:  # the reference's own v2 semantics: direct distances, stable key-index order, S = min(SOFT, K_eff)
                dd = G["direct_d2"](u, keys)
                nn = np.argsort(dd, 1, kind="stable")[:, : min(SOFT, len(keys))]
            else:
                dd = (u ** 2).sum(1)[:, None] - 2 * u @ keys.T + (keys ** 2).sum(1)[None, :]
                nn = np.argsort(dd, 1)[:, :SOFT]
            wr = np.exp(-(np.take_along_axis(dd, nn, 1) - np.take_along_axis(dd, nn, 1)[:, :1]) / tau)
            wr /= wr.sum(1, keepdims=True)
            for t in range(len(s)):
                if list(nn[t]) != o["memory_keys"][t]:
                    mism["memory_keys"] += 1
                else:
                    worst["memory_weight"] = max(worst["memory_weight"], rel(o["memory_weights"][t], wr[t]))
            if v2:
                continue  # both sides compute the direct distance: no reference floor applies
            de = ((u[:, None, :] - keys[None, :, :]) ** 2).sum(-1)
            ne = np.argsort(de, 1)[:, :SOFT]
            we = np.exp(-(np.take_along_axis(de, ne, 1) - np.take_along_axis(de, ne, 1)[:, :1]) / tau)
            we /= we.sum(1, keepdims=True)
            Xe = X.copy()
            Xe[:, -d:] = np.einsum("ik,ikd->id", we, vals[ne])
            floor = max(floor, rel(Xe @ W[:-1] + W[-1], X @ W[:-1] + W[-1]))
    # select-split bits: the reference's probs() against the engine's evaluation
    t0 = time.time()
    tot, n = 0.0, 0
    for i in range(1000, 3000):
        seq = np.array([wid[w] for w in dev[i]] + [END])
        p = G["probs"](G["states_batch"](seq))
        tot -= np.log(p[np.arange(len(seq)), seq]).sum()
        n += len(seq)
    t_ref = time.time() - t0
    t0 = time.time()
    ev = m.evaluate([[wid[w] for w in dev[i]] + [END] for i in range(1000, 3000)])
    t_eng = time.time() - t0
    b_ref = tot / n / math.log(2)
    tol = max(1e-12, 10 * floor) if (use_ffn and not v2) else 1e-12
    ok = all(v == 0 for v in mism.values()) and worst["state"] <= tol and worst["logp"] <= tol and worst["memory_weight"] <= tol and abs(ev["bits"] - b_ref) <= 1e-9
    log("ENGINE QUALIFICATION " + json.dumps({"checkpoint_id": m.id, "sentences": k, "mismatches": mism, "worst_relative": worst, "reference_floor_memory_logits": floor,
        "tolerance": tol, "select_bits_reference": b_ref, "select_bits_engine": ev["bits"], "seconds": {"engine_load": t_load, "select_reference": t_ref, "select_engine": t_eng},
        "memory_semantics": 2 if v2 else 1, "result": "QUALIFIED" if ok else "FAILED"}))
    return ok


if QK:
    sys.exit(0 if qualify(G, out, QK) else 1)
