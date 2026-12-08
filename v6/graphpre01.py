"""GRAPH-PRE-01 (2026-12-08): GRAPH-PRE-05's transition run inside the engine's working graph (engine #73, dense node
features), with parity against the research arithmetic (v6/graphpre05.py).

The graph per PRE-01 item:
  - one TOKEN node per word (Graph.add(tok) returns its id; engine requirement 7), its dense "ctx" = [s1 row, 1] (193):
    the frozen block's standardised output for the row that has read the word, plus a constant (carries the bias);
  - one node per sentence (kind "event", op "sentence"): "state" = read_dense(uniform weights over its word nodes, "ctx"),
    written back with set_dense_transformed(identity);
  - the transition, as messages written by each of the last two sentence nodes and summed on the prediction node:
      part(t)   = state(t)   @ A,   part(t-1) = state(t-1) @ B      (set_dense_transformed, type "part")
      pred      = read_dense({t: 1, t-1: 1}, "part")                (written on a new event node, type "pred")
    with A, B the ridge operator STATE of v6/graphpre05.py rewritten for [m, 1] inputs:
      feats [m_t, m_t - m_{t-1}, 1] W  =  [m_t, 1] A + [m_{t-1}, 1] B,  A = [W1 + W2; b],  B = [-W2; 0]
  - each candidate's state is computed the same way on its own sentence node; the score is cos(pred, state(c)).
Learning is closed form (ridge, outside the graph, as before). The operator is data applied by the engine.
The graph's token passes are not run here (the typed graph is used as storage, addressing and transformation only).
    python3 v6/graphpre01.py N [SEED ...]   -> runs/graphpre/pre01g-sS.json (+ parity)
Prototype status: experiment harness (labelled research spike)."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
# The engine package (qlm, from main; set PYTHONPATH to its isolated install) and the research layer's single-module
# build (target/pyrepr/qlm.so, imported by gen003 as `qlm`) share a name: bind the graph API first, then release the
# name so gen003 imports its own build unchanged.
from qlm.graph import Graph, normalise  # noqa: E402,F401
import qlm as _engine_pkg  # noqa: E402
ENGINE = os.path.dirname(_engine_pkg.__file__)
for _k in [k for k in sys.modules if k == "qlm" or k.startswith("qlm.")]:
    del sys.modules[_k]
import graphpre05 as G5  # noqa: E402  (imports archd, gen003: changes directory to the repository root)

P, GM, AD = G5.P, G5.GM, G5.AD
D = 192


def operators():
    Mp, Mc, Mn, _, _ = G5.train_triples()
    X = np.stack([G5.feats(a, b) for a, b in zip(Mp, Mc)])
    W = G5.ridge(X, Mn)
    W1, W2, b = W[:D], W[D:2 * D], W[2 * D]
    A = np.vstack([W1 + W2, b[None]]); B = np.vstack([-W2, np.zeros((1, D))])
    return W, A, B


class ItemGraph:
    def __init__(self, n_nodes):
        self.g = Graph.typed(max_nodes=n_nodes, max_edges=4, max_dense_values=n_nodes * (D + 1) * 3)
        for t, w in (("ctx", D + 1), ("state", D + 1), ("part", D), ("pred", D)):
            self.g.declare_dense(t, w)
        self.I = np.eye(D + 1)

    def sentence(self, ids, rows):
        """Token nodes with their contextual rows; a sentence node whose state is the uniform read of them."""
        g = self.g; ws = []
        for t, r in zip(ids, rows):
            n = g.add(int(t)); g.set_dense(n, "ctx", np.r_[r, 1.0]); ws.append(n)
        s = g.add_node("event", mode="observed", op="sentence")
        g.set_dense_transformed(s, "state", self.I, g.read_dense([(n, 1.0 / len(ws)) for n in ws], "ctx"))
        return s

    def predict(self, s_t, s_p, A, B):
        g = self.g
        g.set_dense_transformed(s_t, "part", A, g.dense(s_t, "state"))
        g.set_dense_transformed(s_p, "part", B, g.dense(s_p, "state"))
        p = g.add_node("event", mode="statistical", op="transition")
        g.set_dense_transformed(p, "pred", np.eye(D), g.read_dense([(s_t, 1.0), (s_p, 1.0)], "part"))
        return p


if __name__ == "__main__":
    os.makedirs("runs/graphpre", exist_ok=True)
    n = int(sys.argv[1]); seeds = [int(s) for s in sys.argv[2:]] or [1]
    t0 = time.time(); W, A, B = operators()
    print(f"operators fitted ({time.time() - t0:.0f}s)", flush=True)
    gm = AD.GenModel2(G5.STATE)

    def rows_of(ids):
        _, X2 = gm._block1(list(ids) + [G5.G3.V])
        return (X2[1:len(ids) + 1] - gm.mu2) / gm.sd2
    for seed in seeds:
        if seed != 1:
            os.environ["PRE01_FRESH"] = "1"
        its = P.items(n, seed); os.environ.pop("PRE01_FRESH", None)
        sc, par = [], {"state": 0.0, "pred": 0.0, "cos": 0.0}
        for it in its:
            gm.reset(); ctx_rows = []; ctx_ids = [GM.ids(s) for s in it["ctx"]]; cand_ids = [GM.ids(c) for c in it["cand"]]
            for ids in ctx_ids:
                ctx_rows.append(rows_of(ids)); gm.push(ids)
            cand_rows = [rows_of(ids) for ids in cand_ids]
            ig = ItemGraph(sum(len(r) + 1 for r in ctx_rows + cand_rows) + 2)
            sn = [ig.sentence(i, r) for i, r in zip(ctx_ids, ctx_rows)]; cn = [ig.sentence(i, r) for i, r in zip(cand_ids, cand_rows)]
            p = ig.predict(sn[-1], sn[-2], A, B)
            pred = np.array(ig.g.dense(p, "pred"))
            cs = [np.array(ig.g.dense(c, "state"))[:D] for c in cn]
            row = [G5.cos(pred, c) for c in cs]; sc.append(row)
            # parity with the research arithmetic
            ms = [r.mean(0) for r in ctx_rows]; mh = G5.feats(ms[-2], ms[-1]) @ W
            ref_c = [r.mean(0) for r in cand_rows]
            par["state"] = max(par["state"], max(float(np.abs(a - b).max()) for a, b in zip(cs, ref_c)))
            par["pred"] = max(par["pred"], float(np.abs(pred - mh).max()))
            par["cos"] = max(par["cos"], max(abs(a - G5.cos(mh, b)) for a, b in zip(row, ref_c)))
        v = np.array(sc)
        out = {"4way": float((v.argmax(1) == 0).mean()),
               **{f"TRUE>{nm}": float((v[:, 0] > v[:, i]).mean()) for i, nm in enumerate(P.KINDS) if i}}
        print(f"set {seed} graph STATE " + " ".join(f"{a} {b:.3f}" for a, b in out.items()) +
              f" | parity max abs: state {par['state']:.1e} pred {par['pred']:.1e} cos {par['cos']:.1e}", flush=True)
        json.dump({"n": len(its), "seed": seed, "scores": out, "parity": par}, open(f"runs/graphpre/pre01g-s{seed}.json", "w"), indent=1)
