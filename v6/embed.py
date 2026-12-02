"""QLM-EMBED-001 stage E1: static word embeddings from corpus statistics (training sentences only).

Contexts: left and right neighbours at offsets -2, -1, +1, +2, kept separate (word order), with
sentence START and END. PPMI with context-distribution smoothing (alpha 0.75). Then:
- svd-d: truncated SVD of PPMI, U * sqrt(S) (dense);
- nmf-d: non-negative factorisation of PPMI (additive);
- sparse-d: the nmf codes truncated to each word's top K features.
Saved to DIR/embed-N-METHOD-D.npz (matrix: V x d, rows indexed by word id).

    <qlm venv python> -E -P v6/embed.py DIR N [--dims 32,64,128,256] [--k 8] [--svd-only]

--svd-only skips NMF and sparse (the SVD output is unchanged) and writes the build's wall clock,
CPU time and PPMI size to DIR/embed-N-svd-D.cost.json (LEARNING-CURVE-001).
Prototype status: mechanism prototype; static word embeddings: PPMI with context smoothing, truncated SVD, NMF,
sparse codes -> not ported (qlm-block::embed only holds a given embedding matrix); parity: none.
"""
import os, sys, time

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import NMF, TruncatedSVD

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "v2"))
import core  # noqa: E402

args = sys.argv[1:]
d_dir, n = args[0], int(args[1])
DIMS = [int(x) for x in (args[args.index("--dims") + 1] if "--dims" in args else "32,64,128,256").split(",")]
K = int(args[args.index("--k") + 1]) if "--k" in args else 8
SVD_ONLY = "--svd-only" in args
import json, resource  # noqa: E402
_cpu = lambda: sum(resource.getrusage(resource.RUSAGE_SELF)[:2])
core.setup(d_dir, n)
V, enc, wid = core.V, core.enc, core.wid
inv = {i: w for w, i in wid.items()}
START, END, V2 = V + 1, V, V + 2
OFFS = (-2, -1, 1, 2)

t0, c0 = time.time(), _cpu()
rows, cols = [], []
for s in enc:
    seq = np.array([START, START] + list(s) + [END, END], dtype=np.int64)
    for oi, o in enumerate(OFFS):
        w = seq[2:-2]
        c = seq[2 + o: len(seq) - 2 + o]
        rows.append(w)
        cols.append(oi * V2 + c)
r, c = np.concatenate(rows), np.concatenate(cols)
M = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(V, len(OFFS) * V2)).tocsr()
M.sum_duplicates()
tot = M.sum()
pw = np.asarray(M.sum(1)).ravel() / tot
pc = np.asarray(M.sum(0)).ravel() ** 0.75
pc /= pc.sum()
M = M.tocoo()
pmi = np.log(M.data / tot / (pw[M.row] * pc[M.col]))
keep = pmi > 0
P = sp.csr_matrix((pmi[keep], (M.row[keep], M.col[keep])), shape=M.shape)
print(f"PPMI: {V} words x {P.shape[1]} contexts, {P.nnz} positive entries; {time.time() - t0:.0f}s")
ppmi_cost = {"wall_s": time.time() - t0, "cpu_s": _cpu() - c0, "ppmi_nnz": int(P.nnz), "tokens": int(sum(len(s) + 1 for s in enc))}

freq = np.asarray((M.tocsr()).sum(1)).ravel()
PROBES = "dog puppy cat ran jumped happy sad she he mom ball park big quickly said".split()
PAIRS = [("dog", "puppy"), ("cat", "kitten"), ("mom", "mother"), ("dad", "father"), ("ran", "jumped"),
         ("happy", "glad"), ("big", "huge"), ("small", "little"), ("boy", "girl"), ("said", "asked")]
hard = core.learn(np.arange(V), 256, 1)[0]
rng = np.random.default_rng(0)
common = np.flatnonzero(freq >= 20)
rand_pairs = rng.choice(common, (2000, 2))


def report(name, E):
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    print(f"\n== {name}: {E.shape[1]} dimensions, {np.count_nonzero(E)} non-zero values "
          f"({np.count_nonzero(E) / V:.1f} per word), {E.astype(np.float32).nbytes / 1e6:.1f} MB as float32")
    for w in PROBES:
        if w not in wid:
            continue
        sims = En @ En[wid[w]]
        sims[wid[w]] = -2
        nb = [inv[i] for i in np.argsort(-sims)[:8]]
        print(f"  {w}: {', '.join(nb)}")
    rs = np.sum(En[rand_pairs[:, 0]] * En[rand_pairs[:, 1]], axis=1)
    out = []
    for a, b in PAIRS:
        if a in wid and b in wid:
            s = float(En[wid[a]] @ En[wid[b]])
            out.append(f"{a}/{b} {s:.2f} (pct {np.mean(rs < s):.0%}; hard classes {'same' if hard[wid[a]] == hard[wid[b]] else 'differ'})")
    print("  pairs (cosine; percentile among 2,000 random frequent pairs): " + "; ".join(out))


for d in DIMS:
    t, cs = time.time(), _cpu()
    svd = TruncatedSVD(d, random_state=0, algorithm="randomized", n_iter=7)
    U = svd.fit_transform(P)  # U * S
    E = U / np.sqrt(np.maximum(svd.singular_values_, 1e-12))  # U * sqrt(S)
    np.savez_compressed(f"{d_dir}/embed-{n}-svd-{d}.npz", matrix=E.astype(np.float32))
    print(f"svd-{d}: {time.time() - t:.0f}s")
    if SVD_ONLY:
        with open(f"{d_dir}/embed-{n}-svd-{d}.cost.json", "w") as f:
            json.dump({"ppmi": ppmi_cost, "svd_wall_s": time.time() - t, "svd_cpu_s": _cpu() - cs, "n_iter": 7, "sentences": n, "dims": d}, f, indent=1)
    report(f"svd-{d}", E)
    if SVD_ONLY:
        continue
    t = time.time()
    nmf = NMF(d, init="nndsvda", random_state=0, max_iter=300, tol=1e-4)
    Wn = nmf.fit_transform(P)
    np.savez_compressed(f"{d_dir}/embed-{n}-nmf-{d}.npz", matrix=Wn.astype(np.float32))
    print(f"nmf-{d}: {time.time() - t:.0f}s, {nmf.n_iter_} iterations, reconstruction error {nmf.reconstruction_err_:.1f}")
    report(f"nmf-{d}", Wn)
    S = np.zeros_like(Wn)
    top = np.argsort(-Wn, axis=1)[:, :K]
    np.put_along_axis(S, top, np.take_along_axis(Wn, top, 1), 1)
    np.savez_compressed(f"{d_dir}/embed-{n}-sparse{K}-{d}.npz", matrix=S.astype(np.float32))
    report(f"sparse{K}-{d}", S)
print(f"\ntotal {time.time() - t0:.0f}s")
