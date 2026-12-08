"""Engine requirement 6: a SYNTHETIC parity fixture for the vector read (no corpus text, no model parameters). The
arithmetic is exactly v6/archd_fixture.py's (ARCH-D D1), with every input drawn from a seeded generator, and widths
declared, not tied to any block.
  score  s_tj = (q_t Q) . (k_j K) + beta[d_j]    q_t: query features (DQ); k_j: the node's key features (DK)
  read   r_t = softmax_j(s_t) @ x                 x_j: the node's dense vector (DX)
  output o_t = r_t V                              (DX x DO)
    python3 v6/archd_fixture_synth.py OUT.npz [--seed S]"""
import argparse
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=20261208)
A = ap.parse_args()
rng = np.random.default_rng(A.seed)
T, N, DQ, DK, DX, DO, R, WIN = 7, 11, 5, 4, 6, 3, 2, 3
q, k, x = rng.standard_normal((T, DQ)), rng.standard_normal((N, DK)), rng.standard_normal((N, DX))
Q, K, V = rng.standard_normal((DQ, R)), rng.standard_normal((DK, R)), rng.standard_normal((DX, DO))
beta, dist = rng.standard_normal(WIN), rng.integers(0, WIN, N)
S = (q @ Q) @ (k @ K).T + beta[dist]
B = np.exp(S - S.max(1, keepdims=True)); B /= B.sum(1, keepdims=True)
Rd = B @ x
O = Rd @ V
np.savez(A.out, query=q, keys=k, node_vectors=x, Q=Q, K=K, V=V, beta=beta, node_distance=dist, scores=S, weights=B,
         read=Rd, output=O, seed=np.array(A.seed))
print(f"synthetic fixture: {N} nodes (vector width {DX}), {T} queries; read {Rd.shape}, output {O.shape} -> {A.out}")
