"""GRAPH-PRE-02 (2026-12-08, exploratory): can the interaction transformation be acquired WITHOUT credit through another
component (principles §3, tightened 2026-12-08)?

ARCH-I's second INT stage (credit through the frozen readout; class B) gave -0.045 dev / -0.034 held-out bits. Its
contribution to the logits is z (O W[:128]) with z = (s P) * (s R): the readout consuming m conjunction features of the
state. Here the conjunction directions come from DATA STATISTICS of the state alone, and the only fitted parameters are
the readout's own new rows Wz (logits += z Wz; the existing readout W fixed as an offset). That is a convex penalised
log-linear fit of one component (allowed): no derivative passes through any other component.

Features of the frozen first block's standardised output s (192; ARCH-D's s1), all standardised per column:
  pcaprod   products u_i u_j (i <= j) of the top 8 principal-component scores of s        (36)
  ccaprod   products of the top 8 canonical directions between s and e(y) (the target word's embedding; closed form) (36)
  pcalin    the top 36 principal-component scores themselves (control: 36 more linear features; s is already read linearly)
  pcaboth   pcalin + pcaprod (72): the conjunction's increment over the linear refit in the same subspace
  pcashuf   pcaprod with u_j taken from a random other position (control: same marginals, no conjunction within a state)
Fit: Wz (36 x V) by L-BFGS on mean NLL + lam/2 |Wz|^2, training sentences 150000-169999 (as ARCH-D), early stopping on
dev 0-999 every 5 iterations; held-out `sel` read once per arm at the end.
    python3 v6/graphpre02.py ARM [ARM ...]   [--minutes N] [--lam L]      -> runs/graphpre/pre02-ARM.json
Prototype status: experiment harness (labelled research spike)."""
import argparse, json, os, sys, time
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("arms", nargs="+")
ap.add_argument("--minutes", type=float, default=25.0)
ap.add_argument("--lam", type=float, default=1e-4)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--slice", default="150000:170000")
ap.add_argument("--base", default="runs/explore/bnd005-dv3-ro100k.npz")
A = ap.parse_args()
_argv = sys.argv; sys.argv = ["archd"]
import archd as AD  # noqa: E402  (imports gen003: changes directory to the repository root)
sys.argv = _argv
AD.A = A  # archd's frame builders read A.slice / A.base
G3, qlm = AD.G3, AD.qlm


def pca(S, k):
    C = np.cov(S, rowvar=False); w, U = np.linalg.eigh(C)
    return U[:, ::-1][:, :k]


def cca(S, E, k, reg=1e-3):
    """Canonical directions in S (closed form): whiten both blocks, SVD of the cross-covariance."""
    Sc, Ec = S - S.mean(0), E - E.mean(0)
    Css = Sc.T @ Sc / len(S) + reg * np.eye(S.shape[1]); Cee = Ec.T @ Ec / len(E) + reg * np.eye(E.shape[1])
    Cse = Sc.T @ Ec / len(S)
    iS = np.linalg.inv(np.linalg.cholesky(Css)).T; iE = np.linalg.inv(np.linalg.cholesky(Cee)).T
    u, sv, _ = np.linalg.svd(iS.T @ Cse @ iE)
    return iS @ u[:, :k], sv[:k]


def pairs(U):
    k = U.shape[1]
    return np.stack([U[:, i] * U[:, j] for i in range(k) for j in range(i, k)], 1)


class Feat:
    """The feature map, fitted on the TRAINING frame only (directions, column statistics), applied to any frame."""

    def __init__(self, arm, tr, k):
        self.arm, self.k = arm, k
        S = tr.S1
        if arm in ("pcaprod", "pcashuf"):
            self.D = pca(S, k)
        elif arm in ("pcalin", "pcaboth"):
            self.D = pca(S, k * (k + 1) // 2)
        elif arm == "ccaprod":
            self.D, self.sv = cca(S, G3.EMB[tr.y], k)
        Z = self.raw(tr, seed=0)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9

    def raw(self, fr, seed):
        U = fr.S1 @ self.D
        if self.arm == "pcalin":
            return U
        if self.arm == "pcaboth":
            return np.hstack([U, pairs(U[:, :self.k])])
        if self.arm == "pcashuf":  # u_j from a random other position: no conjunction within one state
            V = U[np.random.default_rng(seed).permutation(len(U))]
            return np.stack([U[:, i] * V[:, j] for i in range(self.k) for j in range(i, self.k)], 1)
        return pairs(U)

    def __call__(self, fr, seed=1):
        return np.ascontiguousarray((self.raw(fr, seed) - self.mu) / self.sd)


def bits(fr, Z, W, Wz):
    X = np.ascontiguousarray(np.hstack([fr.X2, Z]))
    Wa = np.ascontiguousarray(np.vstack([W[:-1], Wz, W[-1:]]))
    return float(qlm.linear_nll(X, fr.y, Wa)) / np.log(2)


def run(arm, tr, dv, sl, W):
    t0 = time.time(); deadline = t0 + 60 * A.minutes
    f = Feat(arm, tr, A.k); Ztr, Zdv = f(tr), f(dv)
    m, V = Ztr.shape[1], W.shape[1]
    Xa = np.ascontiguousarray(np.hstack([tr.X2, Ztr])); D0 = tr.X2.shape[1]

    def fg(x):
        Wz = x.reshape(m, V)
        Wa = np.ascontiguousarray(np.vstack([W[:-1], Wz, W[-1:]]))
        fv, g = qlm.linear_nll_grad(Xa, tr.y, Wa)
        g = np.asarray(g)[D0:D0 + m]
        return fv + 0.5 * A.lam * float(x @ x), g.ravel() + A.lam * x

    x0 = np.zeros(m * V); start = bits(dv, Zdv, W, x0.reshape(m, V))
    best, it, traj = [start, x0.copy(), 0], [0], []

    class Stop(Exception):
        pass

    def cb(x):
        it[0] += 1
        if time.time() > deadline:
            raise Stop("deadline")
        if it[0] % 5 == 0:
            b = bits(dv, Zdv, W, x.reshape(m, V)); traj.append((it[0], b))
            print(f"  {arm} {it[0]}: {b:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if b < best[0] - 1e-5:
                best[:] = [b, x.copy(), it[0]]
            elif it[0] - best[2] >= 20:
                raise Stop("early stopping")
    stop = "cap"
    try:
        r = minimize(fg, x0, jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 400, "maxcor": 20})
        stop = str(r.message); xl = r.x
        b = bits(dv, Zdv, W, xl.reshape(m, V))
        if b < best[0] - 1e-5:
            best[:] = [b, xl.copy(), it[0]]
    except Stop as s_:
        stop = str(s_)
    Wz = best[1].reshape(m, V)
    held = bits(sl, f(sl), W, Wz)
    rec = {"arm": arm, "features": m, "params": m * V, "lam": A.lam, "base_dev": bits(dv, Zdv, W, 0 * Wz), "dev": best[0],
           "base_sel": bits(sl, f(sl), W, 0 * Wz), "sel": held, "best_iter": best[2], "stop": stop, "trajectory": traj,
           "seconds": time.time() - t0, "slice": A.slice}
    rec["d_dev"], rec["d_sel"] = rec["dev"] - rec["base_dev"], rec["sel"] - rec["base_sel"]
    if arm == "ccaprod":
        rec["canonical_correlations"] = f.sv.tolist()
    json.dump(rec, open(f"runs/graphpre/pre02-{arm}.json", "w"), indent=1)
    np.savez(f"runs/graphpre/pre02-{arm}.npz", Wz=Wz, D=f.D, mu=f.mu, sd=f.sd)
    print(f"{arm:8s} dev {rec['dev']:.4f} ({rec['d_dev']:+.4f}) sel {held:.4f} ({rec['d_sel']:+.4f}) {stop}", flush=True)


if __name__ == "__main__":
    os.makedirs("runs/graphpre", exist_ok=True)
    st1 = AD.load_base(A.base); win = int(st1["win"]); W = np.ascontiguousarray(st1["W"])
    tr = AD.train_frame(st1, win, False)
    dv = AD.dev_frame(st1, win, (tr.mu2, tr.sd2), False, "fit")
    sl = AD.dev_frame(st1, win, (tr.mu2, tr.sd2), False, "sel")
    print(f"frames: train {tr.n}, dev {dv.n}, sel {sl.n}; base dev {bits(dv, np.zeros((dv.n, 0)), W, np.zeros((0, W.shape[1]))):.4f}", flush=True)
    for arm in A.arms:
        run(arm, tr, dv, sl, W)
