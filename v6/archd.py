"""EXPLORATORY (2026-12-08, ARCH-D): can the transformed state become the input of another QLM block? A SECOND READ
over the story's earlier sentences whose material is the FIRST BLOCK'S OUTPUT (story read + INT applied: s1 = the
standardised state the readout decodes), on top of a frozen first block (bnd005-dv3-ro100k: H2xL+R, story read,
INT, readout). The second read's output is added to the read slot [D:2D] and decoded by the frozen readout.

    r2_t = sum_j b_tj v_j       j over the content tokens of the last WIN sentences (as the first read)
    b_tj = softmax_j( q_t . k_j + beta2[d(j)] )

Arms (one question each; every arm reads the same tokens):
  D0      repeated static (control): q = x0_t Q2, k = e(w_j) K2, v = VP[w_j] M2  -- the first read again, own map
  D1      static addressing, transformed values: q = x0_t Q2, k = e(w_j) K2, v = s1_j V2
  D2      contextual query: q = s1_t Qc, k = e(w_j) K2, v = s1_j V2
  D3      contextual query, keys and values: q = s1_t Qc, k = e(w_j) K2 + s1_j Kc, v = s1_j V2
  D3ctrl  D3 with each s1_j replaced by the state of ANOTHER occurrence of the same word (capacity-matched control:
          same parameters, the transformed state's context removed)
  I       a second INT stage on s1 (no second read): x[:DO] += ((s P2) * (s R2)) O2
  D4      I on top of a fitted D3 (alternating: the D3 read frozen, then the INT stage fitted)
Source state of token j: the row whose CURRENT word is w_j (row j+1; a frame's row t predicts token t).
x0_t: the first pass's query features (first read's own query input); e: the embedding table; VP: BND-001's values.
Credit: one frozen stage (the readout) for every fitted group (class B); D4 alternates, never joint.
Training sentences 150000-169999 (data/ts/train.txt; beyond the block's fitting data, as ARCH-K), early stopping on
dev 0-999. Held-out: split "sel" (dev 1000+), read once by `eval` for all arms together.

    python3 v6/archd.py fit ARM NAME [--from STATE] [--minutes N] [--lam L]
    python3 v6/archd.py eval NAME ...             (dev and sel bits, by class)
States: runs/explore/archd-NAME.npz (the second block's parameters, its standardisation, and the base path).
Prototype status: mechanism prototype (numpy reference)."""
import argparse, json, os, sys, time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=("fit", "eval"))
ap.add_argument("args", nargs="+")
ap.add_argument("--from", dest="src", default=None)
ap.add_argument("--base", default="runs/explore/bnd005-dv3-ro100k.npz")
ap.add_argument("--minutes", type=float, default=30.0)
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--slice", default="150000:170000")
A = ap.parse_args() if __name__ == "__main__" else None
_argv = sys.argv; sys.argv = ["archd"]
import gen003 as G3  # noqa: E402  (changes directory to the repository root)
sys.argv = _argv
import block2 as K2  # noqa: E402
import hist as H  # noqa: E402

qlm, D, V, DS, DO = G3.qlm, G3.D, G3.V, H.DS, K2.DO
TH = G3.theta("H2xL+R")
VP = np.load("runs/explore/bnd001-PREV@H2xLR.npy").reshape(V + 2, D)
NORM = np.load("runs/explore/blk001-norm.npz"); MU, SD = NORM["mu"], NORM["sd"]
NV = len(open(os.path.join(G3.FRCK, "vocab.txt")).read().splitlines())
ARMS = {"D0": ("Q2", "K2", "beta2", "M2"), "D1": ("Q2", "K2", "beta2", "V2"), "D2": ("Qc", "K2", "beta2", "V2"),
        "D3": ("Qc", "K2", "Kc", "beta2", "V2"), "D3ctrl": ("Qc", "K2", "Kc", "beta2", "V2"), "I": ("INT2",), "D4": ("INT2",)}
READ = ("Q2", "Qc", "K2", "Kc", "beta2", "M2", "V2")


def load_base(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def block1(st1, Xb, h):
    """The frozen first block's output (the readout's input): first pass + story read, then INT."""
    R, _ = h.forward(st1)
    X = Xb.copy(); X[:, D:2 * D] += R
    o = K2.forward("INT", st1["INT"], (X - MU) / SD, None)
    X[:, :DO] += o
    return X


def same_word_perm(tok, seed=0):
    rng = np.random.default_rng(seed); perm = np.arange(len(tok))
    order = np.argsort(tok, kind="stable"); b = np.flatnonzero(np.r_[True, tok[order][1:] != tok[order][:-1], True])
    for a, c in zip(b[:-1], b[1:]):
        perm[order[a:c]] = order[a:c][rng.permutation(c - a)]
    return perm


def rowdot(A, ia, B, ib, chunk=1000000):
    out = np.empty(len(ia))
    for i in range(0, len(ia), chunk):
        out[i:i + chunk] = np.einsum("ij,ij->i", A[ia[i:i + chunk]], B[ib[i:i + chunk]])
    return out


class Frame:
    def __init__(self, F, seqs, sid, st1, win, norm2=None, ctrl=False):
        self.Xb, self.y = G3.X_of(F, TH), F["y"]
        self.h = H.Hist(seqs, sid, F["X0"][:, D:], (self.Xb - MU) / SD, VP, G3.EMB, NV, win)
        self.X2 = np.ascontiguousarray(block1(st1, self.Xb, self.h))
        self.mu2, self.sd2 = (self.X2.mean(0), self.X2.std(0) + 1e-6) if norm2 is None else norm2
        self.S1 = np.ascontiguousarray((self.X2 - self.mu2) / self.sd2)
        self.Ssrc = self.S1
        if ctrl:  # D3ctrl: each source row carries the state of another row with the same current word
            self.Ssrc = np.ascontiguousarray(self.S1[same_word_perm(np.asarray(F["d"]["cur"]))])
        self.qf = np.ascontiguousarray(F["X0"][:, D:])
        h = self.h; self.pos, self.w, self.dist, self.n = h.pos, h.w, h.dist, h.n
        # Row t of a frame PREDICTS token t (its current word is token t-1); hist.Hist's src is token j's own row,
        # i.e. the state before w_j. The state that has read w_j is row src+1 (it exists: every sentence ends in END).
        self.src = h.src + 1
        assert (np.asarray(F["d"]["cur"])[self.src] == self.w).all()
        self.starts, self.segpos = h.starts, h.segpos

    # ---- the second read
    def r2(self, th):
        qA = self.qf @ th["Q2"] if "Q2" in th else self.S1 @ th["Qc"]
        EK = G3.EMB @ th["K2"]
        sc = rowdot(qA, self.pos, EK, self.w) + th["beta2"][self.dist]
        XK = None
        if "Kc" in th:
            XK = self.Ssrc @ th["Kc"]; sc += rowdot(qA, self.pos, XK, self.src)
        mx = np.zeros(self.n); mx[self.segpos] = np.maximum.reduceat(sc, self.starts)
        ex = np.exp(sc - mx[self.pos]); b = ex / np.bincount(self.pos, ex, minlength=self.n)[self.pos]
        c = {"qA": qA, "EK": EK, "XK": XK, "b": b}
        if "M2" in th:
            c["BV"] = sp.csr_matrix((b, (self.pos, self.w)), shape=(self.n, V + 2)) @ VP
            return c["BV"] @ th["M2"], c
        c["AX"] = sp.csr_matrix((b, (self.pos, self.src)), shape=(self.n, self.n)) @ self.Ssrc
        return c["AX"] @ th["V2"], c

    def r2_back(self, th, c, G):
        out, b = {}, c["b"]
        if "M2" in th:
            out["M2"] = c["BV"].T @ G; a = rowdot(G, self.pos, VP @ th["M2"], self.w)
        else:
            out["V2"] = c["AX"].T @ G; a = rowdot(G, self.pos, self.Ssrc @ th["V2"], self.src)
        abar = np.bincount(self.pos, b * a, minlength=self.n); ds = b * (a - abar[self.pos])
        out["beta2"] = np.bincount(self.dist, ds, minlength=len(th["beta2"]))
        Dw = sp.csr_matrix((ds, (self.pos, self.w)), shape=(self.n, V + 2))
        dq = Dw @ c["EK"]
        if c["XK"] is not None:
            Dsrc = sp.csr_matrix((ds, (self.pos, self.src)), shape=(self.n, self.n))
            dq += Dsrc @ c["XK"]; out["Kc"] = self.Ssrc.T @ (Dsrc.T @ c["qA"])
        out["K2"] = G3.EMB.T @ (Dw.T @ c["qA"])
        if "Q2" in th:
            out["Q2"] = self.qf.T @ dq
        else:
            out["Qc"] = self.S1.T @ dq
        return out

    # ---- the whole second block
    def state(self, th, keep=False):
        X = self.X2.copy(); c = None
        if any(k in th for k in READ):
            R, c = self.r2(th); X[:, D:2 * D] += R
        ci = thi = S = None
        if "INT2" in th:
            S = (X - self.mu2) / self.sd2
            o, ci, thi = K2.forward("INT", th["INT2"], S, None, keep=True)
            X[:, :DO] += o
        return (np.ascontiguousarray(X), c, S, ci, thi) if keep else np.ascontiguousarray(X)

    def tok_bits(self, th, W):
        Z = self.state(th) @ W[:-1] + W[-1]
        Z -= Z.max(1, keepdims=True)
        return -(Z[np.arange(len(Z)), self.y] - np.log(np.exp(Z).sum(1))) / np.log(2)

    def fg(self, th, groups, W):
        X, c, S, ci, thi = self.state(th, keep=True)
        f, g = qlm.linear_nll_grad_input(X, self.y, np.ascontiguousarray(W), 0, DS)
        g = np.asarray(g); out = {}
        if "INT2" in groups:
            out["INT2"] = K2.backward("INT", S, None, ci, thi, g[:, :DO])
        if any(k in groups for k in READ):  # only when the INT stage is absent or frozen-free (arms D0-D3)
            assert "INT2" not in th, "class B only: the read is never fitted through a second learned stage"
            out.update(self.r2_back(th, c, g[:, D:2 * D]))
        return f, {k: out[k] for k in groups}


def init(arm, st1, win, seed=1):
    rng = np.random.default_rng(seed); th = {}
    for k in ARMS[arm]:
        if k == "Q2":
            th[k] = st1["Q"].copy()  # the first read's addressing, as the start
        elif k == "K2":
            th[k] = st1["K"].copy()
        elif k == "Qc":
            th[k] = 0.1 * rng.standard_normal((DS, st1["Q"].shape[1])) / np.sqrt(DS)
        elif k == "Kc":
            th[k] = np.zeros((DS, st1["K"].shape[1]))
        elif k == "beta2":
            th[k] = st1["beta"].copy()
        elif k == "M2":
            th[k] = np.zeros((D, D))
        elif k == "V2":
            th[k] = np.zeros((DS, D))
        elif k == "INT2":
            th[k] = K2.init("INT", seed=seed)
    return th


def train_frame(st1, win, ctrl):
    import core
    a_, b_ = map(int, A.slice.split(":")); END = len(core.vocab)
    lines = open("data/ts/train.txt").read().split("\n")[a_:b_]
    sids = [int(x) for x in open("data/ts/train.txt.story")][a_:b_]
    tr, sid = [], []
    for l, s_ in zip(lines, sids):
        ws = l.split()
        if ws and all(w in core.wid for w in ws):
            tr.append([core.wid[w] for w in ws] + [END]); sid.append(s_)
    return Frame(G3.frame(G3.pairs_safe(tr), tr, G3.pF), tr, sid, st1, win, ctrl=ctrl)


def dev_frame(st1, win, norm2, ctrl, split="fit"):
    seqs = G3.SRC[split]
    if split == "fit":
        F, sid = G3.F_fit(), [int(x) for x in open("data/ts/dev.txt.story")][:len(seqs)]
    else:
        F = G3.frame(G3.DATA["sel"], seqs, G3.pF, G3.H1RAW["sel"])
        sid = [int(x) for x in open("data/ts/dev.txt.story")][1000:1000 + len(seqs)]
    return Frame(F, seqs, sid, st1, win, norm2=norm2, ctrl=ctrl)


def save(name, th, arm, fr, extra=None):
    np.savez(f"runs/explore/archd-{name}.npz", arm=np.array(arm), base=np.array(A.base), mu2=fr.mu2, sd2=fr.sd2,
             **{f"p_{k}": v for k, v in th.items()}, **(extra or {}))


def load(path):
    z = np.load(path)
    th = {k[2:]: z[k] for k in z.files if k.startswith("p_")}
    fz = {k[2:]: z[k] for k in z.files if k.startswith("f_")}  # frozen parts (D4's read)
    return str(z["arm"]), str(z["base"]), (z["mu2"], z["sd2"]), th, fz


def fit(arm, name):
    st1 = load_base(A.base); win = int(st1["win"]); W = st1["W"]; ctrl = arm == "D3ctrl"
    deadline = time.time() + 60 * A.minutes; t0 = time.time()
    frozen = {}
    if arm == "D4":
        _, _, _, th_r, _ = load(A.src); frozen = th_r  # the fitted D3 read, frozen
    tr = train_frame(st1, win, ctrl)
    dv = dev_frame(st1, win, (tr.mu2, tr.sd2), ctrl)
    print(f"{name}: train {tr.n} positions {len(tr.pos)} pairs; dev {dv.n} ({time.time() - t0:.0f}s)", flush=True)
    th0 = init(arm, st1, win); groups = list(th0)
    full = lambda th: {**frozen, **th}  # noqa: E731
    base_dev = float(dv.tok_bits({}, W).mean())
    if frozen:  # D4: the frozen read and INT2 are both in the state; credit for INT2 only
        pass
    x0 = np.concatenate([th0[k].ravel() for k in groups])

    def unpack(x):
        th, at = {}, 0
        for k in groups:
            th[k] = x[at:at + th0[k].size].reshape(th0[k].shape); at += th0[k].size
        return th

    def fg(x, fr):
        th = unpack(x)
        f, g = fr.fg(full(th), groups, W)
        return f + 0.5 * A.lam * float(x @ x), np.concatenate([g[k].ravel() for k in groups]) + A.lam * x

    start = float(dv.tok_bits(full(th0), W).mean())
    rng = np.random.default_rng(2); xc = x0 + 1e-3 * rng.standard_normal(len(x0))
    f0, g0 = fg(xc, dv); worst = 0.0
    for i in list(np.argsort(-np.abs(g0))[:5]) + list(rng.integers(0, len(x0), 5)):
        e = np.zeros_like(xc); e[i] = 1e-5
        num = (fg(xc + e, dv)[0] - fg(xc - e, dv)[0]) / 2e-5
        worst = max(worst, abs(num - g0[i]) / (abs(num) + abs(g0[i]) + 1e-12))
    print(f"{name}: arm {arm} groups {groups} {len(x0)} params; gradcheck {worst:.1e}; base dev {base_dev:.4f} start {start:.4f}", flush=True)
    assert worst < 1e-3, worst
    best, traj, it = [start, x0.copy(), 0], [], [0]

    class Stop(Exception):
        pass

    last = [x0]

    def cb(x):
        it[0] += 1; last[0] = x.copy()
        if time.time() > deadline:
            raise Stop("deadline")
        if it[0] % 5 == 0:
            b = float(dv.tok_bits(full(unpack(x)), W).mean()); traj.append((it[0], b))
            print(f"  {name} {it[0]}: {b:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if b < best[0] - 1e-5:
                best[:] = [b, x.copy(), it[0]]; save(name, full(unpack(x)), arm, tr, {f"f_{k}": v for k, v in frozen.items()})
            elif it[0] - best[2] >= 20:
                raise Stop("early stopping")
    stop = "cap"
    try:
        r = minimize(lambda x: fg(x, tr), x0, jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 300, "maxcor": 20})
        stop = str(r.message)
    except Stop as s_:
        stop = str(s_)
    bl = float(dv.tok_bits(full(unpack(last[0])), W).mean())  # the final iterate (a fit may converge between checks)
    traj.append((it[0], bl))
    if bl < best[0] - 1e-5:
        best[:] = [bl, last[0].copy(), it[0]]
    th = full(unpack(best[1])); save(name, th, arm, tr, {f"f_{k}": v for k, v in frozen.items()})
    rec = {"name": name, "arm": arm, "base": A.base, "base_dev": base_dev, "dev_bits": best[0], "delta": best[0] - base_dev,
           "best_iter": best[2], "stop": stop, "params": len(x0), "gradcheck": worst, "lam": A.lam, "slice": A.slice,
           "trajectory": traj, "seconds": time.time() - t0}
    json.dump(rec, open(f"runs/archd/{name}.json", "w"), indent=1)
    print(name, json.dumps({k: rec[k] for k in ("dev_bits", "delta", "best_iter", "stop", "params")}), flush=True)


def evaluate(names):
    st1 = load_base(A.base); win = int(st1["win"]); W = st1["W"]
    frames = {}
    for name in names:
        arm, base, norm2, th, fz = load(f"runs/explore/archd-{name}.npz") if name != "base" else ("base", A.base, None, {}, {})
        ctrl = arm == "D3ctrl"
        key = (ctrl, None if norm2 is None else float(norm2[0][0]))
        if key not in frames:
            frames[key] = {s: dev_frame(st1, win, norm2, ctrl, s) for s in ("fit", "sel")}
        out = {s: float(f.tok_bits({**fz, **th}, W).mean()) for s, f in frames[key].items()}
        print(f"{name:10s} {arm:7s} dev {out['fit']:.4f} sel(held-out) {out['sel']:.4f}", flush=True)
        with open("runs/archd/eval.jsonl", "a") as f:
            f.write(json.dumps({"name": name, "arm": arm, **out}) + "\n")


class GenModel2(H.GenModel):
    """Generation / diagnostics with the second block: the frozen first block (hist.GenModel's computation), then the
    second read over the window's first-block OUTPUT states (stored at push: the rows that have read each word), then
    the second INT stage, then the readout. D3ctrl is evaluated with the real states (its control is training-time)."""

    def __init__(self, path):
        arm, base, (self.mu2, self.sd2), th, fz = load(path)
        super().__init__(G3, "H2xL+R", base, "runs/explore/bnd001-PREV@H2xLR.npy", NV)
        # The ARCH-D arm goes in its own attribute: hist.GenModel._state() reads self.arm ("H2xL+R") to choose the first
        # block's within-sentence tables. Overwriting it (before 2026-12-08) dropped them from a sentence's second word on.
        self.arch_arm, self.th2, self.h2 = arm, {**fz, **th}, []

    def reset(self):
        super().reset(); self.h2 = []

    def _block1(self, seq):
        F, X = self._state(seq)
        h = self.hist[::-1]
        toks = np.concatenate([x[0] for x in h]) if h else np.zeros(0, dtype=np.int64)
        dist = np.concatenate([np.full(len(x[0]), d) for d, x in enumerate(h)]) if h else np.zeros(0, dtype=np.int64)
        sums = [x[1] for x in h] if self.use_t else []
        out = X.copy()
        for t in range(len(seq)):
            out[t, D:2 * D] += H.read_one(self.st, F["X0"][t, D:], toks, dist, sums, self.VP, G3.EMB)
        s_ = (out - self.mu) / self.sd
        out[:, :self.DO] += ((s_ @ self.th["P"]) * (s_ @ self.th["R"])) @ self.th["O"]
        return F, out

    def push(self, ids):
        if not len(ids):
            return
        ids = np.asarray(list(ids), dtype=np.int64)
        _, X2 = self._block1(list(ids) + [G3.V])
        keep = np.flatnonzero(ids < self.nvocab)
        self.h2 = (self.h2 + [(ids[keep], (X2[keep + 1] - self.mu2) / self.sd2)])[-self.win:]
        super().push(list(ids))

    def logits(self, prefix, all_positions=False):
        seq = list(prefix) + ([] if all_positions else [G3.V])
        F, X2 = self._block1(seq)
        th, h = self.th2, self.h2[::-1]
        if any(k in th for k in READ) and h:
            toks = np.concatenate([x[0] for x in h]); Ssrc = np.concatenate([x[1] for x in h])
            dist = np.concatenate([np.full(len(x[0]), d) for d, x in enumerate(h)])
            S1 = (X2 - self.mu2) / self.sd2
            qA = F["X0"][:, D:] @ th["Q2"] if "Q2" in th else S1 @ th["Qc"]
            sc = qA @ (G3.EMB[toks] @ th["K2"]).T + th["beta2"][dist]
            if "Kc" in th:
                sc = sc + qA @ (Ssrc @ th["Kc"]).T
            b = np.exp(sc - sc.max(1, keepdims=True)); b /= b.sum(1, keepdims=True)
            X2[:, D:2 * D] += (b @ self.VP[toks]) @ th["M2"] if "M2" in th else (b @ Ssrc) @ th["V2"]
        if "INT2" in th:
            X2[:, :DO] += K2.forward("INT", th["INT2"], (X2 - self.mu2) / self.sd2, None)
        Z = X2 @ self.st["W"][:-1] + self.st["W"][-1]
        return Z if all_positions else Z[len(prefix)]


if __name__ == "__main__":
    os.makedirs("runs/archd", exist_ok=True)
    if A.stage == "fit":
        fit(A.args[0], A.args[1])
    else:
        evaluate(A.args)
