"""EXPLORATORY (2026-12-06, QLM-BND-002): ADDRESSING the previous sentence. QLM-BND-001's PREV read the previous
sentence uniformly (b_j = 1/n) through a learned table VP (-0.059 dev bits, all continuity). Here VP is FROZEN at PREV's
values and only the addressing is learned (GEN-004's addressing-only design):
    b_tj = softmax_j( (q_t Q) . (k_j K) )  over the previous sentence's tokens j (END excluded); 0 start = uniform
  PQC  q_t = s1(t), the position's first-pass state (128: [r1 | H1 | K4], CONTEXTUAL); k_j = e(w_j); Q 128 x 8, K 64 x 8
  PQL  q_t = e(cur_t), the current word (LEXICAL control);                   k_j = e(w_j); Q 64 x 12, K 64 x 12
(1,536 parameters each.) Learned by local credit through the frozen readout (the chain rule across one frozen stage;
no neural layer); same data (training sentences 0-29,999, continuous by data/ts/train.txt.story), optimiser, penalty,
early stopping on dev 0-999. Select and confirm5 are not read. Per-class dev bits as BND-001.
Usage: QLM_REPR=<engine> python3 v6/bnd002.py ARM [ARM ...]"""
import json, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))
ARGS = sys.argv[1:]  # before gen003's import, which rewrites sys.argv
assert ARGS and all(a in ("PQC", "PQL") for a in ARGS), ARGS
import gen003 as G3  # noqa: E402

qlm, D, V, sp = G3.qlm, G3.D, G3.V, G3.sp
BASE = os.environ.get("BND_BASE", "H2x")  # as bnd001.py: the frozen base; non-default results carry "@<base>"
WIN = int(os.environ.get("BND_WIN", "1"))  # COHERENCE-002: read over the last WIN sentences
SUF = ("" if BASE == "H2x" else "@" + BASE.replace("+", "")) + ("" if WIN == 1 else f"-w{WIN}")
WF = G3.readout(BASE)
TH = G3.theta(BASE)
OUT = "docs/tables/explore/bnd002.json"
LAMBDA = float(os.environ.get("BND_LAMBDA", "1e-6"))
DEADLINE = float(os.environ.get("BND_DEADLINE", "4102444800"))
RANK = {"PQC": 8, "PQL": 12}
VP = np.load(f"runs/explore/bnd001-PREV{SUF.split('-w')[0]}.npy").reshape(V + 2, D)  # previous-sentence values (frozen, any window)
_src = open(os.path.join(HERE, "bnd001.py")).read()
sys.argv = [sys.argv[0], "PREV"]  # satisfies bnd001's argument check (its main() is not run)
_ns = {"__name__": "bnd001_defs", "__file__": os.path.join(HERE, "bnd001.py")}
exec(compile(_src[:_src.index("\nmain()")], "bnd001.py", "exec"), _ns)  # bnd001's definitions, without running it
prev_index, classes, stories = _ns["prev_index"], _ns["classes"], _ns["stories"]


class Arm:
    def __init__(self, F, seqs, src, arm):
        self.Xb, self.y = G3.X_of(F, TH), F["y"]
        pos, w, o = [], [], 0
        for i, s in enumerate(seqs):
            toks, j = [], i  # the last WIN sentences of the story (WIN = 1: the previous sentence, as BND-002)
            for _ in range(WIN):
                j = src[j]
                if j < 0:
                    break
                toks = [x for x in seqs[j] if x < len(_ns["vocab"])] + toks
            for t in range(len(s)):
                if toks:
                    pos += [o + t] * len(toks)
                    w += toks
            o += len(s)
        self.n, self.pos, self.w = o, np.asarray(pos, dtype=np.int64), np.asarray(w, dtype=np.int64)
        self.starts = np.flatnonzero(np.r_[True, self.pos[1:] != self.pos[:-1]]) if len(pos) else np.zeros(0, dtype=np.int64)
        self.segpos = self.pos[self.starts]
        self.qf = F["X0"][:, D:] if arm == "PQC" else G3.EMB[F["d"]["cur"]]
        self.kf = G3.EMB[self.w]
        self.vk = VP[self.w]  # pair values (frozen)
        self.r = RANK[arm]

    def unpack(self, x):
        a = self.qf.shape[1] * self.r
        return x[:a].reshape(-1, self.r), x[a:].reshape(D, self.r)

    def beta(self, Q, K):
        s = ((self.qf @ Q)[self.pos] * (self.kf @ K)).sum(1)
        mx = np.zeros(self.n)
        mx[self.segpos] = np.maximum.reduceat(s, self.starts)
        ex = np.exp(s - mx[self.pos])
        z = np.bincount(self.pos, ex, minlength=self.n)
        return ex / z[self.pos]

    def X(self, x):
        b = self.beta(*self.unpack(x))
        X = self.Xb.copy()
        for c in range(D):
            X[:, D + c] += np.bincount(self.pos, b * self.vk[:, c], minlength=self.n)
        return np.ascontiguousarray(X), b

    def fg(self, x, lam):
        Q, K = self.unpack(x)
        X, b = self.X(x)
        f, g = qlm.linear_nll_grad_input(X, self.y, np.ascontiguousarray(WF), 0, 2 * D)
        g = np.asarray(g)[:, D:]
        a = (g[self.pos] * self.vk).sum(1)
        abar = np.bincount(self.pos, b * a, minlength=self.n)
        ds = b * (a - abar[self.pos])
        qq, kk = self.qf @ Q, self.kf @ K
        seg = np.zeros((self.n, self.r))
        for c in range(self.r):
            seg[:, c] = np.bincount(self.pos, ds * kk[:, c], minlength=self.n)
        dQ = self.qf.T @ seg
        dK = self.kf.T @ (ds[:, None] * qq[self.pos])
        return f + 0.5 * lam * float(x @ x), np.concatenate([dQ.ravel(), dK.ravel()]) + lam * x

    def tok_bits(self, x):
        Z = self.X(x)[0] @ WF[:-1] + WF[-1]
        Z -= Z.max(1, keepdims=True)
        return -(Z[np.arange(len(Z)), self.y] - np.log(np.exp(Z).sum(1))) / np.log(2)


def main():
    tr, dv = G3.SRC["ro"], G3.SRC["fit"]
    sid_tr, sid_dv = stories("data/ts/train.txt.story", len(tr)), stories("data/ts/dev.txt.story", len(dv))
    Fr, Ff = G3.F_ro(), G3.F_fit()
    cls = classes(dv, prev_index(sid_dv, False))
    for arm in ARGS:
        t0 = time.time()
        h = Arm(Fr, tr, prev_index(sid_tr, False), arm)
        hd = Arm(Ff, dv, prev_index(sid_dv, False), arm)
        n = (hd.qf.shape[1] + D) * hd.r
        x0 = np.zeros(n)
        b_uniform = hd.tok_bits(x0)  # = BND-001 PREV exactly (uniform read of the same table)
        rng = np.random.default_rng(0)
        x0 = 0.05 * rng.standard_normal(n) / np.sqrt(hd.r)
        xc = x0.copy()
        f0, g0 = hd.fg(xc, LAMBDA)
        worst = 0.0
        for i in np.argsort(-np.abs(g0))[:10]:
            e = np.zeros_like(xc)
            e[i] = 1e-5
            num = (hd.fg(xc + e, LAMBDA)[0] - hd.fg(xc - e, LAMBDA)[0]) / 2e-5
            worst = max(worst, abs(num - g0[i]) / (abs(num) + abs(g0[i])))
        print(f"{arm}: gradient check {worst:.1e}; uniform (PREV) dev {b_uniform.mean():.4f}", flush=True)
        assert worst < 1e-4
        best = [float(hd.tok_bits(x0).mean()), x0.copy(), 0]
        hist, it = [f"0: {best[0]:.4f}"], [0]

        class Stop(Exception):
            pass

        def cb(x):
            it[0] += 1
            if time.time() > DEADLINE:
                raise Stop("deadline")
            if it[0] % 5 == 0:
                b_ = float(hd.tok_bits(x).mean())
                hist.append(f"{it[0]}: {b_:.4f}")
                print(f"  {arm} {hist[-1]} ({time.time() - t0:.0f}s)", flush=True)
                if b_ < best[0] - 1e-5:
                    best[:] = [b_, x.copy(), it[0]]
                elif it[0] - best[2] >= 20:
                    raise Stop("early stopping (dev 0-999)")

        stop = "iteration cap"
        try:
            r_ = minimize(lambda x: h.fg(x, LAMBDA), x0, jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 200, "maxcor": 20})
            stop = str(r_.message)
        except Stop as s_:
            stop = str(s_)
        np.save(f"runs/explore/bnd002-{arm}{SUF}.npy", best[1])
        b1 = hd.tok_bits(best[1])
        byc = {c: {"uniform": float(b_uniform[cls == c].mean()), "arm": float(b1[cls == c].mean())} for c in ("cross", "copy", "new", "function")}
        cur = json.load(open(OUT)) if os.path.exists(OUT) else {"note": __doc__.split("\n")[0], "arms": {}}
        cur["arms"][arm + SUF] = {"base": BASE, "dev_bits": best[0], "uniform_PREV_dev_bits": float(b_uniform.mean()), "best_iter": best[2], "stop": stop,
                            "trajectory": hist, "by_class": byc, "gradcheck": worst, "lambda": LAMBDA, "params": n, "rank": hd.r,
                            "seconds": time.time() - t0, "train_sentences": len(tr)}
        json.dump(cur, open(OUT, "w"), indent=1)
        print(arm + SUF, json.dumps(byc), f"dev {best[0]:.4f} vs uniform {b_uniform.mean():.4f}", flush=True)


main()
