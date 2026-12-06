"""EXPLORATORY (2026-12-06, QLM-BLK-001): a second contextual block (v6/block2.py) on the best first block,
H2xL+R + the addressed previous-sentence read (BND-002 PQC@H2xLR), all frozen; readout frozen (H2xL+R's).
Arms: ATT (second attention: contextual Q, K and V), INT (explicit second-order interactions), ATT+INT (both).
Learned by local credit through the frozen readout; L-BFGS; training sentences 0-29,999 (continuous); early stopping on
dev 0-999 (every 5 iterations, stop after 20 without improvement). Select and confirm5 are not read.
Diagnostics on dev 0-999: bits per class (BND-001's cross/copy/new/function), bits of the END token (sentence
completion), bits by position in the sentence.
Usage: QLM_REPR=<engine> python3 v6/blk001.py ARM [ARM ...]"""
import json, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARGS = sys.argv[1:]
assert ARGS and all(a in ("ATT", "INT", "ATT+INT") for a in ARGS), ARGS
os.environ["BND_BASE"] = "H2xL+R"
sys.argv = [sys.argv[0], "PQC"]  # bnd002's argument check (its main() is not run)
_src = open(os.path.join(HERE, "bnd002.py")).read()
B = {"__name__": "bnd002_defs", "__file__": os.path.join(HERE, "bnd002.py")}
exec(compile(_src[:_src.index("\nmain()")], "bnd002.py", "exec"), B)
sys.argv = [sys.argv[0]] + ARGS
import block2 as K  # noqa: E402

G3, qlm, D, V = B["G3"], B["qlm"], B["D"], B["V"]
WF = np.ascontiguousarray(B["WF"])
OUT = "docs/tables/explore/blk001.json"
LAMBDA = float(os.environ.get("BLK_LAMBDA", "1e-6"))
DEADLINE = float(os.environ.get("BLK_DEADLINE", "4102444800"))
XPQC = np.load("runs/explore/bnd002-PQC@H2xLR.npy")
ns1 = B["_ns"]


PREV = [p.split(":") for p in os.environ.get("BLK_PREV", "").split(",") if p]  # earlier stages (arm:path:norm), applied in order
STAGE = len(PREV) + 1  # this fit's stage; stage 1 reads the first block's state


def state(F, seqs, sid):
    h = B["Arm"](F, seqs, ns1["prev_index"](sid, False), "PQC")
    X, pr = h.X(XPQC)[0], K.Pairs(F["d"]["pos"], F["kn"], len(F["y"]))
    for arm_, path, nrm in PREV:
        n_ = np.load(nrm)
        X = X.copy()
        X[:, :K.DO] += K.forward(arm_, np.load(path), (X - n_["mu"]) / n_["sd"], pr)
    return X, F["y"], pr


def main():
    tr, dv = G3.SRC["ro"], G3.SRC["fit"]
    sid_tr, sid_dv = ns1["stories"]("data/ts/train.txt.story", len(tr)), ns1["stories"]("data/ts/dev.txt.story", len(dv))
    X1t, yt, prt = state(G3.F_ro(), tr, sid_tr)
    X1d, yd, prd = state(G3.F_fit(), dv, sid_dv)
    mu, sd = X1t.mean(0), X1t.std(0) + 1e-8
    np.savez("runs/explore/blk001-norm.npz" if STAGE == 1 else f"runs/explore/blk001-norm-s{STAGE}.npz", mu=mu, sd=sd)
    St, Sd = (X1t - mu) / sd, (X1d - mu) / sd
    cls = ns1["classes"](dv, ns1["prev_index"](sid_dv, False))
    posn = np.concatenate([np.arange(len(s)) for s in dv])
    endm = yd == V
    print(f"train {len(yt)} positions, {len(prt.pos)} pairs; dev {len(yd)}", flush=True)

    def tok_bits(x, X1, S, y, pr):
        X = X1.copy()
        X[:, :K.DO] += K.forward(arm, x, S, pr)
        Z = X @ WF[:-1] + WF[-1]
        Z -= Z.max(1, keepdims=True)
        return -(Z[np.arange(len(Z)), y] - np.log(np.exp(Z).sum(1))) / np.log(2)

    def fg(x, X1, S, y, pr):
        o, c, th = K.forward(arm, x, S, pr, keep=True)
        X = X1.copy()
        X[:, :K.DO] += o
        f, g = qlm.linear_nll_grad_input(np.ascontiguousarray(X), y, WF, 0, K.DO)
        gr = K.backward(arm, S, pr, c, th, np.asarray(g))
        return f + 0.5 * LAMBDA * float(x @ x), gr + LAMBDA * x

    for arm in ARGS:
        t0 = time.time()
        base = tok_bits(np.zeros(len(K.init(arm))), X1d, Sd, yd, prd)
        x0 = K.init(arm)
        # gradient check on the dev split (largest-gradient coordinates and some random ones)
        f0, g0 = fg(x0 + 1e-3 * np.random.default_rng(1).standard_normal(len(x0)), X1d, Sd, yd, prd)
        xc = x0 + 1e-3 * np.random.default_rng(1).standard_normal(len(x0))
        worst = 0.0
        for i in list(np.argsort(-np.abs(g0))[:6]) + list(np.random.default_rng(2).integers(0, len(x0), 4)):
            e = np.zeros_like(xc)
            e[i] = 1e-5
            num = (fg(xc + e, X1d, Sd, yd, prd)[0] - fg(xc - e, X1d, Sd, yd, prd)[0]) / 2e-5
            worst = max(worst, abs(num - g0[i]) / (abs(num) + abs(g0[i]) + 1e-12))
        print(f"{arm}: {len(x0)} parameters; gradient check {worst:.1e}; base (H2xL+R+PQC) dev {base.mean():.4f}", flush=True)
        assert worst < 1e-3, worst
        best = [float(tok_bits(x0, X1d, Sd, yd, prd).mean()), x0.copy(), 0]
        hist, it = [f"0: {best[0]:.4f}"], [0]

        class Stop(Exception):
            pass

        def cb(x):
            it[0] += 1
            if time.time() > DEADLINE:
                raise Stop("deadline")
            if it[0] % 5 == 0:
                b_ = float(tok_bits(x, X1d, Sd, yd, prd).mean())
                hist.append(f"{it[0]}: {b_:.4f}")
                print(f"  {arm} {hist[-1]} ({time.time() - t0:.0f}s)", flush=True)
                if b_ < best[0] - 1e-5:
                    best[:] = [b_, x.copy(), it[0]]
                elif it[0] - best[2] >= 20:
                    raise Stop("early stopping (dev 0-999)")

        stop = "iteration cap"
        try:
            r_ = minimize(lambda x: fg(x, X1t, St, yt, prt), x0, jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 300, "maxcor": 20})
            stop = str(r_.message)
        except Stop as s_:
            stop = str(s_)
        tag = arm.replace("+", "") + ("" if K.M == 32 else f"m{K.M}") + ("" if STAGE == 1 else f"-s{STAGE}")
        np.save(f"runs/explore/blk001-{tag}.npy", best[1])
        b1 = tok_bits(best[1], X1d, Sd, yd, prd)
        byc = {c: {"base": float(base[cls == c].mean()), "arm": float(b1[cls == c].mean())} for c in ("cross", "copy", "new", "function")}
        byc["END"] = {"base": float(base[endm].mean()), "arm": float(b1[endm].mean())}
        byp = {f"{a}-{b}": {"base": float(base[(posn >= a) & (posn < b)].mean()), "arm": float(b1[(posn >= a) & (posn < b)].mean())} for a, b in ((0, 2), (2, 5), (5, 9), (9, 41))}
        rec = {"note": __doc__.split("\n")[0], "arm": tag, "dev_bits": best[0], "base_dev_bits": float(base.mean()), "best_iter": best[2], "stop": stop,
               "trajectory": hist, "by_class": byc, "by_position": byp, "gradcheck": worst, "lambda": LAMBDA, "params": len(x0),
               "seconds": time.time() - t0, "train_sentences": len(tr)}
        json.dump(rec, open(OUT.replace(".json", f"-{tag}.json"), "w"), indent=1)  # one file per arm (arms run in parallel)
        print(tag, json.dumps({k: {a: round(b, 3) for a, b in v.items()} for k, v in {**byc, **byp}.items()}), f"dev {best[0]:.4f} vs base {base.mean():.4f}", flush=True)


main()
