"""EXPLORATORY (2026-12-06, QLM-BND-001): does training on continuous multi-sentence text recover what the sentence
boundary loses? (QLM-COHERENCE-001: content words seen only in earlier sentences are 13.5% of tokens and cost 7.5 bits.)

Base: GEN-003's H2x, frozen (FR attention and readout; dV, V2, Ux). One added read, from the PREVIOUS sentence of the
same story:
    r_t += sum_j b_j VP[w_j]      b uniform over the previous sentence's tokens (END excluded)
a weighted read of a learned table VP (V+2 x D), learned by local credit through the frozen readout (the chain rule
across one frozen stage; no neural layer). Arms, identical in parameters, optimiser, penalty and data:
  PREV   the previous sentence of the same story (none at a story's first sentence: no read)
  OTHER  the control: the previous sentence of a DIFFERENT story (a fixed shift of the same sentences by half the corpus; same
         positions read, same token statistics, no continuity). PREV - OTHER is the continuity gain; OTHER - H2x is
         what extra capacity alone buys.
Data: training sentences 0-29,999 in corpus order (stories by data/ts/train.txt.story); early stopping on dev 0-999
(dev.txt.story). Select and confirm5 are not read. Per-class dev bits: CROSS (a content word in the previous sentence
and not earlier in the current one), COPY (a content word earlier in the current sentence), NEW, FUNCTION.
Usage: QLM_REPR=<engine> python3 v6/bnd001.py ARM [ARM ...]"""
import json, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))
ARGS = sys.argv[1:]  # before gen003's import, which rewrites sys.argv for its own loaders
assert ARGS and all(a in ("PREV", "OTHER") for a in ARGS), ARGS
import gen003 as G3  # noqa: E402

qlm, D, V = G3.qlm, G3.D, G3.V
sp = G3.sp
# BND_BASE (default H2x): the frozen base (its tables and, for +R, readout); non-default results carry "@<base>"
BASE = os.environ.get("BND_BASE", "H2x")
SUF = "" if BASE == "H2x" else "@" + BASE.replace("+", "")
WF = G3.readout(BASE)
TH = G3.theta(BASE)
OUT = "docs/tables/explore/bnd001.json"
LAMBDA = float(os.environ.get("BND_LAMBDA", "1e-6"))
DEADLINE = float(os.environ.get("BND_DEADLINE", "4102444800"))
vocab = open(os.path.join(G3.FRCK, "vocab.txt")).read().splitlines()
FUNC = set("the a an and to was he she it they of in his her said is with on for that had were at you i but so be not "
           "very then one day their them we me my up all too could would did do saw went time".split())
content = np.array([w.isalpha() and w not in FUNC for w in vocab] + [False, False])


def stories(path, n):
    return [int(x) for x in open(path)][:n]


def prev_index(sid, other):
    """Per sentence, the sentence whose tokens are read (or -1). other: a fixed derangement to another story."""
    prev = np.array([i - 1 if i > 0 and sid[i] == sid[i - 1] else -1 for i in range(len(sid))])
    if not other:
        return prev
    has = np.flatnonzero(prev >= 0)
    # a fixed shift by half the readers (far apart in the corpus, so another story); advanced until no reader
    # gets its own story
    for k in range(len(has) // 2, len(has)):
        perm = np.roll(has, k)
        if not any(sid[prev[a]] == sid[prev[b]] for a, b in zip(has, perm)):
            break
    assert not any(sid[prev[a]] == sid[prev[b]] for a, b in zip(has, perm)), "derangement"
    out = prev.copy()
    out[has] = prev[perm]
    return out


def bag(seqs, src):
    """B (n x V+2): each position of sentence i reads uniformly the tokens (END excluded) of sentence src[i]."""
    rows, cols, vals, o = [], [], [], 0
    for i, s in enumerate(seqs):
        if src[i] >= 0:
            toks = [w for w in seqs[src[i]] if w != G3.V]
            toks = [w for w in toks if w < len(vocab)]
            if toks:
                for t in range(len(s)):
                    rows += [o + t] * len(toks)
                    cols += toks
                    vals += [1.0 / len(toks)] * len(toks)
        o += len(s)
    return sp.csr_matrix((vals, (rows, cols)), shape=(o, V + 2))


def classes(seqs, src):
    out = []
    for i, s in enumerate(seqs):
        prev = set(seqs[src[i]]) if src[i] >= 0 else set()
        seen = set()
        for w in s:
            if not content[w]:
                out.append("function")
            elif w in seen:
                out.append("copy")
            elif w in prev:
                out.append("cross")
            else:
                out.append("new")
            seen.add(w)
    return np.array(out)


class Arm:
    def __init__(self, F, seqs, src):
        self.Xb, self.y, self.B = G3.X_of(F, TH), F["y"], bag(seqs, src)

    def X(self, VP):
        X = self.Xb.copy()
        X[:, D:2 * D] += self.B @ VP
        return np.ascontiguousarray(X)

    def fg(self, x, lam):
        VP = x.reshape(V + 2, D)
        f, g = qlm.linear_nll_grad_input(self.X(VP), self.y, np.ascontiguousarray(WF), 0, 2 * D)
        g = np.asarray(g)[:, D:]
        return f + 0.5 * lam * float(x @ x), np.asarray(self.B.T @ g).ravel() + lam * x

    def tok_bits(self, x):
        Z = self.X(x.reshape(V + 2, D)) @ WF[:-1] + WF[-1]
        Z -= Z.max(1, keepdims=True)
        return -(Z[np.arange(len(Z)), self.y] - np.log(np.exp(Z).sum(1))) / np.log(2)


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"note": __doc__.split("\n")[0], "arms": {}}
    tr, dv = G3.SRC["ro"], G3.SRC["fit"]
    sid_tr = stories("data/ts/train.txt.story", len(tr))
    sid_dv = stories("data/ts/dev.txt.story", len(dv))
    Fr, Ff = G3.F_ro(), G3.F_fit()
    cls = classes(dv, prev_index(sid_dv, False))  # classes by the TRUE previous sentence, for every arm
    res["dev_class_share"] = {c: float(np.mean(cls == c)) for c in ("cross", "copy", "new", "function")}
    res["dev_sentences_with_previous"] = float(np.mean(prev_index(sid_dv, False) >= 0))
    for arm in ARGS:
        t0 = time.time()
        other = arm == "OTHER"
        h = Arm(Fr, tr, prev_index(sid_tr, other))
        hd = Arm(Ff, dv, prev_index(sid_dv, other))
        x0 = np.zeros((V + 2) * D)
        b0 = hd.tok_bits(x0)
        # gradient check (central differences, largest-gradient coordinates) on the dev frame
        xc = 0.01 * np.random.default_rng(1).standard_normal(len(x0))
        f0, g0 = hd.fg(xc, LAMBDA)
        worst = 0.0
        for i in np.argsort(-np.abs(g0))[:10]:
            e = np.zeros_like(xc)
            e[i] = 1e-5
            num = (hd.fg(xc + e, LAMBDA)[0] - hd.fg(xc - e, LAMBDA)[0]) / 2e-5
            worst = max(worst, abs(num - g0[i]) / (abs(num) + abs(g0[i])))
        print(f"{arm}: gradient check {worst:.1e}", flush=True)
        assert worst < 1e-4
        best = [float(b0.mean()), x0.copy(), 0]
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
                elif it[0] - best[2] >= 15:
                    raise Stop("early stopping (dev 0-999)")

        stop = "iteration cap"
        try:
            r_ = minimize(lambda x: h.fg(x, LAMBDA), x0, jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 200, "maxcor": 20})
            stop = str(r_.message)
        except Stop as s_:
            stop = str(s_)
        np.save(f"runs/explore/bnd001-{arm}{SUF}.npy", best[1])
        b1 = hd.tok_bits(best[1])
        byc = {c: {"H2x": float(b0[cls == c].mean()), "arm": float(b1[cls == c].mean())} for c in ("cross", "copy", "new", "function")}
        cur = json.load(open(OUT)) if os.path.exists(OUT) else res
        cur.setdefault("arms", {})[arm + SUF] = {"base": BASE, "dev_bits": best[0], "H2x_dev_bits": float(b0.mean()), "best_iter": best[2], "stop": stop,
                                          "trajectory": hist, "by_class": byc, "gradcheck": worst, "lambda": LAMBDA,
                                          "params": len(x0), "seconds": time.time() - t0, "train_sentences": len(tr)}
        for k in ("note", "dev_class_share", "dev_sentences_with_previous"):
            cur[k] = res[k]
        json.dump(cur, open(OUT, "w"), indent=1)
        print(arm + SUF, json.dumps(cur["arms"][arm + SUF]["by_class"]), f"dev {best[0]:.4f} vs H2x {b0.mean():.4f}", flush=True)


main()
