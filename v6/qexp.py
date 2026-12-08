"""Shared pieces for the small post-parity experiments (REPRESENTATION-001, CONTEXT-001).

- The engine: the `qlm` package built from engine main (QLM_PKG, default ~/chris-source/qlm-py-main), or the legacy
  build only if QLM_REPR is set (v6/qlm_build.py); never the installed extension.
- Data: train-N (learning), dev 0-999 (`fit`, every choice), select dev 1000-2999 (`sel`, the
  report); confirm5 is not read.
- The select-split breakdown groups and story bootstrap of QLM-BLOCK-PARITY-001.
- FBLOCK's ML readout rule (refit), and per-token scoring with read counts.
Prototype status: shared utility; engine loader, scoring and the early-stopped readout fit; uses qlm-block::readout::linear.
"""
import collections, hashlib, json, math, os, subprocess, sys, time

import numpy as np
from scipy.optimize import minimize

# The engine (engine requirement 8, 2026-12-08): the `qlm` PACKAGE built from engine main, installed in isolation at
# QLM_PKG (default ~/chris-source/qlm-py-main; one engine at one revision per process). The legacy single-module build
# (QLM_ENGINE's target/pyrepr, a 3 Dec build) is used only if QLM_REPR is set explicitly (v6/qlm_build.py). Parity of a
# new build against the old: tools/engine_parity.py.
ENGINE_DIR = os.path.expanduser(os.environ.get("QLM_ENGINE", "~/chris-source/qlm"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qlm_build  # noqa: E402
qlm = qlm_build.qlm  # the whole module, as importers (qexp.qlm) expect; the readout fit below uses qlm_build.learn

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(R)
sys.path.insert(0, os.path.join(R, "v2"))
import core  # noqa: E402

SIZES = {"1k": 1000, "10k": 10000, "100k": 100000}


class Exp:
    def __init__(self, size, name):
        self.size, self.n = size, SIZES[size]
        core.setup("data/ts", self.n)
        self.vocab = core.vocab
        self.END = len(core.vocab)
        enc = lambda s: [core.wid[w] for w in s] + [self.END]
        self.train = [enc(s) for s in core.train]
        self.fit = [enc(core.dev[i]) for i in range(0, 1000)]
        self.sel = [enc(core.dev[i]) for i in range(1000, 3000)]
        # QEXP_LOG=- logs to stdout only: for code that executes an experiment's definitions without running it (e.g.
        # v6/story_ref.py), so a reference load never appends to the experiment's tracked run log
        self.logf = None if os.environ.get("QEXP_LOG") == "-" else open(f"docs/tables/{name}.log", "a")
        self._groups()

    def log(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        if self.logf is not None:
            self.logf.write(s + "\n")
            self.logf.flush()

    def _groups(self):
        story = [int(x) for x in open("data/ts/dev.txt.story")]
        counts = collections.Counter(w for l in open("data/ts/train-100000.txt") for w in l.split())
        rank = {w: i for i, (w, _) in enumerate(counts.most_common())}
        pos, freq, elig, ts = [], [], [], []
        for i in range(1000, 3000):
            s = core.dev[i] + ["END"]
            for t, w in enumerate(s):
                pos.append(t)
                r = rank.get(w)
                freq.append("END" if w == "END" else "top50" if r is not None and r < 50 else "51-500" if r is not None and r < 500 else "rarer")
                elig.append(w != "END" and w in s[:t])
                ts.append(story[i])
        pos, freq, elig = np.array(pos), np.array(freq), np.array(elig)
        assert len(pos) == 25865
        self.pos = pos
        bands = {"0-1": pos <= 1, "2-4": (pos >= 2) & (pos <= 4), "5-9": (pos >= 5) & (pos <= 9), "10+": pos >= 10}
        self.groups = {**{f"pos {k}": v for k, v in bands.items()}, **{f"freq {k}": freq == k for k in ("top50", "51-500", "rarer", "END")},
                       "retrieval-eligible": elig, "not eligible": ~elig}
        us, self.sidx = np.unique(np.array(ts), return_inverse=True)
        self.nst = len(us)
        self.BOOT = np.random.default_rng(0).integers(0, len(us), size=(10000, len(us)))
        self.scnt = np.bincount(self.sidx, minlength=len(us)).astype(float)

    def breakdown(self, b):
        return {"bits": float(b.mean()), **{g: float(b[m].mean()) for g, m in self.groups.items()}}

    def contrast(self, a, b):
        d = a - b
        ssum = np.bincount(self.sidx, d, minlength=self.nst)
        bs = ssum[self.BOOT].sum(1) / self.scnt[self.BOOT].sum(1)
        ci = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
        return {"diff": float(d.mean()), "ci95": ci, "counts": bool((ci[0] > 0 or ci[1] < 0) and abs(d.mean()) >= 0.05),
                "by_group": {g: float(d[m].mean()) for g, m in self.groups.items()}}

    def score(self, m, seqs=None):
        """Per-token bits on the select split (or seqs), and reads and read mass per position
        (overall and by group)."""
        seqs = self.sel if seqs is None else seqs
        lp, nr, ms = [], [], []
        for s in seqs:
            o = m.run(s)
            lp.append(o["logp"])
            nr += [len(r) for r in o["routes"]]
            ms += [sum(w for _, w in r) for r in o["routes"]]
        bits = -np.concatenate(lp) / math.log(2)
        e = m.evaluate(seqs)
        assert abs(bits.mean() - e["bits"]) < 1e-9
        nr, ms = np.array(nr, float), np.array(ms)
        reads = {"reads": float(nr.mean()), "mass": float(ms.mean())}
        if seqs is self.sel:
            reads["by_group"] = {g: {"reads": float(nr[k].mean()), "mass": float(ms[k].mean())} for g, k in self.groups.items() if g.startswith("pos")}
        return bits, reads

    def bits(self, m, seqs):
        return m.evaluate(seqs)["bits"]

    def refit_readout(self, m, tag):
        """FBLOCK's ML readout rule on a model's own states (see fit_linear)."""
        X, y = m.states(self.train)
        Xf, yf = m.states(self.fit)
        W, rec = self.fit_linear(X, y, Xf, yf, m.readout(), tag)
        return m.with_readout(W), rec

    def fit_linear(self, X, y, Xf, yf, W0, tag, deadline=None, maxiter=300):
        """FBLOCK's ML readout rule: L-BFGS-B on the training NLL from W0 (maxiter 300, maxcor 20,
        no penalty), dev 0-999 every 10 iterations, best kept, stop after 30 without improvement.
        X: N x D states, W0: (D + 1) x V1. `maxiter` is the iteration budget (300 unless a protocol
        declares otherwise); the record counts training and dev evaluations."""
        t0 = time.time()
        X, Xf = np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(Xf, dtype=np.float64)
        y, yf = np.array(y, dtype=np.int64), np.array(yf, dtype=np.int64)
        shape = W0.shape
        assert shape[0] == X.shape[1] + 1

        nev = [0, 0]

        def nll(w):
            nev[0] += 1
            f, g = qlm_build.learn.linear_nll_grad(X, y, np.ascontiguousarray(w.reshape(shape)))
            return f, g.ravel()

        def dev(w):
            nev[1] += 1
            return qlm_build.learn.linear_nll(Xf, yf, np.ascontiguousarray(w.reshape(shape))) / math.log(2)

        best, it, hist = [dev(W0.ravel()), W0.ravel().copy(), 0], [0], []
        hist.append(f"0: {best[0]:.4f}")

        class Stop(Exception):
            pass

        class Deadline(Exception):
            pass

        def cb(wk):
            it[0] += 1
            if deadline is not None and time.time() > deadline:
                raise Deadline
            if it[0] % 10 == 0:
                b = dev(wk)
                hist.append(f"{it[0]}: {b:.4f}")
                if b < best[0] - 1e-5:
                    best[:] = [b, wk.copy(), it[0]]
                elif it[0] - best[2] >= 30:
                    raise Stop

        stop = "iteration cap"
        try:
            res = minimize(nll, W0.ravel(), jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": maxiter, "maxcor": 20})
            stop = str(res.message)
            b = dev(res.x)
            if b < best[0]:
                best[:] = [b, res.x.copy(), it[0]]
        except Stop:
            stop = "early stopping (dev 0-999)"
        except Deadline:
            stop = "BUDGET STOP (deadline)"
        W = np.ascontiguousarray(best[1].reshape(shape))
        rec = {"dev_fit_start": float(hist[0].split()[-1]), "dev_fit_bits": best[0], "best_iter": best[2], "stop": stop, "trajectory": hist,
               "seconds": time.time() - t0, "train_positions": len(y), "inputs": X.shape[1],
               "maxiter": maxiter, "train_evals": nev[0], "dev_evals": nev[1], "dev_positions": len(yf)}
        self.log(f"  {tag} readout refit ({X.shape[1]} inputs): dev 0-999 {hist[0].split()[-1]} -> {best[0]:.4f} (best at {best[2]}); {stop}; {time.time() - t0:.0f}s")
        return W, rec


def provenance(path_npy, base_id, **kw):
    """Identity for a derived table: its sha256, the base checkpoint, revisions and settings."""
    sha = hashlib.sha256(open(path_npy, "rb").read()).hexdigest()
    rev = lambda d: subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"file": path_npy, "sha256": sha, "base_checkpoint": base_id, "research_revision": rev(R),
            "engine_revision": qlm_build.build().get("engine_revision"), "engine_checkout_head": rev(ENGINE_DIR), "engine_module": qlm.__file__, "engine_build": qlm_build.build(), **kw}
