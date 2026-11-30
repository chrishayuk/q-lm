"""The penalised readout of LEARNING-CURVE-001 section 7 (revision 1): fit, lambda search, diagnostics.

Objective (nats): f(W) = mean NLL + lam_w/2 ||W[:D]||^2 + lam_b/2 ||W[D]||^2, lam_w, lam_b > 0, so the
minimiser exists and is unique. Fitted to numerical convergence (no dev early stopping) with the native
kernel qlm.linear_nll_grad_l2. Dev 0-999 is used only to choose (lam_w, lam_b), by the registered
coordinate-wise search. Every fit's cost is recorded and the search cost is summed.
"""
import math, resource, time

import numpy as np
from scipy.optimize import minimize

GRID = [1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]  # descending: each fit warm-starts from the previous
LAM_B0 = 1e-4  # registered initial bias penalty for the first lam_w sweep
GTOL, FTOL, MAXITER, GMAX_OK = 1e-7, 1e-14, 5000, 1e-5
TIE = 1e-4  # dev bits; ties go to the larger lambda
MAX_EXT = 2  # at most two one-decade extensions per axis and direction
MAX_FITS = 60  # total fit budget for one cell's search


def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def fit(qlm, X, y, W0, lw, lb, deadline=None, maxiter=MAXITER):
    """Minimise the penalised objective from W0. Complete only if L-BFGS-B reports convergence and the
    final max |gradient| <= GMAX_OK; otherwise incomplete (cap, line-search failure, deadline)."""
    t0, c0 = time.time(), cpu()
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    shape = W0.shape
    nev = [0]

    class Deadline(Exception):
        pass

    def fg(w):
        nev[0] += 1
        f, g = qlm.linear_nll_grad_l2(X, y, np.ascontiguousarray(w.reshape(shape)), lw, lb)
        return f, np.asarray(g).ravel()

    def cb(_):
        if deadline is not None and time.time() > deadline:
            raise Deadline

    try:
        r = minimize(fg, np.ascontiguousarray(W0, dtype=np.float64).ravel(), jac=True, method="L-BFGS-B", callback=cb,
                     options={"maxiter": maxiter, "maxcor": 20, "gtol": GTOL, "ftol": FTOL, "maxfun": 2 * maxiter})
        w, msg, nit = r.x, str(r.message), int(r.nit)
    except Deadline:
        return None, {"complete": False, "stop": "BUDGET STOP (deadline)", "seconds": time.time() - t0, "cpu_seconds": cpu() - c0, "train_evals": nev[0]}
    f, g = fg(w)
    gmax = float(np.abs(g).max())
    complete = "CONVERGENCE" in msg and gmax <= GMAX_OK
    W = np.ascontiguousarray(w.reshape(shape))
    return W, {"lam_w": lw, "lam_b": lb, "objective": float(f), "grad_max": gmax, "stop": msg, "iterations": nit, "complete": bool(complete),
               "train_evals": nev[0], "positions_presented": nev[0] * len(y), "seconds": time.time() - t0, "cpu_seconds": cpu() - c0}


def dev_bits(qlm, Xf, yf, W):
    return qlm.linear_nll(np.ascontiguousarray(Xf), np.asarray(yf, dtype=np.int64), np.ascontiguousarray(W)) / math.log(2)


def search(qlm, X, y, Xf, yf, W0, log, deadline=None):
    """The registered coordinate-wise search (section 7.4):
    1. lam_w over GRID (descending, warm-started) at lam_b = LAM_B0; choose by dev;
    2. lam_b over GRID at the chosen lam_w; choose;
    3. lam_w over GRID again at the chosen lam_b (the interaction check); choose.
    An axis whose choice lies at a grid end is extended by a decade, at most MAX_EXT times per direction.
    Only complete fits may be chosen. Ties within TIE go to the larger lambda. Returns the chosen pair,
    its W, every fit's record and the summed cost. Coordinate-wise selection does not guarantee the
    global optimum over the pair."""
    fits, cache = [], {}
    budget = {"fits": 0}

    def one(lw, lb, Wstart):
        key = (lw, lb)
        if key in cache:
            return cache[key]
        if budget["fits"] >= MAX_FITS:
            raise RuntimeError("search budget (fits) exhausted")
        budget["fits"] += 1
        W, rec = fit(qlm, X, y, Wstart, lw, lb, deadline)
        if W is None:
            raise RuntimeError("deadline during the lambda search")
        rec["dev_bits"] = dev_bits(qlm, Xf, yf, W)
        rec["dev_evals"] = 1
        fits.append(rec)
        log(f"    fit lam_w {lw:.0e} lam_b {lb:.0e}: dev {rec['dev_bits']:.5f}; objective {rec['objective']:.8f}; |g| {rec['grad_max']:.1e}; "
            f"{rec['iterations']} it; {'complete' if rec['complete'] else 'INCOMPLETE: ' + rec['stop']}; {rec['seconds']:.0f}s")
        cache[key] = (W, rec)
        return W, rec

    def sweep(axis, fixed, Wstart, label):
        grid = list(GRID)
        ext = {"low": 0, "high": 0}
        W = Wstart
        res = {}
        while True:
            for lam in grid:
                if lam in res:
                    continue
                lw, lb = (lam, fixed) if axis == "w" else (fixed, lam)
                # warm start from the nearest already-fitted larger lambda on this sweep, else Wstart
                larger = [l_ for l_ in res if l_ > lam]
                Ws = cache[(min(larger), fixed) if axis == "w" else (fixed, min(larger))][0] if larger else W
                res[lam] = one(lw, lb, Ws)[1]
            ok = {l_: r_ for l_, r_ in res.items() if r_["complete"]}
            if not ok:
                raise RuntimeError(f"{label}: no complete fit")
            best = min(r_["dev_bits"] for r_ in ok.values())
            choice = max(l_ for l_, r_ in ok.items() if r_["dev_bits"] <= best + TIE)
            lo, hi = min(grid), max(grid)
            if choice == lo and ext["low"] < MAX_EXT:
                ext["low"] += 1
                grid.append(lo / 10)
                continue
            if choice == hi and ext["high"] < MAX_EXT:
                ext["high"] += 1
                grid.insert(0, hi * 10)
                continue
            at_end = choice in (min(grid), max(grid))
            log(f"  {label}: chose {choice:.0e} (dev {ok[choice]['dev_bits']:.5f}); extensions {ext}{'; AT A GRID END AFTER THE EXTENSION LIMIT' if at_end else ''}")
            return choice, {"axis": axis, "fixed": fixed, "choice": choice, "extensions": ext, "at_grid_end": at_end,
                            "dev": {f"{l_:.0e}": res[l_]["dev_bits"] for l_ in sorted(res)}, "complete": {f"{l_:.0e}": res[l_]["complete"] for l_ in sorted(res)}}

    t0, c0 = time.time(), cpu()
    lw1, s1 = sweep("w", LAM_B0, W0, "sweep 1 (lam_w at lam_b 1e-4)")
    lb1, s2 = sweep("b", lw1, cache[(lw1, LAM_B0)][0], f"sweep 2 (lam_b at lam_w {lw1:.0e})")
    lw2, s3 = sweep("w", lb1, cache[(lw1, lb1)][0], f"sweep 3 (lam_w at lam_b {lb1:.0e})")
    W, rec = cache[(lw2, lb1)]
    cost = {"fits": len(fits), "seconds": time.time() - t0, "cpu_seconds": cpu() - c0, "train_evals": sum(f_["train_evals"] for f_ in fits),
            "positions_presented": sum(f_["positions_presented"] for f_ in fits), "dev_evals": len(fits), "dev_positions_presented": len(fits) * len(yf)}
    out = {"chosen": {"lam_w": lw2, "lam_b": lb1}, "interaction_changed_lam_w": lw2 != lw1, "sweeps": [s1, s2, s3], "fits": fits, "cost": cost,
           "note": "coordinate-wise selection; not guaranteed to be the global optimum over (lam_w, lam_b)"}
    log(f"  search: chose lam_w {lw2:.0e}, lam_b {lb1:.0e} (sweep 1 chose lam_w {lw1:.0e}); dev {rec['dev_bits']:.5f}; {len(fits)} fits; {cost['seconds']:.0f}s")
    return (lw2, lb1), W, out


def logp_rows(X, W, rows=4000):
    """Row-wise log-probabilities (nats), in chunks, as a generator of (lo, hi, logp)."""
    for lo in range(0, len(X), rows):
        z = X[lo:lo + rows] @ W[:-1] + W[-1]
        z -= z.max(1, keepdims=True)
        z -= np.log(np.exp(z).sum(1, keepdims=True))
        yield lo, lo + len(z), z


def kl_bits(X, W1, W2):
    """Mean KL(p1 || p2) in bits over the rows of X."""
    tot = 0.0
    for (_, _, a), (_, _, b) in zip(logp_rows(X, W1), logp_rows(X, W2)):
        tot += float((np.exp(a) * (a - b)).sum())
    return tot / len(X) / math.log(2)


def diagnostics(X, y, W, unseen, common, pfx=""):
    """Section 7.4 diagnostics on one split: overall bits, seen/unseen-target bits and their contributions
    to the mean, bits on the fixed common set, and the mean probability mass on unseen classes."""
    y = np.asarray(y)
    tok = np.empty(len(y))
    mass = np.empty(len(y))
    for lo, hi, lp in logp_rows(X, W):
        tok[lo:hi] = -lp[np.arange(hi - lo), y[lo:hi]] / math.log(2)
        mass[lo:hi] = np.exp(lp[:, unseen]).sum(1)
    return tok, target_diag(tok, y, unseen, common, mass)


def target_diag(tok, y, unseen, common, mass=None):
    m, c = unseen[y], common[y]
    n = len(y)
    d = {"bits": float(tok.mean()), "unseen_target_share": float(m.mean()),
         "seen_bits": float(tok[~m].mean()), "seen_contribution": float(tok[~m].sum() / n),
         "unseen_bits": float(tok[m].mean()) if m.any() else None, "unseen_contribution": float(tok[m].sum() / n),
         "common_set_bits": float(tok[c].mean()), "common_set_tokens": int(c.sum())}
    if mass is not None:
        d["unseen_mass"] = float(mass.mean())
    return d


LIDSTONE = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0]


def unigram(counts, yf, ys):
    """A Lidstone-smoothed unigram, p(c) = (n_c + a) / (n + a V); a chosen on dev 0-999 from LIDSTONE
    (ties to the larger a). Returns a, the dev bits and the per-token select bits."""
    n, V = counts.sum(), len(counts)
    bits = lambda a, t: -np.log2((counts[t] + a) / (n + a * V))
    dev = {a: float(bits(a, yf).mean()) for a in LIDSTONE}
    best = min(dev.values())
    a = max(a_ for a_, b_ in dev.items() if b_ <= best + TIE)
    return a, dev, bits(a, ys)
