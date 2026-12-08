"""The penalised readout of LEARNING-CURVE-001 section 7 (revision 1): fit, lambda search, diagnostics.

Objective (nats): f(W) = mean NLL + lam_w/2 ||W[:D]||^2 + lam_b/2 ||W[D]||^2, lam_w, lam_b > 0, so the
minimiser exists and is unique. Fitted to numerical convergence (no dev early stopping) with the native
kernel qlm.linear_nll_grad_l2. Dev 0-999 is used only to choose (lam_w, lam_b), by the registered
coordinate-wise search. Every fit's cost is recorded and the search cost is summed.
Prototype status: mechanism prototype; penalised readout: L2, grouped unseen classes (sqrt(m)), per-row block
penalties, soft tying to beta E^T -> qlm-block::readout::linear (objective and gradient); L-BFGS, grouping and lambda search
stay in Python; parity: reference for v6/check_native_grouped.py, v6/check_tied_grouped.py, v6/check_precond.py.
"""
import json, math, os, resource, time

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


def search(qlm, X, y, Xf, yf, W0, log, deadline=None, store=None, collapsed=True, native=False):
    """The registered coordinate-wise search (section 7.4):
    1. lam_w over GRID (descending, warm-started) at lam_b = LAM_B0; choose by dev;
    2. lam_b over GRID at the chosen lam_w; choose;
    3. lam_w over GRID again at the chosen lam_b (the interaction check); choose.
    An axis whose choice lies at a grid end is extended by a decade, at most MAX_EXT times per direction.
    Only complete fits may be chosen. Ties within TIE go to the larger lambda. `store` (a directory) keeps
    every finished fit (W and its record) so a stopped search resumes without refitting. `collapsed` uses
    the exact reduced problem (fit_collapsed); warm starts then pass the collapsed solution. Returns the chosen pair,
    its W, every fit's record and the summed cost. Coordinate-wise selection does not guarantee the
    global optimum over the pair."""
    fits, cache = [], {}
    budget = {"fits": 0}
    if store:
        os.makedirs(store, exist_ok=True)

    V1 = W0.shape[1]

    def one(lw, lb, Wstart):
        key = (lw, lb)
        if key in cache:
            return cache[key]
        stem = f"{store}/fit-{lw:.0e}-{lb:.0e}" if store else None
        if stem and os.path.exists(stem + ".json"):
            rec = json.load(open(stem + ".json"))
            W = np.load(stem + "-W.npy")
            Wc = np.load(stem + "-Wc.npy") if collapsed else W
            rec["reloaded"] = True
            fits.append(rec)
            cache[key] = (W, rec, Wc)
            return cache[key]
        if budget["fits"] >= MAX_FITS:
            raise RuntimeError("search budget (fits) exhausted")
        budget["fits"] += 1
        if native:  # the same exact collapsed objective and coordinates, through the engine (theta carries a beta slot)
            W, _, Wc, rec = fit_grouped_native(qlm, X, y, V1, lw, lb, W0c=Wstart, deadline=deadline)
        elif collapsed:
            W, Wc, rec = fit_pre(qlm, X, y, V1, lw, lb, center=False, scale=False, sqrtm=True, W0c=Wstart, deadline=deadline)
        else:
            W, rec = fit(qlm, X, y, Wstart if Wstart is not None else np.zeros_like(W0), lw, lb, deadline)
            Wc = W
        if W is None:
            raise RuntimeError("deadline during the lambda search")
        rec["dev_bits"] = dev_bits(qlm, Xf, yf, W)
        rec["dev_evals"] = 1
        rec["lam_w"], rec["lam_b"] = lw, lb
        if stem:
            np.save(stem + "-W.npy", W)
            if collapsed:
                np.save(stem + "-Wc.npy", Wc)
            tmp = stem + ".json.tmp"
            json.dump(rec, open(tmp, "w"))
            os.replace(tmp, stem + ".json")
        fits.append(rec)
        log(f"    fit lam_w {lw:.0e} lam_b {lb:.0e}: dev {rec['dev_bits']:.5f}; objective {rec['objective']:.8f}; |g| {rec['grad_max']:.1e}; "
            f"{rec['iterations']} it; {'complete' if rec['complete'] else 'INCOMPLETE: ' + rec['stop']}; {rec['seconds']:.0f}s")
        cache[key] = (W, rec, Wc)
        return cache[key]

    def sweep(axis, fixed, Wstart, label):
        grid = list(GRID)
        ext = {"low": 0, "high": 0}
        res = {}
        while True:
            for lam in grid:
                if lam in res:
                    continue
                lw, lb = (lam, fixed) if axis == "w" else (fixed, lam)
                # warm start from the nearest already-fitted larger lambda on this sweep, else Wstart
                larger = [l_ for l_ in res if l_ > lam]
                Ws = cache[(min(larger), fixed) if axis == "w" else (fixed, min(larger))][2] if larger else Wstart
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
    start = None if collapsed else W0  # collapsed: None is W = 0
    lw1, s1 = sweep("w", LAM_B0, start, "sweep 1 (lam_w at lam_b 1e-4)")
    lb1, s2 = sweep("b", lw1, cache[(lw1, LAM_B0)][2], f"sweep 2 (lam_b at lam_w {lw1:.0e})")
    lw2, s3 = sweep("w", lb1, cache[(lw1, lb1)][2], f"sweep 3 (lam_w at lam_b {lb1:.0e})")
    W, rec, _ = cache[(lw2, lb1)]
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


def fit_collapsed(qlm, X, y, V1, lw, lb, W0c=None, deadline=None, maxiter=MAXITER, gtol=GTOL):
    """The same minimiser as `fit`, computed exactly on a reduced problem. The penalised objective is
    invariant under permutations of the classes unseen in y, and its minimiser is unique, so at the
    optimum every unseen class has the same weight column and bias. They are fitted as one class u with
    multiplicity m: its logit carries + log m (parameterised as b_u' = b_u + log m) and its penalty is
    weighted by m. Completeness is judged on the FULL objective: the expanded W must have
    max |full gradient| <= GMAX_OK (one full-vocabulary evaluation). W0c, if given, is a collapsed start."""
    t0, c0 = time.time(), cpu()
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    seen = np.bincount(y, minlength=V1) > 0
    S = np.flatnonzero(seen)
    m = V1 - len(S)
    Vc = len(S) + (1 if m else 0)
    remap = np.full(V1, -1)
    remap[S] = np.arange(len(S))
    yc = remap[y]
    mult = np.ones(Vc)
    off = np.zeros(Vc)
    if m:
        mult[-1], off[-1] = m, math.log(m)
    Dd = X.shape[1]
    shape = (Dd + 1, Vc)
    nev = [0]

    def fg(w):
        nev[0] += 1
        W = np.ascontiguousarray(w.reshape(shape))
        f, g = qlm.linear_nll_grad(X, yc, W)
        g = np.array(g)
        bw, bb = W[:-1], W[-1] - off
        f += 0.5 * lw * float((bw * bw * mult).sum()) + 0.5 * lb * float((bb * bb * mult).sum())
        g[:-1] += lw * mult * bw
        g[-1] += lb * mult * bb
        return f, g.ravel()

    class Deadline(Exception):
        pass

    def cb(_):
        if deadline is not None and time.time() > deadline:
            raise Deadline

    if W0c is None:
        W0c = np.zeros(shape)
        W0c[-1] = off  # W = 0 in the full parameterisation
    try:
        r = minimize(fg, W0c.ravel(), jac=True, method="L-BFGS-B", callback=cb,
                     options={"maxiter": maxiter, "maxcor": 20, "gtol": gtol, "ftol": FTOL, "maxfun": 2 * maxiter})
    except Deadline:
        return None, None, {"complete": False, "stop": "BUDGET STOP (deadline)", "seconds": time.time() - t0, "train_evals": nev[0]}
    Wc = r.x.reshape(shape)
    W = np.empty((Dd + 1, V1))
    W[:, S] = Wc[:, :len(S)]
    if m:
        un = np.flatnonzero(~seen)
        W[:-1, un] = Wc[:-1, -1:]
        W[-1, un] = Wc[-1, -1] - off[-1]
    t1 = time.time()
    f_full, g_full = qlm.linear_nll_grad_l2(X, y, np.ascontiguousarray(W), lw, lb)
    gmax = float(np.abs(np.asarray(g_full)).max())
    rec = {"lam_w": lw, "lam_b": lb, "objective": float(f_full), "grad_max": gmax, "collapsed_classes": Vc, "unseen_merged": int(m),
           "stop": str(r.message), "iterations": int(r.nit), "complete": bool("CONVERGENCE" in str(r.message) and gmax <= GMAX_OK),
           "train_evals": nev[0], "positions_presented": nev[0] * len(y), "full_check_seconds": time.time() - t1,
           "seconds": time.time() - t0, "cpu_seconds": cpu() - c0}
    return np.ascontiguousarray(W), Wc, rec


def fit_pre(qlm, X, y, V1, lw, lb, center=True, scale=True, sqrtm=True, W0c=None, deadline=None, maxiter=MAXITER, gtol=GTOL):
    """`fit_collapsed` in preconditioned coordinates: the same objective, an exact change of variables.
    - centre: logits = (X - mu) W' + b~ with b = b~ - mu W (decouples the bias from the weights);
    - scale: X' = (X - mu) / s, W = W' / s (per-feature standard deviation);
    - sqrtm: the merged unseen class's parameters are divided by sqrt(m) (its curvature and penalty carry m).
    The returned W is the full (D + 1) x V1 matrix; completeness is judged on the FULL objective.
    W0c, if given, is a start in these preconditioned coordinates (as returned)."""
    t0, c0 = time.time(), cpu()
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    seen = np.bincount(y, minlength=V1) > 0
    S = np.flatnonzero(seen)
    m = V1 - len(S)
    Vc = len(S) + (1 if m else 0)
    remap = np.full(V1, -1)
    remap[S] = np.arange(len(S))
    yc = remap[y]
    mult, off = np.ones(Vc), np.zeros(Vc)
    if m:
        mult[-1], off[-1] = m, math.log(m)
    r = 1.0 / np.sqrt(mult) if sqrtm else np.ones(Vc)
    mu = X.mean(0) if center else np.zeros(X.shape[1])
    s = np.maximum(X.std(0), 1e-8) if scale else np.ones(X.shape[1])
    Xp = np.ascontiguousarray((X - mu) / s)
    a = mu / s  # b'' = b~ - a . W'
    Dd = X.shape[1]
    shape = (Dd + 1, Vc)
    nev = [0]
    LWV = np.broadcast_to(np.asarray(lw, dtype=np.float64), (Dd,)).copy()  # one weight penalty per input row (scalar = uniform)

    def unpack(th):
        T = th.reshape(shape)
        Wp = T[:-1] * r
        bt = T[-1] * r + off
        return Wp, bt

    def fg(th):
        nev[0] += 1
        Wp, bt = unpack(th)
        f, g = qlm.linear_nll_grad(Xp, yc, np.ascontiguousarray(np.vstack([Wp, bt])))
        g = np.array(g)
        b2 = bt - a @ Wp - off  # the bias's deviation from its offset, in the original coordinates
        Wo = Wp / s[:, None]
        f += 0.5 * float((LWV[:, None] * Wo * Wo * mult).sum()) + 0.5 * lb * float((b2 * b2 * mult).sum())
        gb_pen = lb * mult * b2
        g[:-1] += LWV[:, None] * mult * Wo / s[:, None] - np.outer(a, gb_pen)
        g[-1] += gb_pen
        g *= r  # chain rule through the sqrt(m) rescaling
        return f, g.ravel()

    class Deadline(Exception):
        pass

    def cb(_):
        if deadline is not None and time.time() > deadline:
            raise Deadline

    th0 = np.zeros(shape).ravel() if W0c is None else W0c.ravel()
    try:
        res = minimize(fg, th0, jac=True, method="L-BFGS-B", callback=cb,
                       options={"maxiter": maxiter, "maxcor": 20, "gtol": gtol, "ftol": FTOL, "maxfun": 2 * maxiter})
    except Deadline:
        return None, None, {"complete": False, "stop": "BUDGET STOP (deadline)", "seconds": time.time() - t0, "train_evals": nev[0]}
    Wp, bt = unpack(res.x)
    Wo = Wp / s[:, None]
    b2 = bt - a @ Wp  # logit bias incl. the offset
    W = np.empty((Dd + 1, V1))
    W[:-1, S], W[-1, S] = Wo[:, :len(S)], b2[:len(S)]
    if m:
        un = np.flatnonzero(~seen)
        W[:-1, un] = Wo[:, -1:]
        W[-1, un] = b2[-1] - off[-1]
    t1 = time.time()
    f_full, g_full = qlm.linear_nll_grad(X, y, np.ascontiguousarray(W))
    g_full = np.array(g_full)
    f_full += 0.5 * float((LWV[:, None] * W[:-1] ** 2).sum()) + 0.5 * lb * float((W[-1] ** 2).sum())
    g_full[:-1] += LWV[:, None] * W[:-1]
    g_full[-1] += lb * W[-1]
    gmax = float(np.abs(g_full).max())
    rec = {"lam_w": lw if np.isscalar(lw) else list(map(float, np.unique(LWV))), "lam_b": lb, "precondition": {"center": center, "scale": scale, "sqrtm": sqrtm}, "objective": float(f_full), "grad_max": gmax,
           "collapsed_classes": Vc, "unseen_merged": int(m), "stop": str(res.message), "iterations": int(res.nit),
           "complete": bool("CONVERGENCE" in str(res.message) and gmax <= GMAX_OK), "train_evals": nev[0], "positions_presented": nev[0] * len(y),
           "full_check_seconds": time.time() - t1, "seconds": time.time() - t0, "cpu_seconds": cpu() - c0}
    return np.ascontiguousarray(W), res.x.reshape(shape), rec


def fit_native(qlm, X, y, V1, lw, lb, W0c=None, deadline=None, maxiter=MAXITER, gtol=GTOL):
    """`fit_pre(..., center=False, scale=False, sqrtm=True)` with the objective and gradient computed
    natively (qlm.linear_grouped_nll_grad_l2, rescale=True). Same coordinates, so starts are interchangeable."""
    t0, c0 = time.time(), cpu()
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    seen = np.bincount(y, minlength=V1) > 0
    S = np.flatnonzero(seen)
    m = V1 - len(S)
    Vc = len(S) + (1 if m else 0)
    remap = np.full(V1, -1)
    remap[S] = np.arange(len(S))
    yc = np.ascontiguousarray(remap[y])
    mult = np.ones(Vc)
    if m:
        mult[-1] = m
    shape = (X.shape[1] + 1, Vc)
    nev = [0]

    def fg(th):
        nev[0] += 1
        f, g = qlm.linear_grouped_nll_grad_l2(X, yc, np.ascontiguousarray(th.reshape(shape)), mult, lw, lb, True)
        return f, np.asarray(g).ravel()

    class Deadline(Exception):
        pass

    def cb(_):
        if deadline is not None and time.time() > deadline:
            raise Deadline

    try:
        res = minimize(fg, np.zeros(shape).ravel() if W0c is None else W0c.ravel(), jac=True, method="L-BFGS-B", callback=cb,
                       options={"maxiter": maxiter, "maxcor": 20, "gtol": gtol, "ftol": FTOL, "maxfun": 2 * maxiter})
    except Deadline:
        return None, None, {"complete": False, "stop": "BUDGET STOP (deadline)", "seconds": time.time() - t0, "train_evals": nev[0]}
    T = res.x.reshape(shape)
    r = 1.0 / np.sqrt(mult)
    Wg = T * r
    W = np.empty((shape[0], V1))
    W[:, S] = Wg[:, :len(S)]
    if m:
        W[:, np.flatnonzero(~seen)] = Wg[:, -1:]
    t1 = time.time()
    f_full, g_full = qlm.linear_nll_grad_l2(X, y, np.ascontiguousarray(W), lw, lb)
    gmax = float(np.abs(np.asarray(g_full)).max())
    rec = {"lam_w": lw, "lam_b": lb, "optimizer": "native-grouped-sqrtm", "objective": float(f_full), "grad_max": gmax, "collapsed_classes": Vc,
           "unseen_merged": int(m), "stop": str(res.message), "iterations": int(res.nit),
           "complete": bool("CONVERGENCE" in str(res.message) and gmax <= GMAX_OK), "train_evals": nev[0], "positions_presented": nev[0] * len(y),
           "full_check_seconds": time.time() - t1, "seconds": time.time() - t0, "cpu_seconds": cpu() - c0}
    return np.ascontiguousarray(W), T, rec


def fit_tied_grouped(qlm, X, y, V1, P, lc, lt, lb, beta_free=True, sqrtm=True, W0c=None, deadline=None, maxiter=MAXITER, gtol=GTOL):
    """The soft-tied readout, fitted exactly on a grouped class set.
        f(W, beta) = mean NLL + lc/2 |W_C|^2 + lt/2 |W_R - beta P|^2 + lb/2 |b|^2
    X rows are [e(cur) (D); read (D)]; W is (2D + 1) x V1 (W_C, W_R, bias); P is D x V1 (the prior, E^T).
    EXACT GROUPING (2026-12-01): for fixed beta the objective is strictly convex in W, and classes unseen
    in y with IDENTICAL prior columns are exchangeable, so their columns are equal at the optimum; they
    merge (logit + ln m, penalties x m). Unseen classes with distinct priors stay separate. beta_free=False
    is the untied-same-penalty control. Completeness is judged on the FULL, ungrouped objective.
    Returns (W full, beta, theta in grouped coordinates, record)."""
    t0, c0 = time.time(), cpu()
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    D = P.shape[0]
    assert X.shape[1] == 2 * D and P.shape[1] == V1
    seen = np.bincount(y, minlength=V1) > 0
    S, un = np.flatnonzero(seen), np.flatnonzero(~seen)
    if len(un):
        _, first, inv = np.unique(np.ascontiguousarray(P[:, un].T), axis=0, return_index=True, return_inverse=True)
        inv = np.asarray(inv).ravel()
        G = len(first)
    else:
        first, inv, G = np.zeros(0, int), np.zeros(0, int), 0
    Vc = len(S) + G
    remap = np.full(V1, -1)
    remap[S] = np.arange(len(S))
    yc = remap[y]
    mult = np.ones(Vc)
    if G:
        mult[len(S):] = np.bincount(inv, minlength=G)
    off = np.log(mult)
    Pc = np.hstack([P[:, S], P[:, un[first]]]) if G else P[:, S].copy()
    r = 1.0 / np.sqrt(mult) if sqrtm else np.ones(Vc)
    shape = (2 * D + 1, Vc)
    nW = 2 * D * Vc + Vc
    nev = [0]

    def fg(th):
        nev[0] += 1
        T = th[:nW].reshape(shape)
        beta = th[nW] if beta_free else 0.0
        Wp = T[:-1] * r
        bt = T[-1] * r + off
        f, g = qlm.linear_nll_grad(X, yc, np.ascontiguousarray(np.vstack([Wp, bt])))
        g = np.array(g)
        C, R, b2 = Wp[:D], Wp[D:] - beta * Pc, bt - off
        f += 0.5 * float((mult * (lc * (C * C).sum(0) + lt * (R * R).sum(0) + lb * b2 * b2)).sum())
        g[:D] += lc * mult * C
        g[D:2 * D] += lt * mult * R
        g[-1] += lb * mult * b2
        g *= r
        gb = -lt * float((mult * (R * Pc).sum(0)).sum()) if beta_free else 0.0
        return f, np.concatenate([g.ravel(), [gb]])

    class Deadline(Exception):
        pass

    def cb(_):
        if deadline is not None and time.time() > deadline:
            raise Deadline

    th0 = np.zeros(nW + 1) if W0c is None else W0c.ravel()
    try:
        res = minimize(fg, th0, jac=True, method="L-BFGS-B", callback=cb,
                       options={"maxiter": maxiter, "maxcor": 20, "gtol": gtol, "ftol": FTOL, "maxfun": 2 * maxiter})
    except Deadline:
        return None, None, None, {"complete": False, "stop": "BUDGET STOP (deadline)", "seconds": time.time() - t0, "train_evals": nev[0]}
    T = res.x[:nW].reshape(shape)
    beta = float(res.x[nW]) if beta_free else 0.0
    Wg = np.vstack([T[:-1] * r, T[-1] * r])  # bias without the offset = the member's own bias
    W = np.empty((2 * D + 1, V1))
    W[:, S] = Wg[:, :len(S)]
    if G:
        W[:, un] = Wg[:, len(S) + inv]
    t1 = time.time()
    f_full, g_full = qlm.linear_nll_grad(X, y, np.ascontiguousarray(W))
    g_full = np.array(g_full)
    R = W[D:2 * D] - beta * P
    f_full += 0.5 * lc * float((W[:D] ** 2).sum()) + 0.5 * lt * float((R ** 2).sum()) + 0.5 * lb * float((W[-1] ** 2).sum())
    g_full[:D] += lc * W[:D]
    g_full[D:2 * D] += lt * R
    g_full[-1] += lb * W[-1]
    gb_full = -lt * float((R * P).sum()) if beta_free else 0.0
    gmax = max(float(np.abs(g_full).max()), abs(gb_full))
    rec = {"lam_c": lc, "lam_t": lt, "lam_b": lb, "beta_free": beta_free, "beta": beta, "objective": float(f_full), "grad_max": gmax,
           "grouped_classes": Vc, "unseen": len(un), "unseen_groups": G, "stop": str(res.message), "iterations": int(res.nit),
           "complete": bool("CONVERGENCE" in str(res.message) and gmax <= GMAX_OK), "train_evals": nev[0],
           "full_check_seconds": time.time() - t1, "seconds": time.time() - t0, "cpu_seconds": cpu() - c0}
    return np.ascontiguousarray(W), beta, theta, rec


def to_collapsed(W, y, V1, sqrtm=True):
    """The fit_pre (center=False, scale=False) coordinates of a full W whose unseen-class columns are equal
    (as every collapsed solution's are; W = 0 trivially). Used to warm-start a collapsed fit from a full W.
    Exact when the unseen columns are equal; otherwise their mean is used and the start is only approximate."""
    seen = np.bincount(np.asarray(y), minlength=V1) > 0
    S, un = np.flatnonzero(seen), np.flatnonzero(~seen)
    cols = [W[:, S]]
    if len(un):
        cols.append(W[:, un].mean(1, keepdims=True) * (math.sqrt(len(un)) if sqrtm else 1.0))
    return np.ascontiguousarray(np.hstack(cols))


def fit_grouped_native(qlm, X, y, V1, lam_rows, lb, prior=None, beta_free=False, W0c=None, deadline=None, maxiter=MAXITER, gtol=GTOL, precond=None, partial=False,
                       checkpoint=None):
    """THE NATIVE READOUT FIT (2026-12-01): every penalised readout (uniform, per-block, soft-tied) through the
    engine's qlm.linear_grouped_tied_nll_grad (qlm main bab53ad); the optimiser (SciPy L-BFGS-B) and the class
    grouping stay in Python.
        f(W, beta) = mean NLL + sum_r lam_rows[r]/2 |W_r - beta P_r|^2 + lb/2 |b|^2
    X is N x F (no bias column); W is (F + 1) x V1; lam_rows has F entries (a scalar is broadcast); prior P is
    F x V1 or None (None: untied, beta = 0). Exact grouping as fit_tied_grouped: classes unseen in y with
    identical prior columns merge (with no prior, every unseen class merges: fit_pre's collapse). sqrt(m)
    rescaling. Completeness is judged on the FULL, ungrouped objective, also computed natively.
    Returns (W full, beta, theta, record); theta = grouped coordinates with beta appended (a warm start).
    precond="row" (the peer session's qlm PR #9, bench/tied_precond.py: -39% iterations on the 10k tied fit): the
    optimiser sees V[k] = W[k] / s_k with s_k = 1/rms(X[:, k]); the kernel runs unchanged on X s, lam s^2, P / s (the
    bias row is not scaled). The same objective and optimum in W; starts and theta stay in unscaled coordinates."""
    t0, c0 = time.time(), cpu()
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    F = X.shape[1]
    LR = np.ascontiguousarray(np.broadcast_to(np.asarray(lam_rows, dtype=np.float64), (F,)))
    tied = prior is not None
    if tied:
        prior = np.ascontiguousarray(prior, dtype=np.float64)
        assert prior.shape == (F, V1)
    assert precond in (None, "row"), precond
    sc = np.ones(F)
    if precond == "row":
        rms = np.sqrt((X ** 2).mean(0))
        sc = np.where(rms > 0, 1.0 / np.where(rms > 0, rms, 1.0), 1.0)
    Xk, LRk = (np.ascontiguousarray(X * sc), np.ascontiguousarray(LR * sc ** 2)) if precond else (X, LR)
    seen = np.bincount(y, minlength=V1) > 0
    S, un = np.flatnonzero(seen), np.flatnonzero(~seen)
    if len(un) and tied:
        _, first, inv = np.unique(np.ascontiguousarray(prior[:, un].T), axis=0, return_index=True, return_inverse=True)
        inv, G = np.asarray(inv).ravel(), len(first)
    elif len(un):
        first, inv, G = np.zeros(1, int), np.zeros(len(un), int), 1
    else:
        first, inv, G = np.zeros(0, int), np.zeros(0, int), 0
    Vc = len(S) + G
    remap = np.full(V1, -1)
    remap[S] = np.arange(len(S))
    yc = remap[y]
    mult = np.ones(Vc)
    if G:
        mult[len(S):] = np.bincount(inv, minlength=G)
    Pc = np.ascontiguousarray(np.hstack([prior[:, S], prior[:, un[first]]]) if G else prior[:, S]) if tied else None
    Pk = np.ascontiguousarray(Pc / sc[:, None]) if (tied and precond) else Pc
    rsc = np.r_[sc, 1.0][:, None]  # W rows = V rows * rsc (the bias row, last, unscaled)
    shape = (F + 1, Vc)
    nW = (F + 1) * Vc
    nev = [0]

    def fg(th):
        nev[0] += 1
        beta = float(th[nW]) if (tied and beta_free) else 0.0
        f, g, gb = qlm.linear_grouped_tied_nll_grad(Xk, yc, np.ascontiguousarray(th[:nW].reshape(shape)), mult, LRk, lb, Pk, beta, True)
        return f, np.concatenate([np.asarray(g).ravel(), [gb if (tied and beta_free) else 0.0]])

    class Deadline(Exception):
        pass

    last = [None, 0]

    saved = [time.time()]

    def cb(xk):
        last[0], last[1] = xk.copy(), last[1] + 1
        if checkpoint is not None and time.time() - saved[0] >= checkpoint[1]:
            # checkpoint=(path, seconds): the current iterate in W0c's coordinates (resume by passing it as W0c; the
            # L-BFGS curvature memory restarts), written atomically so a kill never leaves a torn file
            th = np.r_[(xk[:nW].reshape(shape) * rsc).ravel(), xk[nW:]]
            tmp = checkpoint[0] + ".tmp.npz"
            np.savez(tmp, theta=th, iterations=last[1], seconds=time.time() - t0)
            os.replace(tmp, checkpoint[0])
            saved[0] = time.time()
        if deadline is not None and time.time() > deadline:
            raise Deadline

    th0 = np.zeros(nW + 1) if W0c is None else np.asarray(W0c, dtype=np.float64).ravel()
    if th0.size == nW:  # a start in fit_pre's coordinates (no beta slot): the same coordinates
        th0 = np.r_[th0, 0.0]
    if precond:
        th0 = np.r_[(th0[:nW].reshape(shape) / rsc).ravel(), th0[nW:]]
    try:
        res = minimize(fg, th0, jac=True, method="L-BFGS-B", callback=cb,
                       options={"maxiter": maxiter, "maxcor": 20, "gtol": gtol, "ftol": FTOL, "maxfun": 2 * maxiter})
    except Deadline:
        if not partial or last[0] is None:
            return None, None, None, {"complete": False, "stop": "BUDGET STOP (deadline)", "seconds": time.time() - t0, "train_evals": nev[0]}

        class _R:  # partial=True: keep the last iterate (reported incomplete; descriptive use only)
            x, message, nit = last[0], "BUDGET STOP (deadline): last iterate kept", last[1]
        res = _R()
    T = res.x[:nW].reshape(shape) * rsc
    theta = np.r_[T.ravel(), res.x[nW:]]
    beta = float(res.x[nW]) if (tied and beta_free) else 0.0
    Wg = T / np.sqrt(mult)  # the member's own parameters (the kernel adds ln m to the logit bias internally)
    W = np.empty((F + 1, V1))
    W[:, S] = Wg[:, :len(S)]
    if G:
        W[:, un] = Wg[:, len(S) + inv]
    t1 = time.time()
    f_full, g_full, gb_full = qlm.linear_grouped_tied_nll_grad(X, y, np.ascontiguousarray(W), np.ones(V1), LR, lb, prior, beta, True)
    gmax = max(float(np.abs(np.asarray(g_full)).max()), abs(gb_full) if (tied and beta_free) else 0.0)
    rec = {"backend": f"native qlm.linear_grouped_tied_nll_grad ({qlm.__file__})", "lam_rows": sorted(set(map(float, LR))), "lam_b": lb, "tied": tied,
           "precond": precond or "none", "beta_free": bool(tied and beta_free), "beta": beta, "objective": float(f_full), "grad_max": gmax, "grouped_classes": Vc, "unseen": len(un),
           "unseen_groups": G, "stop": str(res.message), "iterations": int(res.nit), "complete": bool("CONVERGENCE" in str(res.message) and gmax <= GMAX_OK),
           "train_evals": nev[0], "positions_presented": nev[0] * len(y), "full_check_seconds": time.time() - t1, "seconds": time.time() - t0, "cpu_seconds": cpu() - c0}
    return np.ascontiguousarray(W), beta, theta, rec
