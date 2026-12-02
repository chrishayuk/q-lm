"""EXPLORATORY (not a registered qualification): the penalised readout at 1k, d = 32.
Results: docs/tables/explore/pen-1k.json (written after every item; finished items are skipped on rerun).
Choices are made on dev 0-999; select is reported for reading only.

  A  collapsed (unseen classes merged, exact) vs full fit at one pair: equivalence and speed
  B  early-stopped references: U from W = 0 and from ckpt/fblock-F1-1k's readout
  C  a 5 x 5 (lam_w, lam_b) grid, collapsed fits
  D  at the dev-best pair: full fits from W = 0 and from the warm start (start independence)
  E  repeated refit x 3
  F  convergence tolerance: gtol 1e-5 and 1e-6 against 1e-7
  G  BC, 3 rounds: penalised readout at the dev-best pair, and the early-stopped rule, each with its U
Prototype status: experiment harness; penalised readout exploration at 1k; uses qlm-block::readout::linear.
"""
import json, math, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TAG = "explore-pen-1k"
sys.argv = ["lcurve.py", "--tag", TAG, "--d", "32", "--rep", "1000", "--att", "1000", "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import ckpt, pread  # noqa: E402

qlm, e, DATA, states, NP, D, V, Q1 = (G[k] for k in ("qlm", "e", "DATA", "states", "NP", "D", "V", "Q1"))
step_attention, outcome, _atomic = G["step_attention"], G["outcome"], G["_atomic"]
os.makedirs("docs/tables/explore", exist_ok=True)
RES = "docs/tables/explore/pen-1k.json"
OUT = "runs/explore/pen-1k"
os.makedirs(OUT, exist_ok=True)
res = json.load(open(RES)) if os.path.exists(RES) else {"note": "EXPLORATORY; not a registered qualification; choices on dev 0-999 only"}
save = lambda: _atomic(res, RES)
log = e.log
V1 = V + 1
MASK_BC = np.r_[np.ones(Q1 * Q1), np.zeros(4), np.ones(4 * Q1)]
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
p0 = np.zeros(NP)
Xr, Xf, Xs = states(DATA["ro"], p0), states(DATA["fit"], p0), states(DATA["sel"], p0)
counts = np.bincount([w for s in e.train[:1000] for w in s], minlength=V1)
UNSEEN = counts == 0
COMMON = counts > 0
bits = lambda X, y_, W: pread.dev_bits(qlm, X, y_, W)


def item(name, fn):
    if name in res:
        return res[name]
    t0 = time.time()
    r = fn()
    r["item_seconds"] = time.time() - t0
    res[name] = r
    save()
    return r


def summary(W, X=Xs, p=None):
    d = pread.diagnostics(X if p is None else states(DATA["sel"], p), ys, W, UNSEEN, COMMON)[1]
    return {k: d[k] for k in ("bits", "seen_bits", "unseen_bits", "unseen_contribution", "common_set_bits", "unseen_mass")}


log(f"=== EXPLORE penalised readout 1k at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}: {len(yr)} training positions; unseen classes {UNSEEN.sum()}")
res.setdefault("unigram", (lambda a: {"lidstone_a": a[0], **pread.target_diag(a[2], ys, UNSEEN, COMMON)})(pread.unigram(counts, yf, ys)))
save()


# A
def do_A():
    lw, lb = 1e-4, 1e-4
    Wc_full, _, rc = pread.fit_collapsed(qlm, Xr, yr, V1, lw, lb)
    Wf, rf = pread.fit(qlm, Xr, yr, np.zeros((2 * D + 1, V1)), lw, lb)
    r = {"collapsed": rc, "full": rf, "objective_rel_diff": abs(rc["objective"] - rf["objective"]) / rf["objective"],
         "dev_diff": abs(bits(Xf, yf, Wc_full) - bits(Xf, yf, Wf)), "param_rel_max_diff": float(np.abs(Wc_full - Wf).max() / np.abs(Wf).max()),
         "kl_dev_bits": pread.kl_bits(Xf, Wf, Wc_full), "speedup": rf["seconds"] / rc["seconds"]}
    log(f"[A] collapsed {rc['seconds']:.0f}s ({rc['iterations']} it, {rc['collapsed_classes']} classes) vs full {rf['seconds']:.0f}s ({rf['iterations']} it): "
        f"objective rel {r['objective_rel_diff']:.1e}, dev diff {r['dev_diff']:.1e}, params {r['param_rel_max_diff']:.1e}, KL {r['kl_dev_bits']:.1e}; speedup {r['speedup']:.1f}x")
    return r


item("A_collapsed_vs_full", do_A)


# B
def do_B():
    out = {}
    _, A0, _ = ckpt.load("ckpt/fblock-F1-1k")
    for name, W0 in (("zero", np.zeros((2 * D + 1, V1))), ("warm", np.asarray(A0["w"], dtype=np.float64))):
        W, rb = e.fit_linear(Xr, yr, Xf, yf, W0, f"ES U from {name}", maxiter=1000)
        out[name] = {"dev": rb["dev_fit_bits"], "stop": rb["stop"], "best_iter": rb["best_iter"], "seconds": rb["seconds"], "select": summary(W)}
        np.save(f"{OUT}/ES-U-{name}-W.npy", W)
        log(f"[B] ES U from {name}: dev {rb['dev_fit_bits']:.4f}; select {out[name]['select']}")
    return out


B = item("B_early_stopped_U", do_B)

# C
LG = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]


def do_C():
    grid = res.get("C_partial", {})
    for lb in LG:
        Wc = None
        for lw in LG:
            key = f"{lw:.0e},{lb:.0e}"
            if key in grid:
                Wc = np.load(f"{OUT}/C-{key}-Wc.npy") if grid[key].get("optimizer") == "sqrtm" else None  # plain-coordinate starts are not reused
                continue
            W, Wc, r = pread.fit_pre(qlm, Xr, yr, V1, lw, lb, center=False, scale=False, sqrtm=True, W0c=Wc)
            r["optimizer"] = "sqrtm"
            np.save(f"{OUT}/C-{key}-Wc.npy", Wc)
            np.save(f"{OUT}/C-{key}-W.npy", W)
            r["dev"] = bits(Xf, yf, W)
            r["select"] = summary(W)
            grid[key] = r
            res["C_partial"] = grid
            save()
            log(f"[C] lam_w {lw:.0e} lam_b {lb:.0e}: dev {r['dev']:.4f}; select {r['select']['bits']:.4f} (seen {r['select']['seen_bits']:.3f}, "
                f"unseen {r['select']['unseen_bits']:.2f}, common {r['select']['common_set_bits']:.4f}, unseen mass {r['select']['unseen_mass']:.4f}); "
                f"{r['iterations']} it; complete {r['complete']}; {r['seconds']:.0f}s")
    ok = {k: v for k, v in grid.items() if v["complete"]}
    best = min(ok, key=lambda k: ok[k]["dev"])
    log(f"[C] dev-best {best}: dev {ok[best]['dev']:.4f}; select {ok[best]['select']['bits']:.4f}")
    res.pop("C_partial", None)
    return {"grid": grid, "best": best}


C = item("C_grid", do_C)
LW, LB = (float(x) for x in C["best"].split(","))
WB = np.load(f"{OUT}/C-{C['best']}-W.npy")


# D
def do_D():
    _, A0, _ = ckpt.load("ckpt/fblock-F1-1k")
    out = {}
    for name, W0 in (("zero", np.zeros((2 * D + 1, V1))), ("warm", np.asarray(A0["w"], dtype=np.float64))):
        W, r = pread.fit(qlm, Xr, yr, W0, LW, LB)
        np.save(f"{OUT}/D-{name}-W.npy", W)
        r["dev"], r["select"] = bits(Xf, yf, W), bits(Xs, ys, W)
        out[name] = r
        log(f"[D] full fit from {name}: objective {r['objective']:.10f}; dev {r['dev']:.6f}; select {r['select']:.6f}; {r['iterations']} it; complete {r['complete']}; {r['seconds']:.0f}s")
    Wz, Ww = np.load(f"{OUT}/D-zero-W.npy"), np.load(f"{OUT}/D-warm-W.npy")
    out["compare"] = {"objective_rel_diff": abs(out["zero"]["objective"] - out["warm"]["objective"]) / out["zero"]["objective"],
                      "dev_diff": abs(out["zero"]["dev"] - out["warm"]["dev"]), "select_diff": abs(out["zero"]["select"] - out["warm"]["select"]),
                      "kl_dev_bits": pread.kl_bits(Xf, Wz, Ww), "param_rel_max_diff": float(np.abs(Wz - Ww).max() / np.abs(Wz).max()),
                      "collapsed_vs_zero_dev_diff": abs(bits(Xf, yf, WB) - out["zero"]["dev"])}
    log(f"[D] compare {out['compare']}")
    return out


item("D_start_independence", do_D)


# E
def do_E():
    Wc = np.load(f"{OUT}/C-{C['best']}-Wc.npy") if C["grid"][C["best"]].get("optimizer") == "sqrtm" else None
    s0 = bits(Xs, ys, WB)
    recs = []
    for k in range(3):
        W, Wc, r = pread.fit_pre(qlm, Xr, yr, V1, LW, LB, center=False, scale=False, sqrtm=True, W0c=Wc)
        r["select"] = bits(Xs, ys, W)
        recs.append({k_: r[k_] for k_ in ("objective", "select", "iterations", "complete", "seconds")})
    out = {"start_select": s0, "refits": recs, "max_select_change": max(abs(r_["select"] - s0) for r_ in recs)}
    log(f"[E] repeated refit: max select change {out['max_select_change']:.2e}; iterations {[r_['iterations'] for r_ in recs]}")
    return out


item("E_repeated_refit", do_E)


# F
def do_F():
    out = {}
    ref = bits(Xf, yf, WB)
    for gt in (1e-5, 1e-6):
        W, _, r = pread.fit_pre(qlm, Xr, yr, V1, LW, LB, center=False, scale=False, sqrtm=True, gtol=gt)
        out[f"{gt:.0e}"] = {"dev_diff_vs_1e-7": abs(bits(Xf, yf, W) - ref), "iterations": r["iterations"], "seconds": r["seconds"], "grad_max_full": r["grad_max"]}
    _, _, r7 = pread.fit_pre(qlm, Xr, yr, V1, LW, LB, center=False, scale=False, sqrtm=True)
    out["1e-07"] = {"iterations": r7["iterations"], "seconds": r7["seconds"], "grad_max_full": r7["grad_max"]}
    log(f"[F] tolerance: {out}")
    return out


item("F_tolerance", do_F)


# G
class Pen:
    """A readout fitter at the dev-best pair (collapsed, exact), warm-started from the previous collapsed solution."""
    def __init__(self):
        self.Wc = None

    def __call__(self, p, W0, tag):
        W, self.Wc, r = pread.fit_pre(qlm, states(DATA["ro"], p), yr, V1, LW, LB, center=False, scale=False, sqrtm=True, W0c=self.Wc)
        r["dev_fit_bits"] = bits(states(DATA["fit"], p), yf, W)
        log(f"  {tag}: penalised readout dev {r['dev_fit_bits']:.4f}; {r['iterations']} it; complete {r['complete']}; {r['seconds']:.0f}s")
        return W, r


def es(p, W0, tag):
    W, r = e.fit_linear(states(DATA["ro"], p), yr, states(DATA["fit"], p), yf, W0, tag, maxiter=1000)
    return W, r


def run_bc(rule):
    fitter = Pen() if rule == "pen" else es
    WU, rU = fitter(p0, np.zeros((2 * D + 1, V1)), f"{rule} U")
    uU = summary(WU)
    p, W, rounds = p0.copy(), WU, []
    for rd in (1, 2, 3):
        p_new, ra = step_attention(p, W, MASK_BC, f"{rule} BC round {rd}")
        W_new, rb = fitter(p_new, W, f"{rule} BC round {rd} readout")
        p, W = p_new, W_new
        np.save(f"{OUT}/G-{rule}-round{rd}-params.npy", p)
        np.save(f"{OUT}/G-{rule}-round{rd}-W.npy", W)
        rounds.append({"dev": rb["dev_fit_bits"], "attention_stop": ra["stop"], "attention_seconds": ra["seconds"], "readout_seconds": rb["seconds"],
                       "readout_outcome": "convergence" if rb.get("complete") else rb.get("stop"), "select": summary(W, p=p)})
    ch = 1 + int(np.argmin([r_["dev"] for r_ in rounds]))
    tokU = pread.diagnostics(Xs, ys, WU, UNSEEN, COMMON)[0]
    pc, Wc = np.load(f"{OUT}/G-{rule}-round{ch}-params.npy"), np.load(f"{OUT}/G-{rule}-round{ch}-W.npy")
    tokB = pread.diagnostics(states(DATA["sel"], pc), ys, Wc, UNSEEN, COMMON)[0]
    out = {"U": {"dev": rU["dev_fit_bits"], "select": uU}, "rounds": rounds, "chosen_round": ch, "BC_select": rounds[ch - 1]["select"],
           "BC_minus_U": e.contrast(tokB, tokU)}
    log(f"[G] {rule}: U select {uU['bits']:.4f}; BC select {out['BC_select']['bits']:.4f} (round {ch}); BC - U {out['BC_minus_U']['diff']:+.4f} {out['BC_minus_U']['ci95']}")
    return out


item("G_BC_pen", lambda: run_bc("pen"))
item("G_BC_es", lambda: run_bc("es"))
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
log("done")
