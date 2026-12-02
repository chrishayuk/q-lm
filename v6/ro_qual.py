"""LEARNING-CURVE-001 section 7.4: qualification of the penalised readout at 10k, d = 32.

Stages, each written atomically to docs/tables/lcurve/qual-10k-d32.json as it completes (and resumable
from runs/lcurve/qual-10k-d32/):
  search    the registered coordinate-wise (lam_w, lam_b) search on U's states (v6/pread.py)
  parity    native penalised objective and gradient against numpy on the real states
  starts    fits from W = 0 and from ckpt/fblock-F1-10k's readout at the chosen pair, compared
  refit     U's readout refitted 3 times in a row
  block     the 3 x 3 neighbourhood of the chosen pair (coordinate-search stability)
  BC-p0     BC alternating rounds from uniform attention, penalised readouts at the chosen pair
  BC-pert   the same from a registered perturbation of the learned entries (N(0, 0.1^2), seed 1)
  diag      the registered diagnostics on select for U and both BC runs, and the unigram baseline
Usage: python v6/ro_qual.py --deadline 2026-12-01T03:00:00Z
Prototype status: experiment harness; penalised readout qualification at 10k; uses qlm-cli::block (CLI `qlm block`),
qlm-block::readout::linear.
"""
import argparse, json, math, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--deadline", required=True)
qa = ap.parse_args()
TAG = "qual-10k-d32"
sys.argv = ["lcurve.py", "--tag", TAG, "--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000", "--deadline", qa.deadline, "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import ckpt, pread  # noqa: E402

qlm, e, DATA, states, NP, D, V, Q1 = (G[k] for k in ("qlm", "e", "DATA", "states", "NP", "D", "V", "Q1"))
step_attention, outcome, asave, _atomic, DEADLINE, left = (G[k] for k in ("step_attention", "outcome", "asave", "_atomic", "DEADLINE", "left"))
OUT, RES = G["OUT"], f"docs/tables/lcurve/{TAG}.json"
res = json.load(open(RES)) if os.path.exists(RES) else {}
save = lambda: _atomic(res, RES)
log = e.log
V1 = V + 1
MASK_BC = np.r_[np.ones(Q1 * Q1), np.zeros(4), np.ones(4 * Q1)]
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
p0 = np.zeros(NP)
Xr, Xf, Xs = states(DATA["ro"], p0), states(DATA["fit"], p0), states(DATA["sel"], p0)
counts = np.bincount([w for s in e.train[:10000] for w in s], minlength=V1)
UNSEEN = counts == 0
COMMON = np.bincount([w for s in e.train[:1000] for w in s], minlength=V1) > 0
log(f"=== QUALIFICATION {TAG} (section 7.4) at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; unseen classes {UNSEEN.sum()}; "
    f"common-set select tokens {COMMON[ys].sum()} of {len(ys)}; engine {qlm.__file__}")
res.setdefault("execution", {"engine_module": qlm.__file__, "research_revision": ckpt.research_revision(os.path.join(HERE, ".."))})


def stage(name, fn):
    if name in res:
        log(f"[{name}] already done")
        return res[name]
    t0, c0 = time.time(), pread.cpu()
    r = fn()
    r["stage_seconds"], r["stage_cpu_seconds"] = time.time() - t0, pread.cpu() - c0
    res[name] = r
    save()
    return r


def wpath(name):
    return f"{OUT}/{name}-W.npy"


# 1. the registered lambda search, from W = 0
def do_search():
    os.makedirs(f"{OUT}/search", exist_ok=True)
    (lw, lb), W, out = pread.search(qlm, Xr, yr, Xf, yf, np.zeros((2 * D + 1, V1)), log, deadline=DEADLINE, store=f"{OUT}/search", collapsed=True)
    asave(W, wpath("search"))
    return out


S = stage("search", do_search)
LW, LB = S["chosen"]["lam_w"], S["chosen"]["lam_b"]
Wsearch = np.load(wpath("search"))


# 2. numpy reference parity at the chosen pair
def do_parity():
    W = Wsearch + 1e-3 * np.random.default_rng(0).standard_normal(Wsearch.shape)
    fn, gn = qlm.linear_nll_grad_l2(Xr, yr, W, LW, LB)
    gn = np.asarray(gn)
    nll, g = 0.0, np.zeros_like(W)
    for lo in range(0, len(Xr), 4000):
        x = Xr[lo:lo + 4000]
        z = x @ W[:-1] + W[-1]
        z -= z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1))
        yy = yr[lo:lo + 4000]
        nll -= float((z[np.arange(len(x)), yy] - lse).sum())
        pm = np.exp(z - lse[:, None])
        pm[np.arange(len(x)), yy] -= 1
        g[:-1] += x.T @ pm
        g[-1] += pm.sum(0)
    n = len(Xr)
    fr = nll / n + 0.5 * LW * float((W[:-1] ** 2).sum()) + 0.5 * LB * float((W[-1] ** 2).sum())
    gr = g / n
    gr[:-1] += LW * W[:-1]
    gr[-1] += LB * W[-1]
    r = {"objective_rel_diff": abs(fn - fr) / abs(fr), "grad_max_rel_diff": float(np.abs(gn - gr).max() / np.abs(gr).max())}
    r["pass"] = r["objective_rel_diff"] < 1e-10 and r["grad_max_rel_diff"] < 1e-8
    log(f"[parity] {r}")
    return r


P = stage("parity", do_parity)
assert P["pass"], "native/numpy parity failed: stop"


# 3. start independence at the chosen pair
def do_starts():
    _, A0, _ = ckpt.load("ckpt/fblock-F1-10k")
    Wwarm = np.ascontiguousarray(A0["w"], dtype=np.float64)
    assert Wwarm.shape == (2 * D + 1, V1)
    fits = {}
    for name, W0 in (("zero", np.zeros((2 * D + 1, V1))), ("warm", Wwarm)):
        W, rec = pread.fit(qlm, Xr, yr, W0, LW, LB, deadline=DEADLINE)
        assert W is not None, "deadline in the start qualification"
        rec["dev_bits"] = pread.dev_bits(qlm, Xf, yf, W)
        rec["select_bits"] = pread.dev_bits(qlm, Xs, ys, W)
        asave(W, wpath(f"start-{name}"))
        fits[name] = rec
        log(f"[starts] {name}: objective {rec['objective']:.12f}; dev {rec['dev_bits']:.6f}; select {rec['select_bits']:.6f}; |g| {rec['grad_max']:.1e}; "
            f"{rec['iterations']} it; complete {rec['complete']}; {rec['seconds']:.0f}s")
    Wz, Ww = np.load(wpath("start-zero")), np.load(wpath("start-warm"))
    a, b = fits["zero"], fits["warm"]
    cmp = {"objective_rel_diff": abs(a["objective"] - b["objective"]) / abs(a["objective"]),
           "dev_diff": abs(a["dev_bits"] - b["dev_bits"]), "select_diff": abs(a["select_bits"] - b["select_bits"]),
           "kl_dev_bits": pread.kl_bits(Xf, Wz, Ww), "param_rel_max_diff": float(np.abs(Wz - Ww).max() / np.abs(Wz).max()),
           "search_path_vs_zero": {"dev_diff": abs(pread.dev_bits(qlm, Xf, yf, Wsearch) - a["dev_bits"]),
                                   "param_rel_max_diff": float(np.abs(Wsearch - Wz).max() / np.abs(Wz).max())}}
    crit = {"complete": a["complete"] and b["complete"], "objective": cmp["objective_rel_diff"] <= 1e-9, "dev": cmp["dev_diff"] <= 1e-4,
            "select": cmp["select_diff"] <= 1e-4, "kl": cmp["kl_dev_bits"] <= 1e-5, "params": cmp["param_rel_max_diff"] <= 1e-3}
    r = {"fits": fits, "compare": cmp, "criteria": crit, "pass": all(crit.values())}
    log(f"[starts] compare {cmp}; criteria {crit}; PASS {r['pass']}")
    return r


ST = stage("starts", do_starts)
if not ST["pass"]:
    log("start-independence FAILED: stop and report (section 7.3)")
    sys.exit(2)
WU = np.load(wpath("start-zero"))


# 4. uniform repeated refit
def do_refit():
    W, recs = WU, []
    s0 = pread.dev_bits(qlm, Xs, ys, W)
    f0 = ST["fits"]["zero"]["objective"]
    for k in range(3):
        W, rec = pread.fit(qlm, Xr, yr, W, LW, LB, deadline=DEADLINE)  # full objective, from the previous solution
        assert W is not None
        rec["select_bits"] = pread.dev_bits(qlm, Xs, ys, W)
        recs.append(rec)
        log(f"[refit] {k + 1}: objective {rec['objective']:.12f}; select {rec['select_bits']:.6f}; {rec['iterations']} it")
    crit = {"select": max(abs(r_["select_bits"] - s0) for r_ in recs) <= 1e-4,
            "objective": max(abs(r_["objective"] - f0) / abs(f0) for r_ in recs) <= 1e-9, "complete": all(r_["complete"] for r_ in recs)}
    return {"start_select": s0, "refits": recs, "criteria": crit, "pass": all(crit.values())}


RF = stage("refit", do_refit)
if not RF["pass"]:
    log("repeated-refit control FAILED: stop and report")
    sys.exit(3)


# 5. coordinate-search stability: the 3 x 3 block around the chosen pair
def do_block():
    known = {(f_["lam_w"], f_["lam_b"]): f_ for f_ in S["fits"]}
    grid = {}
    for lw in (LW * 10, LW, LW / 10):
        for lb in (LB * 10, LB, LB / 10):
            key = min(known, key=lambda k: abs(math.log10(k[0] / lw)) + abs(math.log10(k[1] / lb)))
            if abs(math.log10(key[0] / lw)) + abs(math.log10(key[1] / lb)) < 1e-9:
                rec = known[key]
            else:
                W, _, rec = pread.fit_pre(qlm, Xr, yr, V1, lw, lb, center=False, scale=False, sqrtm=True, deadline=DEADLINE)
                assert W is not None
                rec["dev_bits"] = pread.dev_bits(qlm, Xf, yf, W)
                log(f"[block] lam_w {lw:.0e} lam_b {lb:.0e}: dev {rec['dev_bits']:.5f}; complete {rec['complete']}; {rec['seconds']:.0f}s")
            grid[f"{lw:.0e},{lb:.0e}"] = {"dev_bits": rec["dev_bits"], "complete": rec["complete"], "seconds": rec.get("seconds")}
    c = grid[f"{LW:.0e},{LB:.0e}"]["dev_bits"]
    better = {k: v["dev_bits"] for k, v in grid.items() if v["complete"] and v["dev_bits"] < c - 1e-4}
    log(f"[block] chosen dev {c:.5f}; neighbours better by > 1e-4: {better or 'none'}")
    incomplete = [k for k, v in grid.items() if not v["complete"]]
    if incomplete:
        log(f"[block] incomplete neighbourhood fits {incomplete}: stability NOT established")
    return {"grid": grid, "better_neighbours": better, "incomplete": incomplete, "pass": not better and not incomplete}


BK = stage("block", do_block)
if not BK["pass"]:
    log("coordinate search unstable (a neighbour beats the choice): stop; the full grid is needed (section 7.4)")
    sys.exit(4)


# 6. BC, twice
def bc(name, pstart):
    p, W = pstart.copy(), WU
    Wc_prev = None
    rounds = res.get(f"{name}-partial", [])  # completed rounds survive a stop
    if rounds:
        rd0 = len(rounds)
        p, W = np.load(f"{OUT}/{name}-round{rd0}-params.npy"), np.load(f"{OUT}/{name}-round{rd0}-W.npy")
        log(f"[{name}] resuming after round {rd0}")
    for rd in range(len(rounds) + 1, 4):
        p_new, ra = step_attention(p, W, MASK_BC, f"{name} round {rd}")
        assert "BUDGET" not in ra["stop"], "deadline"
        Xn = states(DATA["ro"], p_new)
        W_new, Wc_prev, rb = pread.fit_pre(qlm, Xn, yr, V1, LW, LB, center=False, scale=False, sqrtm=True, W0c=Wc_prev, deadline=DEADLINE)  # exact reduced problem
        assert W_new is not None, "deadline"
        rb["dev_bits"] = pread.dev_bits(qlm, states(DATA["fit"], p_new), yf, W_new)
        p, W = p_new, W_new
        asave(p, f"{OUT}/{name}-round{rd}-params.npy")
        asave(W, f"{OUT}/{name}-round{rd}-W.npy")
        rounds.append({"attention": ra, "readout": rb, "dev_bits": rb["dev_bits"], "outcomes": [outcome(ra["stop"]), "convergence" if rb["complete"] else "INCOMPLETE"]})
        res[f"{name}-partial"] = rounds
        save()
        log(f"[{name}] round {rd}: dev {rb['dev_bits']:.5f}; outcomes {rounds[-1]['outcomes']}; readout {rb['iterations']} it, {rb['seconds']:.0f}s")
    ch = 1 + int(np.argmin([r_["dev_bits"] for r_ in rounds]))
    pc, Wc = np.load(f"{OUT}/{name}-round{ch}-params.npy"), np.load(f"{OUT}/{name}-round{ch}-W.npy")
    sel = pread.dev_bits(qlm, states(DATA["sel"], pc), ys, Wc)
    adm = all(o in ("early stopping", "convergence") for r_ in rounds[:ch] for o in r_["outcomes"])
    log(f"[{name}] chosen round {ch}: dev {rounds[ch - 1]['dev_bits']:.5f}; select {sel:.5f}; admissible {adm}")
    res.pop(f"{name}-partial", None)
    return {"rounds": rounds, "chosen_round": ch, "dev_bits": rounds[ch - 1]["dev_bits"], "select_bits": sel, "admissible": adm, "start_params_norm": float(np.linalg.norm(pstart))}


B0 = stage("BC-p0", lambda: bc("BC-p0", p0))
B1 = stage("BC-pert", lambda: bc("BC-pert", 0.1 * np.random.default_rng(1).standard_normal(NP) * MASK_BC))


def do_bccmp():
    pa = np.load(f"{OUT}/BC-p0-round{B0['chosen_round']}-params.npy")
    pb = np.load(f"{OUT}/BC-pert-round{B1['chosen_round']}-params.npy")
    cmp = {"dev_diff": abs(B0["dev_bits"] - B1["dev_bits"]), "select_diff": abs(B0["select_bits"] - B1["select_bits"]),
           "chosen_rounds": [B0["chosen_round"], B1["chosen_round"]], "params_rel_diff": float(np.linalg.norm(pa - pb) / np.linalg.norm(pa))}
    r = {"compare": cmp, "admissible": [B0["admissible"], B1["admissible"]],
         "pass": B0["admissible"] and B1["admissible"] and cmp["dev_diff"] <= 0.005 and cmp["select_diff"] <= 0.005}
    log(f"[BC qualification] {cmp}; PASS {r['pass']}")
    return r


BQ = stage("BC-compare", do_bccmp)


# 7. diagnostics on select
def do_diag():
    out = {}
    for name, p, W in (("U", p0, WU), ("BC-p0", np.load(f"{OUT}/BC-p0-round{B0['chosen_round']}-params.npy"), np.load(f"{OUT}/BC-p0-round{B0['chosen_round']}-W.npy"))):
        tok, d = pread.diagnostics(states(DATA["sel"], p), ys, W, UNSEEN, COMMON)
        asave(tok, f"{OUT}/{name}.tok.npy")
        d["breakdown"] = e.breakdown(tok)
        out[name] = d
        log(f"[diag] {name}: " + json.dumps({k: v for k, v in d.items() if k != 'breakdown'}))
    a, dev, utok = pread.unigram(counts, yf, ys)
    out["unigram"] = {"lidstone_a": a, "dev": dev, **pread.target_diag(utok, ys, UNSEEN, COMMON)}
    log(f"[diag] unigram (a {a}): " + json.dumps({k: v for k, v in out['unigram'].items() if k != 'dev'}))
    out["BC_minus_U"] = e.contrast(np.load(f"{OUT}/BC-p0.tok.npy"), np.load(f"{OUT}/U.tok.npy"))
    return out


stage("diag", do_diag)
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
res["summary"] = {"chosen": S["chosen"], "parity": P["pass"], "starts": ST["pass"], "refit": RF["pass"], "block": BK["pass"], "BC": BQ["pass"]}
save()
log(f"summary {res['summary']}")
