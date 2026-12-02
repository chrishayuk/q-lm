"""LEARNING-CURVE-001 sections 7.4 + 7.5 + 7.5.1: the 10k qualification of the penalised readout, d = 32,
on the native learning path (v6/native.py; pread.fit_grouped_native). Tag qual-10k-d32-r2.

Stages, each written atomically to docs/tables/lcurve/qual-10k-d32-r2.json and resumable (every fit is stored):
  search    the registered coordinate-wise (lam_w, lam_b) search on U's states, with 7.4's extensions
  parity    the native grouped/tied kernel's FULL objective and gradient against numpy on the real states
  starts    three compatible starts in the exact coordinates (theta = 0, N(0, 0.01^2) seed 1, converged + 0.5 sd
            perturbation seed 2), compared with theta = 0 by the 7.3 criteria on the full objective
  refit     U's readout refitted 3 times from the previous solution
  block     the 3 x 3 neighbourhood of the chosen pair (warm-started from the choice)
  BC-p0     BC from uniform attention: up to 3 alternating rounds, regularised attention step (L2 lam_M 1e-2 on M,
            lam_q 1e-3 on qb, L-BFGS-B to convergence, maxiter 300), exact readout refits; round chosen on dev
            among admissible rounds, round 0 (= U) included
  BC-pert   the same from N(0, 0.1^2) seed 1 on the learned entries; compared with BC-p0 (within 0.005 bits)
  B-p0      distance only (qb learned, L2 1e-3), as BC-p0
  diag      select diagnostics for U, B and BC, the Lidstone unigram, contrasts (BC - U, B - U, BC - B)
  tf        TF-ATT-1 and TF-ATT-4 seeds 1-3: per seed, seed mean, seed range; 7.5.1's non-inferiority and TOST
            equivalence at delta 0.05 against the seed mean AND each seed; BLOCK-PARITY-001's counting rule
  tied      the registered secondary (7.5 item 7) on BC-p0's chosen attention
Usage: python v6/ro_qual2.py [--stop-after STAGE]
Prototype status: experiment harness; penalised readout qualification at 10k on the native path; uses
qlm-block::fit::attention, qlm-cli::block (CLI `qlm block`), qlm-block::readout::linear.
"""
import argparse, json, math, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--stop-after", default=None)
qa = ap.parse_args()
TAG = "qual-10k-d32-r2"
DEADLINE = float(open("runs/explore/day-deadline.txt").read())
sys.argv = ["lcurve.py", "--tag", TAG, "--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import ckpt, native, pread  # noqa: E402

MANIFEST = native.install(G)
qlm, e, DATA, states, loss_grad, NP, D, V, Q1, EMB0 = (G[k] for k in ("qlm", "e", "DATA", "states", "loss_grad", "NP", "D", "V", "Q1", "EMB"))
OUT, RES = f"runs/lcurve/{TAG}", f"docs/tables/lcurve/{TAG}.json"
os.makedirs(OUT, exist_ok=True)
res = json.load(open(RES)) if os.path.exists(RES) else {}
res.setdefault("manifests", []).append(dict(MANIFEST, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), threads=os.environ.get("RAYON_NUM_THREADS"),
                                            research_revision=ckpt.research_revision(os.path.join(HERE, ".."))))


def save():
    tmp = RES + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, RES)


log = e.log
V1 = V + 1
CONFIG = {"script": "ro_qual2 r2", "objective": "mean NLL + lam_w/2|W|^2 + lam_b/2|b|^2 (exact sqrt(m) collapsed, native)", "grid": list(pread.GRID),
          "lam_b0": pread.LAM_B0, "max_ext": pread.MAX_EXT, "tie": pread.TIE, "gtol": pread.GTOL, "ftol": pread.FTOL, "gmax_ok": pread.GMAX_OK,
          "attention_step": "L2 lam_M 1e-2, lam_q 1e-3, L-BFGS-B maxiter 300 gtol 1e-7", "rounds": 3}
native.check_resume(res, G, CONFIG, log)
IM = np.r_[np.ones(Q1 * Q1), np.zeros(4 + 4 * Q1)].astype(bool)
IQ = np.r_[np.zeros(Q1 * Q1 + 4), np.ones(4 * Q1)].astype(bool)
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
p0 = np.zeros(NP)
Xr, Xf, Xs = states(DATA["ro"], p0), states(DATA["fit"], p0), states(DATA["sel"], p0)
counts = np.bincount([w for s in e.train[:10000] for w in s], minlength=V1)
UNSEEN = counts == 0
COMMON = np.bincount([w for s in e.train[:1000] for w in s], minlength=V1) > 0
log(f"=== QUALIFICATION {TAG} (7.4 + 7.5 + 7.5.1, native) at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; unseen classes {UNSEEN.sum()}; "
    f"{(DEADLINE - time.time()) / 3600:.2f} h to the day deadline")
save()


def stage(name, fn):
    if name in res:
        log(f"[{name}] already done")
        return res[name]
    t0, c0 = time.time(), pread.cpu()
    r = fn()
    r["stage_seconds"], r["stage_cpu_seconds"] = time.time() - t0, pread.cpu() - c0
    res[name] = r
    save()
    if qa.stop_after == name:
        log(f"stopping after {name} (--stop-after)")
        sys.exit(0)
    return r


def fit(X, lw, lb, th0=None, **kw):
    W, beta, th, rec = pread.fit_grouped_native(qlm, X, yr, V1, lw, lb, W0c=th0, deadline=DEADLINE - 60, **kw)
    if W is None:
        save()
        raise SystemExit(f"deadline inside a readout fit: {rec}")
    return W, beta, th, rec


# 1. search
def do_search():
    (lw, lb), W, out = pread.search(qlm, Xr, yr, Xf, yf, np.zeros((2 * D + 1, V1)), log, deadline=DEADLINE - 60, store=f"{OUT}/search", native=True)
    np.save(f"{OUT}/search-W.npy", W)
    return out


S = stage("search", do_search)
LW, LB = S["chosen"]["lam_w"], S["chosen"]["lam_b"]
log(f"[search] chosen lam_w {LW:.0e}, lam_b {LB:.0e}")


# 2. parity of the native full objective (the kernel used for every completeness judgement)
def do_parity():
    Wsearch = np.load(f"{OUT}/search-W.npy")
    W = Wsearch + 1e-3 * np.random.default_rng(0).standard_normal(Wsearch.shape)
    fn, gn, _ = qlm.linear_grouped_tied_nll_grad(Xr, yr, np.ascontiguousarray(W), np.ones(V1), np.full(2 * D, LW), LB, None, 0.0, True)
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


# 3. starts
def do_starts():
    fits, Ws = {}, {}
    Wz, _, thz, rz = fit(Xr, LW, LB, None)
    starts = {"small random": 0.01 * np.random.default_rng(1).standard_normal(thz.shape),
              "converged + perturbation": thz + 0.5 * thz[:-1].std() * np.random.default_rng(2).standard_normal(thz.shape)}
    for name, W, rec in [("zero", Wz, rz)] + [(nm, *(lambda r_: (r_[0], r_[3]))(fit(Xr, LW, LB, th))) for nm, th in starts.items()]:
        rec["dev_bits"] = pread.dev_bits(qlm, Xf, yf, W)
        rec["select_bits"] = pread.dev_bits(qlm, Xs, ys, W)
        np.save(f"{OUT}/start-{name.replace(' ', '_').replace('+', 'p')}-W.npy", W)
        fits[name], Ws[name] = rec, W
        log(f"[starts] {name}: objective {rec['objective']:.12f}; dev {rec['dev_bits']:.6f}; select {rec['select_bits']:.6f}; |g| {rec['grad_max']:.1e}; "
            f"{rec['iterations']} it; complete {rec['complete']}; {rec['seconds']:.0f}s")
    a = fits["zero"]
    cmp, crit = {}, {}
    for name in starts:
        b = fits[name]
        c = {"objective_rel_diff": abs(a["objective"] - b["objective"]) / abs(a["objective"]), "dev_diff": abs(a["dev_bits"] - b["dev_bits"]),
             "select_diff": abs(a["select_bits"] - b["select_bits"]), "kl_dev_bits": pread.kl_bits(Xf, Wz, Ws[name]),
             "param_rel_max_diff": float(np.abs(Wz - Ws[name]).max() / np.abs(Wz).max())}
        cmp[name] = c
        crit[name] = {"complete": a["complete"] and b["complete"], "objective": c["objective_rel_diff"] <= 1e-9, "dev": c["dev_diff"] <= 1e-4,
                      "select": c["select_diff"] <= 1e-4, "kl": c["kl_dev_bits"] <= 1e-5, "params": c["param_rel_max_diff"] <= 1e-3}
    r = {"fits": fits, "compare": cmp, "criteria": crit, "pass": all(all(v.values()) for v in crit.values())}
    np.save(f"{OUT}/U-theta.npy", thz)
    log(f"[starts] compare {cmp}; PASS {r['pass']}")
    return r


ST = stage("starts", do_starts)
if not ST["pass"]:
    log("start-independence FAILED: reported as a finding; the remaining stages run on the theta = 0 fit")
WU, THU = np.load(f"{OUT}/start-zero-W.npy"), np.load(f"{OUT}/U-theta.npy")


# 4. refit
def do_refit():
    th, recs = THU, []
    s0, f0 = pread.dev_bits(qlm, Xs, ys, WU), ST["fits"]["zero"]["objective"]
    for k in range(3):
        W, _, th, rec = fit(Xr, LW, LB, th)
        rec["select_bits"] = pread.dev_bits(qlm, Xs, ys, W)
        recs.append(rec)
        log(f"[refit] {k + 1}: objective {rec['objective']:.12f}; select {rec['select_bits']:.6f}; {rec['iterations']} it")
    crit = {"select": max(abs(r_["select_bits"] - s0) for r_ in recs) <= 1e-4,
            "objective": max(abs(r_["objective"] - f0) / abs(f0) for r_ in recs) <= 1e-9, "complete": all(r_["complete"] for r_ in recs)}
    return {"start_select": s0, "refits": recs, "criteria": crit, "pass": all(crit.values())}


RF = stage("refit", do_refit)


# 5. block
def do_block():
    known = {(f_["lam_w"], f_["lam_b"]): f_ for f_ in S["fits"]}
    grid = {}
    for lw in (LW * 10, LW, LW / 10):
        for lb in (LB * 10, LB, LB / 10):
            hit = [k for k in known if abs(math.log10(k[0] / lw)) + abs(math.log10(k[1] / lb)) < 1e-9]
            if hit:
                rec = known[hit[0]]
            else:
                W, _, _, rec = fit(Xr, lw, lb, THU)
                rec["dev_bits"] = pread.dev_bits(qlm, Xf, yf, W)
                log(f"[block] lam_w {lw:.0e} lam_b {lb:.0e}: dev {rec['dev_bits']:.5f}; complete {rec['complete']}; {rec['iterations']} it; {rec['seconds']:.0f}s")
            grid[f"{lw:.0e},{lb:.0e}"] = {"dev_bits": rec["dev_bits"], "complete": rec["complete"]}
    c = grid[f"{LW:.0e},{LB:.0e}"]["dev_bits"]
    better = {k: v["dev_bits"] for k, v in grid.items() if v["complete"] and v["dev_bits"] < c - 1e-4}
    incomplete = [k for k, v in grid.items() if not v["complete"]]
    log(f"[block] chosen dev {c:.5f}; better neighbours {better or 'none'}; incomplete {incomplete or 'none'}")
    return {"grid": grid, "better_neighbours": better, "incomplete": incomplete, "pass": not better and not incomplete}


BK = stage("block", do_block)
U_DEV = pread.dev_bits(qlm, Xf, yf, WU)


# 6. learned attention
def att_step(p, W, kind):
    free = np.flatnonzero(IQ if kind == "B" else (IM | IQ))
    lam = np.where(IM, 1e-2, 1e-3)[free]

    def fg(x):
        q = p.copy()
        q[free] = x
        f, g = loss_grad(q, DATA["att"], W)
        return f + 0.5 * float((lam * x * x).sum()), g[free] + lam * x

    class Stop(Exception):
        pass

    def cb(_):
        if time.time() > DEADLINE - 60:
            raise Stop

    t0 = time.time()
    try:
        o = minimize(fg, p[free], jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 300, "gtol": 1e-7})
    except Stop:
        save()
        raise SystemExit("deadline inside an attention step (completed rounds are kept; resumable)")
    q = p.copy()
    q[free] = o.x
    return q, {"converged": "CONVERGENCE" in str(o.message), "iterations": int(o.nit), "stop": str(o.message), "seconds": time.time() - t0}


def learn(name, kind, pstart):
    rounds = res.get(f"{name}-partial", [])
    p, W, th = (pstart.copy(), WU, THU) if not rounds else (np.load(f"{OUT}/{name}-r{len(rounds)}-p.npy"), np.load(f"{OUT}/{name}-r{len(rounds)}-W.npy"),
                                                            np.load(f"{OUT}/{name}-r{len(rounds)}-theta.npy"))
    for rd in range(len(rounds) + 1, 4):
        p, ra = att_step(p, W, kind)
        W, _, th, rb = fit(states(DATA["ro"], p), LW, LB, th)
        for k, a in (("p", p), ("W", W), ("theta", th)):
            np.save(f"{OUT}/{name}-r{rd}-{k}.npy", a)
        rounds.append({"attention": ra, "readout": {k: rb[k] for k in ("objective", "grad_max", "iterations", "complete", "seconds")},
                       "dev_bits": pread.dev_bits(qlm, states(DATA["fit"], p), yf, W)})
        res[f"{name}-partial"] = rounds
        save()
        log(f"[{name}] round {rd}: dev {rounds[-1]['dev_bits']:.5f} (U {U_DEV:.5f}); attention {ra['iterations']} it, converged {ra['converged']}; "
            f"readout {rb['iterations']} it, complete {rb['complete']}, {rb['seconds']:.0f}s")
    adm = [i + 1 for i in range(len(rounds)) if all(r_["attention"]["converged"] and r_["readout"]["complete"] for r_ in rounds[:i + 1])]
    devs = {0: U_DEV, **{i: rounds[i - 1]["dev_bits"] for i in adm}}
    ch = min(devs, key=devs.get)
    out = {"rounds": rounds, "admissible_rounds": adm, "chosen_round": ch, "dev_bits": devs[ch]}
    if ch:
        pc, Wc = np.load(f"{OUT}/{name}-r{ch}-p.npy"), np.load(f"{OUT}/{name}-r{ch}-W.npy")
        out["select_bits"] = pread.dev_bits(qlm, states(DATA["sel"], pc), ys, Wc)
    else:
        out["select_bits"] = pread.dev_bits(qlm, Xs, ys, WU)
    res.pop(f"{name}-partial", None)
    log(f"[{name}] chosen round {ch}: dev {out['dev_bits']:.5f}; select {out['select_bits']:.5f}")
    return out


B0 = stage("BC-p0", lambda: learn("BC-p0", "BC", p0))
B1 = stage("BC-pert", lambda: learn("BC-pert", "BC", 0.1 * np.random.default_rng(1).standard_normal(NP) * (IM | IQ)))
def do_bccmp():
    # advisor correction (2026-12-01 08:17Z): both chains must be admissible AND choose a learned round; two chains
    # that both fall back to round 0 (uniform) agree trivially and do not establish start-independence
    c = {"dev_diff": abs(B0["dev_bits"] - B1["dev_bits"]), "select_diff": abs(B0["select_bits"] - B1["select_bits"]),
         "chosen_rounds": [B0["chosen_round"], B1["chosen_round"]], "admissible_rounds": [B0["admissible_rounds"], B1["admissible_rounds"]]}
    learned = B0["chosen_round"] > 0 and B1["chosen_round"] > 0
    return {"compare": c, "both_learned_and_admissible": learned, "pass": learned and c["dev_diff"] <= 0.005 and c["select_diff"] <= 0.005}


BQ = stage("BC-compare", do_bccmp)
log(f"[BC qualification] {BQ}")
BB = stage("B-p0", lambda: learn("B-p0", "B", p0))


def model(name, info):
    if info["chosen_round"] == 0:
        return p0, WU
    return np.load(f"{OUT}/{name}-r{info['chosen_round']}-p.npy"), np.load(f"{OUT}/{name}-r{info['chosen_round']}-W.npy")


# 7. diagnostics
def do_diag():
    out = {}
    for name, (p, W) in (("U", (p0, WU)), ("B", model("B-p0", BB)), ("BC", model("BC-p0", B0))):
        tok, d = pread.diagnostics(states(DATA["sel"], p), ys, W, UNSEEN, COMMON)
        np.save(f"{OUT}/{name}.tok.npy", tok)
        d["breakdown"] = e.breakdown(tok)
        out[name] = d
        log(f"[diag] {name}: select {tok.mean():.5f}")
    a, dev, utok = pread.unigram(counts, yf, ys)
    out["unigram"] = {"lidstone_a": a, "dev": dev, **pread.target_diag(utok, ys, UNSEEN, COMMON)}
    for x, y_ in (("BC", "U"), ("B", "U"), ("BC", "B")):
        out[f"{x}_minus_{y_}"] = e.contrast(np.load(f"{OUT}/{x}.tok.npy"), np.load(f"{OUT}/{y_}.tok.npy"))
        log(f"[diag] {x} - {y_}: {out[f'{x}_minus_{y_}']}")
    return out


stage("diag", do_diag)


# 8. transformers (7.5 item 6, 7.5.1)
def do_tf():
    dev_ = [l.split() for l in open("data-ts/dev.txt")]
    story = [int(x) for x in open("data-ts/dev.txt.story")]
    tok_story, elig = [], []
    for i in range(1000, 3000):
        s = dev_[i] + ["END"]
        for t, w in enumerate(s):
            tok_story.append(story[i])
            elig.append(w != "END" and w in s[:t])
    us, sidx = np.unique(tok_story, return_inverse=True)
    elig = np.array(elig)
    BOOT = np.random.default_rng(0).integers(0, len(us), size=(10000, len(us)))
    scnt = np.bincount(sidx, minlength=len(us)).astype(float)

    def boot(d):
        bs = np.bincount(sidx, d, minlength=len(us))[BOOT].sum(1) / scnt[BOOT].sum(1)
        return {"diff": float(d.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                "ci90": [float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))]}

    def sub(d, m):
        # subgroup: per-story sums over the subgroup's tokens, resampled, divided by the resampled subgroup count
        ss = np.bincount(sidx, d * m, minlength=len(us))[BOOT].sum(1)
        sc = np.bincount(sidx, m.astype(float), minlength=len(us))[BOOT].sum(1)
        bs = ss / np.maximum(sc, 1)
        return {"diff": float((d * m).sum() / m.sum()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "tokens": int(m.sum())}

    DELTA = 0.05
    out = {"delta": DELTA}
    for k, base in (("TF-ATT-4", "llama-L1-nomlp"), ("TF-ATT-1", "llama-L1-nomlp-H1")):
        seeds = {s: -np.load(f"data-ts/{base}-sel-10000-s{s}.tok.npy") for s in (1, 2, 3)}
        tot = {s: float(b.mean()) for s, b in seeds.items()}
        rng_ = max(tot.values()) - min(tot.values())
        mean = np.mean(list(seeds.values()), axis=0)
        for arm in ("U", "B", "BC"):
            q = np.load(f"{OUT}/{arm}.tok.npy")
            vm = boot(q - mean)
            vs = {s: boot(q - b) for s, b in seeds.items()}
            allv = [vm] + list(vs.values())
            r = {"select": float(q.mean()), "vs_seed_mean": vm, "vs_seed": vs, "seed_totals": tot, "seed_range": rng_,
                 "retrieval_eligible_vs_mean": sub(q - mean, elig), "not_eligible_vs_mean": sub(q - mean, ~elig),
                 "non_inferior": all(v["ci95"][1] < DELTA for v in allv),
                 "equivalent_tost": all(-DELTA < v["ci90"][0] and v["ci90"][1] < DELTA for v in allv),
                 "better_by_counting_rule": vm["ci95"][1] < 0 and -vm["diff"] >= 0.05 and -vm["diff"] > rng_}
            r["wording"] = ("better" if r["better_by_counting_rule"] else "equivalent (TOST, delta 0.05)" if r["equivalent_tost"]
                            else "non-inferior (delta 0.05)" if r["non_inferior"] else "comparable" if vm["ci95"][0] < 0 < vm["ci95"][1] else
                            "worse" if vm["ci95"][0] > 0 else "better (not by the counting rule)")
            out[f"{arm} vs {k}"] = r
            log(f"[tf] {arm} vs {k}: {vm['diff']:+.4f} 95% [{vm['ci95'][0]:+.4f}, {vm['ci95'][1]:+.4f}] 90% [{vm['ci90'][0]:+.4f}, {vm['ci90'][1]:+.4f}]; "
                f"per seed {', '.join(f'{v['diff']:+.4f}' for v in vs.values())}; non-inferior {r['non_inferior']}; equivalent {r['equivalent_tost']}; wording: {r['wording']}")
    return out


stage("tf", do_tf)


# 9. the tied secondary (7.5 item 7) on BC-p0's chosen attention
def do_tied():
    p, Wb = model("BC-p0", B0)
    X, Xf_, Xs_ = (states(DATA[k], p) for k in ("ro", "fit", "sel"))
    ET = np.ascontiguousarray(EMB0[:V1].T)
    prior = np.ascontiguousarray(np.vstack([np.zeros((D, V1)), ET]))
    seen = np.flatnonzero(counts[:V] > 0)
    PS = ET.copy()
    PS[:, seen] = ET[:, np.random.default_rng(4).permutation(seen)]
    prior_s = np.ascontiguousarray(np.vstack([np.zeros((D, V1)), PS]))
    ref = np.load(f"{OUT}/BC.tok.npy")
    from xdiag import populations, report, line
    POPS = populations(e, 10000, ys)
    out = {}
    for mult in (1, 3):
        lr = np.r_[np.full(D, LW), np.full(D, mult * LW)]
        W, beta, _, rec = fit(X, lr, LB, None, prior=prior, beta_free=True)
        rec["dev"] = pread.dev_bits(qlm, Xf_, yf, W)
        out[f"lam_t {mult} x lam_w"] = rec
        log(f"[tied] lam_t {mult} x lam_w: beta {beta:.4f}; dev {rec['dev']:.5f} (untied {B0['dev_bits']:.5f}); {rec['iterations']} it; complete {rec['complete']}")
    ch = min((k for k in out if out[k]["complete"]), key=lambda k: out[k]["dev"])
    mult = 1 if ch.startswith("lam_t 1") else 3
    lr = np.r_[np.full(D, LW), np.full(D, mult * LW)]
    toks = {}
    for name, kw in (("tied", dict(prior=prior, beta_free=True)), ("untied same penalty", dict()), ("shuffled prior", dict(prior=prior_s, beta_free=True))):
        W, beta, _, rec = fit(X, lr, LB, None, **kw)
        tok = pread.diagnostics(Xs_, ys, W, POPS["unseen"], POPS["common"])[0]
        np.save(f"{OUT}/BC-{name.replace(' ', '_')}.tok.npy", tok)
        toks[name] = tok
        out[name] = {"beta": beta, "dev": pread.dev_bits(qlm, Xf_, yf, W), "select": float(tok.mean()), "complete": rec["complete"], "vs_untied_BC": report(e, tok, ref, POPS, ys)}
    for a, b in (("tied", "untied same penalty"), ("tied", "shuffled prior")):
        out[f"{a} - {b}"] = report(e, toks[a], toks[b], POPS, ys)
        log(f"[tied] {a} - {b}: {line(out[f'{a} - {b}'])}")
    out["chosen"] = ch
    return out


stage("tied", do_tied)
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
res["summary"] = {"chosen": S["chosen"], "parity": P["pass"], "starts": ST["pass"], "refit": RF["pass"], "block": BK["pass"], "BC": BQ["pass"]}
save()
log(f"summary {res['summary']}")
