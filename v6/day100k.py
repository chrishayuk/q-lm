"""EXPLORATORY (daytime programme 2026-12-01, workstream 3): the penalised learning rule at 100k, d = 64.

Execution: Rust-first (v6/native.py: qlm.AttentionStep for attention; pread.fit_grouped_native for readouts).
Cell m15 (matched to ATTENTION-SCALE-001's fitting: representations from 100k sentences, attention and
readout fitted on the first 15,000 training sentences). Stages, each persisted and resumable:
  lam      readout penalties on U's states (exact sqrt(m) collapsed fits, warm-started, descending):
           lam_w over {1e-5, 3e-6, 1e-6, 3e-7, 1e-7} at lam_b 1e-5 (stops descending after two worse fits),
           then lam_b 1e-6 at the chosen lam_w. Chosen on dev 0-999. Exploratory, not the 7.4 search.
  U        uniform attention, penalised readout.
  Bh, BCh  the HISTORICAL learned attention (runs/attnscale/100k, chosen round 3) under the penalised
           readout: the readout rule's contribution with attention held fixed.
  B, BC    attention re-learned against the penalised readout, starting from the historical parameters,
           up to 3 alternating rounds, round chosen on dev 0-999 (round 0 = the Bh / BCh model). Attention
           step: L2 towards 0 (lam_M 1e-2 on M, lam_q 1e-3 on qb; B learns qb only), L-BFGS-B to
           convergence (maxiter 300), native vocabulary path; readout refitted exactly, warm-started.
Every arm reports select bits, story-bootstrap contrasts (overall, retrieval-eligible, not eligible, novel
bigrams, common set) against U and against the historical arm, wall and CPU time and peak memory.
Arrays: runs/day100k/; results: docs/tables/day100k.json; log: the qexp log (lcurve-day100k-m15).
    python3 v6/day100k.py [--stages lam,U,BCh,Bh,BC,B]
Prototype status: experiment harness; penalised learning rule at 100k; uses qlm-block::fit::attention,
qlm-block::readout::linear.
"""
import argparse, json, os, resource, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--stages", default="lam,U,BCh,Bh,BC,B")
ap.add_argument("--rounds", type=int, default=3)
qa = ap.parse_args()
DEADLINE = float(open("runs/explore/day-deadline.txt").read())
sys.argv = ["lcurve.py", "--tag", "day100k-m15", "--d", "64", "--rep", "100000", "--att", "15000", "--ro", "15000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import native, pread, xdiag  # noqa: E402

MANIFEST = native.install(G)  # Rust-first: native attention (parity asserted) or refuse to run
qlm, e, DATA, states, NP, V, D, Q1, loss_grad = (G[k] for k in ("qlm", "e", "DATA", "states", "NP", "V", "D", "Q1", "loss_grad"))
V1 = V + 1
OUT = "runs/day100k"
os.makedirs(OUT, exist_ok=True)
RES = "docs/tables/day100k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"note": "EXPLORATORY daytime programme 2026-12-01, workstream 3", "cell": "m15: d 64, N_rep 100k, N_att 15k, N_ro 15k"}
save = lambda: (json.dump(res, open(RES + ".tmp", "w"), indent=1), os.replace(RES + ".tmp", RES))
res.setdefault("manifests", []).append(dict(MANIFEST, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), threads=os.environ.get("RAYON_NUM_THREADS")))
LAMW_PATH, TRY_LB = (1e-5, 1e-6, 3e-7), False
native.check_resume(res, G, {"script": "day100k m15", "readout": "fit_grouped_native (exact sqrt(m) collapse)", "lam_grid_w": list(LAMW_PATH),
                             "lam_b": [1e-5], "attention_step": "L2 lam_M 1e-2, lam_q 1e-3 (B: qb only), L-BFGS-B maxiter 300 gtol 1e-7",
                             "hist": "runs/attnscale/100k round 3", "rounds": qa.rounds}, e.log)
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
POPS = xdiag.populations(e, 15000, ys)
IM = np.r_[np.ones(Q1 * Q1), np.zeros(4 + 4 * Q1)].astype(bool)
IQ = np.r_[np.zeros(Q1 * Q1 + 4), np.ones(4 * Q1)].astype(bool)
HIST = {"BC": "runs/attnscale/100k/BC-100k", "B": "runs/attnscale/100k/B-100k"}
log = e.log
left = lambda: DEADLINE - time.time()
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
cpu = lambda: sum(resource.getrusage(resource.RUSAGE_SELF)[:2])


def fit(X, lw, lb, Wc0=None):
    W, _, Wc, r = pread.fit_grouped_native(qlm, X, yr, V1, lw, lb, W0c=Wc0, deadline=DEADLINE - 120)
    if W is None:
        save()
        raise SystemExit(f"deadline inside a readout fit ({r})")
    return W, Wc, r


def score(p, W, X=None):
    X = states(DATA["sel"], p) if X is None else X
    return pread.diagnostics(X, ys, W, POPS["unseen"], POPS["common"])[0]


def contrasts(tok, refs):
    return {k: xdiag.report(e, tok, np.load(v), POPS, ys) for k, v in refs.items() if os.path.exists(v)}


stages = qa.stages.split(",")
log(f"=== day100k m15 at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; stages {stages}; {left() / 3600:.2f} h to the day deadline; "
    f"unseen classes {int(POPS['unseen'].sum())}; peak RSS {rss():.2f} GB")
p0 = np.zeros(NP)
XU = None

# ---- lam
if "lam" in stages and "lam" not in res:
    XU = {k: states(DATA[k], p0) for k in ("ro", "fit")}
    fits = res.setdefault("lam_fits", {})
    Wc, worse, best = None, 0, None
    for lw in LAMW_PATH:
        key = f"{lw:.0e},1e-05"
        if key not in fits:
            t0, c0 = time.time(), cpu()
            W, Wc, r = fit(XU["ro"], lw, 1e-5, Wc)
            np.save(f"{OUT}/lam-{key}-Wc.npy", Wc)
            fits[key] = {"dev": pread.dev_bits(qlm, XU["fit"], yf, W), "complete": r["complete"], "iterations": r["iterations"], "seconds": time.time() - t0, "cpu_seconds": cpu() - c0}
            save()
            log(f"[100k] lam_w {lw:.0e} lam_b 1e-05: dev {fits[key]['dev']:.4f}; complete {r['complete']}; {r['iterations']} it; {fits[key]['seconds']:.0f}s; RSS {rss():.2f} GB")
        else:
            Wc = np.load(f"{OUT}/lam-{key}-Wc.npy")
        if fits[key]["complete"] and (best is None or fits[key]["dev"] < fits[best]["dev"]):
            best, worse = key, 0
        else:
            worse += 1
        if worse >= 1:
            break
    lw = float(best.split(",")[0])
    key = f"{lw:.0e},1e-06"
    if TRY_LB and key not in fits:
        t0 = time.time()
        W, Wc, r = fit(XU["ro"], lw, 1e-6, np.load(f"{OUT}/lam-{best}-Wc.npy"))
        np.save(f"{OUT}/lam-{key}-Wc.npy", Wc)
        fits[key] = {"dev": pread.dev_bits(qlm, XU["fit"], yf, W), "complete": r["complete"], "iterations": r["iterations"], "seconds": time.time() - t0}
        log(f"[100k] lam_w {lw:.0e} lam_b 1e-06: dev {fits[key]['dev']:.4f}; complete {r['complete']}; {r['iterations']} it; {fits[key]['seconds']:.0f}s")
    ch = min((k for k, v in fits.items() if v["complete"] and float(k.split(",")[0]) == lw), key=lambda k: fits[k]["dev"])
    res["lam"] = [float(x) for x in ch.split(",")]
    res["lam_at_grid_edge"] = lw in (LAMW_PATH[0], LAMW_PATH[-1])
    res["lam_note"] = ("EXPLORATORY shortened path (08:35Z): per-fit cost at 100k (~40+ min) makes the 5-point path too long for the day; "
                       f"lam_w over {LAMW_PATH} (stop at the first worse fit), lam_b fixed at 1e-5 (the 10k choice over 1e-6); not the 7.4 search")
    save()
    log(f"[100k] readout penalties chosen on dev: lam_w {res['lam'][0]:.0e}, lam_b {res['lam'][1]:.0e}" + (" (AT THE GRID EDGE)" if res["lam_at_grid_edge"] else ""))
if "lam" not in res:
    raise SystemExit("no readout penalties yet")
LW, LB = res["lam"]
LAMKEY = f"{LW:.0e},{LB:.0e}"
REFS = {"hist U refit3": "runs/attnscale/100k/U-refit3.tok.npy", "hist BC": "runs/attnscale/100k/BC-100k.tok.npy", "hist B": "runs/attnscale/100k/B-100k.tok.npy"}


def arm_record(name, p, W, Wc, r, t0, c0, extra=None):
    tok = score(p, W)
    np.save(f"{OUT}/{name}-W.npy", W)
    np.save(f"{OUT}/{name}-Wc.npy", Wc)
    np.save(f"{OUT}/{name}-p.npy", p)
    np.save(f"{OUT}/{name}.tok.npy", tok)
    refs = dict(REFS)
    if name != "U" and os.path.exists(f"{OUT}/U.tok.npy"):
        refs["U pen"] = f"{OUT}/U.tok.npy"
    for k in ("BCh", "Bh"):
        if name.startswith(k[:-1]) and name != k and os.path.exists(f"{OUT}/{k}.tok.npy"):
            refs[f"{k} (hist attention, pen readout)"] = f"{OUT}/{k}.tok.npy"
    out = {"select": float(tok.mean()), "dev": pread.dev_bits(qlm, states(DATA["fit"], p), yf, W), "readout_complete": r["complete"], "readout_iterations": r["iterations"],
           "seconds": time.time() - t0, "cpu_seconds": cpu() - c0, "peak_rss_gb": rss(), "contrasts": contrasts(tok, refs), **(extra or {})}
    res[name] = out
    save()
    log(f"[100k] {name}: select {out['select']:.4f}; dev {out['dev']:.4f}; " + "; ".join(f"vs {k}: {xdiag.line(v)}" for k, v in out["contrasts"].items()) + f"; {out['seconds']:.0f}s")
    return tok


# ---- U
if "U" in stages and "U" not in res:
    t0, c0 = time.time(), cpu()
    Xr = states(DATA["ro"], p0)
    Wc0 = np.load(f"{OUT}/lam-{LAMKEY}-Wc.npy") if os.path.exists(f"{OUT}/lam-{LAMKEY}-Wc.npy") else None
    W, Wc, r = fit(Xr, LW, LB, Wc0)  # from the search's solution: the optimum is unique, so this only saves time
    arm_record("U", p0, W, Wc, r, t0, c0)

# ---- historical attention under the penalised readout
for name, kind in (("BCh", "BC"), ("Bh", "B")):
    if name in stages and name not in res:
        t0, c0 = time.time(), cpu()
        p = np.load(f"{HIST[kind]}-round3-params.npy")
        Xr = states(DATA["ro"], p)
        W, Wc, r = fit(Xr, LW, LB, np.load(f"{OUT}/U-Wc.npy") if os.path.exists(f"{OUT}/U-Wc.npy") else None)
        arm_record(name, p, W, Wc, r, t0, c0, {"attention": f"{HIST[kind]}-round3-params.npy (ATTENTION-SCALE-001, early-stopped rule)"})


# ---- attention re-learned against the penalised readout
def step(p, W, kind):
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
        if left() < 300:
            raise Stop

    t0 = time.time()
    try:
        o = minimize(fg, p[free], jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 300, "gtol": 1e-7})
    except Stop:
        save()
        raise SystemExit("deadline inside an attention step")
    q = p.copy()
    q[free] = o.x
    return q, {"converged": "CONVERGENCE" in str(o.message), "iterations": int(o.nit), "stop": str(o.message), "seconds": time.time() - t0}


for kind in ("BC", "B"):
    if kind not in stages or kind in res:
        continue
    h = f"{kind}h"
    if h not in res:
        log(f"[100k] {kind}: needs {h} first")
        continue
    t0, c0 = time.time(), cpu()
    st = res.setdefault(f"{kind}_rounds", [])
    p = np.load(f"{OUT}/{kind}-r{len(st)}-p.npy") if st else np.load(f"{OUT}/{h}-p.npy")
    W = np.load(f"{OUT}/{kind}-r{len(st)}-W.npy") if st else np.load(f"{OUT}/{h}-W.npy")
    Wc = np.load(f"{OUT}/{kind}-r{len(st)}-Wc.npy") if st else np.load(f"{OUT}/{h}-Wc.npy")
    for rd in range(len(st) + 1, qa.rounds + 1):
        p, ra = step(p, W, kind)
        W, Wc, rb = fit(states(DATA["ro"], p), LW, LB, Wc)
        for nm, arr in (("p", p), ("W", W), ("Wc", Wc)):
            np.save(f"{OUT}/{kind}-r{rd}-{nm}.npy", arr)
        st.append({"dev": pread.dev_bits(qlm, states(DATA["fit"], p), yf, W), "attention": ra, "readout_complete": rb["complete"], "readout_iterations": rb["iterations"],
                   "readout_seconds": rb["seconds"]})
        save()
        log(f"[100k] {kind} round {rd}: dev {st[-1]['dev']:.4f} (round 0 {res[h]['dev']:.4f}); attention {ra['iterations']} it, converged {ra['converged']}; "
            f"readout {rb['iterations']} it, complete {rb['complete']}; {left() / 60:.0f} min left")
    devs = [res[h]["dev"]] + [x["dev"] for x in st]
    ok = [0] + [i + 1 for i in range(len(st)) if all(x["attention"]["converged"] and x["readout_complete"] for x in st[:i + 1])]
    ch = min(ok, key=lambda i: devs[i])
    if ch == 0:
        res[kind] = {"chosen_round": 0, "note": f"round 0 ({h}) has the best dev", "devs": devs}
        save()
        log(f"[100k] {kind}: round 0 chosen on dev; per round {[round(x, 4) for x in devs]}")
        continue
    arm_record(kind, np.load(f"{OUT}/{kind}-r{ch}-p.npy"), np.load(f"{OUT}/{kind}-r{ch}-W.npy"), np.load(f"{OUT}/{kind}-r{ch}-Wc.npy"),
               {"complete": st[ch - 1]["readout_complete"], "iterations": st[ch - 1]["readout_iterations"]}, t0, c0, {"chosen_round": ch, "devs": devs})
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
log("[100k] done")
