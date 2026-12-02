"""QLM-ATTENTION-SCALE-001 (docs/qlm-attention-scale-001-protocol.md): learned attention at 100k under
a hard wall-clock deadline, with resume, profiling and per-arm scoring.

    <qlm venv python> -E -P -u v6/attnscale.py
Prototype status: mechanism prototype; learned attention at 100k: numpy attend/loss_grad (local attention credit) ->
qlm-block::fit::attention (reference: v6/lcurve.py); native vocabulary path qlm-block::readout::linear; parity: its loss_grad is
the reference of v6/attngrad_bench.py and v6/native_round_check.py.
"""
import calendar, json, math, os, resource, sys, time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt, qexp  # noqa: E402

DEADLINE = calendar.timegm(time.strptime("2026-11-30T05:22:00Z", "%Y-%m-%dT%H:%M:%SZ"))
SMOKE = os.environ.get("QLM_SMOKE") == "1"  # a fast end-to-end check of the script, written to scratch
SIZE, CK, FIT_SENTS = "100k", "ckpt/fblock-F1-100k", (300 if SMOKE else 15000)
MAXITER = 3 if SMOKE else 200
if SMOKE:
    DEADLINE = time.time() + float(os.environ.get("QLM_SMOKE_SECONDS", "1200"))
e = qexp.Exp(SIZE, "attnscale-100k-smoke" if SMOKE else "attnscale-100k")
qlm = qexp.qlm
OUT = os.environ.get("QLM_SMOKE_DIR", "runs/attnscale/100k-smoke") if SMOKE else "runs/attnscale/100k"
os.makedirs(OUT, exist_ok=True)
STATE = f"{OUT}/state.json"
RES = f"{OUT}/result.json" if SMOKE else "docs/tables/attnscale-100k.json"
man, A, _ = ckpt.load(CK)
EQ, EMB = A["eq1"], A["ein"]
Q1, D = EQ.shape[1], EMB.shape[1]
BANDS = man["config"]["bands"]
START = EMB.shape[0] - 1
NP = Q1 * Q1 + 4 + 4 * Q1
band = lambda dist: 0 if dist <= BANDS[0] else 1 if dist <= BANDS[1] else 2 if dist <= BANDS[2] else 3
left = lambda: DEADLINE - time.time()
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
PROF = {"attention_s": 0.0, "vocab_s": 0.0, "gradient_s": 0.0, "evals": 0}
e.log(f"=== ATTENTION-SCALE-001 at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; deadline in {left() / 3600:.2f} h; d {D}, q1 {Q1}; fitting sentences {FIT_SENTS}")


def pairs(seqs):
    pos, qt, kt, bd, cur, y = [], [], [], [], [], []
    n = 0
    for s in seqs:
        for t in range(len(s)):
            c = s[t - 1] if t > 0 else START
            cur.append(c)
            y.append(s[t])
            for j in range(t - 1):
                pos.append(n), qt.append(c), kt.append(s[j]), bd.append(band(t - 1 - j))
            n += 1
    d = {k: np.array(v) for k, v in dict(pos=pos, q=qt, k=kt, b=bd, cur=cur, y=y).items()}
    d["n"] = n
    st = np.flatnonzero(np.r_[True, d["pos"][1:] != d["pos"][:-1]])
    d["starts"], d["segpos"] = st, d["pos"][st]
    return d


t0 = time.time()
DATA = {"train": pairs(e.train[:FIT_SENTS]), "fit": pairs(e.fit), "sel": pairs(e.sel)}
e.log("pairs: " + ", ".join(f"{k} {len(v['pos'])} over {v['n']} positions" for k, v in DATA.items()) + f"; {time.time() - t0:.0f}s; peak RSS {rss() / 1e9:.2f} GB")


def split(p):
    return p[:Q1 * Q1].reshape(Q1, Q1), p[Q1 * Q1:Q1 * Q1 + 4], p[Q1 * Q1 + 4:].reshape(4, Q1)


def attend(d_, M, bb, qb):
    Q = EQ[d_["q"]]
    s = ((Q @ M) * EQ[d_["k"]]).sum(1) + bb[d_["b"]] + (Q * qb[d_["b"]]).sum(1)
    mx = np.zeros(d_["n"])
    mx[d_["segpos"]] = np.maximum.reduceat(s, d_["starts"])
    ex = np.exp(s - mx[d_["pos"]])
    z = np.bincount(d_["pos"], ex, minlength=d_["n"])
    al = ex / z[d_["pos"]]
    V = EMB[d_["k"]]
    r = np.stack([np.bincount(d_["pos"], al * V[:, c], minlength=d_["n"]) for c in range(D)], 1)
    return al, r


def loss_grad(params, d_, W, want_grad=True):
    ta = time.time()
    M, bb, qb = split(params)
    al, r = attend(d_, M, bb, qb)
    PROF["attention_s"] += time.time() - ta
    WC, WR, b0 = W[:D], W[D:2 * D], W[-1]
    nll, g = 0.0, np.zeros((d_["n"], D))
    tv = tg = 0.0
    for lo in range(0, d_["n"], 4000):
        hi = min(lo + 4000, d_["n"])
        t1 = time.time()
        zz = EMB[d_["cur"][lo:hi]] @ WC + r[lo:hi] @ WR + b0
        zz -= zz.max(1, keepdims=True)
        lse = np.log(np.exp(zz).sum(1))
        yy = d_["y"][lo:hi]
        nll -= float((zz[np.arange(hi - lo), yy] - lse).sum())
        tv += time.time() - t1
        if want_grad:
            t2 = time.time()
            p = np.exp(zz - lse[:, None])
            p[np.arange(hi - lo), yy] -= 1.0
            g[lo:hi] = p @ WR.T
            tg += time.time() - t2
    PROF["vocab_s"] += tv
    if not want_grad:
        return nll / d_["n"]
    t3 = time.time()
    a = np.einsum("pd,pd->p", g[d_["pos"]], EMB[d_["k"]])
    abar = np.bincount(d_["pos"], al * a, minlength=d_["n"])
    ds = al * (a - abar[d_["pos"]])
    Qd = EQ[d_["q"]] * ds[:, None]
    dM = Qd.T @ EQ[d_["k"]]
    dbb = np.bincount(d_["b"], ds, minlength=4)
    dqb = np.stack([np.bincount(d_["b"], Qd[:, c], minlength=4) for c in range(Q1)], 1)
    PROF["gradient_s"] += tg + time.time() - t3
    PROF["evals"] += 1
    return nll / d_["n"], np.concatenate([dM.ravel(), dbb, dqb.ravel()]) / d_["n"]


class Budget(Exception):
    pass


def step_attention(p0, W, mask, tag):
    t0, prof0 = time.time(), dict(PROF)
    dev = lambda p: loss_grad(p, DATA["fit"], W, want_grad=False) / math.log(2)
    best, it, hist = [dev(p0), p0.copy(), 0], [0], []
    hist.append(f"0: {best[0]:.4f}")
    free = np.flatnonzero(mask)

    def sub(x):
        q = p0.copy()
        q[free] = x
        return q

    class Stop(Exception):
        pass

    def cb(x):
        it[0] += 1
        if left() < 0:
            raise Budget
        if it[0] % 10 == 0:
            b_ = dev(sub(x))
            hist.append(f"{it[0]}: {b_:.4f}")
            if b_ < best[0] - 1e-5:
                best[:] = [b_, sub(x).copy(), it[0]]
            elif it[0] - best[2] >= 30:
                raise Stop

    def fg(x):
        f_, g_ = loss_grad(sub(x), DATA["train"], W)
        return f_, g_[free]

    stop = "iteration cap"
    try:
        r_ = minimize(fg, p0[free], jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": MAXITER, "maxcor": 20})
        stop = str(r_.message)
        b_ = dev(sub(r_.x))
        if b_ < best[0]:
            best[:] = [b_, sub(r_.x).copy(), it[0]]
    except Stop:
        stop = "early stopping (dev 0-999)"
    except Budget:
        stop = "BUDGET STOP (deadline)"
    prof = {k: PROF[k] - prof0[k] for k in PROF}
    prof["optimiser_and_python_overhead_s"] = (time.time() - t0) - prof["attention_s"] - prof["vocab_s"] - prof["gradient_s"]
    e.log(f"  {tag} attention step: dev {hist[0].split()[-1]} -> {best[0]:.4f} (best at {best[2]}); {stop}; {'; '.join(hist)}; {time.time() - t0:.0f}s; "
          f"profile: attention {prof['attention_s']:.0f}s, vocab {prof['vocab_s']:.0f}s, gradient {prof['gradient_s']:.0f}s over {prof['evals']} train evals; peak RSS {rss() / 1e9:.2f} GB")
    return best[1], {"dev_bits": best[0], "best_iter": best[2], "stop": stop, "trajectory": hist, "seconds": time.time() - t0, "profile": prof,
                     "train_positions_per_s": prof["evals"] * DATA["train"]["n"] / max(time.time() - t0, 1e-9)}


def states(d_, p):
    _, r = attend(d_, *split(p))
    return np.hstack([EMB[d_["cur"]], r])


def outcome(stop):
    if "BUDGET" in stop:
        return "deadline stop"
    if stop.startswith("early"):
        return "early stopping"
    if "CONVERGENCE" in stop:
        return "convergence"
    if "LIMIT" in stop or "cap" in stop:
        return "iteration cap"
    return "numerical"


def engine_model(p, W):
    Mx, bbx, qbx = split(p)
    return m0.with_attention({"selection": "all", "weighting": "softmax", "temp": 1.0}).with_relevance(
        np.ascontiguousarray(Mx), [float(x) for x in bbx], np.ascontiguousarray(qbx)).with_readout(np.ascontiguousarray(W))


def score(mm):
    return np.concatenate([mm.run(s)["logp"] for s in e.sel]) / -math.log(2)


m0 = qlm.BlockModel(CK)
st = json.load(open(STATE)) if os.path.exists(STATE) else {"arms": {}}
res = json.load(open(RES)) if os.path.exists(RES) else {"arms": {}, "fit_sentences": FIT_SENTS}
def _atomic(obj, path):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def save():
    _atomic(st, STATE)
    _atomic(res, RES)


def asave(arr, path):
    tmp = f"{path}.tmp-{os.getpid()}.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)

res["execution"] = {
    "engine_revision": __import__("subprocess").run(["git", "-C", os.path.expanduser(os.environ.get("QLM_ENGINE", "~/chris-source/qlm")), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "engine_module": qlm.__file__,
    "engine_module_sha256": __import__("hashlib").sha256(open(qlm.__file__, "rb").read()).hexdigest(),
    "engine_module_mtime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(qlm.__file__))),
    "backends": {"readout fitting": "native Rust (qlm.linear_nll_grad / linear_nll)", "select scoring": "native Rust engine (BlockModel.run), cross-checked against numpy",
                 "attention-learning loss and gradient": "numpy (validated reference; no native gradient path yet)", "pair construction": "Python, one-time setup",
                 "optimiser": "scipy L-BFGS-B"}}
save()

# --- U-100k: uniform attention, readout refit (warm start rescaled as ATTENTION-GAP-001 revision 1) ---
if not res["arms"].get("U", {}).get("complete"):
    t0 = time.time()
    pU = np.zeros(NP)
    W0 = m0.readout().copy()
    XK0 = np.asarray(m0.states(e.train[:FIT_SENTS])[0])
    Xtr, Xf = states(DATA["train"], pU), states(DATA["fit"], pU)
    scale = float(np.linalg.norm(XK0[:, D:], axis=1).mean() / np.linalg.norm(Xtr[:, D:], axis=1).mean())
    W0[D:2 * D] *= scale
    del XK0
    W, rec = e.fit_linear(Xtr, DATA["train"]["y"], Xf, DATA["fit"]["y"], W0, "U-100k readout", deadline=DEADLINE)
    if "BUDGET" in rec["stop"]:
        res["arms"]["U"] = {"complete": False, "note": "readout fit stopped by the deadline"}
        save()
        e.log("U-100k: stopped by the deadline; nothing further runs")
        sys.exit(0)
    asave(W, f"{OUT}/U-W.npy")
    mm = engine_model(pU, W)
    assert abs(mm.evaluate(e.fit)["bits"] - rec["dev_fit_bits"]) < 1e-6, "engine and numpy disagree for U"
    tok = score(mm)
    asave(tok, f"{OUT}/U.tok.npy")
    res["arms"]["U"] = {"complete": True, "readout": rec, "warm_start_scale": scale, "select": e.breakdown(tok), "seconds": time.time() - t0, "peak_rss_gb": rss() / 1e9}
    save()
    e.log(f"U-100k: select {tok.mean():.4f}; dev {rec['dev_fit_bits']:.4f}; {time.time() - t0:.0f}s")
WU = np.load(f"{OUT}/U-W.npy")

# --- the strongest mechanism from ATTENTION-LEARN-003 (rule fixed in the protocol) ---
r3 = json.load(open("docs/tables/attnlearn3-10k.json")) if os.path.exists("docs/tables/attnlearn3-10k.json") else {"arms": {}}
assert SMOKE or r3["arms"], "ATTENTION-LEARN-003 results are needed to choose the strongest arm"
cands = {k: (r3["arms"][k], n) for k, n in (("B", 68), ("BC", 357)) if k in r3.get("arms", {})}
r1 = json.load(open("docs/tables/attnlearn-10k.json"))
cp_dev = r1["arms"]["L-U"]["rounds"][r1["arms"]["L-U"]["chosen_round"] - 1]["dev_bits"]
devs = {k: v["rounds"][v["chosen_round"] - 1]["dev_bits"] for k, (v, _) in cands.items() if v.get("chosen_round")}
devs["CP"] = cp_dev
params_n = {"B": 68, "BC": 357, "CP": 293}
S1 = min(devs, key=lambda k: (round(devs[k], 6), params_n[k]))
if SMOKE:
    S1 = "B"  # exercise the query-dependent band path
res["strongest_003"] = {"dev_0_999": devs, "chosen": S1}
e.log(f"strongest from ATTENTION-LEARN-003 by dev 0-999: {S1} ({devs})")
MASKS = {"B": np.r_[np.zeros(Q1 * Q1 + 4), np.ones(4 * Q1)], "BC": np.r_[np.ones(Q1 * Q1), np.zeros(4), np.ones(4 * Q1)],
         "CP": np.r_[np.ones(Q1 * Q1 + 4), np.zeros(4 * Q1)]}
order = [S1] + (["B"] if S1 != "B" else [])
for arm in order:
    name = f"{arm}-100k"
    if res["arms"].get(name, {}).get("complete") is True:
        continue
    a = st["arms"].setdefault(name, {"rounds": [], "interrupted": [], "params": None, "W": None})
    a.setdefault("interrupted", [])
    p = np.load(a["params"]) if a["params"] else np.zeros(NP)
    W = np.load(a["W"]) if a["W"] else WU.copy()
    for rd in range(len(a["rounds"]) + 1, 4):
        if left() < (5 if SMOKE else 600):
            e.log(f"{name}: {left() / 60:.0f} min left; not starting round {rd} (the arm is incomplete)")
            break
        p, ra = step_attention(p, W, MASKS[arm], f"{name} round {rd}")
        if "BUDGET" in ra["stop"]:
            a["interrupted"].append({"round": rd, "attention": ra, "outcome": "deadline stop (attention step)"})
            save()
            break
        tr = time.time()
        Xtr, Xf = states(DATA["train"], p), states(DATA["fit"], p)
        W_new, rb = e.fit_linear(Xtr, DATA["train"]["y"], Xf, DATA["fit"]["y"], W, f"{name} round {rd} readout", deadline=DEADLINE)
        if "BUDGET" in rb["stop"]:
            a["interrupted"].append({"round": rd, "attention": ra, "readout": rb, "outcome": "deadline stop (readout step)"})
            save()
            break
        W = W_new
        rb["seconds_total"] = time.time() - tr
        asave(p, f"{OUT}/{name}-round{rd}-params.npy")
        asave(W, f"{OUT}/{name}-round{rd}-W.npy")
        a["rounds"].append({"attention": ra, "readout": rb, "dev_bits": rb["dev_fit_bits"], "outcomes": [outcome(ra["stop"]), outcome(rb["stop"])]})
        a["params"], a["W"] = f"{OUT}/{name}-round{rd}-params.npy", f"{OUT}/{name}-round{rd}-W.npy"
        save()
        e.log(f"{name} round {rd}: dev after readout {rb['dev_fit_bits']:.4f}; outcomes {a['rounds'][-1]['outcomes']}; readout {rb['seconds']:.0f}s; {left() / 60:.0f} min left")
    done = [r_ for r_ in a["rounds"] if "readout" in r_]
    if left() < 0:
        res["arms"][name] = {"complete": False, "note": "deadline reached before scoring", "rounds_completed": len(done)}
        save()
        break
    if not done:
        res["arms"][name] = {"complete": False, "note": "no completed round before the deadline", "rounds": a["rounds"]}
        save()
        continue
    # strict admissibility over completed rounds; the arm is complete only if all 3 rounds ran (or a round plateaued) with admissible steps
    ok = all(o in ("early stopping", "convergence") for r_ in done for o in r_["outcomes"])
    ch = min(range(len(done)), key=lambda i: (round(done[i]["dev_bits"], 6), i)) + 1
    mm = engine_model(np.load(f"{OUT}/{name}-round{ch}-params.npy"), np.load(f"{OUT}/{name}-round{ch}-W.npy"))
    tok = score(mm)
    np_sel = loss_grad(np.load(f"{OUT}/{name}-round{ch}-params.npy"), DATA["sel"], np.load(f"{OUT}/{name}-round{ch}-W.npy"), want_grad=False) / math.log(2)
    assert abs(tok.mean() - np_sel) < 1e-6, "engine and numpy disagree"
    asave(tok, f"{OUT}/{name}.tok.npy")
    res["arms"][name] = {"complete": bool(ok and len(done) == 3), "admissible": bool(ok), "rounds_completed": len(done), "interrupted": a["interrupted"],
                         "chosen_round": ch, "rounds": a["rounds"], "select": e.breakdown(tok), "peak_rss_gb": rss() / 1e9}
    save()
    e.log(f"{name}: select {tok.mean():.4f} (round {ch} of {len(done)} completed; admissible {ok}); {left() / 60:.0f} min left")

# --- contrasts among whatever is complete ---
tok = {k: np.load(f"{OUT}/{k}.tok.npy") for k in res["arms"] if os.path.exists(f"{OUT}/{k}.tok.npy")}
res["contrasts"] = {}
for a_, b_ in dict.fromkeys(((f"{S1}-100k", "U"), ("B-100k", "U"), (f"{S1}-100k", "B-100k"))):
    if a_ in tok and b_ in tok and a_ != b_:
        c = e.contrast(tok[a_], tok[b_])
        c["both_complete"] = bool(res["arms"][a_].get("complete", True) and res["arms"][b_].get("complete", True))
        res["contrasts"][f"{a_} - {b_}"] = c
        e.log(f"{a_} - {b_}: {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] counts {c['counts']} (both complete: {c['both_complete']})  "
              + " ".join(f"{g_}={v_:+.3f}" for g_, v_ in c["by_group"].items() if g_.startswith("pos")))
res["execution"] = {
    "engine_revision": __import__("subprocess").run(["git", "-C", os.path.expanduser(os.environ.get("QLM_ENGINE", "~/chris-source/qlm")), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "engine_module": qlm.__file__,
    "engine_module_sha256": __import__("hashlib").sha256(open(qlm.__file__, "rb").read()).hexdigest(),
    "engine_module_mtime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(qlm.__file__))),
    "backends": {"readout fitting": "native Rust (qlm.linear_nll_grad / linear_nll)", "select scoring": "native Rust engine (BlockModel.run), cross-checked against numpy",
                 "attention-learning loss and gradient": "numpy (validated reference; no native gradient path yet)", "pair construction": "Python, one-time setup",
                 "optimiser": "scipy L-BFGS-B"}}
res["references"] = {"Q-LM F1-100k original": 5.016, "TF-ATT-1": 4.472, "TF-ATT-4": 4.176, "TF-FULL-4": 3.954, "TF-ATT-4 24k steps": 4.021}
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
res["peak_rss_gb"] = rss() / 1e9
save()
e.log(f"written {RES}; {left() / 60:.0f} min before the deadline")
