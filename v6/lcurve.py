"""QLM-LEARNING-CURVE-001 (docs/qlm-learning-curve-001-protocol.md): one cell of the learning curve.

A cell fixes the representation data N_rep, width d, the attention-step data N_att and the
readout-step data N_ro. Its arms are:
- U: uniform attention, readout from W = 0;
- BC: query-dependent bands plus content, learned from exactly uniform, alternating with readout
  steps, up to 3 rounds;
- BC-frozen: a given learned relevance, frozen, with the readout from W = 0 (the supplementary
  cell).

Every arm is fitted from scratch on its own representations; no parameters are transplanted.

Mechanism and rules as in ATTENTION-SCALE-001, except two declared in the protocol:
- the readout starts from W = 0, with at most 1,000 iterations;
- the attention-step loss and gradient use the native vocabulary path
  (qlm.linear_nll_grad_input). The numpy reference is checked against it at each cell's first
  evaluation.

    <qlm venv python> -E -P -u v6/lcurve.py --tag T --d 64 --rep N --att N --ro N --deadline ISO \
        [--arms U,BC] [--frozen PARAMS.npy] [--rounds 3]
Prototype status: mechanism prototype; attention step: bilinear band softmax attention, weighted read, local credit
via a frozen readout -> qlm-block::fit::attention; readout objective qlm-block::readout::linear; parity: reference for
v6/native.py, tools/engine_parity.py, v6/check_native_path.py.
"""
import argparse, calendar, hashlib, json, math, os, resource, subprocess, sys, time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt, pread, qexp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--d", type=int, required=True)
ap.add_argument("--rep", type=int, required=True)
ap.add_argument("--att", type=int, required=True)
ap.add_argument("--ro", type=int, required=True)
ap.add_argument("--deadline", required=True)
ap.add_argument("--arms", default="U,BC")
ap.add_argument("--frozen", default=None)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--ro-maxiter", type=int, default=1000)
ap.add_argument("--readout", choices=["es", "pen"], default="es")  # es: the original early-stopped rule; pen: section 7.4
ap.add_argument("--lam", default="auto")  # pen: "auto" (the registered search on U's states) or "LW,LB" (the fixed-lambda control)
args = ap.parse_args()
DEADLINE = calendar.timegm(time.strptime(args.deadline, "%Y-%m-%dT%H:%M:%SZ"))
left = lambda: DEADLINE - time.time()
ARMS = args.arms.split(",")
ATT_MAXITER = 200

e = qexp.Exp("100k", f"lcurve-{args.tag}")
qlm = qexp.qlm
OUT = f"runs/lcurve/{args.tag}"
os.makedirs(OUT, exist_ok=True)
os.makedirs("docs/tables/lcurve", exist_ok=True)
STATE, RES = f"{OUT}/state.json", f"docs/tables/lcurve/{args.tag}.json"


def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS


def _atomic(obj, path):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def asave(arr, path):
    tmp = f"{path}.tmp-{os.getpid()}.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


# --- representations from N_rep sentences, built as v6/fblock.py does ---
EMBF = f"data/ts/embed-{args.rep}-svd-{args.d}.npz"
V = len(e.vocab)
E = np.load(EMBF)["matrix"].astype(np.float64)[:V]
E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
first = np.array([s[0] for s in e.train[:args.rep] if s])
st = E[first].mean(0)
EMB = np.vstack([E, np.zeros((1, args.d)), st / np.linalg.norm(st)])  # words, END, START
DQ = 16
Eq = EMB[:, :DQ] / np.maximum(np.linalg.norm(EMB[:, :DQ], axis=1, keepdims=True), 1e-12)
EQ = np.hstack([Eq, np.ones((len(Eq), 1))])
Q1, D = EQ.shape[1], EMB.shape[1]
START = EMB.shape[0] - 1
NP = Q1 * Q1 + 4 + 4 * Q1
BANDS = (1, 3, 7)
band = lambda dist: 0 if dist <= BANDS[0] else 1 if dist <= BANDS[1] else 2 if dist <= BANDS[2] else 3
EXISTING = {(1000, 32): "ckpt/fblock-F1-1k", (10000, 32): "ckpt/fblock-F1-10k", (100000, 64): "ckpt/fblock-F1-100k"}
rep_check = None
if (args.rep, args.d) in EXISTING:  # the rebuild must equal the qualified checkpoint's representations
    _, A0, _ = ckpt.load(EXISTING[(args.rep, args.d)])
    rep_check = {"checkpoint": EXISTING[(args.rep, args.d)], "ein_max_abs_diff": float(np.abs(A0["ein"] - EMB).max()),
                 "eq1_max_abs_diff": float(np.abs(A0["eq1"] - EQ).max())}
    assert rep_check["ein_max_abs_diff"] < 1e-12 and rep_check["eq1_max_abs_diff"] < 1e-12, rep_check
    del A0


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
    d = {k: np.array(v, dtype=np.int64) for k, v in dict(pos=pos, q=qt, k=kt, b=bd, cur=cur, y=y).items()}
    d["n"] = n
    st_ = np.flatnonzero(np.r_[True, d["pos"][1:] != d["pos"][:-1]])
    d["starts"], d["segpos"] = st_, d["pos"][st_]
    return d


t0 = time.time()
DATA = {"att": pairs(e.train[:args.att]), "fit": pairs(e.fit), "sel": pairs(e.sel)}
DATA["ro"] = DATA["att"] if args.ro == args.att else pairs(e.train[:args.ro])
e.log(f"=== LEARNING-CURVE-001 cell {args.tag} at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}: d {D}, N_rep {args.rep}, N_att {args.att}, "
      f"N_ro {args.ro}; arms {ARMS}; {left() / 3600:.2f} h to the deadline; representations {EMBF}"
      + (f"; equal to {rep_check['checkpoint']} (ein {rep_check['ein_max_abs_diff']:.1e})" if rep_check else ""))
e.log("pairs: " + ", ".join(f"{k} {len(v['pos'])} over {v['n']} positions" for k, v in DATA.items()) + f"; {time.time() - t0:.0f}s; peak RSS {rss():.2f} GB")


def split(p):
    return p[:Q1 * Q1].reshape(Q1, Q1), p[Q1 * Q1:Q1 * Q1 + 4], p[Q1 * Q1 + 4:].reshape(4, Q1)


def attend(d_, M, bb, qb):
    if len(d_["pos"]) == 0:
        return np.zeros(0), np.zeros((d_["n"], D))
    Q = EQ[d_["q"]]
    s = ((Q @ M) * EQ[d_["k"]]).sum(1) + bb[d_["b"]] + (Q * qb[d_["b"]]).sum(1)
    mx = np.zeros(d_["n"])
    mx[d_["segpos"]] = np.maximum.reduceat(s, d_["starts"])
    ex = np.exp(s - mx[d_["pos"]])
    z = np.bincount(d_["pos"], ex, minlength=d_["n"])
    al = ex / z[d_["pos"]]
    V_ = EMB[d_["k"]]
    r = np.stack([np.bincount(d_["pos"], al * V_[:, c], minlength=d_["n"]) for c in range(D)], 1)
    return al, r


def states(d_, p):
    return np.ascontiguousarray(np.hstack([EMB[d_["cur"]], attend(d_, *split(p))[1]]))


def attn_grad(d_, al, g):
    """The attention-parameter gradient from the readout's credit g (n x D, summed, not averaged)."""
    a = np.einsum("pd,pd->p", g[d_["pos"]], EMB[d_["k"]])
    abar = np.bincount(d_["pos"], al * a, minlength=d_["n"])
    ds = al * (a - abar[d_["pos"]])
    Qd = EQ[d_["q"]] * ds[:, None]
    dM = Qd.T @ EQ[d_["k"]]
    dbb = np.bincount(d_["b"], ds, minlength=4)
    dqb = np.stack([np.bincount(d_["b"], Qd[:, c], minlength=4) for c in range(Q1)], 1)
    return np.concatenate([dM.ravel(), dbb, dqb.ravel()])


ACC = {"evals": 0, "positions": 0, "attention_s": 0.0, "vocab_s": 0.0, "gradient_s": 0.0}


def loss_grad(params, d_, W, want_grad=True):
    """Native vocabulary path (validated: docs/tables/attngrad-bench-100k.json)."""
    ta = time.time()
    al, r = attend(d_, *split(params))
    X = np.ascontiguousarray(np.hstack([EMB[d_["cur"]], r]))
    y = d_["y"]
    t1 = time.time()
    ACC["attention_s"] += t1 - ta
    ACC["positions"] += d_["n"]
    if not want_grad:
        f = qlm.linear_nll(X, y, W)
        ACC["vocab_s"] += time.time() - t1
        return f
    f, g = qlm.linear_nll_grad_input(X, y, W, D, 2 * D)
    t2 = time.time()
    ACC["vocab_s"] += t2 - t1
    grad = attn_grad(d_, al, np.asarray(g) * d_["n"]) / d_["n"]
    ACC["gradient_s"] += time.time() - t2
    ACC["evals"] += 1
    return f, grad


def loss_grad_numpy(params, d_, W):
    """The reference (v6/attnscale.py), for the parity check."""
    al, r = attend(d_, *split(params))
    WC, WR, b0 = W[:D], W[D:2 * D], W[-1]
    nll, g = 0.0, np.zeros((d_["n"], D))
    for lo in range(0, d_["n"], 4000):
        hi = min(lo + 4000, d_["n"])
        zz = EMB[d_["cur"][lo:hi]] @ WC + r[lo:hi] @ WR + b0
        zz -= zz.max(1, keepdims=True)
        lse = np.log(np.exp(zz).sum(1))
        yy = d_["y"][lo:hi]
        nll -= float((zz[np.arange(hi - lo), yy] - lse).sum())
        p = np.exp(zz - lse[:, None])
        p[np.arange(hi - lo), yy] -= 1.0
        g[lo:hi] = p @ WR.T
    return nll / d_["n"], attn_grad(d_, al, g) / d_["n"]


def tok_bits(p, W, d_):
    X = states(d_, p)
    out = np.empty(d_["n"])
    for lo in range(0, d_["n"], 4000):
        hi = min(lo + 4000, d_["n"])
        zz = X[lo:hi] @ W[:-1] + W[-1]
        mx = zz.max(1, keepdims=True)
        lse = (mx[:, 0] + np.log(np.exp(zz - mx).sum(1)))
        out[lo:hi] = (lse - zz[np.arange(hi - lo), d_["y"][lo:hi]]) / math.log(2)
    return out


def flops_att_eval(n, npairs, want_grad):  # estimated arithmetic, stated in the protocol's spirit
    v1 = V + 1
    f = 2 * n * (2 * D + 1) * v1 + 5 * n * v1 + npairs * (2 * Q1 * Q1 + 4 * Q1 + 2 * D)
    if want_grad:
        f += 2 * n * D * v1 + 2 * n * v1 + npairs * (2 * Q1 * Q1 + 4 * Q1 + 4 * D)
    return f


def flops_ro_eval(n, grad):
    v1 = V + 1
    return 2 * n * (2 * D + 1) * v1 + 5 * n * v1 + (2 * n * (2 * D + 1) * v1 if grad else 0)


class Budget(Exception):
    pass


def outcome(stop):
    if "INCOMPLETE" in stop:
        return "incomplete"
    if "BUDGET" in stop:
        return "deadline stop"
    if stop.startswith("early"):
        return "early stopping"
    if "CONVERGENCE" in stop:
        return "convergence"
    if "LIMIT" in stop or "cap" in stop:
        return "iteration cap"
    return "numerical"


def step_attention(p0, W, mask, tag):
    t0, c0, acc0 = time.time(), cpu(), dict(ACC)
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
        f_, g_ = loss_grad(sub(x), DATA["att"], W)
        return f_, g_[free]

    stop = "iteration cap"
    try:
        r_ = minimize(fg, p0[free], jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": ATT_MAXITER, "maxcor": 20})
        stop = str(r_.message)
        b_ = dev(sub(r_.x))
        if b_ < best[0]:
            best[:] = [b_, sub(r_.x).copy(), it[0]]
    except Stop:
        stop = "early stopping (dev 0-999)"
    except Budget:
        stop = "BUDGET STOP (deadline)"
    acc = {k: ACC[k] - acc0[k] for k in ACC}
    wall = time.time() - t0
    n_dev = (acc["positions"] - acc["evals"] * DATA["att"]["n"]) // max(DATA["fit"]["n"], 1)
    rec = {"dev_bits": best[0], "best_iter": best[2], "stop": stop, "trajectory": hist, "seconds": wall, "cpu_seconds": cpu() - c0,
           "train_evals": acc["evals"], "dev_evals": int(n_dev), "positions_presented": acc["positions"],
           "flops_est": acc["evals"] * flops_att_eval(DATA["att"]["n"], len(DATA["att"]["pos"]), True) + n_dev * flops_att_eval(DATA["fit"]["n"], len(DATA["fit"]["pos"]), False),
           "profile": {k: acc[k] for k in ("attention_s", "vocab_s", "gradient_s")}}
    rec["profile"]["optimiser_and_python_overhead_s"] = wall - sum(rec["profile"].values())
    e.log(f"  {tag} attention step: dev {hist[0].split()[-1]} -> {best[0]:.4f} (best at {best[2]}); {stop}; {'; '.join(hist)}; {wall:.0f}s wall, "
          f"{rec['cpu_seconds']:.0f}s CPU; {acc['evals']} train evals; peak RSS {rss():.2f} GB")
    return best[1], rec


LAM = None  # (lam_w, lam_b) for the penalised readout, set before the arms run


def fit_readout(p, W0, tag):
    t0, c0 = time.time(), cpu()
    Xtr, Xf = states(DATA["ro"], p), states(DATA["fit"], p)
    if args.readout == "pen":
        # the exact sqrt(m) collapsed fit (same objective; completeness judged on the full objective), 2026-12-01
        W, _, rb = pread.fit_pre(qlm, Xtr, DATA["ro"]["y"], V + 1, LAM[0], LAM[1], center=False, scale=False, sqrtm=True,
                                 W0c=pread.to_collapsed(W0, DATA["ro"]["y"], V + 1), deadline=DEADLINE)
        if W is None:
            W, rb = W0, dict(rb, iterations=0)
            return W0, dict(rb, dev_fit_bits=None, seconds_total=time.time() - t0, positions_presented=rb["train_evals"] * DATA["ro"]["n"],
                            flops_est=rb["train_evals"] * flops_ro_eval(DATA["ro"]["n"], True))
        rb["dev_fit_bits"] = pread.dev_bits(qlm, Xf, DATA["fit"]["y"], W)
        rb["stop"] = rb["stop"] if rb["complete"] else f"INCOMPLETE: {rb['stop']}"
        rb["dev_evals"], rb["seconds_total"] = 1, time.time() - t0
        rb["cpu_seconds"] = cpu() - c0
        rb["positions_presented"] = rb["train_evals"] * DATA["ro"]["n"] + DATA["fit"]["n"]
        rb["flops_est"] = rb["train_evals"] * flops_ro_eval(DATA["ro"]["n"], True) + flops_ro_eval(DATA["fit"]["n"], False)
        e.log(f"  {tag} penalised readout (lam_w {LAM[0]:.0e}, lam_b {LAM[1]:.0e}): dev {rb['dev_fit_bits']:.4f}; {rb['iterations']} it; {rb['stop']}; {rb['seconds']:.0f}s")
        return W, rb
    W, rb = e.fit_linear(Xtr, DATA["ro"]["y"], Xf, DATA["fit"]["y"], W0, tag, deadline=DEADLINE, maxiter=args.ro_maxiter)
    rb["seconds_total"], rb["cpu_seconds"] = time.time() - t0, cpu() - c0
    rb["positions_presented"] = rb["train_evals"] * DATA["ro"]["n"] + rb["dev_evals"] * DATA["fit"]["n"]
    rb["flops_est"] = rb["train_evals"] * flops_ro_eval(DATA["ro"]["n"], True) + rb["dev_evals"] * flops_ro_eval(DATA["fit"]["n"], False)
    return W, rb


def engine_check(name, p, W, tok, uniform):
    """Checkpoint the arm's model and score select through the engine, from disk."""
    out = f"ckpt/lcurve/{args.tag}-{name}"
    if not os.path.exists(out):
        M, bb, qb = split(p)
        att = {"selection": "all", "weighting": "uniform"} if uniform else {"selection": "all", "weighting": "softmax", "temp": "1.0"}
        config = {"arm": "F1", "d": D, "dq": DQ, "top": 4, "bands": list(BANDS), "embed": {"path": ckpt.recorded(EMBF), "sha256": hashlib.sha256(open(EMBF, "rb").read()).hexdigest()},
                  "kmem": 0, "soft": 4, "readout": "ml", "ml_sents": args.ro, "fit_att": args.att, "use_att": True, "use_ffn": False, "attention": att}
        arrays = {"ein": EMB, "eq1": EQ, "m": M, "bb": bb, "w": W}
        if not uniform:
            arrays["qb"] = qb
        man0 = json.load(open("ckpt/fblock-F1-100k/manifest.json"))
        data = dict(man0["data"], train_sentences=args.rep)
        prov = {"producer": "v6/lcurve.py", "note": f"LEARNING-CURVE-001 cell {args.tag} arm {name}: N_rep {args.rep}, N_att {args.att}, N_ro {args.ro}",
                "research_revision": ckpt.research_revision(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))}
        os.makedirs("ckpt/lcurve", exist_ok=True)
        vocab = open("ckpt/fblock-F1-100k/vocab.txt").read().split("\n")[:-1]
        assert vocab == list(e.vocab), "vocabulary mismatch"
        ckpt.save(out, arrays, vocab, config, data, prov)
    mc = qlm.BlockModel(out)
    got = np.concatenate([mc.run(s)["logp"] for s in e.sel]) / -math.log(2)
    gap = float(np.abs(got - tok).max())
    assert gap < 1e-8, f"engine and numpy disagree for {name}: {gap}"
    return {"checkpoint": out, "engine_max_token_gap": gap}


st = json.load(open(STATE)) if os.path.exists(STATE) else {"arms": {}}
res = json.load(open(RES)) if os.path.exists(RES) else {"arms": {}}
res.update(cell={"tag": args.tag, "d": D, "N_rep": args.rep, "N_att": args.att, "N_ro": args.ro, "representations": EMBF, "representation_check": rep_check,
                 "att_positions": DATA["att"]["n"], "ro_positions": DATA["ro"]["n"], "att_pairs": len(DATA["att"]["pos"]),
                 "unique_sentences": max(args.rep, args.att, args.ro), "unique_tokens": sum(len(s) for s in e.train[:max(args.rep, args.att, args.ro)])},
           rules={"readout": args.readout, "lam": args.lam, "readout_start": "W = 0", "readout_maxiter": args.ro_maxiter, "attention_maxiter": ATT_MAXITER, "rounds": args.rounds},
           execution={"engine_revision": subprocess.run(["git", "-C", os.path.expanduser(os.environ.get("QLM_ENGINE", "~/chris-source/qlm")), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                      "engine_module": qlm.__file__, "engine_module_sha256": hashlib.sha256(open(qlm.__file__, "rb").read()).hexdigest(),
                      "research_revision": ckpt.research_revision(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")),
                      "backends": {"attention-step vocabulary forward and credit": "native Rust (qlm.linear_nll_grad_input / linear_nll)",
                                   "attention scores and parameter gradient": "numpy", "readout fitting": "native Rust (qlm.linear_nll_grad / linear_nll)",
                                   "select scoring": "numpy, cross-checked through the engine from a checkpoint", "optimiser": "scipy L-BFGS-B"}})


def save():
    _atomic(st, STATE)
    _atomic(res, RES)


save()
MASK_BC = np.r_[np.ones(Q1 * Q1), np.zeros(4), np.ones(4 * Q1)]
V1_ = V + 1
UNSEEN = np.bincount([w for s in e.train[:args.ro] for w in s], minlength=V1_) == 0
COMMON = np.bincount([w for s in e.train[:1000] for w in s], minlength=V1_) > 0


def diag(p, W):
    return pread.diagnostics(states(DATA["sel"], p), DATA["sel"]["y"], W, UNSEEN, COMMON)[1]


if "unigram" not in res:
    a_, dev_, utok = pread.unigram(np.bincount([w for s in e.train[:args.ro] for w in s], minlength=V1_), DATA["fit"]["y"], DATA["sel"]["y"])
    res["unigram"] = {"lidstone_a": a_, "dev": dev_, **pread.target_diag(utok, DATA["sel"]["y"], UNSEEN, COMMON)}
    save()
if args.readout == "pen":
    if args.lam != "auto":
        LAM = tuple(float(x) for x in args.lam.split(","))
    elif "lambda_search" in res:
        LAM = (res["lambda_search"]["chosen"]["lam_w"], res["lambda_search"]["chosen"]["lam_b"])
    else:
        p0_ = np.zeros(NP)
        try:
            LAM, _, out_ = pread.search(qlm, states(DATA["ro"], p0_), DATA["ro"]["y"], states(DATA["fit"], p0_), DATA["fit"]["y"],
                                        np.zeros((2 * D + 1, V + 1)), e.log, deadline=DEADLINE, store=f"{OUT}/search")
        except RuntimeError as ex:
            res["lambda_search"] = {"complete": False, "error": str(ex)}
            save()
            raise SystemExit(f"lambda search incomplete: {ex}")
        res["lambda_search"] = out_
        save()
    res["rules"]["lam_used"] = list(LAM)

for arm in ARMS:
    if res["arms"].get(arm, {}).get("complete") is True:
        continue
    a = st["arms"].setdefault(arm, {"rounds": [], "interrupted": [], "params": None, "W": None})
    if arm in ("U", "BC-frozen"):
        p = np.zeros(NP) if arm == "U" else np.load(args.frozen)
        W, rb = fit_readout(p, np.zeros((2 * D + 1, V + 1)), f"{arm} readout")
        if "BUDGET" in rb["stop"]:
            res["arms"][arm] = {"complete": False, "note": "readout stopped by the deadline", "readout": rb}
            save()
            break
        asave(W, f"{OUT}/{arm}-W.npy")
        tok = tok_bits(p, W, DATA["sel"])
        asave(tok, f"{OUT}/{arm}.tok.npy")
        res["arms"][arm] = {"complete": True, "admissible": outcome(rb["stop"]) in ("early stopping", "convergence"), "readout": rb,
                            "select": e.breakdown(tok), "diagnostics": diag(p, W), "engine": engine_check(arm, p, W, tok, uniform=(arm == "U")), "peak_rss_gb": rss(),
                            **({"frozen_params": args.frozen} if arm == "BC-frozen" else {})}
        save()
        e.log(f"{arm}: select {tok.mean():.4f}; dev {rb['dev_fit_bits']:.4f}; {rb['stop']}; {rb['seconds_total']:.0f}s")
        continue
    assert arm == "BC", arm
    # BC starts from U's readout (itself fitted from W = 0), as in ATTENTION-SCALE-001: from W = 0 every
    # logit is equal and the readout's credit to attention is exactly zero
    assert res["arms"].get("U", {}).get("complete") is True, "BC needs this cell's U arm first"
    p = np.load(a["params"]) if a["params"] else np.zeros(NP)
    W = np.load(a["W"]) if a["W"] else np.load(f"{OUT}/U-W.npy")
    if not a["rounds"] and "parity" not in a:  # the numpy reference against the native path, once per cell
        tp = time.time()
        fn, gn = loss_grad(p + 1e-3 * np.random.default_rng(0).standard_normal(NP) * MASK_BC, DATA["att"], W)
        fr, gr = loss_grad_numpy(p + 1e-3 * np.random.default_rng(0).standard_normal(NP) * MASK_BC, DATA["att"], W)
        a["parity"] = {"nll_rel_diff": abs(fn - fr) / abs(fr), "grad_max_rel_diff": float(np.abs(gn - gr).max() / np.abs(gr).max()), "seconds": time.time() - tp}
        assert a["parity"]["nll_rel_diff"] < 1e-10 and a["parity"]["grad_max_rel_diff"] < 1e-8, a["parity"]
        e.log(f"BC: native vs numpy at the start: {a['parity']}")
        save()
    for rd in range(len(a["rounds"]) + 1, args.rounds + 1):
        if left() < 300:
            e.log(f"BC: {left() / 60:.0f} min left; not starting round {rd} (incomplete)")
            break
        p_new, ra = step_attention(p, W, MASK_BC, f"BC round {rd}")
        if "BUDGET" in ra["stop"]:
            a["interrupted"].append({"round": rd, "attention": ra, "outcome": "deadline stop (attention step)"})
            save()
            break
        W_new, rb = fit_readout(p_new, W, f"BC round {rd} readout")
        if "BUDGET" in rb["stop"]:
            a["interrupted"].append({"round": rd, "attention": ra, "readout": rb, "outcome": "deadline stop (readout step)"})
            save()
            break
        p, W = p_new, W_new
        asave(p, f"{OUT}/BC-round{rd}-params.npy")
        asave(W, f"{OUT}/BC-round{rd}-W.npy")
        a["rounds"].append({"attention": ra, "readout": rb, "dev_bits": rb["dev_fit_bits"], "outcomes": [outcome(ra["stop"]), outcome(rb["stop"])]})
        a["params"], a["W"] = f"{OUT}/BC-round{rd}-params.npy", f"{OUT}/BC-round{rd}-W.npy"
        save()
        e.log(f"BC round {rd}: dev {rb['dev_fit_bits']:.4f}; outcomes {a['rounds'][-1]['outcomes']}; {left() / 60:.0f} min left")
    done = a["rounds"]
    if len(done) < args.rounds and (a["interrupted"] or left() < 300):
        res["arms"]["BC"] = {"complete": False, "rounds_completed": len(done), "rounds": done, "interrupted": a["interrupted"]}
        save()
        break
    ch = 1 + int(np.argmin([r_["dev_bits"] for r_ in done]))
    admissible = all(o in ("early stopping", "convergence") for r_ in done[:ch] for o in r_["outcomes"])
    pc, Wc = np.load(f"{OUT}/BC-round{ch}-params.npy"), np.load(f"{OUT}/BC-round{ch}-W.npy")
    tok = tok_bits(pc, Wc, DATA["sel"])
    asave(tok, f"{OUT}/BC.tok.npy")
    # representation pressure (a diagnostic): the readout's credit to the input embedding and the read
    _, gx = qlm.linear_nll_grad_input(states(DATA["ro"], pc), DATA["ro"]["y"], Wc, 0, 2 * D)
    gx = np.asarray(gx) * DATA["ro"]["n"]
    pressure = {"embedding_mean_norm": float(np.linalg.norm(gx[:, :D], axis=1).mean()), "read_mean_norm": float(np.linalg.norm(gx[:, D:], axis=1).mean())}
    del gx
    res["arms"]["BC"] = {"complete": True, "admissible": admissible, "chosen_round": ch, "rounds": done, "parity": a.get("parity"),
                         "select": e.breakdown(tok), "diagnostics": diag(pc, Wc), "engine": engine_check("BC", pc, Wc, tok, uniform=False),
                         "representation_pressure": pressure, "peak_rss_gb": rss()}
    save()
    e.log(f"BC: select {tok.mean():.4f} (round {ch}; admissible {admissible}); pressure {pressure}")

res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
e.log(f"written {RES}")
