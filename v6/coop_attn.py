"""EXPLORATORY (2026-12-03, COOP-ATTN-001 diagnostic at 10k; protocol docs/qlm-coop-attn-001-protocol.md): cooperative
attention learning against the contextual H1+K4 state. One block, one attention channel.

State (as v6/ctx10k.py, CTXCELL=10k): x = [e(cur); r; H1; K4], logits = x W[:-1] + W[-1], with
  r  = sum_j a_j e(k_j)                                   (the embedding read)
  K4 = ((sum_j a_j T[k_j]) P - mu_K4) * s_K4              (the attended static-role read; T = avg_after, the token's mean
                                                           HMM forward posterior over the readout's occurrences)
  H1 = (post(cur) P - mu_H1) * s_H1                       (attention-free)
and a = softmax over earlier words of the bilinear score (M, band biases bb, query-band terms qb; lcurve.py's attend).
Local attention credit through the FROZEN readout (the chain rule across one frozen stage, AGENTS.md):
  dL/da_j = g_r . e(k_j) + g_K4 . (s_K4 T[k_j] P)          (g_r, g_K4: the readout's credit to the r and K4 columns)
i.e. the read's value is the AUGMENTED vector v_j = [e(k_j); s_K4 T[k_j] P]; the softmax Jacobian and the parameter
gradient are lcurve.py's attn_grad with v_j in place of e(k_j). mu/s are frozen at the base attention's readout-split
constants (part of the parameterisation; the readout's bias and rows absorb any drift). "credit r-only" drops the K4
term (the ablation the protocol asks for: addressing optimised against only part of what is retrieved).
Stages:
  check  cheap numerical checks: the numpy state reproduces the base fit's per-token select bits; numpy r equals the
         native AttentionStep read; central finite differences of the full loss along random directions match the
         analytic both-pathway gradient (and do NOT match r-only credit unless K4's share is negligible); the size of
         the K4 share of the gradient.
  run    the bounded 10k arms (dev 0-999 for every choice; select read once at the end):
         A0  base attention + base readout (ctx10k H1@10+K4@10, converged)
         F   attention step against the frozen base readout (both pathways), early-stopped on dev as lcurve.py
         Fronly  the same with r-only credit (ablation; first run's name "Fr" collided with FR on a case-insensitive disk)
         R   readout-only refit at the base attention, from the base readout (added after the first run, which assumed it
             equal to A0; FR's refit moved dev by 0.012, so the assumption is tested, not taken)
         FR  F's attention + readout refit (one cooperative round)
         C   cooperative rounds (attention step, readout refit) up to ROUNDS, stopping when dev does not improve
         The readout-only refit control is A0 itself: its readout is the converged exact fit at the base attention
         (recorded; a refit from it returns it).
COOPCELL=100k (2026-12-03, approved by the user after the 10k diagnostic): the same arms on the 100k candidate, the
converged 30k-readout H1@3+K4@3 (runs/explore/ctx100k-ro30000-H1@3+K4@3-W.npy) and its BCh attention
(runs/day100k/BCh-p.npy, learned on the 15k attention split). As lcurve.py, the attention step trains on the attention
split DATA["att"] (train[:15000]) and the readout refit on the readout split DATA["ro"] (train[:30000]); role rows 3x
(LR 3e-6). The attention step's loss and gradient go through the engine (qlm.AttentionStep(..., values=VAL),
qlm-block::fit::attention::AttnStep::with_values, PR #22): `check` asserts native = numpy (read and gradient) first.
COOP_DEADLINE (epoch seconds) bounds each readout refit (an incomplete refit is recorded as such, never as converged).
Usage: [COOPCELL=100k] python3 v6/coop_attn.py check|run. Output: docs/tables/explore/coop-attn-{10k,100k}.json;
runs/explore/coop{10k,100k}-*.npy.
Prototype status: mechanism prototype; cooperative attention credit through the augmented (embedding + attended role)
value; numpy reference; at 100k the step runs on qlm-block::fit::attention's value table (parity asserted in check)."""
import json, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE = sys.argv[1] if len(sys.argv) > 1 else "check"
ROUNDS = int(os.environ.get("COOP_ROUNDS", "3"))
CELL = os.environ.get("COOPCELL", "10k")
CFG = {"10k": dict(args=["--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000"], hmm="data/ts/hmm-10000-50.npz",
                   p="runs/explore/t10-BC-p.npy", W="runs/explore/ctx10k-H1@10+K4@10-W.npy", tok="runs/explore/ctx10k-H1@10+K4@10.tok.npy",
                   nro=10000, natt=10000, mult=10.0),
       "100k": dict(args=["--d", "64", "--rep", "100000", "--att", "15000", "--ro", "30000"], hmm="data/ts/hmm-100000-50.npz",
                    p="runs/day100k/BCh-p.npy", W="runs/explore/ctx100k-ro30000-H1@3+K4@3-W.npy", tok="runs/explore/ctx100k-ro30000-H1@3+K4@3.tok.npy",
                    nro=30000, natt=15000, mult=3.0)}[CELL]
NATIVE = CELL != "10k"  # the 10k diagnostic ran on the numpy reference; 100k runs the step on the engine
TRAIN = "ro" if CELL == "10k" else "att"  # the attention step's training split (lcurve.py: DATA["att"])
DEADLINE = float(os.environ.get("COOP_DEADLINE", "4102444800"))
sys.argv = ["lcurve.py", "--tag", f"coop{CELL}-{STAGE}"] + CFG["args"] + ["--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v5"))
import hmm as hmmmod  # noqa: E402
import native, pread, qexp  # noqa: E402

MAN = native.install(G)
qlm, e, DATA, V, D, EMB, EQ, Q1 = (G[k] for k in ("qlm", "e", "DATA", "V", "D", "EMB", "EQ", "Q1"))
attend_np, split = G["attend"], G["split"]
V1 = V + 1
NP = Q1 * Q1 + 4 + 4 * Q1
MASK = np.r_[np.ones(Q1 * Q1), np.zeros(4), np.ones(4 * Q1)].astype(bool)  # lcurve.py's MASK_BC: band biases fixed
OUT = f"docs/tables/explore/coop-attn-{CELL}.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {"note": __doc__.split("\n")[0], "manifest": MAN, "check": {}, "arms": {}}
save = lambda: (json.dump(res, open(OUT + ".tmp", "w"), indent=1), os.replace(OUT + ".tmp", OUT))  # noqa: E731
T0 = time.time()

H = hmmmod.HMM.load(CFG["hmm"], qexp.core.wid)
K = H.E.shape[0]
L_ = np.log(np.maximum(H.A @ H.E, 1e-300))
L_ -= L_.mean(0, keepdims=True)
U_, S_, _ = np.linalg.svd(L_, full_matrices=False)
P = U_[:, :32] * S_[:32]
p0 = np.load(CFG["p"])
W0 = np.load(CFG["W"])
assert p0.shape == (NP,) and W0.shape == (2 * D + 64 + 1, V1), (p0.shape, W0.shape)
SRC = {"ro": e.train[:CFG["nro"]], "fit": e.fit, "sel": e.sel}
if CELL == "10k":
    assert DATA["ro"] is DATA["att"], "10k: attention and readout share the training split"
else:  # the attention split is the readout split's first 15k sentences (lcurve.py's DATA)
    SRC["att"] = e.train[:CFG["natt"]]
    assert np.array_equal(DATA["att"]["y"], DATA["ro"]["y"][:DATA["att"]["n"]])

post_ro = np.vstack([np.asarray(H.forward(s)[0]) for s in SRC["ro"]])
tok_ro = np.concatenate([np.asarray(s) for s in SRC["ro"]])
avg_after = np.zeros((V + 2, K))
ca = np.bincount(tok_ro, minlength=V + 2).astype(float)
np.add.at(avg_after, tok_ro, post_ro)
avg_after[ca > 0] /= ca[ca > 0, None]
TP = avg_after @ P  # (V + 2) x 32: each token's projected static role


def cur_role(seqs):
    out = []
    for s in seqs:
        post = np.asarray(H.forward(s)[0])
        out.extend([post[t - 1] if t > 0 else np.zeros(K) for t in range(len(s))])
    return np.asarray(out) @ P


H1RAW = {k: cur_role(SRC[k]) for k in SRC if k != "att"}
if "att" in SRC:
    H1RAW["att"] = H1RAW["ro"][:DATA["att"]["n"]]


def reads(k, p):
    d_ = DATA[k]
    al, r = attend_np(d_, *split(p))
    k4 = np.stack([np.bincount(d_["pos"], al * TP[d_["k"], c], minlength=d_["n"]) for c in range(32)], 1) if len(al) else np.zeros((d_["n"], 32))
    return al, r, k4


_, r_ro, k4_ro = reads("ro", p0)
XB_ro = np.hstack([EMB[DATA["ro"]["cur"]], r_ro])
base_rms = float(np.sqrt((XB_ro ** 2).mean(0)).mean())
NORM = {}
for b, raw in (("H1", H1RAW["ro"]), ("K4", k4_ro)):
    mu = raw.mean(0)
    NORM[b] = (mu, base_rms / max(float(np.sqrt(((raw - mu) ** 2).mean(0)).mean()), 1e-12))
VAL = np.hstack([EMB, NORM["K4"][1] * TP])  # the augmented value table [e; s_K4 T P], (V + 2) x (D + 32)
LR = np.concatenate([np.full(2 * D, 1e-6), np.full(32, 1e-6 * CFG["mult"]), np.full(32, 1e-6 * CFG["mult"])])  # role rows: 10x (10k), 3x (100k)
NAT = {}


def nat(k):
    """The engine's attention step on split k with the augmented value table (qlm-block AttnStep::with_values)."""
    if k not in NAT:
        tok = np.concatenate([np.asarray(s, dtype=np.int64) for s in SRC[k]])
        off = np.r_[0, np.cumsum([len(s) for s in SRC[k]])].astype(np.int64)
        assert np.array_equal(tok, DATA[k]["y"]) and np.array_equal(np.asarray(qlm.attn_queries(tok, off, G["START"])), DATA[k]["cur"]), k
        NAT[k] = qlm.AttentionStep(EMB, EQ, tok, off, DATA[k]["cur"], (1, 3, 7), values=np.ascontiguousarray(VAL))
    return NAT[k]


def state(k, p, native_=None):
    if NATIVE if native_ is None else native_:  # the engine's read: [r | s_K4 sum_j a_j TP[k_j]]
        rd = np.asarray(nat(k).read(np.ascontiguousarray(p, dtype=np.float64)))
        X = np.hstack([EMB[DATA[k]["cur"]], rd[:, :D], (H1RAW[k] - NORM["H1"][0]) * NORM["H1"][1], rd[:, D:] - NORM["K4"][0] * NORM["K4"][1]])
        return None, np.ascontiguousarray(X)
    al, r, k4 = reads(k, p)
    X = np.hstack([EMB[DATA[k]["cur"]], r, (H1RAW[k] - NORM["H1"][0]) * NORM["H1"][1], (k4 - NORM["K4"][0]) * NORM["K4"][1]])
    return al, np.ascontiguousarray(X)


def loss_grad(p, W, credit="both", k="ro", native_=None):
    """Mean NLL (nats) on split k under the frozen W, and its gradient in the attention parameters."""
    d_ = DATA[k]
    nat_ = NATIVE if native_ is None else native_
    al, X = state(k, p, nat_)
    f, g = qlm.linear_nll_grad_input(X, d_["y"], np.ascontiguousarray(W), D, X.shape[1])
    g = np.asarray(g)  # mean-scaled credit for columns D..F: [r (D) | H1 (32) | K4 (32)]
    gv = np.hstack([g[:, :D], g[:, D + 32:D + 64]]) if credit == "both" else np.hstack([g[:, :D], np.zeros((len(g), 32))])
    if nat_:
        return f, np.asarray(nat(k).grad(np.ascontiguousarray(p, dtype=np.float64), np.ascontiguousarray(gv)))
    a = np.einsum("pd,pd->p", gv[d_["pos"]], VAL[d_["k"]])
    abar = np.bincount(d_["pos"], al * a, minlength=d_["n"])
    ds = al * (a - abar[d_["pos"]])
    Qd = EQ[d_["q"]] * ds[:, None]
    dM = Qd.T @ EQ[d_["k"]]
    dbb = np.bincount(d_["b"], ds, minlength=4)
    dqb = np.stack([np.bincount(d_["b"], Qd[:, c], minlength=4) for c in range(Q1)], 1)
    return f, np.concatenate([dM.ravel(), dbb, dqb.ravel()])


def bits(k, p, W):
    return pread.dev_bits(qlm, state(k, p)[1], DATA[k]["y"], W)


def tok_bits(k, p, W, native_=None):
    X = state(k, p, native_)[1]
    Z = X @ W[:-1] + W[-1]
    Z -= Z.max(1, keepdims=True)
    return -(Z[np.arange(len(Z)), DATA[k]["y"]] - np.log(np.exp(Z).sum(1))) / np.log(2)


def subset(k, nsent):
    """pairs() data of the first nsent sentences of split k (for the finite-difference checks)."""
    return G["pairs"](SRC[k][:nsent])


if STAGE == "check":
    chk = {}
    tb = tok_bits("sel", p0, W0, False)
    ref = np.load(CFG["tok"])
    chk["select_bits_numpy"], chk["select_bits_recorded"] = float(tb.mean()), float(ref.mean())
    chk["select_per_token_max_abs_diff"] = float(np.abs(tb - ref).max())
    nst = np.asarray(G["states"](DATA["sel"], p0))
    chk["native_vs_numpy_read_max_abs_diff"] = float(np.abs(nst[:, D:2 * D] - reads("sel", p0)[1]).max())
    print(json.dumps(chk), flush=True)
    assert chk["select_per_token_max_abs_diff"] < 1e-8 and chk["native_vs_numpy_read_max_abs_diff"] < 1e-10, chk
    if NATIVE:  # (100k) the engine's value-table step against the numpy reference, at p0 and a perturbed point
        tbn = tok_bits("sel", p0, W0, True)
        chk["select_per_token_engine_vs_recorded_max_abs_diff"] = float(np.abs(tbn - ref).max())
        rng = np.random.default_rng(2)
        eng = {}
        for name, pp in (("p0", p0), ("perturbed", p0 + 0.05 * rng.standard_normal(NP) * MASK)):
            for cr in ("both", "r-only"):
                fn, gn = loss_grad(pp, W0, cr, "fit", True)
                fr_, gr_ = loss_grad(pp, W0, cr, "fit", False)
                eng[f"{name} {cr}"] = {"loss_rel_diff": abs(fn - fr_) / abs(fr_), "grad_max_rel_diff": float(np.abs(gn - gr_).max() / np.abs(gr_).max())}
        chk["engine_vs_numpy (dev 0-999 split)"] = eng
        print(json.dumps(eng), flush=True)
        assert chk["select_per_token_engine_vs_recorded_max_abs_diff"] < 1e-8, chk
        assert all(v["loss_rel_diff"] < 1e-12 and v["grad_max_rel_diff"] < 1e-9 for v in eng.values()), eng
    # finite differences on a small subset (so the check is cheap): swap the subset in as split "ro"
    full = DATA["ro"], H1RAW["ro"]
    DATA["ro"], H1RAW["ro"] = subset("ro", 300), H1RAW["ro"][:sum(len(s) for s in SRC["ro"][:300])]
    rng = np.random.default_rng(1)
    pc = p0 + 0.05 * rng.standard_normal(NP) * MASK  # away from the base optimum, so the gradient is not tiny
    f0, gb = loss_grad(pc, W0, "both", native_=False)
    _, gr = loss_grad(pc, W0, "r-only", native_=False)
    fd = []
    for i in range(6):
        v = rng.standard_normal(NP) * MASK
        v /= np.linalg.norm(v)
        h = 1e-5
        num = (loss_grad(pc + h * v, W0, native_=False)[0] - loss_grad(pc - h * v, W0, native_=False)[0]) / (2 * h)
        fd.append({"numeric": num, "analytic_both": float(gb @ v), "analytic_r_only": float(gr @ v),
                   "rel_err_both": abs(num - gb @ v) / max(abs(num), 1e-12), "rel_err_r_only": abs(num - gr @ v) / max(abs(num), 1e-12)})
    chk["finite_differences (300 training sentences, 6 random directions, h 1e-5)"] = fd
    chk["max_rel_err_both"] = max(x["rel_err_both"] for x in fd)
    chk["k4_share_of_gradient_norm"] = float(np.linalg.norm(gb - gr) / max(np.linalg.norm(gb), 1e-300))
    chk["cos(both, r-only)"] = float(gb @ gr / (np.linalg.norm(gb) * np.linalg.norm(gr)))
    DATA["ro"], H1RAW["ro"] = full
    _, gb0 = loss_grad(p0, W0, "both", TRAIN)
    _, gr0 = loss_grad(p0, W0, "r-only", TRAIN)
    chk["at the base attention (full 10k split)" if CELL == "10k" else f"at the base attention (full attention split {TRAIN})"] = {"grad_norm_both": float(np.linalg.norm(gb0 * MASK)), "grad_norm_r_only": float(np.linalg.norm(gr0 * MASK)),
                                                     "cos(both, r-only)": float((gb0 * MASK) @ (gr0 * MASK) / (np.linalg.norm(gb0 * MASK) * np.linalg.norm(gr0 * MASK)))}
    chk["seconds"] = time.time() - T0
    res["check"] = chk
    save()
    print(json.dumps(chk, indent=1), flush=True)
    assert chk["max_rel_err_both"] < 1e-4, "the analytic both-pathway gradient does not match finite differences"
    sys.exit(0)


# ---- run: the bounded arms
ATT_MAXITER = 200


class Budget(Exception):
    pass


def left():
    return DEADLINE - time.time()


def done(arm):
    """An arm counts as done only if it was recorded complete (an incomplete attention step or readout refit is redone;
    a readout refit resumes from its saved last iterate). 10k records predate the flag and were all complete."""
    r_ = res["arms"].get(arm)
    return r_ is not None and r_.get("complete", CELL == "10k")


def step_attention(p, W, credit, tag):
    """lcurve.py's attention step: L-BFGS-B on the masked parameters, dev bits every 10 iterations, best-on-dev kept,
    stop after 30 iterations without a dev improvement."""
    t0 = time.time()
    best = [bits("fit", p, W), p.copy(), 0]
    hist, it = [f"0: {best[0]:.4f}"], [0]

    class Stop(Exception):
        pass

    def sub(x):
        q = p.copy()
        q[MASK] = x
        return q

    def cb(x):
        it[0] += 1
        if time.time() > DEADLINE:  # (2026-12-03) every stage respects the run's deadline; the best dev state is kept
            raise Budget
        if it[0] % 10 == 0:
            b_ = bits("fit", sub(x), W)
            hist.append(f"{it[0]}: {b_:.4f}")
            if b_ < best[0] - 1e-5:
                best[:] = [b_, sub(x).copy(), it[0]]
            elif it[0] - best[2] >= 30:
                raise Stop

    def fg(x):
        f_, g_ = loss_grad(sub(x), W, credit, TRAIN)
        return f_, g_[MASK]

    stop = "iteration cap"
    try:
        r_ = minimize(fg, p[MASK], jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": ATT_MAXITER, "maxcor": 20})
        stop = str(r_.message)
        b_ = bits("fit", sub(r_.x), W)
        if b_ < best[0]:
            best[:] = [b_, sub(r_.x).copy(), it[0]]
    except Stop:
        stop = "early stopping (dev 0-999)"
    except Budget:
        stop = "BUDGET STOP (deadline): best dev state kept"
    rec = {"dev_bits": best[0], "best_iter": best[2], "stop": stop, "trajectory": hist, "seconds": time.time() - t0,
           "complete": not stop.startswith("BUDGET")}
    print(f"  {tag} attention ({credit}): dev {hist[0].split()[-1]} -> {best[0]:.4f} at {best[2]}; {stop}; {rec['seconds']:.0f}s", flush=True)
    return best[1], rec


def fit_readout(p, Wst, tag):
    X = state("ro", p)[1]
    W, _, _, rec = pread.fit_grouped_native(qlm, X, DATA["ro"]["y"], V1, LR, 1e-5, W0c=pread.to_collapsed(Wst, DATA["ro"]["y"], V1), partial=True,
                                            **({} if CELL == "10k" else {"deadline": DEADLINE}))
    out = {"dev_bits": bits("fit", p, W), "complete": rec["complete"], "iterations": rec["iterations"], "seconds": rec["seconds"], "stop": rec.get("stop"),
           "grad_max (full objective)": rec.get("grad_max"), "objective": rec.get("objective")}
    print(f"  {tag} readout: dev {out['dev_bits']:.4f}; {rec['iterations']} it; complete {rec['complete']}; {rec['seconds']:.0f}s", flush=True)
    return W, out


def record(arm, p, W, extra):
    np.save(f"runs/explore/coop{CELL}-{arm}-p.npy", p)
    np.save(f"runs/explore/coop{CELL}-{arm}-W.npy", W)
    res["arms"][arm] = {"dev_bits": bits("fit", p, W), **extra}
    save()
    print(f"{arm}: dev {res['arms'][arm]['dev_bits']:.4f} ({time.time() - T0:.0f}s)", flush=True)


import hashlib  # noqa: E402

MARGIN = 900  # do not start a stage with under 15 min to the deadline


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def comp_(*recs):
    return all(r_.get("complete", True) for r_ in recs)


def warm(arm, Wdef):
    """Resume an incomplete readout refit from its saved last iterate."""
    f_ = f"runs/explore/coop{CELL}-{arm}-W.npy"
    return np.load(f_) if arm in res["arms"] and os.path.exists(f_) else Wdef


if not done("A0"):
    record("A0", p0, W0, {"what": f"base attention {CFG['p']} + converged readout {CFG['W']} (the existing model)",
                          "W_sha256": sha(CFG["W"]), "p_sha256": sha(CFG["p"]), "complete": True})
for arm, credit in (("F", "both"), ("Fronly", "r-only")):  # not "Fr": the filesystem is case-insensitive (Fr == FR)
    if not done(arm) and left() > MARGIN:
        p1, ra = step_attention(p0, W0, credit, arm)
        record(arm, p1, W0, {"attention": ra, "credit": credit, "complete": ra["complete"]})
if not done("R") and left() > MARGIN:  # (2026-12-03, added after the first run) the explicit readout-only refit at the base attention
    W1, rb = fit_readout(p0, warm("R", W0), "R")
    record("R", p0, W1, {"readout": rb, "from": "A0", "what": "readout-only refit control (base attention)", "complete": rb["complete"]})
if done("F") and not done("FR") and left() > MARGIN:
    p1 = np.load(f"runs/explore/coop{CELL}-F-p.npy")
    W1, rb = fit_readout(p1, warm("FR", W0), "FR")
    record("FR", p1, W1, {"readout": rb, "from": "F", "complete": rb["complete"]})
if done("FR") and not done("C"):
    # rounds persist one by one (res["C_progress"]), so a stop resumes at the next round; each round's state is saved
    prog = res.setdefault("C_progress", {"rounds": [], "from": "FR", "best_dev": res["arms"]["FR"]["dev_bits"]})
    while prog["rounds"] and not prog["rounds"][-1]["complete"]:  # a deadline-stopped round is redone, its record kept
        prog.setdefault("superseded_incomplete_rounds", []).append(prog["rounds"].pop())
    prog.pop("stopped", None)
    src = prog["from"]
    p, W = np.load(f"runs/explore/coop{CELL}-{src}-p.npy"), np.load(f"runs/explore/coop{CELL}-{src}-W.npy")
    finished = bool(prog["rounds"]) and prog["rounds"][-1].get("kept") is False
    for rd in range(2 + len(prog["rounds"]), ROUNDS + 1):
        if finished:
            break
        if left() < MARGIN:
            prog["stopped"] = "deadline: round not started"
            break
        p_n, ra = step_attention(p, W, "both", f"C round {rd}")
        W_n, rb = fit_readout(p_n, W, f"C round {rd}")
        rr = {"round": rd, "attention": ra, "readout": rb, "complete": comp_(ra, rb)}
        np.save(f"runs/explore/coop{CELL}-C{rd}-p.npy", p_n)
        np.save(f"runs/explore/coop{CELL}-C{rd}-W.npy", W_n)
        if not rr["complete"]:
            rr["kept"] = None  # a deadline-stopped round decides nothing
            prog["rounds"].append(rr)
            prog["stopped"] = "deadline inside a round"
            save()
            break
        rr["kept"] = rb["dev_bits"] < prog["best_dev"] - 1e-4
        prog["rounds"].append(rr)
        if rr["kept"]:
            prog["from"], prog["best_dev"], p, W = f"C{rd}", rb["dev_bits"], p_n, W_n
        save()
        if not rr["kept"]:
            finished = True
    complete_c = finished or (len(prog["rounds"]) == ROUNDS - 1 and all(r_["complete"] for r_ in prog["rounds"]))
    record("C", np.load(f"runs/explore/coop{CELL}-{prog['from']}-p.npy") if prog["from"] != "FR" else p,
           np.load(f"runs/explore/coop{CELL}-{prog['from']}-W.npy") if prog["from"] != "FR" else W,
           {"rounds (round 1 = FR)": prog["rounds"], "state_from": prog["from"], "complete": bool(complete_c), "stopped": prog.get("stopped")})
# select: read once, all arms together, and only when every arm is complete (a resumed run cannot read it twice)
ARMS_ALL = ("A0", "F", "Fronly", "R", "FR", "C")
if not all(done(a) for a in ARMS_ALL):
    res["select"] = f"NOT READ: incomplete arms {[a for a in ARMS_ALL if not done(a)]}"
    save()
    print(res["select"], flush=True)
    sys.exit(3)
if res.get("select_read_at"):
    print("select already read at", res["select_read_at"], flush=True)
    sys.exit(0)
res["select_read_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
sel = {a: tok_bits("sel", np.load(f"runs/explore/coop{CELL}-{a}-p.npy"), np.load(f"runs/explore/coop{CELL}-{a}-W.npy")) for a in res["arms"]}
story = np.repeat(np.arange(len(e.sel)), [len(s) for s in e.sel])
sid = np.array([int(x) for x in open("data/ts/dev.txt.story")][1000:1000 + len(e.sel)])[story]
ug, inv = np.unique(sid, return_inverse=True)
BOOT = np.random.default_rng(0).integers(0, len(ug), size=(10000, len(ug)))
for a, tb in sel.items():
    d = tb - sel["A0"]
    S_, C_ = np.bincount(inv, d), np.bincount(inv)
    bs_ = S_[BOOT].sum(1) / C_[BOOT].sum(1)
    res["arms"][a]["select_bits"] = float(tb.mean())
    res["arms"][a]["select_minus_A0"] = [float(d.mean()), float(np.quantile(bs_, 0.025)), float(np.quantile(bs_, 0.975))]
    print(a, res["arms"][a]["select_bits"], res["arms"][a]["select_minus_A0"], flush=True)
res["seconds"] = time.time() - T0
save()
print("done", flush=True)
