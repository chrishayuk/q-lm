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
Usage: python3 v6/coop_attn.py check|run. Output: docs/tables/explore/coop-attn-10k.json; runs/explore/coop10k-*.npy.
Prototype status: mechanism prototype; cooperative attention credit through the augmented (embedding + attended role)
value; numpy reference -> qlm-block::fit::attention needs a separate value table (not ported); parity: native read."""
import json, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE = sys.argv[1] if len(sys.argv) > 1 else "check"
ROUNDS = int(os.environ.get("COOP_ROUNDS", "3"))
sys.argv = ["lcurve.py", "--tag", f"coop10k-{STAGE}", "--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000",
            "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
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
OUT = "docs/tables/explore/coop-attn-10k.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {"note": __doc__.split("\n")[0], "manifest": MAN, "check": {}, "arms": {}}
save = lambda: (json.dump(res, open(OUT + ".tmp", "w"), indent=1), os.replace(OUT + ".tmp", OUT))  # noqa: E731
T0 = time.time()

H = hmmmod.HMM.load("data/ts/hmm-10000-50.npz", qexp.core.wid)
K = H.E.shape[0]
L_ = np.log(np.maximum(H.A @ H.E, 1e-300))
L_ -= L_.mean(0, keepdims=True)
U_, S_, _ = np.linalg.svd(L_, full_matrices=False)
P = U_[:, :32] * S_[:32]
p0 = np.load("runs/explore/t10-BC-p.npy")
W0 = np.load("runs/explore/ctx10k-H1@10+K4@10-W.npy")
SRC = {"ro": e.train[:10000], "fit": e.fit, "sel": e.sel}
assert DATA["ro"] is DATA["att"], "10k: attention and readout share the training split"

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


H1RAW = {k: cur_role(SRC[k]) for k in SRC}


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
LR = np.concatenate([np.full(2 * D, 1e-6), np.full(32, 1e-5), np.full(32, 1e-5)])  # ctx10k H1@10+K4@10: 10x on the role rows


def state(k, p):
    al, r, k4 = reads(k, p)
    X = np.hstack([EMB[DATA[k]["cur"]], r, (H1RAW[k] - NORM["H1"][0]) * NORM["H1"][1], (k4 - NORM["K4"][0]) * NORM["K4"][1]])
    return al, np.ascontiguousarray(X)


def loss_grad(p, W, credit="both", k="ro"):
    """Mean NLL (nats) on split k under the frozen W, and its gradient in the attention parameters."""
    d_ = DATA[k]
    al, X = state(k, p)
    f, g = qlm.linear_nll_grad_input(X, d_["y"], np.ascontiguousarray(W), D, X.shape[1])
    g = np.asarray(g)  # mean-scaled credit for columns D..F: [r (D) | H1 (32) | K4 (32)]
    gv = np.hstack([g[:, :D], g[:, D + 32:D + 64]]) if credit == "both" else np.hstack([g[:, :D], np.zeros((len(g), 32))])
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


def tok_bits(k, p, W):
    X = state(k, p)[1]
    Z = X @ W[:-1] + W[-1]
    Z -= Z.max(1, keepdims=True)
    return -(Z[np.arange(len(Z)), DATA[k]["y"]] - np.log(np.exp(Z).sum(1))) / np.log(2)


def subset(k, nsent):
    """pairs() data of the first nsent sentences of split k (for the finite-difference checks)."""
    return G["pairs"](SRC[k][:nsent])


if STAGE == "check":
    chk = {}
    tb = tok_bits("sel", p0, W0)
    ref = np.load("runs/explore/ctx10k-H1@10+K4@10.tok.npy")
    chk["select_bits_numpy"], chk["select_bits_recorded"] = float(tb.mean()), float(ref.mean())
    chk["select_per_token_max_abs_diff"] = float(np.abs(tb - ref).max())
    nat = np.asarray(G["states"](DATA["sel"], p0))
    chk["native_vs_numpy_read_max_abs_diff"] = float(np.abs(nat[:, D:2 * D] - reads("sel", p0)[1]).max())
    print(json.dumps(chk), flush=True)
    assert chk["select_per_token_max_abs_diff"] < 1e-8 and chk["native_vs_numpy_read_max_abs_diff"] < 1e-10, chk
    # finite differences on a small subset (so the check is cheap): swap the subset in as split "ro"
    full = DATA["ro"], H1RAW["ro"]
    DATA["ro"], H1RAW["ro"] = subset("ro", 300), H1RAW["ro"][:sum(len(s) for s in SRC["ro"][:300])]
    rng = np.random.default_rng(1)
    pc = p0 + 0.05 * rng.standard_normal(NP) * MASK  # away from the base optimum, so the gradient is not tiny
    f0, gb = loss_grad(pc, W0, "both")
    _, gr = loss_grad(pc, W0, "r-only")
    fd = []
    for i in range(6):
        v = rng.standard_normal(NP) * MASK
        v /= np.linalg.norm(v)
        h = 1e-5
        num = (loss_grad(pc + h * v, W0)[0] - loss_grad(pc - h * v, W0)[0]) / (2 * h)
        fd.append({"numeric": num, "analytic_both": float(gb @ v), "analytic_r_only": float(gr @ v),
                   "rel_err_both": abs(num - gb @ v) / max(abs(num), 1e-12), "rel_err_r_only": abs(num - gr @ v) / max(abs(num), 1e-12)})
    chk["finite_differences (300 training sentences, 6 random directions, h 1e-5)"] = fd
    chk["max_rel_err_both"] = max(x["rel_err_both"] for x in fd)
    chk["k4_share_of_gradient_norm"] = float(np.linalg.norm(gb - gr) / max(np.linalg.norm(gb), 1e-300))
    chk["cos(both, r-only)"] = float(gb @ gr / (np.linalg.norm(gb) * np.linalg.norm(gr)))
    DATA["ro"], H1RAW["ro"] = full
    _, gb0 = loss_grad(p0, W0, "both")
    _, gr0 = loss_grad(p0, W0, "r-only")
    chk["at the base attention (full 10k split)"] = {"grad_norm_both": float(np.linalg.norm(gb0 * MASK)), "grad_norm_r_only": float(np.linalg.norm(gr0 * MASK)),
                                                     "cos(both, r-only)": float((gb0 * MASK) @ (gr0 * MASK) / (np.linalg.norm(gb0 * MASK) * np.linalg.norm(gr0 * MASK)))}
    chk["seconds"] = time.time() - T0
    res["check"] = chk
    save()
    print(json.dumps(chk, indent=1), flush=True)
    assert chk["max_rel_err_both"] < 1e-4, "the analytic both-pathway gradient does not match finite differences"
    sys.exit(0)


# ---- run: the bounded 10k arms
ATT_MAXITER = 200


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
        if it[0] % 10 == 0:
            b_ = bits("fit", sub(x), W)
            hist.append(f"{it[0]}: {b_:.4f}")
            if b_ < best[0] - 1e-5:
                best[:] = [b_, sub(x).copy(), it[0]]
            elif it[0] - best[2] >= 30:
                raise Stop

    def fg(x):
        f_, g_ = loss_grad(sub(x), W, credit)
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
    rec = {"dev_bits": best[0], "best_iter": best[2], "stop": stop, "trajectory": hist, "seconds": time.time() - t0}
    print(f"  {tag} attention ({credit}): dev {hist[0].split()[-1]} -> {best[0]:.4f} at {best[2]}; {stop}; {rec['seconds']:.0f}s", flush=True)
    return best[1], rec


def fit_readout(p, Wst, tag):
    X = state("ro", p)[1]
    W, _, _, rec = pread.fit_grouped_native(qlm, X, DATA["ro"]["y"], V1, LR, 1e-5, W0c=pread.to_collapsed(Wst, DATA["ro"]["y"], V1), partial=True)
    out = {"dev_bits": bits("fit", p, W), "complete": rec["complete"], "iterations": rec["iterations"], "seconds": rec["seconds"]}
    print(f"  {tag} readout: dev {out['dev_bits']:.4f}; {rec['iterations']} it; complete {rec['complete']}; {rec['seconds']:.0f}s", flush=True)
    return W, out


def record(arm, p, W, extra):
    np.save(f"runs/explore/coop10k-{arm}-p.npy", p)
    np.save(f"runs/explore/coop10k-{arm}-W.npy", W)
    res["arms"][arm] = {"dev_bits": bits("fit", p, W), **extra}
    save()
    print(f"{arm}: dev {res['arms'][arm]['dev_bits']:.4f} ({time.time() - T0:.0f}s)", flush=True)


if "A0" not in res["arms"]:
    record("A0", p0, W0, {"what": "base attention t10-BC-p + converged H1@10+K4@10 readout (also the readout-only refit control)"})
for arm, credit in (("F", "both"), ("Fronly", "r-only")):  # not "Fr": the filesystem is case-insensitive (Fr == FR)
    if arm not in res["arms"]:
        p1, ra = step_attention(p0, W0, credit, arm)
        record(arm, p1, W0, {"attention": ra, "credit": credit})
if "R" not in res["arms"]:  # (2026-12-03, added after the first run) the explicit readout-only refit at the base attention
    W1, rb = fit_readout(p0, W0, "R")
    record("R", p0, W1, {"readout": rb, "from": "A0", "what": "readout-only refit control (base attention)"})
if "FR" not in res["arms"]:
    p1 = np.load("runs/explore/coop10k-F-p.npy")
    W1, rb = fit_readout(p1, W0, "FR")
    record("FR", p1, W1, {"readout": rb, "from": "F"})
if "C" not in res["arms"]:
    p, W, rounds = np.load("runs/explore/coop10k-FR-p.npy"), np.load("runs/explore/coop10k-FR-W.npy"), []
    best = res["arms"]["FR"]["dev_bits"]
    for rd in range(2, ROUNDS + 1):
        p_n, ra = step_attention(p, W, "both", f"C round {rd}")
        W_n, rb = fit_readout(p_n, W, f"C round {rd}")
        rounds.append({"round": rd, "attention": ra, "readout": rb})
        if rb["dev_bits"] >= best - 1e-4:
            rounds[-1]["kept"] = False
            break
        p, W, best = p_n, W_n, rb["dev_bits"]
        rounds[-1]["kept"] = True
    record("C", p, W, {"rounds (round 1 = FR)": rounds})
# select: read once, all arms together
sel = {a: tok_bits("sel", np.load(f"runs/explore/coop10k-{a}-p.npy"), np.load(f"runs/explore/coop10k-{a}-W.npy")) for a in res["arms"]}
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
