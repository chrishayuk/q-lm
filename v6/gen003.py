"""EXPLORATORY (2026-12-05, QLM-GEN-003: learned value transformations). What attention READS, at FR's attention.

FR (frozen; ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR = coop100k-FR p and W): x = [e(cur) | r | H1 | K4], logits = [x, 1] W,
r = sum_j a_j e(k_j): the read's value IS the input embedding. GEN-002: the read identifies its word (99.5%) but the readout
ranks that word ~411th; an aligned value (oracle) takes copy events from 7.13 to 1.75 bits.

Why no "linear value projection" arm: the readout is a free linear map, so (e P) W_r = e (P W_r) -- any linear projection of
the value is absorbed by a readout refit, and FR's readout is already the converged refit at its attention (COOP-ATTN-001:
a readout-only refit returned the same model; docs/tables/explore/coop-attn-100k.json, arms R/A0, FR, C). The value-side
transformations that can change what the read contributes are (i) a value TABLE decoupled from the embedding (the OV
circuit of a token-only residual, at full rank per token) and (ii) context in the value (occurrence-specific values).

Arms (attention fixed at FR's; readout frozen at FR's W unless "+R"; learned by local credit through the frozen readout,
AGENTS.md: dL/dr_t from the engine's qlm.linear_nll_grad_input, scattered to the value rows by the attention weights):
  A    FR as is.
  C    learned value table V' = e + dV (V+2 x 64): r = sum_j a_j V'[k_j].
  Cc   CONTROL, parameter-matched, not through attention: learned current-word table e(cur) + dE[cur] (V+2 x 64).
  Eu   contextual occurrence values, token values fixed: v_j = e(k_j) + U h_j, h_j the (normalised) H1 occurrence posterior
       after token j (left context only), U 32 x 64.
  E    learned table and context: v_j = V'[k_j] + U h_j.
  X+R  arm X followed by a readout refit at its state (pread.fit_grouped_native, as every readout in this line; ~1 h).
Penalty LAMBDA/2 |theta|^2 (theta = 0 is FR); L-BFGS-B, dev (data/ts dev 0-999, split "fit") every 10 iterations, best kept,
stop after 30 iterations without improvement. Select (split "sel") is read once, all arms together, at "eval".
Diagnostics per arm (dev 0-999): bits; COPY EVENTS (target y a content word read at an earlier position; GEN-002 C):
bits and rank of y under the arm's route, oracle addressing (all weight on y's last occurrence), and oracle addressing +
the ORACLE ALIGNED VALUE (W_r[:, y] minus the mean column, scaled to the arm's value norm) as the reference ceiling;
BINDING minimal pairs (GEN-002 D) and CONTEXTUAL IDENTITY (|v(o@1) - v(o@2)| / |v| for the repeated object o).
Usage: python3 v6/gen003.py frozen | refit ARM | eval. Outputs: runs/explore/gen003-*.npy, docs/tables/explore/gen003.json.
Prototype status: experiment harness (mechanism prototype: learned value table and contextual values through a frozen
readout; numpy reference with the engine's readout gradient)."""
import json, os, sys, time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
STAGE, ARGS = (sys.argv[1], sys.argv[2:]) if __name__ == "__main__" else ("lib", [])
LAMBDA = float(os.environ.get("GEN003_LAMBDA", "1e-7"))  # "Cr"/"Er": the same arms as C/E, run with GEN003_LAMBDA=1e-5
DEADLINE = float(os.environ.get("GEN003_DEADLINE", "4102444800"))
OUT = "docs/tables/explore/gen003.json"
FRCK = "ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR"

os.environ["COOPCELL"] = "100k"
_ARGV = sys.argv  # coop_attn.py reads its stage from sys.argv: set it for the exec only, then restore the caller's
sys.argv = ["coop_attn.py", "gen003"]
G = {"__file__": os.path.join(HERE, "coop_attn.py"), "__name__": "coop_defs"}
try:
    exec(compile(open(os.path.join(HERE, "coop_attn.py")).read().split('\nif STAGE == "check":')[0], os.path.join(HERE, "coop_attn.py"), "exec"), G)
finally:
    sys.argv = _ARGV
qlm, DATA, SRC, EMB, D, V, TP, NORM, H1RAW = (G[k] for k in ("qlm", "DATA", "SRC", "EMB", "D", "V", "TP", "NORM", "H1RAW"))
attend_np, split, pairs, cur_role, pread = G["attend_np"], G["split"], G["G"]["pairs"], G["cur_role"], G["pread"]
V1 = V + 1
pF = np.load("runs/explore/coop100k-FR-p.npy")
WF = np.load("runs/explore/coop100k-FR-W.npy")
ENG = qlm.BlockModel(os.path.join(ROOT, FRCK))
assert float(np.abs(np.asarray(ENG.readout()).reshape(WF.shape) - WF).max()) == 0.0, "FR's checkpoint readout is coop100k-FR-W"
res = json.load(open(OUT)) if os.path.exists(OUT) else {"note": __doc__.split("\n")[0], "lambda": LAMBDA, "arms": {}}


def save():
    """Merge this process's arms into the file (frozen arms and refits run as separate processes)."""
    cur = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for k, v in res.items():
        if k == "arms":
            cur.setdefault("arms", {}).update(v)
        else:
            cur[k] = v
    tmp = f"{OUT}.{os.getpid()}.tmp"
    json.dump(cur, open(tmp, "w"), indent=1)
    os.replace(tmp, OUT)
T0 = time.time()
H1MU, H1S = NORM["H1"]
K4MU, K4S = NORM["K4"]
ARMS = {"C": ("dV",), "Cc": ("dE",), "Eu": ("U",), "E": ("dV", "U"), "Ex": ("Ux",), "ECx": ("dV", "Ux"), "H2": ("dV", "V2"), "Cr": ("dV",), "Er": ("dV", "U"), "H2x": ("dV", "V2", "Ux"), "H3x": ("dV", "V2", "V3", "Ux"), "H2xL": ("dV", "V2", "Ux"), "H2xa": ("dV", "V2", "Ux")}
NRO = int(os.environ.get("GEN003_NRO", "30000"))  # training sentences for the value fit (H2xL: 100000; readout frozen)
INIT = os.environ.get("GEN003_INIT")  # warm start from another arm's saved parameters (same groups)
SHAPES = {"dV": (V + 2, D), "dE": (V + 2, D), "U": (32, D), "Ux": (D + 64, D), "V2": (V + 2, D), "V3": (V + 2, D)}
H2_LOCAL = 3.0  # head 2's addressing: FR's, plus this bias on band 1 (the nearest words); fixed, not fitted


def p_head2(p):
    q = p.copy()
    q[G["Q1"] * G["Q1"]] += H2_LOCAL
    return q


H3_FAR = 3.0  # head 3's addressing: FR's, plus this bias on the farthest band (the longest distances); fixed


def p_head3(p):
    q = p.copy()
    q[G["Q1"] * G["Q1"] + 3] += H3_FAR
    return q


def node_index(seqs):
    """For pairs()'s candidate order: the flat index of the position whose H1 row is the posterior after candidate j."""
    out, o = [], 0
    for s in seqs:
        for t in range(len(s)):
            out.extend(range(o + 1, o + t))
        o += len(s)
    return np.asarray(out, dtype=np.int64)


P2 = {}  # arm -> learned head-2 addressing (H2xa); otherwise p_head2(p)


def p2_of(arm):
    a = arm.split("+")[0]
    if a not in P2 and os.path.exists(f"runs/explore/gen003-{a}-p2.npy"):
        P2[a] = np.load(f"runs/explore/gen003-{a}-p2.npy")
    return P2.get(a)


def frame(d_, seqs, p, h1raw=None, p2=None):
    """Fixed parts of the state of pairs-data d_ at attention p: the read operator A, the contextual read HC, X0."""
    al, r = attend_np(d_, *split(p))
    n = d_["n"]
    A = sp.csr_matrix((al, (d_["pos"], d_["k"])), shape=(n, V + 2))
    h1raw = cur_role(seqs) if h1raw is None else h1raw
    Hn = (h1raw - H1MU) * H1S
    kn = node_index(seqs)
    assert len(kn) == len(d_["pos"])
    Bm = sp.csr_matrix((al, (d_["pos"], kn)), shape=(n, n))
    HC = Bm @ Hn
    k4 = A @ TP
    X0 = np.hstack([EMB[d_["cur"]], A @ EMB, Hn, (k4 * K4S - K4MU * K4S)])
    HCX = Bm @ X0[:, D:]  # second pass: each candidate's own first-pass state [r1 | H1 | K4] at its occurrence
    S = sp.csr_matrix((np.ones(n), (np.arange(n), d_["cur"])), shape=(n, V + 2))
    al2, _ = attend_np(d_, *split(p_head2(p) if p2 is None else p2))
    A2 = sp.csr_matrix((al2, (d_["pos"], d_["k"])), shape=(n, V + 2))
    al3, _ = attend_np(d_, *split(p_head3(p)))
    A3 = sp.csr_matrix((al3, (d_["pos"], d_["k"])), shape=(n, V + 2))
    return {"A": A, "A2": A2, "A3": A3, "HC": HC, "HCX": HCX, "X0": np.ascontiguousarray(X0), "S": S, "y": d_["y"], "al": al, "kn": kn, "Hn": Hn, "d": d_}


def unpack(arm, x):
    th, at = {}, 0
    for k in ARMS.get(arm, ()):
        n = int(np.prod(SHAPES[k]))
        th[k] = x[at:at + n].reshape(SHAPES[k])
        at += n
    return th


def X_of(F, th):
    X = F["X0"].copy()
    if "dE" in th:
        X[:, :D] += F["S"] @ th["dE"]
    if "dV" in th:
        X[:, D:2 * D] += F["A"] @ th["dV"]
    if "U" in th:
        X[:, D:2 * D] += F["HC"] @ th["U"]
    if "Ux" in th:
        X[:, D:2 * D] += F["HCX"] @ th["Ux"]
    if "V2" in th:
        X[:, D:2 * D] += F["A2"] @ th["V2"]
    if "V3" in th:
        X[:, D:2 * D] += F["A3"] @ th["V3"]
    return np.ascontiguousarray(X)


def lam_vec(arm):
    """Per-group penalty: GEN003_LAMBDA_<group> (e.g. GEN003_LAMBDA_dV) overrides LAMBDA for that group."""
    return np.concatenate([np.full(int(np.prod(SHAPES[k])), float(os.environ.get(f"GEN003_LAMBDA_{k}", LAMBDA))) for k in ARMS[arm]])


LAMV = {}


def fg(arm, x, F, W):
    th = unpack(arm, x)
    lv = LAMV.setdefault(arm, lam_vec(arm))
    f, g = qlm.linear_nll_grad_input(X_of(F, th), F["y"], np.ascontiguousarray(W), 0, 2 * D)
    g = np.asarray(g)
    parts = {"dV": lambda: F["A"].T @ g[:, D:], "dE": lambda: F["S"].T @ g[:, :D], "U": lambda: F["HC"].T @ g[:, D:], "Ux": lambda: F["HCX"].T @ g[:, D:], "V2": lambda: F["A2"].T @ g[:, D:], "V3": lambda: F["A3"].T @ g[:, D:]}
    grad = np.concatenate([np.asarray(parts[k]()).ravel() for k in ARMS[arm]])
    return f + 0.5 * float(lv @ (x * x)), grad + lv * x


def bits(F, th, W):
    return float(qlm.linear_nll_grad_input(X_of(F, th), F["y"], np.ascontiguousarray(W), 0, 0)[0] / np.log(2))


def tok_bits(F, th, W):
    Z = X_of(F, th) @ W[:-1] + W[-1]
    Z -= Z.max(1, keepdims=True)
    return -(Z[np.arange(len(Z)), F["y"]] - np.log(np.exp(Z).sum(1))) / np.log(2)


def theta(arm):
    a = arm.split("+")[0]
    f = f"runs/explore/gen003-{'H2x' if a == 'H2xa' else a}.npy"  # H2xa: H2x's tables, learned head-2 addressing
    return unpack(arm.split("+")[0], np.load(f)) if arm.split("+")[0] in ARMS else {}


def readout(arm):
    f = f"runs/explore/gen003-{arm}-W.npy"
    return np.load(f) if arm.endswith("+R") else WF


FR_, FF_ = {}, {}


def F_ro():
    if "x" not in FR_:
        if NRO == 30000:
            FR_["x"] = frame(DATA["ro"], SRC["ro"], pF, H1RAW["ro"])
        else:  # a larger training allocation: training sentences 0..NRO (dev, select and confirm5 untouched)
            seqs = G["e"].train[:NRO]
            FR_["x"] = frame(pairs_safe(seqs), seqs, pF)
        print(f"training frame: {FR_['x']['d']['n']} positions ({NRO} sentences)", flush=True)
    return FR_["x"]


def F_fit():
    if "x" not in FF_:
        FF_["x"] = frame(DATA["fit"], SRC["fit"], pF, H1RAW["fit"])
    return FF_["x"]


def parity():
    """The numpy frame reproduces the engine's FR states (native read) and the recorded coop FR dev bits."""
    F = F_fit()
    Xn = G["state"]("fit", pF)[1]
    chk = {"frame_vs_coop_state_max_abs_diff": float(np.abs(F["X0"] - Xn).max()), "fr_dev_bits": bits(F, {}, WF)}
    seq = SRC["fit"][0]
    o = ENG.run(list(seq))
    chk["frame_vs_engine_states_first_sentence"] = float(np.abs(np.asarray(o["states"]) - F["X0"][:len(seq)]).max())
    print("parity", chk, flush=True)
    assert chk["frame_vs_coop_state_max_abs_diff"] < 1e-9 and chk["frame_vs_engine_states_first_sentence"] < 1e-9, chk
    return chk


def pairs_safe(seqs):
    """lcurve.py's pairs(), also for sequences with no read candidate at all (its segment starts assume one)."""
    if sum(max(len(x) - 1, 0) * max(len(x) - 2, 0) for x in seqs) > 0:
        return pairs(seqs)
    cur = [x[t - 1] if t > 0 else G["G"]["START"] for x in seqs for t in range(len(x))]
    y = [w for x in seqs for w in x]
    e_ = np.zeros(0, dtype=np.int64)
    return {"pos": e_, "q": e_, "k": e_, "b": e_, "cur": np.asarray(cur, dtype=np.int64), "y": np.asarray(y, dtype=np.int64),
            "n": len(y), "starts": e_, "segpos": e_}


def sentence_lm(arm):
    """The arm's sentence model as a function of the current sentence's token ids: next-token logits (V1), computed
    with this file's numpy frame (for generation with the engine's story memory: StorySession.log_probs_from)."""
    th, W = (theta(arm), readout(arm)) if arm != "A" else ({}, WF)

    p2 = p2_of(arm)

    def lm(prefix):
        seq = list(prefix) + [V]
        F = frame(pairs_safe([seq]), [seq], pF, p2=p2)
        return X_of(F, th)[len(prefix)] @ W[:-1] + W[-1]

    def sentence(seq):
        """Every position's logits of a whole sentence (causal: position t sees seq[:t] only)."""
        F = frame(pairs_safe([list(seq)]), [list(seq)], pF, p2=p2)
        return X_of(F, th) @ W[:-1] + W[-1]
    lm.sentence = sentence
    return lm


if STAGE == "check":
    res["parity"] = parity()
    Fr = F_ro()
    t0 = time.time()
    f, g = fg("E", np.zeros(sum(int(np.prod(SHAPES[k])) for k in ARMS["E"])), Fr, WF)
    print("ro positions", Fr["d"]["n"], "pairs", len(Fr["d"]["pos"]), "f", f, "|g|", float(np.linalg.norm(g)), f"{time.time() - t0:.1f}s per evaluation", flush=True)
    rng = np.random.default_rng(0)
    sub = {k: (v[:3000] if k in ("X0", "y", "Hn") else v) for k, v in Fr.items()}
    sub["A"], sub["HC"], sub["S"], sub["HCX"], sub["A2"] = Fr["A"][:3000], Fr["HC"][:3000], Fr["S"][:3000], Fr["HCX"][:3000], Fr["A2"][:3000]
    for arm in (ARGS or ["C", "Cc", "Eu", "Ex"]):
        n = sum(int(np.prod(SHAPES[k])) for k in ARMS[arm])
        x = 0.01 * rng.standard_normal(n)
        v = rng.standard_normal(n)
        v /= np.linalg.norm(v)
        h = 1e-5
        num = (fg(arm, x + h * v, sub, WF)[0] - fg(arm, x - h * v, sub, WF)[0]) / (2 * h)
        ana = float(fg(arm, x, sub, WF)[1] @ v)
        print(arm, "finite difference", num, "analytic", ana, "rel", abs(num - ana) / abs(num), flush=True)
        assert abs(num - ana) / abs(num) < 1e-4
    save()

elif STAGE == "frozen":
    res["parity"] = parity()
    res["arms"]["A"] = {"dev_bits": res["parity"]["fr_dev_bits"], "params": 0, "what": "FR as is"}
    save()
    Fr, Ff = F_ro(), F_fit()
    for arm in (ARGS or ["C", "Cc", "Eu", "E"]):
        if res["arms"].get(arm, {}).get("complete"):
            continue
        t0, n = time.time(), sum(int(np.prod(SHAPES[k])) for k in ARMS[arm])
        x0 = np.load(f"runs/explore/gen003-{INIT}.npy") if INIT else np.zeros(n)
        assert len(x0) == n
        best = [bits(Ff, unpack(arm, x0), WF), x0.copy(), 0]
        hist, it = [f"0: {best[0]:.4f}"], [0]

        class Stop(Exception):
            pass

        def cb(x):
            it[0] += 1
            if time.time() > DEADLINE:
                raise Stop("deadline")
            if it[0] % 10 == 0:
                b_ = bits(Ff, unpack(arm, x), WF)
                hist.append(f"{it[0]}: {b_:.4f}")
                print(f"  {arm} {hist[-1]} ({time.time() - t0:.0f}s)", flush=True)
                if b_ < best[0] - 1e-5:
                    best[:] = [b_, x.copy(), it[0]]
                elif it[0] - best[2] >= 30:
                    raise Stop("early stopping (dev 0-999)")

        stop = "iteration cap"
        try:
            r_ = minimize(lambda x: fg(arm, x, Fr, WF), x0, jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 300, "maxcor": 20})
            stop = str(r_.message)
        except Stop as s_:
            stop = str(s_)
        np.save(f"runs/explore/gen003-{arm}.npy", best[1])
        res["arms"][arm] = {"dev_bits": best[0], "params": n, "best_iter": best[2], "stop": stop, "trajectory": hist,
                            "seconds": time.time() - t0, "complete": stop != "deadline", "theta_norm": float(np.linalg.norm(best[1])), "lambda": {k: float(os.environ.get(f"GEN003_LAMBDA_{k}", LAMBDA)) for k in ARMS[arm]}, "train_sentences": NRO, "init": INIT}
        save()
        print(f"{arm}: dev {best[0]:.4f} ({stop}; {time.time() - t0:.0f}s)", flush=True)

elif STAGE == "head2":  # H2xa: learn head 2's addressing (M, qb; band biases fixed) through the frozen readout
    arm, src = "H2xa", "H2x"
    th = theta(src)
    Fr, Ff = F_ro(), F_fit()
    MASK = G["MASK"]
    tok = np.concatenate([np.asarray(x, dtype=np.int64) for x in SRC["ro"]])
    off = np.r_[0, np.cumsum([len(x) for x in SRC["ro"]])].astype(np.int64)
    step = qlm.AttentionStep(EMB, G["EQ"], tok, off, DATA["ro"]["cur"], (1, 3, 7), values=np.ascontiguousarray(th["V2"]))
    p2_0 = p_head2(pF)
    assert float(np.abs(np.asarray(step.read(p2_0)) - Fr["A2"] @ th["V2"]).max()) < 1e-10, "native head-2 read = numpy"
    th1 = {k: v for k, v in th.items() if k != "V2"}
    Xb, Xbd = X_of(Fr, th1), X_of(Ff, th1)

    def sub(x):
        q = p2_0.copy()
        q[MASK] = x
        return q

    def f_g(x):
        q = sub(x)
        X = Xb.copy()
        X[:, D:2 * D] += np.asarray(step.read(q))
        f, g = qlm.linear_nll_grad_input(np.ascontiguousarray(X), DATA["ro"]["y"], np.ascontiguousarray(WF), D, 2 * D)
        return f, np.asarray(step.grad(q, np.ascontiguousarray(np.asarray(g))))[MASK]

    def dev(q):
        al2, _ = attend_np(DATA["fit"], *split(q))
        A2 = sp.csr_matrix((al2, (DATA["fit"]["pos"], DATA["fit"]["k"])), shape=(DATA["fit"]["n"], V + 2))
        X = Xbd.copy()
        X[:, D:2 * D] += A2 @ th["V2"]
        return float(qlm.linear_nll_grad_input(np.ascontiguousarray(X), DATA["fit"]["y"], np.ascontiguousarray(WF), 0, 0)[0] / np.log(2))

    t0 = time.time()
    best = [dev(p2_0), p2_0.copy(), 0]
    hist, it = [f"0: {best[0]:.4f}"], [0]
    print("H2xa start", hist[0], flush=True)

    class Stop(Exception):
        pass

    def cb(x):
        it[0] += 1
        if time.time() > DEADLINE:
            raise Stop("deadline")
        if it[0] % 5 == 0:
            b_ = dev(sub(x))
            hist.append(f"{it[0]}: {b_:.4f}")
            print(f"  H2xa {hist[-1]} ({time.time() - t0:.0f}s)", flush=True)
            if b_ < best[0] - 1e-5:
                best[:] = [b_, sub(x).copy(), it[0]]
            elif it[0] - best[2] >= 20:
                raise Stop("early stopping (dev 0-999)")

    stop = "iteration cap"
    try:
        minimize(f_g, p2_0[MASK], jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 100, "maxcor": 20})
    except Stop as s_:
        stop = str(s_)
    np.save(f"runs/explore/gen003-{arm}-p2.npy", best[1])
    res["arms"][arm] = {"dev_bits": best[0], "from": src, "params_learned": int(MASK.sum()), "best_iter": best[2], "stop": stop,
                        "trajectory": hist, "seconds": time.time() - t0, "complete": stop != "deadline",
                        "what": "H2x's tables and second-pass transform, head 2's addressing learned (M, qb; band biases fixed)"}
    save()
    print(f"{arm}: dev {best[0]:.4f} ({stop})", flush=True)

elif STAGE == "refit":
    arm = ARGS[0]
    th = theta(arm)
    X = X_of(F_ro(), th)
    W, _, _, rec = pread.fit_grouped_native(qlm, X, DATA["ro"]["y"], V1, G["LR"], 1e-5, W0c=pread.to_collapsed(WF, DATA["ro"]["y"], V1),
                                            partial=True, deadline=DEADLINE)
    np.save(f"runs/explore/gen003-{arm}+R-W.npy", W)
    out = {"dev_bits": bits(F_fit(), th, W), "complete": rec["complete"], "iterations": rec["iterations"], "seconds": rec["seconds"],
           "stop": rec.get("stop"), "params": res["arms"].get(arm, {}).get("params", 0)}
    res["arms"][f"{arm}+R"] = out
    save()
    print(f"{arm}+R: dev {out['dev_bits']:.4f}; complete {out['complete']}; {out['seconds']:.0f}s", flush=True)

elif STAGE == "eval":
    import gen002_audit as g2a

    vocab = open(os.path.join(FRCK, "vocab.txt")).read().splitlines()
    index = {w: i for i, w in enumerate(vocab)}
    counts = np.zeros(V1)
    for l in open("data/ts/dev.txt").read().splitlines()[:5000]:
        for w in l.split():
            if w in index:
                counts[index[w]] += 1
    stop_ = set("the a an and to was he she it they his her of in on with for that is at as but so had said one day".split())
    content = set([int(i) for i in np.argsort(-counts) if i < V and vocab[i].isalpha() and vocab[i] not in stop_ and counts[i] >= 3][:2000])
    Ff = F_fit()
    d_ = Ff["d"]
    yq = Ff["y"][d_["pos"]]
    hit = (d_["k"] == yq) & np.isin(yq, list(content))
    ev = np.unique(d_["pos"][hit])
    last = {}
    for pp, kn in zip(d_["pos"][hit], Ff["kn"][hit]):
        last[pp] = max(last.get(pp, -1), kn)
    jn = np.asarray([last[p] for p in ev])
    wy = np.bincount(d_["pos"][hit], Ff["al"][hit], minlength=d_["n"])[ev]
    arms = [a for a in res["arms"] if a == "A" or os.path.exists(f"runs/explore/gen003-{a.split('+')[0]}.npy")]
    arms = [a for a in arms if not a.endswith("+R") or os.path.exists(f"runs/explore/gen003-{a}-W.npy")]
    arms = [a for a in arms if p2_of(a) is None]  # H2xa (learned head-2 addressing) is measured by dev and story bits only
    for arm in arms:
        th, W = theta(arm), readout(arm)
        X = X_of(Ff, th)
        Vt = EMB + th.get("dV", 0)
        y = Ff["y"][ev]
        lp = lambda Z: (Z[np.arange(len(Z)), y] - np.logaddexp.reduce(Z, axis=1)) / np.log(2)  # noqa: E731
        rank = lambda Z: (Z > Z[np.arange(len(Z)), y][:, None]).sum(1) + 1  # noqa: E731
        Xe = X[ev]
        Zn = Xe @ W[:-1] + W[-1]
        Xo = Xe.copy()
        Xo[:, D:2 * D] = Vt[y] + (Ff["Hn"][jn] @ th["U"] if "U" in th else 0) + (Ff["X0"][jn, D:] @ th["Ux"] if "Ux" in th else 0) + (th["V2"][y] if "V2" in th else 0) + (th["V3"][y] if "V3" in th else 0)
        Xo[:, 2 * D + 32:] = (TP[y] - K4MU) * K4S
        Zo = Xo @ W[:-1] + W[-1]
        col = W[D:2 * D, y].T - W[D:2 * D, :V].mean(1)
        Xa = Xo.copy()
        Xa[:, D:2 * D] = col / np.linalg.norm(col, axis=1, keepdims=True) * np.linalg.norm(Xo[:, D:2 * D], axis=1, keepdims=True)
        Za = Xa @ W[:-1] + W[-1]
        # the read pathway alone for a read of w (GEN-002 B): rank of w itself
        ws = sorted(content)
        zr = Vt[ws] @ W[D:2 * D] + ((TP[ws] - K4MU) * K4S) @ W[2 * D + 32:2 * D + 64]
        zr[:, V] = -np.inf
        rr = (zr > zr[np.arange(len(ws)), ws][:, None]).sum(1) + 1
        res["arms"][arm]["copy_events_dev"] = {
            "events": int(len(ev)), "route_weight_on_y_mean": float(wy.mean()),
            "bits_route": float(-lp(Zn).mean()), "rank_route_median": float(np.median(rank(Zn))),
            "bits_oracle_addressing": float(-lp(Zo).mean()), "rank_oracle_addressing_median": float(np.median(rank(Zo))),
            "bits_oracle_addressing_aligned_value": float(-lp(Za).mean()),
            "read_pathway_rank_of_itself_median": float(np.median(rr)), "read_pathway_rank_top10": float((rr <= 10).mean())}
        # binding minimal pairs and contextual identity
        sens, corr, ident = [], [], []
        for oi, o in enumerate(g2a.OBJS):
            for a1, a2 in g2a.ATTRS:
                for i, n1 in enumerate(g2a.NAMES):
                    n2 = g2a.NAMES[(i + 1 + oi) % len(g2a.NAMES)]
                    dd = {}
                    for q in (n1, n2):
                        toks = f"{n1} had a {a1} {o} and {n2} had a {a2} {o} , and {q} played with the".split()
                        seq = [index[w] for w in toks] + [V]
                        Fb = frame(pairs([seq]), [seq], pF)
                        Xb = X_of(Fb, th)
                        z = Xb[len(toks)] @ W[:-1] + W[-1]
                        dd[q] = z[index[a1]] - z[index[a2]]
                        corr.append((z[index[a1]] > z[index[a2]]) == (q == n1))
                        if q == n1:
                            j1, j2 = toks.index(o), len(toks) - 1 - toks[::-1].index(o)
                            vj = lambda j: Vt[seq[j]] + (Fb["Hn"][j + 1] @ th["U"] if "U" in th else 0) + (Fb["X0"][j + 1, D:] @ th["Ux"] if "Ux" in th else 0)  # noqa: E731
                            ident.append(float(np.linalg.norm(vj(j1) - vj(j2)) / np.linalg.norm(vj(j1))))
                    sens.append(dd[n1] - dd[n2])
        res["arms"][arm]["binding"] = {"pairs": len(sens), "sensitivity_nats_mean": float(np.mean(sens)), "sensitivity_sd": float(np.std(sens)),
                                       "attribute_correct": float(np.mean(corr)),
                                       "contextual_identity_rel_value_difference_median": float(np.median(ident))}
        print(arm, json.dumps({k: res["arms"][arm][k] for k in ("dev_bits", "copy_events_dev", "binding")}), flush=True)
        save()
    if "--select" in ARGS and not res.get("select_read_at"):
        res["select_read_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        Fs = frame(DATA["sel"], SRC["sel"], pF, H1RAW["sel"])
        base = tok_bits(Fs, {}, WF)
        story = np.repeat(np.arange(len(SRC["sel"])), [len(s) for s in SRC["sel"]])
        sid = np.array([int(x) for x in open("data/ts/dev.txt.story")][1000:1000 + len(SRC["sel"])])[story]
        _, inv = np.unique(sid, return_inverse=True)
        B_ = np.random.default_rng(0).integers(0, inv.max() + 1, size=(10000, inv.max() + 1))
        for arm in arms:
            tb = tok_bits(Fs, theta(arm), readout(arm))
            dlt = tb - base
            S_, C_ = np.bincount(inv, dlt), np.bincount(inv)
            bs_ = S_[B_].sum(1) / C_[B_].sum(1)
            res["arms"][arm]["select_bits"] = float(tb.mean())
            res["arms"][arm]["select_minus_A"] = [float(dlt.mean()), float(np.quantile(bs_, 0.025)), float(np.quantile(bs_, 0.975))]
            print(arm, "select", res["arms"][arm]["select_bits"], res["arms"][arm]["select_minus_A"], flush=True)
        save()
