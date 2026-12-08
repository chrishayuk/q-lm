"""EXPLORATORY (2026-12-06, QLM-BND-005): the distance-aware story read (v6/hist.py), fitted WITH the INT block
downstream, and cooperatively with INT and the readout.

Base: H2xL+R (frozen tables), BND-001's PREV table VP (frozen), the INT block (v6/block2.py, blk001-INT, with its fixed
standardisation blk001-norm). State: x = [e(cur) | r + hist read | H1 | K4]; INT adds ((sP)*(sR))O to [e(cur) | r];
the readout decodes. Credit for the read's parameters is the chain rule through INT's bilinear form and the readout
(both frozen for that step, or fitted jointly when "INT" is among the groups).
Groups: Q, K (PQC addressing), U, beta (distance preference of the addressing), M (per-distance value maps),
T (per-distance state transitions), INT (the block's P, R, O).
Training sentences 0-29,999 (continuous by data/ts/train.txt.story), early stopping on dev 0-999 (every 5 iterations,
stop after 20 without improvement). Select and confirm5 are not read.

    python3 v6/bnd005.py fit NAME --groups Q,K,U,beta,M [--from STATE.npz | --pqc PQC.npy] [--win 3] [--minutes N]
    python3 v6/bnd005.py refit NAME --from STATE.npz [--minutes N]      (readout refit at STATE's states -> NAME)
    python3 v6/bnd005.py eval STATE.npz                                   (dev bits by class)
States: runs/explore/bnd005-NAME.npz (every parameter of the read, INT and the readout, so generation needs one file).
Prototype status: experiment harness."""
import argparse, json, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=("fit", "refit", "eval"))
ap.add_argument("name")
ap.add_argument("--groups", default="Q,K,U,beta,M")
ap.add_argument("--from", dest="src", default=None)
ap.add_argument("--pqc", default="runs/explore/bnd002-PQC@H2xLR.npy")
ap.add_argument("--win", type=int, default=3)
ap.add_argument("--minutes", type=float, default=60.0)
ap.add_argument("--lam", type=float, default=1e-6)
ap.add_argument("--no-int", action="store_true", help="without the INT block (the first block alone)")
ap.add_argument("--slice", default="0:30000", help="training sentences A:B (the readout and INT were fitted on 0:30000; a read "
                "fitted through them on the same sentences overfits their residuals at once, so fit it on other sentences)")
ap.add_argument("--prep-only", action="store_true", help="refit: build and cache the training design matrix, then stop "
                "(its own budget: preparation never spends the fit's --minutes)")
ap.add_argument("--checkpoint-minutes", type=float, default=0.0, help="refit: save the iterate every N minutes "
                "(runs/explore/bnd005-NAME.ckpt.npz; 0 = never)")
ap.add_argument("--resume", action="store_true", help="refit: start from NAME's checkpoint (L-BFGS memory restarts)")
ap.add_argument("--max-iter", type=int, default=0, help="refit: stop at this TOTAL iteration count (resumed runs included); 0 = the fitter's default. For matched-iteration comparisons")
A = ap.parse_args()
import gen003 as G3  # noqa: E402  (changes directory to the repository root)
import block2 as K2  # noqa: E402
import hist as H  # noqa: E402

qlm, D, V = G3.qlm, G3.D, G3.V
BASE = "H2xL+R"
TH = G3.theta(BASE)
VP = np.load("runs/explore/bnd001-PREV@H2xLR.npy").reshape(V + 2, D)
NORM = np.load("runs/explore/blk001-norm.npz")
MU, SD = NORM["mu"], NORM["sd"]
vocab = open(os.path.join(G3.FRCK, "vocab.txt")).read().splitlines()
FUNC = set("the a an and to was he she it they of in his her said is with on for that had were at you i but so be not "
           "very then one day their them we me my up all too could would did do saw went time".split())
content = np.array([w.isalpha() and w not in FUNC for w in vocab] + [False, False])
DEADLINE = time.time() + 60 * A.minutes


def load_state(path, win):
    if path:
        z = np.load(path)
        st = {k: z[k] for k in z.files}
        assert int(st["win"]) == win, (st["win"], win)
        return st
    st = H.zeros(D, 128, win)
    xa = np.load(A.pqc)
    st["Q"], st["K"] = xa[:128 * 8].reshape(128, 8).copy(), xa[128 * 8:].reshape(D, 8).copy()
    st["INT"] = np.zeros(len(K2.init("INT"))) if A.no_int else np.load("runs/explore/blk001-INT.npy")
    st["W"] = G3.readout(BASE)
    st["win"] = np.array(win)
    return st


def stories(path, n):
    return [int(x) for x in open(path)][:n]


def classes(seqs, prev):
    """function | copy (earlier in the sentence) | cross1 (in the previous sentence) | cross2 (2+ back in the window) | new."""
    out = []
    for i, s in enumerate(seqs):
        p1 = set(seqs[prev[i, 0]]) if prev[i, 0] >= 0 else set()
        p2 = set(w for d in range(1, prev.shape[1]) if prev[i, d] >= 0 for w in seqs[prev[i, d]])
        seen = set()
        for w in s:
            out.append("function" if not content[w] else "copy" if w in seen else "cross1" if w in p1 else "cross2" if w in p2 else "new")
            seen.add(w)
    return np.array(out)


class Frame:
    def __init__(self, F, seqs, sid, win):
        self.Xb, self.y = G3.X_of(F, TH), F["y"]
        self.h = H.Hist(seqs, sid, F["X0"][:, D:], (self.Xb - MU) / SD, VP, G3.EMB, len(vocab), win)

    def state(self, st, keep=False):
        """The readout's input: the first block's state with the history read, then the INT block's output added."""
        R, c = self.h.forward(st)
        X = self.Xb.copy()
        X[:, D:2 * D] += R
        S = (X - MU) / SD
        o, ci, thi = K2.forward("INT", st["INT"], S, None, keep=True)
        X2 = X.copy()
        X2[:, :K2.DO] += o
        return (np.ascontiguousarray(X2), S, c, ci, thi) if keep else np.ascontiguousarray(X2)

    def tok_bits(self, st):
        Z = self.state(st) @ st["W"][:-1] + st["W"][-1]
        Z -= Z.max(1, keepdims=True)
        return -(Z[np.arange(len(Z)), self.y] - np.log(np.exp(Z).sum(1))) / np.log(2)

    def fg(self, st, groups):
        X2, S, c, ci, thi = self.state(st, keep=True)
        f, g = qlm.linear_nll_grad_input(X2, self.y, np.ascontiguousarray(st["W"]), 0, H.DS)
        g = np.asarray(g)
        Go = g[:, :K2.DO]
        dz = Go @ thi["O"].T
        gX = g + ((dz * ci["a2"]) @ thi["P"].T + (dz * ci["a1"]) @ thi["R"].T) / SD  # through INT's bilinear form
        out = self.h.backward(st, c, gX[:, D:2 * D], groups)
        if "INT" in groups:
            out["INT"] = K2.backward("INT", S, None, ci, thi, Go)
        return f, out


def pack(st, groups):
    return np.concatenate([np.asarray(st[k], dtype=float).ravel() for k in groups])


def unpack(st, groups, x):
    new, at = dict(st), 0
    for k in groups:
        n = st[k].size
        new[k] = x[at:at + n].reshape(st[k].shape)
        at += n
    return new


def report(name, st, hd, cls, extra):
    b = hd.tok_bits(st)
    rec = {"note": __doc__.split("\n")[0], "name": name, "dev_bits": float(b.mean()),
           "by_class": {c: float(b[cls == c].mean()) for c in ("function", "copy", "cross1", "cross2", "new")},
           "class_share": {c: float((cls == c).mean()) for c in ("function", "copy", "cross1", "cross2", "new")},
           "beta": st["beta"].tolist(), "M_norm": [float(np.linalg.norm(m)) for m in st["M"]],
           "T_norm": [float(np.linalg.norm(t)) for t in st["T"]], "win": int(st["win"]), **extra}
    json.dump(rec, open(f"docs/tables/explore/bnd005-{name}.json", "w"), indent=1)
    print(name, json.dumps({k: rec[k] for k in ("dev_bits", "by_class", "beta", "M_norm", "T_norm")}), flush=True)


def train_frame(a_, b_, win):
    """The training Frame for sentences a_:b_ (the read's states are computed from it)."""
    tr, sid_tr = G3.SRC["ro"], stories("data/ts/train.txt.story", len(G3.SRC["ro"]))
    if (a_, b_) == (0, 30000):
        return Frame(G3.F_ro(), tr, sid_tr, win)
    if b_ <= len(G3.G["e"].train):
        tr = G3.G["e"].train[a_:b_]
        sid_tr = stories("data/ts/train.txt.story", b_)[a_:]
    else:  # beyond the loaded 100k: read data/ts/train.txt (same tokenisation and vocabulary); drop OOV sentences
        import core
        END = len(core.vocab)
        lines = open("data/ts/train.txt").read().split("\n")[a_:b_]
        sids = stories("data/ts/train.txt.story", b_)[a_:]
        tr, sid_tr = [], []
        for l, s_ in zip(lines, sids):
            ws = l.split()
            if ws and all(w in core.wid for w in ws):
                tr.append([core.wid[w] for w in ws] + [END]); sid_tr.append(s_)
    return Frame(G3.frame(G3.pairs_safe(tr), tr, G3.pF), tr, sid_tr, win)


def sha_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def refit(st, hd, cls, a_, b_, win):
    """Readout refit at fixed states (convex; class A). The design matrix X (the frozen state's readout input on
    sentences a_:b_) is cached under a key of everything it depends on, so preparation is paid once; the fit's
    deadline starts after preparation; the iterate is checkpointed and a run can resume from it."""
    key = {"slice": f"{a_}:{b_}", "win": win, "from_sha256": sha_file(A.src),
           "code_sha256": {f: sha_file(os.path.join(HERE, f)) for f in ("bnd005.py", "gen003.py", "hist.py", "block2.py")},
           "inputs_sha256": {p: sha_file(p) for p in ("data/ts/train.txt", "data/ts/train.txt.story",
                                                      "runs/explore/blk001-norm.npz", "runs/explore/bnd001-PREV@H2xLR.npy")}}
    tag = hashlib_short(json.dumps(key, sort_keys=True))
    cx, cy, cm = (f"runs/explore/refit-cache-{tag}.{e}" for e in ("X.npy", "y.npy", "json"))
    t0 = time.time()
    if os.path.exists(cm) and json.load(open(cm)) == key:
        X, y = np.load(cx), np.load(cy)
        print(f"design matrix from cache {tag}: {X.shape} ({time.time() - t0:.0f}s)", flush=True)
    else:
        h = train_frame(a_, b_, win)
        X, y = h.state(st), np.asarray(h.y)
        np.save(cx, X); np.save(cy, y)
        json.dump(key, open(cm, "w"), indent=1)  # written last: a cache without its key is never used
        print(f"design matrix built and cached as {tag}: {X.shape} ({time.time() - t0:.0f}s)", flush=True)
    if A.prep_only:
        return
    deadline = time.time() + 60 * A.minutes  # the fit's own budget, from here
    start = float(hd.tok_bits(st).mean())
    ck = f"runs/explore/bnd005-{A.name}.ckpt.npz"
    V1 = G3.V1
    prior_iters, W0c = 0, G3.pread.to_collapsed(st["W"], y, V1)
    ckm = ck[:-4] + ".json"  # iterations completed before the run that writes the checkpoint
    if A.resume:
        z = np.load(ck)
        W0c = z["theta"]
        prior_iters = int(json.load(open(ckm))["iterations_before"]) + int(z["iterations"])
        print(f"resuming from {ck}: {prior_iters} iterations done", flush=True)
    json.dump({"iterations_before": prior_iters, "design_cache": tag, "from": A.src}, open(ckm, "w"))
    t1 = time.time()
    kw = {"maxiter": A.max_iter - prior_iters} if A.max_iter else {}
    if A.max_iter and A.max_iter <= prior_iters:
        raise SystemExit(f"--max-iter {A.max_iter} is not above the {prior_iters} iterations already done")
    W, _, _, rec = G3.pread.fit_grouped_native(qlm, X, y, V1, G3.G["LR"], 1e-5, W0c=W0c, partial=True, deadline=deadline, **kw,
                                               checkpoint=(ck, 60 * A.checkpoint_minutes) if A.checkpoint_minutes > 0 else None)
    if W is None:
        print(f"stopped before a first iterate ({rec.get('stop')}); nothing saved", flush=True)
        return
    st["W"] = W
    np.savez(f"runs/explore/bnd005-{A.name}.npz", **st)
    report(A.name, st, hd, cls, {"stage": "refit", "from": A.src, "start_dev_bits": start, "complete": rec["complete"],
                                 "iterations": rec["iterations"], "iterations_before_resume": prior_iters,
                                 "iterations_total": prior_iters + rec["iterations"], "seconds_fit": time.time() - t1,
                                 "seconds_prep": t1 - t0, "stop": rec.get("stop"), "train_slice": f"{a_}:{b_}",
                                 "train_positions": int(len(y)), "design_cache": tag})


def hashlib_short(s):
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def main():
    win = A.win
    tr, dv = G3.SRC["ro"], G3.SRC["fit"]
    sid_tr, sid_dv = stories("data/ts/train.txt.story", len(tr)), stories("data/ts/dev.txt.story", len(dv))
    st = load_state(A.src, win)
    for k, shp in (("KC", (H.DS, 8)), ("VC", (H.DS, D))):  # ARCH-K groups start at zero (= the source state exactly)
        if k in A.groups.split(",") and k not in st:
            st[k] = np.zeros(shp)
    hd = Frame(G3.F_fit(), dv, sid_dv, win)
    cls = classes(dv, H.story_prev(sid_dv, win))
    if A.stage == "eval":
        report(A.name, st, hd, cls, {"stage": "eval", "from": A.src})
        return
    a_, b_ = map(int, A.slice.split(":"))
    if A.stage == "refit":
        refit(st, hd, cls, a_, b_, win)
        return
    if (a_, b_) != (0, 30000):
        if b_ <= len(G3.G["e"].train):
            tr = G3.G["e"].train[a_:b_]
            sid_tr = stories("data/ts/train.txt.story", b_)[a_:]
        else:  # beyond the loaded 100k: read data/ts/train.txt (same tokenisation and vocabulary); drop OOV sentences
            import core
            END = len(core.vocab)
            lines = open("data/ts/train.txt").read().split("\n")[a_:b_]
            sids = stories("data/ts/train.txt.story", b_)[a_:]
            tr, sid_tr = [], []
            for l, s_ in zip(lines, sids):
                ws = l.split()
                if ws and all(w in core.wid for w in ws):
                    tr.append([core.wid[w] for w in ws] + [END]); sid_tr.append(s_)
        h = Frame(G3.frame(G3.pairs_safe(tr), tr, G3.pF), tr, sid_tr, win)
    else:
        h = Frame(G3.F_ro(), tr, sid_tr, win)
    print(f"train {h.h.n} positions, {len(h.h.pos)} pairs; dev {hd.h.n} positions, {len(hd.h.pos)} pairs", flush=True)
    t0 = time.time()
    start = float(hd.tok_bits(st).mean())
    if A.stage == "refit":
        X = h.state(st)
        V1 = G3.V1
        W, _, _, rec = G3.pread.fit_grouped_native(qlm, X, h.y, V1, G3.G["LR"], 1e-5, W0c=G3.pread.to_collapsed(st["W"], h.y, V1),
                                                   partial=True, deadline=DEADLINE)
        st["W"] = W
        np.savez(f"runs/explore/bnd005-{A.name}.npz", **st)
        report(A.name, st, hd, cls, {"stage": "refit", "from": A.src, "start_dev_bits": start, "complete": rec["complete"],
                                     "iterations": rec["iterations"], "seconds": time.time() - t0, "stop": rec.get("stop")})
        return
    groups = [g for g in ("Q", "K", "U", "beta", "M", "T", "KC", "VC", "INT") if g in A.groups.split(",")]
    x0 = pack(st, groups)
    if "T" in groups and not np.any(st["T"]) and groups == ["T"]:
        pass  # a zero start is a fair start for a linear map through a frozen readout

    def fg(x, fr):
        s_ = unpack(st, groups, x)
        f, gd = fr.fg(s_, groups)
        return f + 0.5 * A.lam * float((x - xref) @ (x - xref)), np.concatenate([gd[k].ravel() for k in groups]) + A.lam * (x - xref)

    xref = np.zeros_like(x0)  # the penalty pulls to zero (M = 0: no distance dependence; T = 0: no transition)
    rng = np.random.default_rng(1)
    xc = x0 + 1e-3 * rng.standard_normal(len(x0))
    f0, g0 = fg(xc, hd)
    worst = 0.0
    for i in list(np.argsort(-np.abs(g0))[:6]) + list(rng.integers(0, len(x0), 6)):
        e = np.zeros_like(xc)
        e[i] = 1e-5
        num = (fg(xc + e, hd)[0] - fg(xc - e, hd)[0]) / 2e-5
        worst = max(worst, abs(num - g0[i]) / (abs(num) + abs(g0[i]) + 1e-12))
    print(f"{A.name}: groups {groups}, {len(x0)} parameters; gradient check {worst:.1e}; start dev {start:.4f}", flush=True)
    assert worst < 1e-3, worst
    best = [start, x0.copy(), 0]
    hist_, it = [f"0: {start:.4f}"], [0]

    class Stop(Exception):
        pass

    def cb(x):
        it[0] += 1
        if time.time() > DEADLINE:
            raise Stop("deadline")
        if it[0] % 5 == 0:
            b_ = float(hd.tok_bits(unpack(st, groups, x)).mean())
            hist_.append(f"{it[0]}: {b_:.4f}")
            print(f"  {A.name} {hist_[-1]} ({time.time() - t0:.0f}s)", flush=True)
            if b_ < best[0] - 1e-5:
                best[:] = [b_, x.copy(), it[0]]
                np.savez(f"runs/explore/bnd005-{A.name}.npz", **unpack(st, groups, x))
            elif it[0] - best[2] >= 20:
                raise Stop("early stopping (dev 0-999)")

    stop = "iteration cap"
    try:
        r_ = minimize(lambda x: fg(x, h), x0, jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 300, "maxcor": 20})
        stop = str(r_.message)
    except Stop as s_:
        stop = str(s_)
    st = unpack(st, groups, best[1])
    np.savez(f"runs/explore/bnd005-{A.name}.npz", **st)
    report(A.name, st, hd, cls, {"stage": "fit", "groups": groups, "from": A.src or A.pqc, "start_dev_bits": start, "best_iter": best[2],
                                 "stop": stop, "trajectory": hist_, "gradcheck": worst, "lambda": A.lam, "params": len(x0),
                                 "seconds": time.time() - t0, "train_sentences": len(tr), "train_slice": A.slice, "int": not A.no_int})


main()
