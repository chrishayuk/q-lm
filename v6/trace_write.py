"""TRACE-WRITE / TRACE-RENAME (2026-12-08 evening). Instead of regressing the whole next register vector (GRAPH-PRE-05T),
the next step is decomposed into
  WHICH node changes (destination register), WHICH operation (ADD / SUB / a nested call's literal WRITE / HALT),
  WHICH operands (source registers), and the VALUE, which is not predicted: the exact executor computes it (a + b, a - b).
The traces are qlm.capabilities.trace_call records of the frozen MID-CURRICULUM-001 library. Every APPLY step is one
`APPLY OP dest a b`, and its write equals a + b or a - b exactly on 2468 / 2468 checked steps.

Model: one conditional logit over the candidate instructions of a step, all APPLY (op, d, a, b) plus WRITE(d) plus HALT.
Each candidate is scored by w . phi(candidate). Fitting is convex (penalised NLL, L-BFGS): allowed statistical learning,
with no credit through another component.

INDEX-FREE features: a register enters only through what it holds and what happened to it, never through its number.
  node phi_j   value == 0 / == 1 / < 0, signed log1p, equals its initial value, initial value nonzero; written at t-1 / t-2,
               read at t-1, write count / steps, never written, steps since its last write
  candidate    op one-hot; d == a, d == b, a == b; the same instruction as at t-1 / t-2 / t-3, used before (count);
               RESULT features from the exact executor: result == 0, < 0, equals another register's value, equals d's
               current value (no change)
  HALT         last result == 0, last result equals another register, equal-value register pairs, t == 0, loop signature
  WRITE        phi_d (a nested call's result: its value is not computable here, so it is the INVOKE case, counted apart)
Feature sets (the controls):
  FULL     everything above
  PERIOD   only the repetition features (same as t-1 / t-2 / t-3, used before) and block indicators: it can only
           continue a loop pattern, so it reveals position, not state. It is the "merely the next instruction" control.
  NOVALUE  FULL without value-dependent features (node values, result features, equal-value pairs): structure only
  NOREL    FULL without the operand-relative features (TRACE-REL): each candidate operand's identity with the destination
           and operands of the last two instructions (index-free relations, no values)
Accuracy is also split by first step (no history: the instruction can only come from priors, since the program text is
not an input) and later steps.
RENAME: an INDEX-BASED comparator (multinomial logistic on the padded raw state and the last destination's one-hot,
predicting the destination's INDEX) is trained on the original registers and tested with every test run's registers
randomly permuted. The index-free model is invariant by construction; its permuted results are computed, not assumed.

Splits (one model shared across programs in all of them):
  runs    70/30 runs within every program (unseen inputs)
  lopo    leave one program out (unseen programs), every traceable program in turn
  lofo    leave one family out (arithmetic / logic / program; graph and sequence cannot be traced: memory reads raise)
Statistics are paired at the PROGRAM level: per-program accuracy differences between models, mean ± s.e.m. over
programs, and a Wilcoxon signed-rank test. Steps are never treated as independent.
    python3 v6/trace_write.py [--runs 24] [--maxarg 12] [--seed 0]   -> $GP_OUT/trace-write.json"""
import argparse, json, os, sys
import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from qlm import capabilities as C

ap = argparse.ArgumentParser(); ap.add_argument("--runs", type=int, default=24); ap.add_argument("--maxarg", type=int, default=12)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--lam", type=float, default=1e-2)
ap.add_argument("--lib", default=os.path.expanduser("~/chris-source/qlm/crates/qlm-synth/tests/fixtures/curriculum001-library.json"))
A = ap.parse_args()
B = dict(result_bits=4096, work_bits=8192, store_bits=1 << 16, trace_bits=1 << 26)
OPS = ("ADD", "SUB")


def parse(instr):
    p = instr.split()
    if p[0] == "APPLY":
        return ("APPLY", p[1], int(p[2][1:]), int(p[3][1:]), int(p[4][1:]))
    if p[0] == "WRITE":
        return ("WRITE", None, int(p[1][1:]), None, None)
    return ("HALT", None, None, None, None)


def collect(lib):
    rng = np.random.default_rng(A.seed); T = {}; skipped = {}
    for name, cap in sorted(lib.items()):
        op = cap["operation"]; e = json.dumps(op); k = len(op["interface"]["inputs"]); runs = []; seen = set()
        for _ in range(A.runs * 4):
            args = tuple(int(x) for x in rng.integers(0, A.maxarg + 1, k))
            if args in seen:
                continue
            seen.add(args)
            try:
                t = C.trace_call(e, list(args), 1 << 16, **B)
            except Exception as ex:
                skipped[name] = str(ex); break
            if t["status"] != "halted":
                continue
            runs.append({"initial": list(t["initial"]), "instr": [parse(r["instr"]) for r in t["records"]],
                         "writes": [r["writes"] for r in t["records"]], "final": list(t["final"])})
            if len(runs) == A.runs:
                break
        if len(runs) >= 4:
            T[name] = runs
    return T, skipped


# ---------------------------------------------------------------- features (index-free)
NODE = 12


def node_feats(S, init, hist_w, hist_r, i):
    R = len(S); F = np.zeros((R, NODE), np.float32)
    for j in range(R):
        v = S[j]; ws = [t for t, d in enumerate(hist_w) if d == j]
        F[j] = [v == 0, v == 1, v < 0, np.sign(v) * np.log1p(abs(v)), v == init[j], init[j] != 0,
                bool(hist_w) and hist_w[-1] == j, len(hist_w) > 1 and hist_w[-2] == j,
                bool(hist_r) and j in hist_r[-1], len(ws) / (i + 1), not ws, min(i - ws[-1], 8) / 8 if ws else 1.0]
    return F


VALUE_NODE = [0, 1, 2, 3, 4]            # node features that depend on register values
NREL = 19                               # operand-relative: (d, a, b) x (d', a', b') of the last two instructions, op == last op
NA = 3 * NODE + 2 + 3 + 4 + 4 + NREL    # APPLY block
NW = 1 + NODE                           # WRITE block
NH = 6                                  # HALT block
DIM = 2 + NA + NW + NH                  # + two block indicators (APPLY, WRITE); HALT has its own indicator inside NH


def step_candidates(run, i):
    """Candidates and features for predicting instruction i from the state before it. Returns (cands, X, true_index)."""
    S = list(run["initial"]); hist_w, hist_r, hist_i = [], [], []
    for t in range(i):
        ins = run["instr"][t]
        for site, v in run["writes"][t]:
            S[int(site[1:])] = v
        hist_w.append(ins[2]); hist_r.append({ins[3], ins[4]} if ins[0] == "APPLY" else set()); hist_i.append(ins)
    R = len(S); init = run["initial"]; F = node_feats(S, init, hist_w, hist_r, i)
    used = {}
    for ins in hist_i:
        used[ins] = used.get(ins, 0) + 1
    vals = np.array(S)
    cands, X = [], []
    for op in OPS:
        for d in range(R):
            for a in range(R):
                for b in range(R):
                    c = ("APPLY", op, d, a, b); r = S[a] + S[b] if op == "ADD" else S[a] - S[b]
                    x = np.zeros(DIM, np.float32); x[0] = 1; o = 2
                    x[o:o + NODE] = F[d]; x[o + NODE:o + 2 * NODE] = F[a]; x[o + 2 * NODE:o + 3 * NODE] = F[b]; o += 3 * NODE
                    x[o + OPS.index(op)] = 1; o += 2
                    x[o:o + 3] = [d == a, d == b, a == b]; o += 3
                    x[o:o + 4] = [len(hist_i) > 0 and hist_i[-1] == c, len(hist_i) > 1 and hist_i[-2] == c,
                                  len(hist_i) > 2 and hist_i[-3] == c, min(used.get(c, 0), 4) / 4]; o += 4
                    others = np.delete(vals, d)
                    x[o:o + 4] = [r == 0, r < 0, bool((others == r).any()), r == S[d]]; o += 4
                    for lag in (1, 2):
                        if len(hist_i) >= lag and hist_i[-lag][0] == "APPLY":
                            q = hist_i[-lag]
                            x[o:o + 9] = [u == v for u in (d, a, b) for v in (q[2], q[3], q[4])]
                        o += 9
                    x[o] = bool(hist_i) and hist_i[-1][0] == "APPLY" and hist_i[-1][1] == op
                    cands.append(c); X.append(x)
    for d in range(R):
        c = ("WRITE", None, d, None, None); x = np.zeros(DIM, np.float32); x[1] = 1
        o = 2 + NA; x[o] = 1; x[o + 1:o + 1 + NODE] = F[d]; cands.append(c); X.append(x)
    c = ("HALT", None, None, None, None); x = np.zeros(DIM, np.float32); o = 2 + NA + NW
    last = run["writes"][i - 1][0][1] if i and run["writes"][i - 1] else None
    eq_pairs = sum(int(vals[p] == vals[q]) for p in range(R) for q in range(p + 1, R))
    x[o:o + NH] = [1, last == 0 if last is not None else 0,
                   bool(last is not None and (np.delete(vals, hist_w[-1]) == last).any()) if hist_w else 0,
                   eq_pairs / R, i == 0, len(hist_i) > 1 and hist_i[-1] == hist_i[-2]]
    cands.append(c); X.append(x)
    true = run["instr"][i]
    return cands, np.array(X), cands.index(true)


def masks():
    full = np.ones(DIM, bool)
    period = np.zeros(DIM, bool); period[[0, 1]] = True; o = 2 + 3 * NODE + 2 + 3; period[o:o + 4] = True
    period[2 + NA] = True; period[2 + NA + NW] = True; period[2 + NA + NW + 4:2 + NA + NW + 6] = True
    novalue = full.copy()
    for blk in range(3):
        for k in VALUE_NODE:
            novalue[2 + blk * NODE + k] = False
    o = 2 + 3 * NODE + 2 + 3 + 4; novalue[o:o + 4] = False
    for k in VALUE_NODE:
        novalue[2 + NA + 1 + k] = False
    novalue[2 + NA + NW + 1:2 + NA + NW + 4] = False
    norel = full.copy(); o = 2 + 3 * NODE + 2 + 3 + 4 + 4; norel[o:o + NREL] = False
    return {"FULL": full, "PERIOD": period, "NOVALUE": novalue, "NOREL": norel}


# ---------------------------------------------------------------- conditional logit
def fit(steps, mask):
    Xs = [X[:, mask] for X, _ in steps]; ys = [y for _, y in steps]; d = int(mask.sum())
    Xc = np.vstack(Xs).astype(np.float64); off = np.r_[0, np.cumsum([len(X) for X in Xs])]; yi = off[:-1] + np.array(ys)

    starts = off[:-1]; seg = np.repeat(np.arange(len(Xs)), np.diff(off)); Xt = Xc[yi]

    def f(w):
        z = Xc @ w; m = np.maximum.reduceat(z, starts); e = np.exp(z - m[seg]); s_ = np.add.reduceat(e, starts)
        p = e / s_[seg]; n = len(Xs)
        out = float(np.sum(m + np.log(s_) - z[yi])) / n
        g = (Xc.T @ p - Xt.sum(0)) / n
        return out + 0.5 * A.lam * w @ w, g + A.lam * w
    r = minimize(f, np.zeros(d), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    w = np.zeros(DIM); w[mask] = r.x
    return w


def predict(steps, w):
    return [int(np.argmax(X @ w)) for X, _ in steps]


# ---------------------------------------------------------------- data per run, evaluation
def build(T):
    D = {}
    for name, runs in T.items():
        D[name] = []
        for ri, run in enumerate(runs):
            D[name].append([step_candidates(run, i) for i in range(len(run["instr"]))])
    return D


def evaluate(steps_meta, w):
    """steps_meta: list of (name, cands, X, y). Per program: instruction accuracy, component accuracies, exact next state."""
    per = {}
    for name, cands, X, y in steps_meta:
        k = int(np.argmax(X @ w)); p, t = cands[k], cands[y]
        r = per.setdefault(name, {"n": 0, "instr": 0, "dest": 0, "op": 0, "state": 0, "kind": {}})
        r["n"] += 1; ok = p == t; r["instr"] += ok
        r["op"] += (p[0], p[1]) == (t[0], t[1]); r["dest"] += p[2] == t[2]
        # exact next state: the executor computes APPLY values exactly, so the state is right iff the instruction is right
        # (or a different instruction writes the same value to the same register); a WRITE is right only if its literal is
        # supplied, i.e. never here
        r["state"] += ok and t[0] != "WRITE"
        kd = r["kind"].setdefault(t[0], [0, 0]); kd[0] += 1; kd[1] += ok
        first = X[:, 2 + NA + NW + 4].max() > 0   # the HALT block's "t == 0" feature
        kd = r["kind"].setdefault("first" if first else "later", [0, 0]); kd[0] += 1; kd[1] += ok
    return per


def flatten(D, names, runs_sel=None):
    out = []
    for n in names:
        for ri, steps in enumerate(D[n]):
            if runs_sel is not None and ri not in runs_sel[n]:
                continue
            for cands, X, y in steps:
                out.append((n, cands, X, y))
    return out


def summary(per):
    tot = {k: sum(r[k] for r in per.values()) for k in ("n", "instr", "dest", "op", "state")}
    kinds = {}
    for r in per.values():
        for k, (n, c) in r["kind"].items():
            kinds.setdefault(k, [0, 0]); kinds[k][0] += n; kinds[k][1] += c
    prog = {n: r["instr"] / r["n"] for n, r in per.items()}
    return {"steps": tot["n"], **{k: tot[k] / tot["n"] for k in ("instr", "dest", "op", "state")},
            "by_kind": {k: [n, c / n] for k, (n, c) in kinds.items()},
            "program_mean_instr": float(np.mean(list(prog.values()))), "per_program_instr": prog}


def paired(a, b):
    """Per-program instruction accuracy, model a minus model b: mean ± sem, Wilcoxon p (two-sided), wins/ties/losses."""
    ks = sorted(set(a) & set(b)); d = np.array([a[k] - b[k] for k in ks])
    nz = d[d != 0]
    p = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else None
    return {"programs": len(ks), "mean_diff": float(d.mean()), "sem": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
            "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum()), "wilcoxon_p": p}


def run_split(D, train, test, tag, out):
    M = masks(); res = {}
    for m, mask in M.items():
        w = fit([(X, y) for _, _, X, y in train], mask)
        res[m] = summary(evaluate(test, w))
    out[tag] = res
    f = lambda r: f"instr {r['instr']:.3f} (prog-mean {r['program_mean_instr']:.3f}) dest {r['dest']:.3f} op {r['op']:.3f} state {r['state']:.3f}"
    for m in M:
        print(f"{tag:22s} {m:8s} n {res[m]['steps']:5d} {f(res[m])} kinds " +
              " ".join(f"{k} {n}:{a:.2f}" for k, (n, a) in sorted(res[m]['by_kind'].items())), flush=True)
    for a, b in (("FULL", "PERIOD"), ("FULL", "NOVALUE"), ("FULL", "NOREL")):
        pr = paired(res[a]["per_program_instr"], res[b]["per_program_instr"]); res[f"{a}-vs-{b}"] = pr
        print(f"{tag:22s} {a} - {b}: {pr['mean_diff']:+.3f} ± {pr['sem'] or 0:.3f} over {pr['programs']} programs "
              f"(w/t/l {pr['wins']}/{pr['ties']}/{pr['losses']}, Wilcoxon p {pr['wilcoxon_p']})", flush=True)
    return res


# ---------------------------------------------------------------- RENAME: index-based comparator
def rename_test(T, train_runs, test_runs, rng):
    from sklearn.linear_model import LogisticRegression
    R = max(len(r["initial"]) for runs in T.values() for r in runs)

    def rows(name, runs, perm=False):
        X, y = [], []
        for run in runs:
            Rn = len(run["initial"]); P = rng.permutation(Rn) if perm else np.arange(Rn)   # P[old] = new index
            S = list(run["initial"]); last = None
            for i, ins in enumerate(run["instr"]):
                if ins[0] == "HALT":
                    break
                s = np.zeros(R); s[P] = S; l1 = np.zeros(R)
                if last is not None:
                    l1[P[last]] = 1
                X.append(np.r_[np.sign(s) * np.log1p(np.abs(s)), l1]); y.append(P[ins[2]])
                for site, v in run["writes"][i]:
                    S[int(site[1:])] = v
                last = ins[2]
        return X, y
    Xtr, ytr = [], []
    for n in T:
        a, b = rows(n, [T[n][i] for i in train_runs[n]]); Xtr += a; ytr += b
    clf = LogisticRegression(max_iter=2000, C=10.0).fit(np.array(Xtr), np.array(ytr))
    out = {}
    for perm in (False, True):
        accs = {}
        for n in T:
            X, y = rows(n, [T[n][i] for i in test_runs[n]], perm)
            if X:
                accs[n] = float((clf.predict(np.array(X)) == np.array(y)).mean())
        out["permuted" if perm else "original"] = {"dest_acc_program_mean": float(np.mean(list(accs.values()))), "per_program": accs}
    return out


def permute_run(run, rng):
    R = len(run["initial"]); P = rng.permutation(R); inv = lambda j: int(P[j])
    init = [0] * R
    for j in range(R):
        init[P[j]] = run["initial"][j]
    instr = [(i[0], i[1], inv(i[2]) if i[2] is not None else None, inv(i[3]) if i[3] is not None else None,
              inv(i[4]) if i[4] is not None else None) for i in run["instr"]]
    writes = [[(f"r{inv(int(s[1:]))}", v) for s, v in w] for w in run["writes"]]
    return {"initial": init, "instr": instr, "writes": writes, "final": None}


if __name__ == "__main__":
    lib = json.load(open(A.lib))["capabilities"]; T, skipped = collect(lib); rng = np.random.default_rng(A.seed + 1)
    names = sorted(T); fam = lambda n: n.split(".")[0]
    print(f"{len(T)} traceable programs ({sum(len(v) for v in T.values())} runs, "
          f"{sum(len(r['instr']) for v in T.values() for r in v)} steps); untraceable: {skipped}", flush=True)
    D = build(T); out = {"programs": {n: {"runs": len(T[n]), "mean_steps": float(np.mean([len(r["instr"]) for r in T[n]]))} for n in names},
                         "untraceable": skipped}
    # runs split
    tr_sel, te_sel = {}, {}
    for n in names:
        p = np.random.default_rng(A.seed + 2).permutation(len(T[n])); k = int(0.7 * len(T[n]))
        tr_sel[n], te_sel[n] = set(p[:k].tolist()), set(p[k:].tolist())
    train, test = flatten(D, names, tr_sel), flatten(D, names, te_sel)
    run_split(D, train, test, "runs (unseen inputs)", out)
    # RENAME: index-free model on permuted test runs (recomputed features), and the index-based comparator
    Tp = {n: [permute_run(T[n][i], rng) if i in te_sel[n] else T[n][i] for i in range(len(T[n]))] for n in names}
    Dp = build({n: [Tp[n][i] for i in range(len(Tp[n]))] for n in names})
    w = fit([(X, y) for _, _, X, y in train], masks()["FULL"])
    out["rename"] = {"index_free_FULL_original": summary(evaluate(test, w)),
                     "index_free_FULL_permuted": summary(evaluate(flatten(Dp, names, te_sel), w)),
                     "index_based_dest": rename_test(T, tr_sel, te_sel, np.random.default_rng(A.seed + 4))}
    r = out["rename"]
    print(f"RENAME index-free FULL instr: original {r['index_free_FULL_original']['instr']:.3f}, permuted "
          f"{r['index_free_FULL_permuted']['instr']:.3f} | index-based destination: original "
          f"{r['index_based_dest']['original']['dest_acc_program_mean']:.3f}, permuted {r['index_based_dest']['permuted']['dest_acc_program_mean']:.3f} "
          f"(index-free dest: {r['index_free_FULL_original']['dest']:.3f} / {r['index_free_FULL_permuted']['dest']:.3f})", flush=True)
    # leave one program out: one fit per held-out program, pooled per-program results
    lopo = {m: {} for m in masks()}; lopo_full = {m: {} for m in masks()}
    for n in names:
        tr = flatten(D, [x for x in names if x != n]); te = flatten(D, [n])
        for m, mask in masks().items():
            per = evaluate(te, fit([(X, y) for _, _, X, y in tr], mask)); lopo_full[m].update(per)
    out["lopo"] = {m: summary(lopo_full[m]) for m in masks()}
    for m in masks():
        s = out["lopo"][m]
        print(f"{'lopo (unseen programs)':22s} {m:8s} n {s['steps']:5d} instr {s['instr']:.3f} (prog-mean {s['program_mean_instr']:.3f}) "
              f"dest {s['dest']:.3f} op {s['op']:.3f} state {s['state']:.3f} kinds " +
              " ".join(f"{k} {n_}:{a:.2f}" for k, (n_, a) in sorted(s['by_kind'].items())), flush=True)
    for a, b in (("FULL", "PERIOD"), ("FULL", "NOVALUE"), ("FULL", "NOREL")):
        pr = paired(out["lopo"][a]["per_program_instr"], out["lopo"][b]["per_program_instr"]); out["lopo"][f"{a}-vs-{b}"] = pr
        print(f"{'lopo (unseen programs)':22s} {a} - {b}: {pr['mean_diff']:+.3f} ± {pr['sem'] or 0:.3f} over {pr['programs']} programs "
              f"(w/t/l {pr['wins']}/{pr['ties']}/{pr['losses']}, Wilcoxon p {pr['wilcoxon_p']})", flush=True)
    # leave one family out
    out["lofo"] = {}
    for f_ in sorted({fam(n) for n in names}):
        te_n = [n for n in names if fam(n) == f_]; tr_n = [n for n in names if fam(n) != f_]
        if tr_n and te_n:
            run_split(D, flatten(D, tr_n), flatten(D, te_n), f"lofo {f_} ({len(te_n)})", out["lofo"])
    os.makedirs(os.environ.get("GP_OUT", "runs/graphpre"), exist_ok=True)
    json.dump(out, open(os.path.join(os.environ.get("GP_OUT", "runs/graphpre"), "trace-write.json"), "w"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
