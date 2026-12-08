"""GRAPH-PRE-05T (2026-12-08): does GRAPH-PRE-05's mechanism work on COMPUTATION? The mechanism is a closed-form (ridge)
transition from the current state and its change to the next state, scored by similarity, with next-vs-later
discrimination against controls. The sequences here are execution traces of acquired programs, not sentences.

Source: the frozen MID-CURRICULUM-001 library (an engine repository fixture, the mid-training acquisition's own output).
Traces come from engine requirement 9 (qlm.capabilities.trace_call); the research layer only turns records into state
vectors. A step's state is the register vector after the step. A nested call is one literal WRITE in the caller's trace.

Splits; the held-out unit is always a whole run:
  runs   per program: args drawn per run, runs split 70/30 by a seeded permutation; one operator per program.
  progs  pooled over programs: a program-agnostic encoding [registers padded to the widest program, per-register
         signed log1p]; programs split 70/30; one operator for all; evaluated on unseen programs.
Each test step t with t-1, t+1 and some t+k (k >= 2) in the same run gives candidates TRUE s(t+1), LATER s(t+k),
PAST s(t-1), and OTHER (a step of another test run of the same program, or of another program for progs).
Scores: cos(pred, candidate) and -|pred - candidate|, on states standardised with training statistics.
Predictors (each scored against the same candidates):
  STATE      the operator (ridge on [s_t, s_t - s_{t-1}, 1] -> s_{t+1})
  LAST       persistence: the current state itself, no operator
  POSITION   the mean training state at step index t+1 (of the program for runs; pooled for progs/family)
  SAMETRACE  the same features fitted to predict a random other step of the same run
  SHUF       the same features fitted with the training targets shuffled across rows (any structure the fit finds by
             chance in these dimensions)
Candidates: TRUE s(t+1), LATER s(t+k), PAST s(t-1), OTHER (another run / another program), and SAMEPOS: another test
run of the SAME program at the same step index t+1 (same position, different values). TRUE > SAMEPOS separates
predicting the state from identifying the next position; it is reported only where such a run exists.
Steps whose transition t -> t+1 is a nested call (one literal WRITE, inner steps untraced) are reported separately
(nest) from ordinary steps (plain).
Splits: runs (held-out runs per program), progs (held-out programs, 70/30), family (leave-one-family-out over the
name prefixes arithmetic / logic / program / graph / sequence; pooled operator, program-agnostic encoding).
Value accuracy (a state can be similar in direction and still wrong): each prediction mapped back to register values
(standardisation undone; for the pooled encoding, the signed log1p undone), rounded to integers, against the true next
state: exact (every register right), per-register exact rate, and mean absolute error in register units.
States come from the records only: initial registers plus each step's writes (asserted equal to final).
    python3 v6/graphpre05t.py [--runs 40] [--maxarg 12] [--seed 0]   -> $GP_OUT/pre05t.json"""
import argparse, json, os, sys
import numpy as np
from qlm import capabilities as C

ap = argparse.ArgumentParser(); ap.add_argument("--runs", type=int, default=40); ap.add_argument("--maxarg", type=int, default=12)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--minlen", type=int, default=6)
ap.add_argument("--lib", default=os.path.expanduser("~/chris-source/qlm-d8-main/crates/qlm-synth/tests/fixtures/curriculum001-library.json"))
A = ap.parse_args()
B = dict(result_bits=4096, work_bits=8192, store_bits=1 << 16, trace_bits=1 << 26)
WORK = 1 << 16
KINDS = ("TRUE", "LATER", "PAST", "OTHER")


def traces(lib):
    rng = np.random.default_rng(A.seed); out = {}
    for name, cap in sorted(lib.items()):
        op = cap["operation"]; e = json.dumps(op); n_in = len(op["interface"]["inputs"]); runs = []
        for _ in range(A.runs * 3):
            args = [int(x) for x in rng.integers(0, A.maxarg + 1, n_in)]
            try:
                t = C.trace_call(e, args, WORK, **B)
            except Exception:
                continue
            if t["status"] != "halted" or len(t["records"]) < A.minlen:
                continue
            regs = list(t["initial"]); S = [list(regs)]; nest = [False]
            for r in t["records"]:
                for site, v in r["writes"]:
                    regs[int(site[1:])] = v
                S.append(list(regs)); nest.append(r["op"] == "WRITE" and "#" in r["instr"])
            assert S[-1] == list(t["final"])
            runs.append((np.array(S, dtype=float), np.array(nest)))
            if len(runs) == A.runs:
                break
        if len(runs) >= 6:
            out[name] = runs
    return out


def ridge(X, Y, lam=1.0):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def feats(sp, sc):
    return np.concatenate([sc, sc - sp, [1.0]])


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


PREDS = ("STATE", "LAST", "POSITION", "SAMETRACE", "SHUF")
CANDS = ("TRUE", "LATER", "PAST", "OTHER", "SAMEPOS")


def fit(train, rng):
    """train: list of standardised state arrays. Returns the operators and the per-position mean."""
    X, Y, Yo = [], [], []
    for S in train:
        for t in range(1, len(S) - 1):
            X.append(feats(S[t - 1], S[t])); Y.append(S[t + 1])
            o = [k for k in range(len(S)) if k not in (t, t + 1)]; Yo.append(S[o[int(rng.integers(len(o)))]])
    X, Y, Yo = np.array(X), np.array(Y), np.array(Yo)
    L = max(len(s) for s in train)
    pm = [np.mean([s[min(i, len(s) - 1)] for s in train], 0) for i in range(L + 1)]
    return {"STATE": ridge(X, Y), "SAMETRACE": ridge(X, Yo), "SHUF": ridge(X, Y[rng.permutation(len(Y))])}, pm


def score(test, Ws, pm, other_pool, samepos_pool, rng, acc, inv=None, val=None):
    """test: list of (name, states, nest flags). acc[(pred, metric, part)] -> list of candidate-score rows (nan if absent)."""
    L = len(pm) - 1
    for ri, (name, S, nest) in enumerate(test):
        for t in range(1, len(S) - 2):
            later = int(rng.integers(t + 2, len(S))); oth = other_pool(ri); o = oth[int(rng.integers(len(oth)))]
            sp = samepos_pool(ri, t + 1)
            cands = [S[t + 1], S[later], S[t - 1], o, sp[int(rng.integers(len(sp)))] if sp else None]
            f = feats(S[t - 1], S[t])
            p = {"STATE": f @ Ws["STATE"], "LAST": S[t], "POSITION": pm[min(t + 1, L)],
                 "SAMETRACE": f @ Ws["SAMETRACE"], "SHUF": f @ Ws["SHUF"]}
            part = "nest" if nest[t + 1] else "plain"
            if inv is not None:
                truth = np.rint(inv(S[t + 1])); nreg = len(truth) if inv.width is None else inv.width(name)
                for k, v in p.items():
                    e = np.rint(inv(v))[:nreg] - truth[:nreg]
                    for pt in ("all", part):
                        val.setdefault((k, pt), []).append((float(np.all(e == 0)), float(np.mean(e == 0)), float(np.mean(np.abs(e)))))
            for k, v in p.items():
                c = [cos(v, x) if x is not None else np.nan for x in cands]
                d = [-float(np.linalg.norm(v - x)) if x is not None else np.nan for x in cands]
                for m, row in (("cos", c), ("dist", d)):
                    for pt in ("all", part):
                        acc.setdefault((k, m, pt), []).append(row)


def summarise(acc):
    out = {}
    for (k, m, pt), rows in acc.items():
        v = np.array(rows); r = {"n": len(v), "4way": float((np.nan_to_num(v[:, :4], nan=-1e9).argmax(1) == 0).mean())}
        for i, c in enumerate(CANDS[1:], 1):
            ok = ~np.isnan(v[:, i]); r[">" + c] = float((v[ok, 0] > v[ok, i]).mean()) if ok.any() else None
            if c == "SAMEPOS":
                r["n_samepos"] = int(ok.sum())
                # ties: same values at the same position (deterministic stretches); reported, counted as not beating
                r["samepos_tie"] = float((v[ok, 0] == v[ok, i]).mean()) if ok.any() else None
        out[f"{k}/{m}/{pt}"] = r
    return out


def summarise_values(val):
    return {f"{k}/{pt}": {"n": len(v), "exact_state": float(np.mean([a for a, _, _ in v])),
                          "register_exact": float(np.mean([b for _, b, _ in v])), "mae": float(np.mean([c for _, _, c in v]))}
            for (k, pt), v in val.items()}


def show_values(tag, res):
    for k in sorted(res):
        r = res[k]
        print(f"{tag:7s} {k:16s} n {r['n']:5d} exact state {r['exact_state']:.3f} register exact {r['register_exact']:.3f} "
              f"MAE {r['mae']:.3f}", flush=True)


def show(tag, res):
    for k in sorted(res):
        r = res[k]
        if "/dist/" in k or k == "values":
            continue
        f = lambda x: "  -  " if x is None else f"{x:.3f}"
        print(f"{tag:7s} {k:22s} n {r['n']:5d} 4way {r['4way']:.3f} >LATER {f(r['>LATER'])} >PAST {f(r['>PAST'])} "
              f">OTHER {f(r['>OTHER'])} >SAMEPOS {f(r['>SAMEPOS'])} (n {r['n_samepos']}, tie {f(r['samepos_tie'])})", flush=True)


class Inverse:
    """Standardised (and optionally encoded) state -> register values."""
    def __init__(self, mu, sd, decode=None, width=None):
        self.mu, self.sd, self.decode, self.width = mu, sd, decode, width

    def __call__(self, z):
        x = z * self.sd + self.mu
        return self.decode(x) if self.decode else x


def standardise(train, test, decode=None, width=None):
    allt = np.vstack(train); mu, sd = allt.mean(0), allt.std(0); sd = np.where(sd < 1e-6, 1.0, sd)
    return [(s - mu) / sd for s in train], [(n, (s - mu) / sd, f) for n, s, f in test], Inverse(mu, sd, decode, width)


def samepos_from(test):
    def pool(ri, i):
        name = test[ri][0]
        return [S[i] for j, (n, S, _) in enumerate(test) if j != ri and n == name and len(S) > i]
    return pool


if __name__ == "__main__":
    lib = json.load(open(A.lib))["capabilities"]; T = traces(lib); rng = np.random.default_rng(A.seed + 1)
    print(f"{len(T)} programs with runs of >= {A.minlen} steps: " + ", ".join(
        f"{k}({len(v)}, len {np.mean([len(s) for s, _ in v]):.0f}, nest {np.mean([f.mean() for _, f in v]):.2f})" for k, v in T.items()), flush=True)
    out = {"programs": {k: {"runs": len(v), "mean_len": float(np.mean([len(s) for s, _ in v])),
                            "nest_frac": float(np.mean([f.mean() for _, f in v]))} for k, v in T.items()}}
    # runs: per program, held-out runs
    acc, val = {}, {}
    for name, runs in T.items():
        p = np.random.default_rng(A.seed + 2).permutation(len(runs)); k = int(0.7 * len(runs))
        tr, te, inv = standardise([runs[i][0] for i in p[:k]], [(name, *runs[i]) for i in p[k:]])
        Ws, pm = fit(tr, rng)
        score(te, Ws, pm, lambda ri, te=te: [S[j] for i, (_, S, _) in enumerate(te) if i != ri for j in range(len(S))],
              samepos_from(te), rng, acc, inv, val)
    out["runs"] = summarise(acc); show("runs", out["runs"])
    out["runs_values"] = summarise_values(val); show_values("runs", out["runs_values"])
    # pooled: program-agnostic encoding
    R = max(v[0][0].shape[1] for v in T.values())

    def enc(S):
        Z = np.zeros((len(S), R)); Z[:, :S.shape[1]] = np.sign(S) * np.log1p(np.abs(S)); return Z

    def pooled(trn, ten, tag):
        tr, te, inv = standardise([enc(s) for n in trn for s, _ in T[n]], [(n, enc(s), f) for n in ten for s, f in T[n]],
                                  decode=lambda x: np.sign(x) * np.expm1(np.abs(x)), width=lambda n: T[n][0][0].shape[1])
        Ws, pm = fit(tr, rng); acc, val = {}, {}
        score(te, Ws, pm, lambda ri: [S[j] for i, (n, S, _) in enumerate(te) if n != te[ri][0] for j in range(len(S))]
              or [te[ri][1][0]], samepos_from(te), rng, acc, inv, val)
        r = summarise(acc); r["values"] = summarise_values(val); show_values(tag, r["values"]); return r
    names = sorted(T); p = np.random.default_rng(A.seed + 3).permutation(len(names)); k = int(0.7 * len(names))
    trn, ten = [names[i] for i in p[:k]], [names[i] for i in p[k:]]
    out["progs"] = pooled(trn, ten, "progs"); out["progs_split"] = {"train": trn, "test": ten}; show("progs", out["progs"])
    fams = sorted({n.split(".")[0] for n in names}); out["family"] = {}
    for fam in fams:
        ten = [n for n in names if n.startswith(fam + ".")]; trn = [n for n in names if n not in ten]
        if not ten or not trn:
            continue
        out["family"][fam] = pooled(trn, ten, fam); show("fam:" + fam[:3], {k_: v for k_, v in out["family"][fam].items() if "/all" in k_})
    os.makedirs(os.environ.get("GP_OUT", "runs/graphpre"), exist_ok=True)
    json.dump(out, open(os.path.join(os.environ.get("GP_OUT", "runs/graphpre"), "pre05t.json"), "w"), indent=1)
