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
Controls, as for language:
  LAST       similarity to the current state, no operator
  POSITION   the mean training state at step index t+1 (of the program for runs; overall for progs)
  SAMETRACE  the same features fitted to predict a random other step of the same run
    python3 v6/graphpre05t.py [--runs 40] [--maxarg 12] [--seed 0]   -> runs/graphpre/pre05t.json"""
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
            runs.append(np.array([t["initial"]] + [r["registers"] for r in t["records"]], dtype=float))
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


def triples(runs, rng):
    X, Y, Yo = [], [], []
    for S in runs:
        for t in range(1, len(S) - 1):
            X.append(feats(S[t - 1], S[t])); Y.append(S[t + 1])
            o = [k for k in range(len(S)) if k not in (t, t + 1)]; Yo.append(S[o[int(rng.integers(len(o)))]])
    return np.array(X), np.array(Y), np.array(Yo)


def evaluate(test_runs, other_pool, W, Wo, pos_mean, rng):
    sc = {k: {"cos": [], "dist": []} for k in ("LAST", "STATE", "SAMETRACE", "POSITION")}
    for ri, S in enumerate(test_runs):
        for t in range(1, len(S) - 2):
            later = int(rng.integers(t + 2, len(S)))
            oth = other_pool(ri); o = oth[int(rng.integers(len(oth)))]
            cands = [S[t + 1], S[later], S[t - 1], o]
            f = feats(S[t - 1], S[t])
            preds = {"LAST": S[t], "STATE": f @ W, "SAMETRACE": f @ Wo, "POSITION": pos_mean(t + 1)}
            for k, p in preds.items():
                sc[k]["cos"].append([cos(p, c) for c in cands]); sc[k]["dist"].append([-float(np.linalg.norm(p - c)) for c in cands])
    res = {}
    for k, d in sc.items():
        for m, v in d.items():
            v = np.array(v)
            res[f"{k}/{m}"] = {"n": len(v), "4way": float((v.argmax(1) == 0).mean()),
                               **{f">{nm}": float((v[:, 0] > v[:, i]).mean()) for i, nm in enumerate(KINDS) if i}}
    return res


def show(tag, res):
    for k, r in res.items():
        print(f"{tag:6s} {k:15s} n {r['n']:5d} 4way {r['4way']:.3f} " + " ".join(f"{a} {r[a]:.3f}" for a in (">LATER", ">PAST", ">OTHER")), flush=True)


if __name__ == "__main__":
    lib = json.load(open(A.lib))["capabilities"]; T = traces(lib); rng = np.random.default_rng(A.seed + 1)
    print(f"{len(T)} programs with runs of >= {A.minlen} steps: " + ", ".join(f"{k}({len(v)}, len {np.mean([len(s) for s in v]):.0f})" for k, v in T.items()), flush=True)
    out = {"programs": {k: [len(v), float(np.mean([len(s) for s in v]))] for k, v in T.items()}}
    # runs split: per program, standardised by its training runs
    agg = {}
    for name, runs in T.items():
        p = np.random.default_rng(A.seed + 2).permutation(len(runs)); k = int(0.7 * len(runs))
        tr, te = [runs[i] for i in p[:k]], [runs[i] for i in p[k:]]
        allt = np.vstack(tr); mu, sd = allt.mean(0), allt.std(0); sd = np.where(sd < 1e-6, 1.0, sd)
        tr = [(s - mu) / sd for s in tr]; te = [(s - mu) / sd for s in te]
        X, Y, Yo = triples(tr, rng); W, Wo = ridge(X, Y), ridge(X, Yo)
        L = max(len(s) for s in tr); pm = [np.mean([s[min(i, len(s) - 1)] for s in tr], 0) for i in range(L + 1)]
        res = evaluate(te, lambda ri: [s[j] for i, s in enumerate(te) if i != ri for j in range(len(s))] or [te[ri][0]],
                       W, Wo, lambda i: pm[min(i, L)], rng)
        for k_, r in res.items():
            a = agg.setdefault(k_, {"n": 0}); w = r["n"]
            for m in ("4way", ">LATER", ">PAST", ">OTHER"):
                a[m] = a.get(m, 0.0) + w * r[m]
            a["n"] += w
    runs_res = {k: {"n": a["n"], **{m: a[m] / max(a["n"], 1) for m in ("4way", ">LATER", ">PAST", ">OTHER")}} for k, a in agg.items()}
    show("runs", runs_res); out["runs"] = runs_res
    # progs split: program-agnostic encoding, unseen programs
    R = max(len(v[0][0]) for v in T.values())

    def enc(S):
        Z = np.zeros((len(S), R)); Z[:, :S.shape[1]] = np.sign(S) * np.log1p(np.abs(S)); return Z
    names = sorted(T); p = np.random.default_rng(A.seed + 3).permutation(len(names)); k = int(0.7 * len(names))
    trn, ten = [names[i] for i in p[:k]], [names[i] for i in p[k:]]
    tr = [enc(s) for n in trn for s in T[n]]; te = [(n, enc(s)) for n in ten for s in T[n]]
    allt = np.vstack(tr); mu, sd = allt.mean(0), allt.std(0); sd = np.where(sd < 1e-6, 1.0, sd)
    tr = [(s - mu) / sd for s in tr]; te = [(n, (s - mu) / sd) for n, s in te]
    X, Y, Yo = triples(tr, rng); W, Wo = ridge(X, Y), ridge(X, Yo)
    L = max(len(s) for s in tr); pm = [np.mean([s[min(i, len(s) - 1)] for s in tr], 0) for i in range(L + 1)]
    te_runs = [s for _, s in te]; te_names = [n for n, _ in te]
    prog_res = evaluate(te_runs, lambda ri: [s[j] for i, s in enumerate(te_runs) if te_names[i] != te_names[ri] for j in range(len(s))] or [te_runs[ri][0]],
                        W, Wo, lambda i: pm[min(i, L)], rng)
    show("progs", prog_res); out["progs"] = prog_res; out["progs_split"] = {"train": trn, "test": ten}
    os.makedirs(os.environ.get("GP_OUT", "runs/graphpre"), exist_ok=True)
    json.dump(out, open(os.path.join(os.environ.get("GP_OUT", "runs/graphpre"), "pre05t.json"), "w"), indent=1)
