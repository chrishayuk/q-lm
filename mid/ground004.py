"""MID-GROUND-001 round 2 and GROUND-REPR-001 (development): ground003's learner, unchanged, over several FROZEN representations.

The learner, candidates, supervision (answers only) and executions are ground003's (imported, not copied). What this file adds:
  - the frozen representation is a parameter: a checkpoint's states (one row per token, the state after reading it, 192 numbers:
    the engine's `BlockModel.run(...)["states"]`), its input embeddings, or a vocabulary-shuffled control;
  - leave-one-author-out over any list of sources, each fold reported (the spread across held-out authors);
  - an optional SEPARATE L2 penalty for the pre-trained block of every feature group (round 1's `next` list): lam for the named
    features (words, match, slots, bias) and lam_b for the checkpoint's columns. lam_b = lam is exactly ground003.
Mechanism: one log-linear layer over named features and frozen states, L-BFGS on the penalised log probability of the set of candidates
whose executed value is the answer. The checkpoint is read, never fitted or differentiated through. No neural network.
EXECUTION MODE of every value: ground003.calc, i.e. the operations' NATIVE arithmetic at every size (supplied, not the acquired programs);
the acquired programs are only checked against it on a grid up to 60 at start (`G.check`). Reported as `native` in every table.

    [QLM_PKG=<package dir> | QLM_REPR=<build dir>] QLM_SYNTH=... python3 mid/ground004.py loao OUT.json DIR,DIR,DIR
    [QLM_PKG=...  | QLM_REPR=...]               QLM_SYNTH=... python3 mid/ground004.py eval OUT.json TRAINDIR,TRAINDIR EVALDIR
    env: G004_REPS (comma list, see REPS), G004_KINDS (direct,local,...), G004_LAMB (penalties for the pre-trained block), G004_SEEDS
"""
import hashlib, json, os, random, sys, time
HERE = __file__.rsplit("/", 1)[0]
if os.environ.get("G004_ENGINE"):            # the former name of an explicit build directory
    os.environ.setdefault("QLM_REPR", os.environ["G004_ENGINE"])
sys.path.insert(0, os.path.join(HERE, "..", "v6"))
import qlm_build as QB                       # the engine build, first: QLM_PKG (default) or QLM_REPR (v6/qlm_build.py)
sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import minimize
import ground003 as G
V, Z = G.V, G.Z
FR = "ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR"
CKPT = {"ctx0": "ckpt/ctx100k-H1@3+K4@3", "fr": FR, "g3c": FR + "-story-open-g3C", "h2xl": FR + "-story-open-g3H2xL", "h2xlr": FR + "-story-open-g3H2xLR"}
# name: (checkpoint, shuffle seed, embeddings only)
BASE = {"emb": ("ctx0", None, True), "ctx0": ("ctx0", None, False), "fr": ("fr", None, False), "g3c": ("g3c", None, False), "h2xl": ("h2xl", None, False),
        "h2xlr": ("h2xlr", None, False), "shuf": ("ctx0", 1, False), "shufh": ("h2xl", 1, False), "embfr": ("fr", None, True)}
# the 64 columns of a state that hold the attention's weighted read (0-63 are the token's embedding, 128-191 its role block): the only
# block in which FR, g3C and H2xL differ
READ = {"fr:read": "fr", "g3c:read": "g3c", "h2xl:read": "h2xl", "ctx0:read": "ctx0"}
for k, v in READ.items():
    BASE[k] = BASE[v]
REPS = {"words": ((), ("words", "match"))}
for b in BASE:
    REPS[b] = ((b,), ("match",))
    REPS[b + "+words"] = ((b,), ("words", "match"))
_bases = {}


def base(name):
    if name not in _bases:
        c, sh, emb = BASE[name]
        b = V.Base(CKPT[c], sh, emb)
        if name in READ:
            full = b.states
            b.states = lambda toks, full=full: full(toks)[:, 64:128]
        _bases[name] = b
    return _bases[name]


def lam_vector(m, T, fit, lam, lam_b):
    """Per-parameter penalty: lam_b on the pre-trained columns of each feature group, lam elsewhere."""
    cols = {}
    for key, named in (("S", len(fit["n"][0])), ("E", len(fit["n"][1])), ("Q", len(fit["n"][2]))):
        n = T[key].shape[-1]
        v = np.full(n, lam)
        v[named:n - 1] = lam_b
        cols[n, key] = v
    by = {m.ns: cols[m.ns, "S"], m.ne: cols[m.ne, "E"], m.nq: cols[m.nq, "Q"]}
    kinds = ["S" if m.kind in ("direct", "story") else "E", "S", "Q", "Q", "Q"]
    out = []
    for s, k in zip(m.sizes, kinds):
        out.append(np.broadcast_to(cols[s[-1], k], s).ravel())
    return np.concatenate(out)


def fit(m, T, ok, good, lv, iters=120):
    """ground003.Model.fit with a penalty per parameter."""
    keep = good.any(1)
    T = {k: v[keep] for k, v in T.items()}
    ok, good = ok[keep], good[keep]

    def f(w):
        L, extra = m.logits(w, T, ok)
        mx = L.max(1, keepdims=True)
        E = np.exp(L - mx)
        Zs = E.sum(1, keepdims=True)
        Gd = E * good
        Zg = Gd.sum(1, keepdims=True) + 1e-300
        return float((np.log(Zs) - np.log(Zg)).sum()) + float(lv @ (w * w)), m.grad(T, E / Zs - Gd / Zg, extra) + 2 * lv * w
    return minimize(f, np.zeros(m.size), jac=True, method="L-BFGS-B", options=dict(maxiter=iters)).x


def chance(st, val, ok):
    ans = np.array([s["ans"] for s in st])[:, None]
    r = ((val == ans) & ok).sum(1) / ok.sum(1)
    two = np.array([s["op2"] is not None for s in st])
    return dict(single=round(float(r[~two].mean()), 4), double=round(float(r[two].mean()), 4))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    mode, out, dirs = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    assert "g4" not in " ".join(sys.argv[3:]), "G4 is sealed"
    run, memo = V.executor(), {}
    G.check(run)
    reps = os.environ.get("G004_REPS", "words,emb,ctx0,fr,g3c,h2xl,shuf").split(",")
    kinds = os.environ.get("G004_KINDS", "direct,local").split(",")
    lambs = [float(x) for x in os.environ.get("G004_LAMB", str(G.LAM)).split(",")]
    seeds = [int(x) for x in os.environ.get("G004_SEEDS", "1").split(",")]
    data = {d: G.load(d) for d in dirs}
    if mode == "loao":
        folds = [(h, [d for d in dirs if d != h], h) for h in dirs]
    else:
        ev = sys.argv[4]
        data[ev] = G.load(ev)
        folds = [(ev, dirs, ev)]
    prep = {d: G.prepare(s, run, memo) for d, s in data.items()}
    res = dict(argv=sys.argv, lam=G.LAM, engine=QB.build(), execution="native (ground003.calc); acquired programs checked on a grid to 60",
               code={f: sha(f"{HERE}/{f}") for f in ("ground004.py", "ground003.py", "ground002.py", "ground001.py")}, data={d: sha(d + "/items.jsonl") for d in data},
               checkpoints={}, chance={d: chance(data[d], prep[d][0], prep[d][1]) for d in data}, rows=[])
    print("chance", res["chance"], flush=True)
    for rep in reps:
        names, k2 = REPS[rep]
        bs = [base(b) for b in names]
        for b in names:
            res["checkpoints"][b] = dict(path=CKPT[BASE[b][0]], id=bs[0].m.id, shuffle=BASE[b][1], embeddings_only=BASE[b][2])
        for kind in kinds:
            for lb in (lambs if names else [G.LAM]):
                for seed in seeds:
                    for name, trd, evd in folds:
                        t0 = time.time()
                        train = [s for d in trd for s in data[d]]
                        tv, tok, tg = (np.concatenate([prep[d][i] for d in trd]) for i in range(3))
                        order = list(range(len(train)))
                        random.Random(f"g003:{seed}").shuffle(order)
                        train, tv, tok, tg = [train[i] for i in order], tv[order], tok[order], tg[order]
                        right = (tv == np.array([s["ans"] for s in train])[:, None]) & tok
                        T, ft = G.tensors(train, k2, bs)
                        t1 = time.time()
                        m = G.Model(kind, T)
                        w = fit(m, T, tok, right, lam_vector(m, T, ft, G.LAM, lb))
                        t2 = time.time()
                        T2, _ = G.tensors(data[evd], k2, bs, ft)
                        v, o, g = prep[evd]
                        r = G.measure(m, w, data[evd], T2, o, v, g)[0]
                        rec = dict(rep=rep, kind=kind, lam_b=lb, seed=seed, held=name, train=len(train), params=int(m.size), **r, feat_secs=round(t1 - t0, 1), fit_secs=round(t2 - t1, 1))
                        res["rows"].append(rec)
                        print(rec, flush=True)
                        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
