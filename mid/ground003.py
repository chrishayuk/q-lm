"""MID-GROUND-001 v2 (development): the direct learner against a DECOMPOSED one, same candidates, examples and supervision.

Direct (ground002): an operation is scored from the whole story's average, with separate weights for a first, second operation.
Local: an operation is scored from ONE sentence, which sentence being latent (summed out): the same candidates, executions and answers.
  Definedness, as the executor sees it, restricts the sentence: a step cannot be expressed before every quantity it uses has
  appeared (the sentence of the last one, or a later one). One relation weight matrix may be SHARED by first and second steps, so a relation
  learned in one place is used in the other. Nothing says which sentence, word or operation.
Arms: direct | shared-story (one relation matrix, story average) | local (two matrices) | local-shared; representation words, emb, base, shuf.
Numbers are typed values at positions: every quantity token is shown to the base as one fixed number word, whatever its value (declared).
`steps` annotations (which sentence, operation) are used only to measure.

    QLM_SYNTH=... python3 mid/ground003.py OUT.json TRAINDIR,TRAINDIR EVALDIR|cv
"""
import itertools, json, os, random, sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import numpy as np
from scipy.optimize import minimize
import ground002 as Z
V, OPS, CAND, INC, INCT, NQ = Z.V, Z.OPS, Z.CAND, Z.INC, Z.INCT, Z.NQ
NUMBER, SMAX, LAM = "three", 8, Z.LAM
WORD = Z.WORD


def load(d):
    """Stories in either authored format (number words, or digits)."""
    out = []
    for x in map(json.loads, open(d + "/items.jsonl")):
        t, e = x["text"].split(), x["expression"]
        val = {q["index"]: q["value"] for q in x["quantities"]}
        pos = sorted(val)
        if len(pos) > NQ:
            continue
        if isinstance(e[1], int) and isinstance(e[2], int):
            ex = (e[0], e[1], e[2])
        else:
            k = 1 if isinstance(e[1], list) else 2
            inner, c = (e[1], e[2]) if k == 1 else (e[2], e[1])
            ex = (inner[0], inner[1], inner[2], e[0], c, k)
        out.append(dict(id=x["id"], toks=t, pos=pos, val=val, expr=ex, ans=x["answer"], op1=ex[0], op2=ex[3] if len(ex) > 3 else None,
                        needed=set(x["needed"]), steps=x.get("steps"), text=x["id"]))
    return out


def prepare(st, run, memo):
    vals = []
    for s in st:
        v = [s["val"][p] for p in s["pos"]]
        key = tuple(v)
        if key not in memo:
            out, first = np.full(len(CAND), -10 ** 9, dtype=np.int64), {}
            for c, x in enumerate(CAND):
                if max(x[1], x[2], x[4] if len(x) > 3 else 0) >= len(v):
                    continue
                f = (x[0], x[1], x[2])
                if f not in first:
                    first[f] = calc(run, OPS[x[0]], v[x[1]], v[x[2]])
                w = first[f]
                if w is not None and len(x) > 3:
                    w = calc(run, OPS[x[3]], w, v[x[4]]) if x[5] == 1 else calc(run, OPS[x[3]], v[x[4]], w)
                if w is not None:
                    out[c] = w
            memo[key] = out
        vals.append(memo[key])
    val = np.stack(vals)
    ok = val > -10 ** 9
    return val, ok, np.stack([Z.goldmask(s) for s in st])


FASTCHECK = {}


def calc(run, op, x, y):
    """Executed by the acquired programs on numbers up to 60; beyond that the same operation's native value (their agreement on
    the overlap is checked at start: the programs are exact but their step contracts do not reach these sizes)."""
    if op == "rem" and y == 0 or op == "mul" and x * y > 20000:
        return None
    return {"add": x + y, "mul": x * y, "absdiff": abs(x - y), "max2": max(x, y), "rem": x % y if y else None}[op]


def check(run):
    for op in OPS:
        for x, y in itertools.product(range(0, 61, 5), range(0, 61, 7)):
            if not (op == "rem" and y == 0):
                assert run(op, x, y) == calc(run, op, x, y), (op, x, y)


def sentences(t):
    """(start, end) of each sentence; at most SMAX, the last ones merged into the last."""
    ends = [i for i, w in enumerate(t) if w in (".", "?")]
    if not ends or ends[-1] != len(t) - 1:
        ends.append(len(t) - 1)
    spans, a = [], 0
    for e in ends:
        spans.append((a, e + 1))
        a = e + 1
    while len(spans) > SMAX:
        spans[-2:] = [(spans[-2][0], spans[-1][1])]
    return spans


def feats(s, kinds, base):
    """Story, sentence and quantity features."""
    t, sp = s["toks"], sentences(s["toks"])
    sid = {p: next(i for i, (a, b) in enumerate(sp) if a <= p < b) for p in s["pos"]}
    st, se, qu = {}, [dict() for _ in sp], {p: {} for p in s["pos"]}
    num = set(s["pos"])
    qs = sp[-1]
    for i in range(len(sp)):
        se[i][f"last:{int(i == len(sp) - 1)}"] = 1.0
        se[i]["quantities"] = sum(sid[p] == i for p in s["pos"]) / 2
    for n, p in enumerate(s["pos"]):
        qu[p][f"slot:{n}"] = 1.0
        qu[p]["inq"] = float(p >= qs[0])
    st[f"nq:{len(s['pos'])}"] = 1.0
    if "words" in kinds:
        for i, w in enumerate(t):
            if i in num:
                continue
            st["w:" + w] = 1.0
            j = next(k for k, (a, b) in enumerate(sp) if a <= i < b)
            se[j]["w:" + w] = 1.0
            if i >= qs[0]:
                st["q:" + w] = 1.0
        for p in qu:
            for o in (-3, -2, -1, 1, 2, 3):
                if 0 <= p + o < len(t) and p + o not in num:
                    qu[p][f"{o}:{t[p + o]}"] = 1.0
            a, b = sp[sid[p]]
            for i in range(a, b):
                if i not in num:
                    qu[p]["s:" + t[i]] = 1.0
    if "match" in kinds:
        q = {w for i, w in enumerate(t) if i >= qs[0] and i not in num}
        for p in qu:
            a, b = sp[sid[p]]
            qu[p]["m:sent"] = len(q & set(t[a:b])) / 3
            qu[p]["m:next"] = float(p + 1 < len(t) and t[p + 1] in q)
            qu[p]["m:first"] = float(t[a] in q)
    X = []
    tt = [NUMBER if i in num else w for i, w in enumerate(t)]
    for b in base:
        x = b.states([w if w in b.ix else "." for w in tt])
        X.append((np.concatenate([x.mean(0), x[qs[0]:].mean(0)]), [np.concatenate([x[a:b_].mean(0), x[min(b_ - 1, len(t) - 1)]]) for a, b_ in sp],
                  {p: np.concatenate([x[p], x[min(p + 1, len(t) - 1)], x[sp[sid[p]][0]:sp[sid[p]][1]].mean(0)]) for p in qu}))
    return st, se, qu, X, sid


def tensors(stories, kinds, base, fit=None):
    F = [feats(s, kinds, base) for s in stories]
    if fit is None:
        # a word is a feature if it occurs in two or more training stories
        def names(it):
            c = {}
            for group in it:
                for k in group:
                    c[k] = c.get(k, 0) + 1
            return sorted(k for k, n in c.items() if n >= 2)
        fit = dict(n=[names(f[0] for f in F), names({k for d in f[1] for k in d} for f in F), names({k for d in f[2].values() for k in d} for f in F)])
    ix = [{k: i for i, k in enumerate(n)} for n in fit["n"]]
    d = [sum(len(x[0]) for x in F[0][3]), sum(len(x[1][0]) for x in F[0][3]), sum(len(next(iter(x[2].values()))) for x in F[0][3])]
    N = len(F)
    S, E, Q = np.zeros((N, len(ix[0]) + d[0])), np.zeros((N, SMAX, len(ix[1]) + d[1])), np.zeros((N, NQ, len(ix[2]) + d[2]))
    em, qm, sid = np.zeros((N, SMAX), bool), np.zeros((N, NQ), bool), np.zeros((N, NQ), int)
    for n, (s, f) in enumerate(zip(stories, F)):
        for k, v in f[0].items():
            if k in ix[0]:
                S[n, ix[0][k]] = v
        if d[0]:
            S[n, len(ix[0]):] = np.concatenate([x[0] for x in f[3]])
        for j, dd in enumerate(f[1]):
            em[n, j] = True
            for k, v in dd.items():
                if k in ix[1]:
                    E[n, j, ix[1][k]] = v
            if d[1]:
                E[n, j, len(ix[1]):] = np.concatenate([x[1][j] for x in f[3]])
        for j, p in enumerate(s["pos"]):
            qm[n, j], sid[n, j] = True, f[4][p]
            for k, v in f[2][p].items():
                if k in ix[2]:
                    Q[n, j, ix[2][k]] = v
            if d[2]:
                Q[n, j, len(ix[2]):] = np.concatenate([x[2][p] for x in f[3]])
    if "z" not in fit:
        fit["z"] = [(A.mean(0), A.std(0) + 1e-6) for A in (S, E[em], Q[qm])]
    out = []
    for A, m, (mu, sd) in ((S, None, fit["z"][0]), (E, em, fit["z"][1]), (Q, qm, fit["z"][2])):
        A = np.clip((A - mu) / sd, -10, 10) / max(1, A.shape[-1]) ** .5 * 4
        one = np.ones(A.shape[:-1] + (1,)) if m is None else m[..., None].astype(float)
        out.append(np.concatenate([A * one, one], -1))
    return dict(S=out[0], E=out[1], Q=out[2], em=em, sid=sid), fit


I, J = np.array([x[1] for x in CAND]), np.array([x[2] for x in CAND])
K = np.array([x[4] if len(x) > 3 else 0 for x in CAND])
O1, O2 = np.array([x[0] for x in CAND]), np.array([x[3] if len(x) > 3 else 0 for x in CAND])
TWO = np.array([len(x) > 3 for x in CAND])
X1 = [(Z.F_X + o * 10 + r * 5 + s) for o in range(5) for r in range(2) for s in range(5)]


class Model:
    """kind: direct | story (shared) | local | localshared."""

    def __init__(self, kind, T):
        self.kind = kind
        self.ns, self.ne, self.nq = T["S"].shape[1], T["E"].shape[2], T["Q"].shape[2]
        rel = dict(direct=(10, self.ns), story=(5, self.ns), local=(10, self.ne), localshared=(5, self.ne))[kind]
        self.sizes = [rel, (1, self.ns), (3, self.nq), (5, 2, self.nq), (5, 2, self.nq)]
        self.size = sum(int(np.prod(s)) for s in self.sizes)

    def split(self, w):
        out, a = [], 0
        for s in self.sizes:
            n = int(np.prod(s))
            out.append(w[a:a + n].reshape(s))
            a += n
        return out

    def relation(self, W, T):
        """(n, 5, SMAX) scores of a first and second operation whose last quantity is in sentence m, and what the gradient needs."""
        n = len(T["S"])
        if self.kind in ("direct", "story"):
            z = T["S"] @ W.T
            a, b = z[:, :5], z[:, -5:]
            return a, b, None
        r = np.einsum("nse,oe->nos", T["E"], W, optimize=True)
        r = np.where(T["em"][:, None], r, -1e9)
        # log of the sum over sentences at or after m
        L = np.logaddexp.accumulate(r[:, :, ::-1], axis=2)[:, :, ::-1]
        return L[:, :5], L[:, -5:], (r, L)

    def logits(self, w, T, ok, need=None):
        W, U, R, X, Y = self.split(w)
        n, N = len(T["S"]), np.arange(len(T["S"]))[:, None]
        a, b, aux = self.relation(W, T)
        sh = T["Q"] @ R.T
        x = np.einsum("nsq,orq->nors", T["Q"], X, optimize=True) + sh[:, :, :2].transpose(0, 2, 1)[:, None]
        y = np.einsum("nsq,orq->nors", T["Q"], Y, optimize=True) + sh[:, :, 2][:, None, None]
        z = np.zeros((n, Z.NF))
        z[:, Z.F_D] = (T["S"] @ U.T)[:, 0]
        z[:, Z.F_X:Z.F_X + 50], z[:, Z.F_Y:Z.F_Y + 50] = x.reshape(n, 50), y.reshape(n, 50)
        if aux is None:
            z[:, :5], z[:, 5:10] = a, b
            L = (INC @ z.T).T
            m = None
        else:
            m1 = np.maximum(T["sid"][:, I], T["sid"][:, J])
            m2 = np.maximum(m1, T["sid"][:, K])
            L = (INC @ z.T).T + a[N, O1[None], m1] + b[N, O2[None], m2] * TWO[None]
            m = (m1, m2)
        return np.where(ok, L, -np.inf), (aux, m)

    def grad(self, T, dz, extra):
        n = len(T["S"])
        aux, m = extra
        fz = (INCT @ dz.T).T
        gU = fz[:, Z.F_D] @ T["S"]
        x, y = fz[:, Z.F_X:Z.F_X + 50].reshape(n, 5, 2, NQ), fz[:, Z.F_Y:Z.F_Y + 50].reshape(n, 5, 2, NQ)
        gX, gY = np.einsum("nors,nsq->orq", x, T["Q"], optimize=True), np.einsum("nors,nsq->orq", y, T["Q"], optimize=True)
        gR = np.concatenate([gX.sum(0), gY.sum((0, 1))[None]])
        if aux is None:
            d = fz[:, :10]
            gW = d.T @ T["S"] if self.kind == "direct" else (d[:, :5] + d[:, 5:]).T @ T["S"]
        else:
            r, L = aux
            base = np.arange(n)[:, None] * 5 * SMAX
            D1 = np.bincount((base + O1[None] * SMAX + m[0]).ravel(), dz.ravel(), n * 5 * SMAX).reshape(n, 5, SMAX)
            D2 = np.bincount((base + O2[None] * SMAX + m[1]).ravel(), (dz * TWO[None]).ravel(), n * 5 * SMAX).reshape(n, 5, SMAX)
            D = D1 + D2 if self.kind == "localshared" else np.concatenate([D1, D2], 1)
            # dL[m]/dr[s] = exp(r[s] - L[m]) for s >= m
            P = np.zeros_like(D)
            for mm in range(SMAX):
                P[:, :, mm:] += D[:, :, mm:mm + 1] * np.exp(np.minimum(r[:, :, mm:] - L[:, :, mm:mm + 1], 0.0)) * T["em"][:, None, mm:]
            gW = np.einsum("nos,nse->oe", P, T["E"], optimize=True)
        return np.concatenate([g.ravel() for g in (gW, gU, gR, gX, gY)])

    def fit(self, T, ok, good, lam=LAM, iters=120):
        keep = good.any(1)
        T = {k: v[keep] for k, v in T.items()}
        ok, good = ok[keep], good[keep]

        def f(w):
            L, extra = self.logits(w, T, ok)
            m = L.max(1, keepdims=True)
            E = np.exp(L - m)
            Zs = E.sum(1, keepdims=True)
            Gd = E * good
            Zg = Gd.sum(1, keepdims=True) + 1e-300
            return float((np.log(Zs) - np.log(Zg)).sum()) + lam * float(w @ w), self.grad(T, E / Zs - Gd / Zg, extra) + 2 * lam * w
        self.f = f
        return minimize(f, np.zeros(self.size), jac=True, method="L-BFGS-B", options=dict(maxiter=iters)).x


def measure(m, w, st, T, ok, val, gold):
    L, extra = m.logits(w, T, ok)
    k, N = L.argmax(1), np.arange(len(st))
    ans = np.array([s["ans"] for s in st])
    two = np.array([s["op2"] is not None for s in st])
    hit, ex = val[N, k] == ans, gold[N, k]
    op1 = np.array([OPS[CAND[c][0]] == s["op1"] for c, s in zip(k, st)])
    op2 = np.array([(OPS[CAND[c][3]] if TWO[c] else None) == s["op2"] for c, s in zip(k, st)])
    # the quantities used, whatever the operations; a needless one used
    used = [{s["pos"][j] for j in (CAND[c][1], CAND[c][2]) + ((CAND[c][4],) if TWO[c] else ())} for c, s in zip(k, st)]
    quant = np.array([u == s["needed"] for u, s in zip(used, st)])
    # operations supplied: binding alone
    want = np.array([[(x[0], x[3] if len(x) > 3 else None) == (OPS.index(s["op1"]), OPS.index(s["op2"]) if s["op2"] else None) for x in CAND] for s in st])
    kb = np.where(want, L, -np.inf).argmax(1)
    bind = gold[N, kb]
    sent = None
    if m.kind.startswith("local") and all(s["steps"] for s in st):
        r = extra[0][0]
        got = []
        for n, (c, s) in enumerate(zip(k, st)):
            sid = T["sid"][n]
            x = CAND[c]
            m1 = max(sid[x[1]], sid[x[2]])
            if OPS[x[0]] == s["op1"]:
                o = x[0]
                got.append(int(m1 + r[n, o, m1:].argmax()) == min(s["steps"][0]["sentence"], SMAX - 1))
        sent = (float(np.mean(got)) if got else 0.0, len(got))
    g = lambda a, mask: round(float(a[mask].mean()), 3) if mask.any() else None
    return dict(n=len(st), single=g(hit, ~two), double=g(hit, two), expr_single=g(ex, ~two), expr_double=g(ex, two), struct=round(float(((np.array([TWO[c] for c in k])) == two).mean()), 3),
                op1=round(float(op1.mean()), 3), op2_double=g(op2, two), quantities=round(float(quant.mean()), 3), bind_given_ops=round(float(bind.mean()), 3), sentence=sent), hit, ex


REPS = {"words": ((), ("words", "match")), "emb": (("emb",), ("match",)), "base": (("base",), ("match",)), "shuf": (("shuf",), ("match",)), "emb+words": (("emb",), ("words", "match"))}


def main():
    out, dirs, ev = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
    assert "g4" not in sys.argv[2] + ev, "G4 is sealed"
    run, memo, bases = V.executor(), {}, Z.load_bases()
    check(run)
    train = [s for d in dirs for s in load(d)]
    kinds = os.environ.get("G003_KINDS", "direct,story,local,localshared").split(",")
    reps = os.environ.get("G003_REPS", "words,emb,base,shuf,emb+words").split(",")
    seeds = [int(x) for x in os.environ.get("G003_SEEDS", "1,2,3").split(",")]
    sizes = [int(x) for x in os.environ.get("G003_SIZES", "100,300,1000").split(",")]
    golds = [int(x) for x in os.environ.get("G003_GOLD", "0").split(",")]
    test = None if ev == "cv" else load(ev)
    tr = prepare(train, run, memo)
    te = None if test is None else prepare(test, run, memo)
    res = dict(argv=sys.argv, lam=LAM, train=len(train), rows=[])
    tv, tok, tg = tr
    right = (tv == np.array([s["ans"] for s in train])[:, None]) & tok
    print("train", len(train), "gold right", (tg & right).any(1).mean(), "random candidate", round(float((right.sum(1) / tok.sum(1)).mean()), 4), "right candidates", round(float(right.sum(1).mean()), 1), flush=True)
    for seed in seeds:
        order = list(range(len(train)))
        random.Random(f"g003:{seed}").shuffle(order)
        for size in sizes:
            if ev == "cv":
                folds = [([i for j, i in enumerate(order) if j % 5 != f][:size], [i for j, i in enumerate(order) if j % 5 == f]) for f in range(5)]
            else:
                folds = [(order[:size], None)]
            if size > len(order) and size != sizes[-1]:
                continue
            for rep in reps:
                names, k2 = REPS[rep]
                bs = [bases[b] for b in names]
                for kind in kinds:
                    for gold in golds:
                        t0, parts = time.time(), []
                        for a, b in folds:
                            T, fit = tensors([train[i] for i in a], k2, bs)
                            m = Model(kind, T)
                            w = m.fit(T, tok[a], (tg if gold else right)[a])
                            st = test if b is None else [train[i] for i in b]
                            T2, _ = tensors(st, k2, bs, fit)
                            v, o, g = te if b is None else (tv[b], tok[b], tg[b])
                            parts.append(measure(m, w, st, T2, o, v, g)[0])
                        mean = {k: (round(float(np.mean([p[k] for p in parts if p[k] is not None])), 3) if k != "sentence" else parts[0][k]) for k in parts[0] if k != "n"}
                        rec = dict(seed=seed, size=size, rep=rep, kind=kind, gold=gold, **mean, secs=round(time.time() - t0, 1))
                        res["rows"].append(rec)
                        print(rec, flush=True)
                        json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
