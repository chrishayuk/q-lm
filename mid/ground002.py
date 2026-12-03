"""MID-GROUND-001 v1 (development): one- and two-operation stories, misleading cues, ownership distractors, order, unseen pairings.

Candidate: op(i, j), or op2(op1(i, j), k), or op2(k, op1(i, j)); every candidate is EXECUTED on the acquired programs. Learned from
(story, answer) pairs only, one log-linear layer over a frozen base, as ground001.py; nothing says which operations, how many, which
quantities, which order or whose. Score = structure + first-op + second-op + roles of the quantities (additive).
SUPPLIED: number words; that a candidate has this form; sentence boundaries ('.'); in `match` arms, counts of words shared with the question.
Fixed penalty (no tuning here); `gold` arms are a diagnostic: told the right expression instead of the answer.
Templates and clauses by the author of this harness: NOT independent. G4 is not opened by this program.

    QLM_SYNTH=... G002_SEEDS=100,101 python3 mid/ground002.py OUT.json
"""
import itertools, json, os, random, sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
import ground001 as V
WORD, OPS, NAMES, OBJS = V.WORD, V.OPS, V.NAMES + V.NAMES2, V.OBJS + V.OBJS2
NUMS = [w for w in WORD if w not in ("zero", "one")]
# First clauses give P a number of O; A B are the operands in order. "X|Y" is not used: a clause is one or more sentences.
FIRST = {
    "add": ["P found A O in the park . then P found B O at home .", "P had A O . R gave P B more O .", "P picked A O on monday and B O the next day .",
            "P put A O in a box . then P put B O in the box too .", "P bought A red O and B blue O ."],
    "mul": ["P had A bags with B O in each bag .", "P went out A times . every time P found B O .", "P made A rows of B O .",
            "A friends came and each friend gave P B O .", "every day for A days P got B O ."],
    "absdiff": ["P had A O . P gave B O to R .", "P found A O but B O broke .", "P took A O home . R ate B O .",
                "P needed A O for a party and had only B O . P bought the O that were missing .", "of A O , R took B O and P kept the others ."],
    "max2": ["there were A O here and B O there . P took the bigger pile .", "R made A O and P made B O . P took the best number for a game .", "one bag had A O and one bag had B O . P picked the bag with more .",
             "a box had A O and a jar had B O . P took the one that had the most .", "P could have A O or B O . P wanted as many as P could get ."],
    "rem": ["P had A O . P put them in bags of B and kept the O that were left over .", "P shared A O between B friends and kept the rest .", "A O were put in rows of B . P took the O that did not fit .",
            "B children shared A O in a fair way . P got what was left .", "P filled boxes with B O each from A O . P kept the O that could not fill a box ."]}
SECOND = {
    "add": ["then P got C more O . how many O does P have now ?", "later R came with C O and gave them all to P . how many O does P have ?", "P already had C O at home . how many O is that with the new ones ?",
            "the next day P found C O . how many O did P have then ?"],
    "mul": ["P did this for C days . how many O did P get ?", "C children did the same as P . how many O did they have with no one else ?", "P does it C times . how many O does P get in the end ?",
            "R has C times as many O as P . how many O does R have ?"],
    "absdiff": ["then P lost C O . how many O does P have left ?", "R has C O . how far apart are P and R ?", "P gave C O away . how many O are still with P ?",
                "P wants C O . how many O is P away from that ?"],
    "max2": ["R has C O . how many O does the one with the most O have ?", "S has C O . the one with more wins . how many O did the winner have ?", "R has C O in place of them . P takes what is more . how many O does P have then ?",
             "R got C O . how many O are in the bigger pile ?"],
    "rem": ["then P put the O in boxes of C . how many O were left over ?", "P gave the same number of O to C friends and kept the rest . how many O did P keep ?", "C dogs shared them in a fair way . how many O were left ?",
            "P tied them up in groups of C . how many O had no group ?"]}
# second operation with the third quantity FIRST: C things put into the O
LEFT = {"rem": ["P has C Q . P put the same number of Q on each of the O . how many Q were left over ?", "R shared C Q in a fair way between the O . how many Q did R have left ?"]}
# single-operation stories whose cue words point elsewhere
MIS = {
    "add": ["P left A O at home and B O at school . how many O did P leave ?", "P gave away A O . then P gave away B O . how many O did P give away ?", "R has A O . P has B more O than R . how many O does P have ?",
            "P lost A O on monday and B O the next day . how many O did P lose ?"],
    "absdiff": ["P has A O now , after R gave P B more O . how many O did P have before ?", "R has B O . P has A O . how many O must R find to have as many as P ?", "there are A O on the table , each on a plate . B plates broke . how many O are still on a plate ?",
                "P found B O and then more O . now P has A O . how many O did P find then ?"],
    "mul": ["P gave all the O away , B O to each of A friends . how many O did P lose ?", "no O were left after P put B O in each of A bags . how many O did P have before ?", "P took away A boxes of B O . how many O did P take away ?",
            "R ate B O a day for A days until no more were left . how many O did R eat ?"],
    "max2": ["P has A O and R has B O . no one has more . what is the biggest number of O there ?", "P gave A O and R gave B O . the one who gave more is nice . how many O did the nice one give ?",
             "P left A O and R left B O . how many O did the one who left the most leave ?", "each child took O . P took A and R took B . how many O did the one with more take ?"],
    "rem": ["P added O to bags , B in each bag , until A O were used as well as P could . how many O did not go in a bag ?", "each of B friends got as many O as each other from A O . how many more O were there ?",
            "P gave more and more O to B friends , the same to each , from A O . how many O could P not share ?", "in all there were A O . every B O made a set . how many O were in no set ?"]}


def question(t):
    """Tokens after the last full stop; a story without one is all question."""
    return V.question(t) if "." in t else t


def calc(op, x, y):
    return {"add": x + y, "mul": x * y, "absdiff": abs(x - y), "max2": max(x, y), "rem": x % y if y else None}[op]


def parts(seed):
    """By seed: which clauses, templates and op pairs are held out of training."""
    r = random.Random(f"g002:parts:{seed}")
    cut = lambda d, n: ({k: [x for i, x in enumerate(v) if i not in h] for k, v in d.items() for h in [held[id(d), k]]}, {k: [x for i, x in enumerate(v) if i in held[id(d), k]] for k, v in d.items()})
    held = {(id(d), k): set(r.sample(range(len(v)), n)) for d, n in ((FIRST, 2), (SECOND, 1), (LEFT, 1), (MIS, 2)) for k, v in d.items()}
    pairs = list(itertools.product(OPS, OPS))
    while True:                                         # every operation still seen in both places
        hp = set(r.sample(pairs, 6))
        left = [p for p in pairs if p not in hp]
        if {p[0] for p in left} == set(OPS) == {p[1] for p in left}:
            break
    return dict(first=cut(FIRST, 2), second=cut(SECOND, 1), left=cut(LEFT, 1), mis=cut(MIS, 2), single=V.folds(seed), pairs=(left, sorted(hp)))


def story(r, P, kind, new, pairs=None):
    """kind: single | mis | double | left. new: 0 clauses seen in training, 1 held out."""
    p, q, s3 = r.sample(NAMES, 3)
    o, o2, q2 = r.sample(OBJS, 3)
    while True:
        if kind == "double":
            op1, op2 = r.choice(pairs)
            text, k = r.choice(P["first"][new][op1]) + " " + r.choice(P["second"][new][op2]), 1
        elif kind == "left":
            op1, op2 = r.choice(OPS), "rem"
            text, k = r.choice(P["first"][new][op1]) + " " + r.choice(P["left"][new]["rem"]), 2
        else:
            op1, op2, k = r.choice(OPS), None, 0
            text = r.choice(P["mis"][new][op1] if kind == "mis" else P["single"][op1][new])
        a, b, c, d = r.sample(NUMS, 4)
        x, y, z = WORD[a], WORD[b], WORD[c]
        if op1 in ("rem", "absdiff") and x <= y:
            continue
        v = calc(op1, x, y)
        if k and (v > 200 or v < 1):
            continue
        ans = v if not k else calc(op2, v, z) if k == 1 else calc(op2, z, v)
        if k == 1 and (op2 == "absdiff" and v <= z or op2 == "rem" and v < z) or k == 2 and z <= v or op2 == "mul" and v > 40 or op2 == "max2" and v == z:
            continue
        break
    toks = [dict(P=p, R=q, S=q, O=o, Q=q2).get(w, w) for w in text.split()]
    # a quantity nobody asked for: whose and what
    dk = "none"
    if r.random() < .5:
        opts = ["same_owner_other_thing", "other_owner_other_thing"]
        if p in question(toks) and op1 != "max2" and op2 != "max2":
            opts += ["other_owner_same_thing"] * 2
        dk = r.choice(opts)
        own, thing = (p if dk.startswith("same") else s3), (o if dk.endswith("same_thing") else o2)
        dots = [0] + [i + 1 for i, w in enumerate(toks) if w == "."]
        at = r.choice(dots)
        toks = toks[:at] + f"{own} had D {thing} .".split() + toks[at:]
    gold, out = {}, []
    for i, w in enumerate(toks):
        if w in ("A", "B", "C", "D"):
            gold[w] = i
            w = dict(A=a, B=b, C=c, D=d)[w]
        out.append(w)
    pos = [i for i, w in enumerate(out) if w in WORD and (w != "one")]
    expr = (op1, gold["A"], gold["B"]) if not k else (op1, gold["A"], gold["B"], op2, gold["C"], k)
    return dict(toks=out, pos=pos, kind=kind, expr=expr, ans=ans, distract=dk, op1=op1, op2=op2, swapped=gold["A"] > gold["B"], text=text)


# ---------------------------------------------------------------- candidates over five quantity slots, as sums of factors
NQ = 5
CAND = [(o, i, j) for o in range(5) for i, j in itertools.permutations(range(NQ), 2)]
CAND += [(o, i, j, o2, k, s) for o in range(5) for i, j, k in itertools.permutations(range(NQ), 3) for o2 in range(5) for s in (1, 2)]
F_O1, F_O2, F_D, F_X, F_Y = 0, 5, 10, 11, 11 + 50
NF = 11 + 50 + 50


def incidence():
    r, c = [], []
    for n, x in enumerate(CAND):
        f = [F_O1 + x[0], F_X + x[0] * 10 + x[1], F_X + x[0] * 10 + 5 + x[2]]
        if len(x) > 3:
            f += [F_D, F_O2 + x[3], F_Y + x[3] * 10 + (x[5] - 1) * 5 + x[4]]
        r += [n] * len(f)
        c += f
    return sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(CAND), NF))


INC = incidence()
INCT = INC.T.tocsr()
COMM = {"add", "mul", "absdiff", "max2"}


def canon(op1, a, b, op2=None, k=None, s=None):
    ab = (min(a, b), max(a, b)) if op1 in COMM else (a, b)
    return (op1, *ab) if op2 is None else (op1, *ab, op2, k, s if op2 not in COMM else 0)


def values(s, run, memo):
    v = [WORD[s["toks"][p]] for p in s["pos"]]
    n, out = len(v), np.full(len(CAND), -10 ** 9, dtype=np.int64)
    key = tuple(v)
    if key not in memo:
        first = {}
        for c, x in enumerate(CAND):
            if max(x[1], x[2], x[4] if len(x) > 3 else 0) >= n:
                continue
            f = (x[0], x[1], x[2])
            if f not in first:
                first[f] = safe(run, OPS[x[0]], v[x[1]], v[x[2]])
            w = first[f]
            if w is not None and len(x) > 3:
                w = safe(run, OPS[x[3]], w, v[x[4]]) if x[5] == 1 else safe(run, OPS[x[3]], v[x[4]], w)
            if w is not None:
                out[c] = w
        memo[key] = out
    return memo[key]


def safe(run, op, x, y):
    if op == "rem" and y == 0 or op == "mul" and x * y > 3000:
        return None
    return run(op, x, y)


def feats(s, arm, base):
    t = s["toks"]
    st, qu = {}, {p: {} for p in s["pos"]}
    dots = [-1] + [i for i, w in enumerate(t) if w in (".", "?")]
    span = {p: (max(d for d in dots if d < p) + 1, min(d for d in dots if d > p)) for p in qu}
    qs = len(t) - len(question(t))
    for n, p in enumerate(s["pos"]):                    # order in the story
        qu[p][f"slot:{n}"] = 1.0
        qu[p]["inq"] = float(p >= qs)
    st[f"nq:{len(s['pos'])}"] = 1.0
    if "words" in arm:
        for i, w in enumerate(t):
            if w not in WORD:
                st["w:" + w] = 1.0
                if i >= qs:
                    st["q:" + w] = 1.0
        for p in qu:
            for o in (-3, -2, -1, 1, 2, 3):
                if 0 <= p + o < len(t) and t[p + o] not in WORD:
                    qu[p][f"{o}:{t[p + o]}"] = 1.0
            for w in t[span[p][0]:span[p][1]]:
                if w not in WORD:
                    qu[p]["s:" + w] = 1.0
    if "match" in arm:
        q = set(question(t))
        for p in qu:
            a, b = span[p]
            qu[p]["m:sent"] = len(q & set(t[a:b])) / 3
            qu[p]["m:next"] = float(p + 1 < len(t) and t[p + 1] in q)
            qu[p]["m:first"] = float(t[a] in q)
    X = []
    for b in base:
        x = b.states(t)
        X.append((np.concatenate([x.mean(0), x[qs:].mean(0)]), {p: np.concatenate([x[p], x[min(p + 1, len(t) - 1)], x[span[p][0]:span[p][1]].mean(0)]) for p in qu}))
    return st, qu, X


def tensors(stories, arm, base, fit=None):
    F = [feats(s, arm, base) for s in stories]
    if fit is None:
        fit = dict(n0=sorted({k for f in F for k in f[0]}), n1=sorted({k for f in F for q in f[1].values() for k in q}))
    i0, i1 = ({k: i for i, k in enumerate(fit[n])} for n in ("n0", "n1"))
    ds = sum(len(x[0]) for x in F[0][2])
    dq = sum(len(next(iter(x[1].values()))) for x in F[0][2])
    S, Q = np.zeros((len(F), len(i0) + ds)), np.zeros((len(F), NQ, len(i1) + dq))
    mask = np.zeros((len(F), NQ), bool)
    for n, (s, f) in enumerate(zip(stories, F)):
        for k, v in f[0].items():
            if k in i0:
                S[n, i0[k]] = v
        if ds:
            S[n, len(i0):] = np.concatenate([x[0] for x in f[2]])
        for j, p in enumerate(s["pos"]):
            mask[n, j] = True
            for k, v in f[1][p].items():
                if k in i1:
                    Q[n, j, i1[k]] = v
            if dq:
                Q[n, j, len(i1):] = np.concatenate([x[1][p] for x in f[2]])
    if "ms" not in fit:
        A = Q[mask]
        fit.update(ms=S.mean(0), ss=S.std(0) + 1e-6, mq=A.mean(0), sq=A.std(0) + 1e-6)
    S = np.clip((S - fit["ms"]) / fit["ss"], -10, 10) / max(1, S.shape[1]) ** .5 * 4
    Q = np.clip((Q - fit["mq"]) / fit["sq"], -10, 10) / max(1, Q.shape[2]) ** .5 * 4 * mask[..., None]
    return np.hstack([S, np.ones((len(S), 1))]), np.concatenate([Q, mask[..., None].astype(float)], 2), fit


class Model:
    def __init__(self, ns, nq):
        self.ns, self.nq = ns, nq
        self.sizes = [(11, ns), (3, nq), (5, 2, nq), (5, 2, nq)]
        self.size = sum(int(np.prod(s)) for s in self.sizes)

    def split(self, w):
        out, a = [], 0
        for s in self.sizes:
            n = int(np.prod(s))
            out.append(w[a:a + n].reshape(s))
            a += n
        return out

    def logits(self, w, S, Q, ok):
        W, R, X, Y = self.split(w)
        n = len(S)
        z = np.zeros((n, NF))
        z[:, :11] = S @ W.T
        sh = Q @ R.T                                     # n, slot, (first, second, third)
        x = np.einsum("nsq,orq->nors", Q, X, optimize=True) + sh[:, :, :2].transpose(0, 2, 1)[:, None]
        y = np.einsum("nsq,orq->nors", Q, Y, optimize=True) + sh[:, :, 2][:, None, None]
        z[:, F_X:F_X + 50], z[:, F_Y:F_Y + 50] = x.reshape(n, 50), y.reshape(n, 50)
        L = (INC @ z.T).T
        return np.where(ok, L, -np.inf)

    def fit(self, S, Q, ok, good, lam, iters=120):
        keep = good.any(1)
        S, Q, ok, good = S[keep], Q[keep], ok[keep], good[keep]
        n = len(S)

        def f(w):
            L = self.logits(w, S, Q, ok)
            m = L.max(1, keepdims=True)
            E = np.exp(L - m)
            Z = E.sum(1, keepdims=True)
            Gd = E * good
            Zg = Gd.sum(1, keepdims=True) + 1e-300
            loss = float((np.log(Z) - np.log(Zg)).sum()) + lam * float(w @ w)
            dz = (INCT @ (E / Z - Gd / Zg).T).T          # n, NF
            x, y = dz[:, F_X:F_X + 50].reshape(n, 5, 2, NQ), dz[:, F_Y:F_Y + 50].reshape(n, 5, 2, NQ)
            gW = dz[:, :11].T @ S
            gX = np.einsum("nors,nsq->orq", x, Q, optimize=True)
            gY = np.einsum("nors,nsq->orq", y, Q, optimize=True)
            gR = np.concatenate([gX.sum(0), gY.sum((0, 1))[None]])
            return loss, np.concatenate([g.ravel() for g in (gW, gR, gX, gY)]) + 2 * lam * w
        return minimize(f, np.zeros(self.size), jac=True, method="L-BFGS-B", options=dict(maxiter=iters)).x


def goldmask(s):
    ix = {p: n for n, p in enumerate(s["pos"])}
    e = s["expr"]
    g = canon(e[0], ix[e[1]], ix[e[2]], *((e[3], ix[e[4]], e[5]) if len(e) > 3 else ()))
    return np.array([canon(OPS[x[0]], x[1], x[2], *((OPS[x[3]], x[4], x[5]) if len(x) > 3 else ())) == g for x in CAND])


def score(m, w, data):
    st, S, Q, ok, val, gold = data
    L = m.logits(w, S, Q, ok)
    k = L.argmax(1)
    ans = np.array([s["ans"] for s in st])
    hit = val[np.arange(len(st)), k] == ans
    isd = np.array([len(x) > 3 for x in CAND])
    two = np.array([s["op2"] is not None for s in st])
    g = {}
    op1 = np.array([OPS[CAND[c][0]] == s["op1"] for c, s in zip(k, st)])
    op2 = np.array([(OPS[CAND[c][3]] if len(CAND[c]) > 3 else None) == s["op2"] for c, s in zip(k, st)])
    L2 = np.where(isd[None] == two[:, None], L, -np.inf)   # told how many operations
    kk = L2.argmax(1)
    g = dict(n=len(st), e2e=hit.mean(), struct=(isd[k] == two).mean(), op1=op1.mean(), op2=op2.mean(), expr=gold[np.arange(len(st)), k].mean(),
             e2e_struct=(val[np.arange(len(st)), kk] == ans).mean())
    # told the operations, must bind; told the binding, must choose operations
    cop = lambda x: (x[0], x[3] if len(x) > 3 else None)
    want = [(OPS.index(s["op1"]), OPS.index(s["op2"]) if s["op2"] else None) for s in st]
    mo = np.array([[cop(x) == v for x in CAND] for v in sorted(set(want), key=str)])
    rows = {v: i for i, v in enumerate(sorted(set(want), key=str))}
    kb = np.where(mo[[rows[v] for v in want]], L, -np.inf).argmax(1)
    g["e2e_ops"] = (val[np.arange(len(st)), kb] == ans).mean()
    by = {}
    for s, h in zip(st, hit):
        by.setdefault("d:" + s["distract"], []).append(h)
        if len(s["expr"]) > 3 or "rem" in (s["op1"],):
            by.setdefault("swapped" if s["swapped"] else "inorder", []).append(h)
    g["by"] = {k: [round(float(np.mean(v)), 3), len(v)] for k, v in by.items()}
    return {k: (round(float(v), 3) if k not in ("n", "by") else v) for k, v in g.items()}


ARMS = {"words": ((), ("words", "match"), 0), "shuf": (("shuf",), ("match",), 0), "base": (("base",), ("match",), 0), "emb": (("emb",), ("match",), 0),
        "emb+base": (("emb", "base"), ("match",), 0), "emb+words": (("emb",), ("words", "match"), 0), "emb-gold": (("emb",), ("match",), 1), "base-gold": (("base",), ("match",), 1)}
SIZES = [10, 25, 50, 100, 250, 1000]
SPLITS = {"s0": ("single", 0, None), "s1": ("single", 1, None), "mis1": ("mis", 1, None), "d0": ("double", 0, 0), "d1": ("double", 1, 0), "dpair0": ("double", 0, 1), "dpair1": ("double", 1, 1), "left1": ("left", 1, None)}
LAM = float(os.environ.get("G002_LAM", "0.1"))


def prepare(st, run, memo):
    val = np.stack([values(s, run, memo) for s in st])
    ok = val > -10 ** 9
    return val, ok, np.stack([goldmask(s) for s in st])


def trainset(seed, n):
    P, r = parts(seed), random.Random(f"g002:train:{seed}")
    out = []
    for _ in range(n):
        u = r.random()
        out.append(story(r, P, "single" if u < .35 else "mis" if u < .5 else "left" if u > .93 else "double", 0, P["pairs"][0]))
    return out


def check_vocab(bx):
    ws = {w for d in (FIRST, SECOND, LEFT, MIS) for v in d.values() for t in v for w in t.split()} | {"had"}
    bad = {w for w in ws if w not in ("P", "R", "S", "O", "Q", "A", "B", "C", "D") and w not in bx}
    assert not bad, bad


def load_bases():
    b = {"base": V.Base("ckpt/ctx100k-H1@3+K4@3"), "shuf": V.Base("ckpt/ctx100k-H1@3+K4@3", 1), "emb": V.Base("ckpt/ctx100k-H1@3+K4@3", emb=True)}
    check_vocab(b["base"].ix)
    return b


def main():
    out, run, memo, bases = sys.argv[1], V.executor(), {}, load_bases()
    sizes = [int(x) for x in os.environ.get("G002_SIZES", ",".join(map(str, SIZES))).split(",")]
    arms = os.environ.get("G002_ARMS", ",".join(ARMS)).split(",")
    nt = int(os.environ.get("G002_TEST", "300"))
    res = dict(argv=sys.argv, lam=LAM, sizes=sizes, rows=[], chance={})
    for seed in [int(x) for x in os.environ.get("G002_SEEDS", "100").split(",")]:
        P, train = parts(seed), trainset(seed, max(sizes))
        tv, tok, tg = prepare(train, run, memo)
        tests = {}
        for k, (kind, new, pr) in SPLITS.items():
            r = random.Random(f"g002:test:{seed}:{k}")
            st = [story(r, P, kind, new, P["pairs"][pr or 0]) for _ in range(nt)]
            tests[k] = (st, *prepare(st, run, memo))
        assert all((tg & tok & (tv == np.array([s["ans"] for s in train])[:, None])).any(1))
        ta = np.array([s["ans"] for s in train])[:, None]
        res["chance"][seed] = {k: dict(right_share=round(float(((v == np.array([s["ans"] for s in st])[:, None]) & ok).sum() / ok.sum()), 4), gold_reachable=round(float((g & ok).any(1).mean()), 3)) for k, (st, v, ok, g) in tests.items()}
        print(seed, "chance", res["chance"][seed], "train right cands", round(float(((tv == ta) & tok).sum(1).mean()), 1), "held pairs", P["pairs"][1], flush=True)
        for arm in arms:
            names, kinds, gold = ARMS[arm]
            bs = [bases[b] for b in names]
            for n in sizes:
                t0 = time.time()
                S, Q, fit = tensors(train[:n], kinds, bs)
                m = Model(S.shape[1], Q.shape[2])
                w = m.fit(S, Q, tok[:n], tg[:n] if gold else (tv[:n] == ta[:n]) & tok[:n], LAM)
                rec = dict(seed=seed, arm=arm, n=n, splits={})
                for k, (st, v, ok, g) in tests.items():
                    S2, Q2, _ = tensors(st, kinds, bs, fit)
                    rec["splits"][k] = score(m, w, (st, S2, Q2, ok, v, g))
                rec["secs"] = round(time.time() - t0, 1)
                res["rows"].append(rec)
                print(seed, arm, n, {k: x["e2e"] for k, x in rec["splits"].items()}, rec["secs"], flush=True)
                json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
