"""MID-GROUND-001 development prototype (v0): which acquired operation a story calls for, and on which quantities.

Learned from (story, answer) pairs only. A candidate is (operation, first quantity, second quantity); its value is computed by
executing the acquired program. Log-linear score w.f(story, candidate); training maximises the log probability of the set of
candidates that give the right answer, less an L2 penalty (numerical optimisation of one log-linear layer; the base is
frozen and never differentiated through). No word-to-operation, operand-order or ownership rule is supplied.
SUPPLIED: number words to integers; which tokens are numbers; the operations' executables; the interface (a candidate is one
operation on two different quantities); in arms with `match`, a count of words shared with the question (weight learned).
Templates were written by the author of this harness: NOT independent. Development only.

    QLM_SYNTH=... python3 mid/ground001.py OUT.json
"""
import itertools, json, os, random, sys, threading, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, os.path.join(__file__.rsplit("/", 1)[0], "..", "v6"))
import qlm_build as QB  # the engine build, before anything imports qlm: QLM_PKG (default) or QLM_REPR (v6/qlm_build.py)
import numpy as np
from scipy.optimize import minimize
import address001 as A
import merge001 as M
import ckpt
WORD = dict(zero=0, one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10, eleven=11, twelve=12, fifteen=15, sixteen=16, twenty=20)
SEEN, UNSEEN = ["two", "three", "four", "five", "six", "seven", "eight"], ["nine", "ten", "eleven", "twelve", "fifteen", "sixteen", "twenty"]
NAMES, NAMES2 = ["tom", "lily", "ben", "anna", "max", "mia"], ["sam", "lucy", "jack", "sara", "tim", "sue"]
OBJS, OBJS2 = ["apples", "balls", "books", "cookies", "toys"], ["flowers", "stones", "shells", "cups", "eggs"]
OPS = ["add", "mul", "absdiff", "max2", "rem"]
# train templates, held-out templates. P main person, R other person, O object, A B the quantities in order of the operation.
T = {
    "add": (["P had A O . R gave P B more O . how many O does P have now ?", "P found A O in the park . then P found B O at home . how many O did P find ?",
             "there were A O on the table . P put B O on the table too . how many O are there ?", "P ate A O . later P ate B O . how many O did P eat ?",
             "P bought A O and then B O . how many O did P buy ?", "P saw A O and R saw B O . how many O did they see ?"],
            ["P picked A O on monday and B O the next day . how many O did P pick ?", "A O were in the box . P left B O there as well . how many O are in the box ?",
             "P took A O from the shop and B O from the farm . how many O did P take ?"]),
    "mul": (["P had A bags with B O in each bag . how many O does P have ?", "there are A boxes . each box has B O . how many O are there ?",
             "P gave B O to each of A friends . how many O did P give ?", "P walked to the shop A times . each time P bought B O . how many O did P buy ?",
             "A children came . each child had B O . how many O did they have ?", "P made A rows of B O . how many O did P use ?"],
            ["every day P found B O . P did this for A days . how many O did P find ?", "on A trees there were B O each . P took the O . how many O did P take ?",
             "P left B O in every one of A rooms . how many O did P leave ?"]),
    "absdiff": (["P had A O . P gave B O to R . how many O does P have left ?", "P had A O but B O broke . how many O are left ?", "P has A O and R has B O . how many more O does P have than R ?",
                 "there were A O on the table . P ate B O . how many O are still there ?", "P found A O and lost B O . how many O does P have now ?", "A O were in the box . R took B O . how many O are in the box ?"],
                ["P wants A O and has B O . how many O does P still need ?", "of the A O , B O are red . how many O are not red ?", "R gave B O away after P gave R A O . how many O does R have now ?"]),
    "max2": (["P has A O and R has B O . how many O does the one with the most O have ?", "P found A O and R found B O . what is the bigger number of O ?", "one box has A O and one box has B O . how many O are in the one with more ?",
              "P ate A O and R ate B O . how many did the one who ate the most eat ?", "there are A O here and B O there . P takes the bigger pile . how many O does P take ?", "P made A O and R made B O . who made more wins . how many O did the winner make ?"],
             ["P won A O and R won B O . how many O were in the best score ?", "P has A O , R has B O , and the one with more gets a prize . how many O did that one have ?", "in one bag are A O and in the other bag B O . P gets the heavy bag . how many O does P get ?"]),
    "rem": (["P had A O . P put them in bags of B O . how many O are left over ?", "P shared A O between B friends and kept the rest . how many O did P keep ?", "A O were put in rows of B . how many O did not fit ?",
             "P has A O . each box holds B O . how many O are not in a full box ?", "P cut A O into groups of B . how many O were left ?", "P packed A O , B in each bag , until no bag could be filled . how many O were left ?"],
            ["B children shared A O in a fair way . how many O were left for P ?", "P put A O in cups , B at a time . how many O were in the last small group ?", "P filled each bag with B of the A O . how many O did P have after that ?"])}


def folds(seed):
    """Which 3 of each operation's 9 templates are held out, by seed (they share no template with training)."""
    out = {}
    for op in OPS:
        every = T[op][0] + T[op][1]
        held = random.Random(f"g001:fold:{seed}:{op}").sample(range(9), 3)
        out[op] = ([t for i, t in enumerate(every) if i not in held], [t for i, t in enumerate(every) if i in held])
    return out


def story(r, split, TT):
    op = r.choice(OPS)
    tr, te = TT[op]
    text = r.choice(te if split == "G3" else tr)
    nums = UNSEEN if split == "G1" else SEEN
    while True:
        a, b, d = r.choice(nums), r.choice(nums), r.choice(nums)
        x, y = WORD[a], WORD[b]
        if op == "rem" and x < y or op == "absdiff" and x <= y or op == "max2" and x == y or len({x, y, WORD[d]}) < 3:
            continue
        break
    ns, os_ = (NAMES2, OBJS2) if split == "G2" else (NAMES, OBJS)
    p, q = r.sample(ns, 2)
    o, o2 = r.sample(os_, 2)
    other = r.choice([n for n in ns if n not in (p, q)])
    toks, gold = [], {}
    sent = lambda t: [dict(P=p, R=q, O=o).get(w, w) for w in t.split()]
    toks = sent(text)
    distract = f"{r.choice([p, other])} had D {o2} .".split() if r.random() < .5 else []
    k = r.choice([0, [i for i, w in enumerate(toks) if w == "."][0] + 1]) if distract else 0
    toks = toks[:k] + distract + toks[k:]
    out = []
    for i, w in enumerate(toks):
        if w in ("A", "B", "D"):
            gold[w] = i
            w = dict(A=a, B=b, D=d)[w]
        out.append(w)
    ans = {"add": x + y, "mul": x * y, "absdiff": abs(x - y), "max2": max(x, y), "rem": x % y}[op]
    pos = [i for i, w in enumerate(out) if w in WORD and not (w == "one" and i not in gold.values())]
    return dict(toks=out, pos=pos, op=op, pair=(gold["A"], gold["B"]), ans=ans, distract=bool(distract), text=text)


def executor():
    """Each operation runs as the program its own learner acquired (`add` is the engine's ADD)."""
    lib = {c["name"]: c for c in A.build(100, ["mul", "max2", "absdiff", "rem"], dict(libraries=[]), threading.Lock())}
    assert set(lib) == {"mul", "max2", "absdiff", "rem"}, lib.keys()
    memo = {}

    def run(op, x, y):
        if op == "add":
            return x + y
        if (op, x, y) not in memo:
            i = lib[op]["op"]["interface"]
            s = i["steps"]
            memo[op, x, y] = M.execute(dict(lib[op]["op"], out=i["output"]), list(zip(i["inputs"], (x, y))), [], min(s["base"] + s["per_unit"] * (x + y), s["max"]), [0])
        return memo[op, x, y]
    return run


class Base:
    def __init__(self, path, shuffle=None, emb=False):
        _, arr, self.vocab = ckpt.load(path)
        self.m, self.ix = QB.block.BlockModel(path), {w: i for i, w in enumerate(self.vocab)}
        self.perm = list(range(len(self.vocab)))
        if shuffle is not None:
            random.Random(shuffle).shuffle(self.perm)
        self.emb = arr['ein'] if emb else None
        self.memo = {}

    def states(self, toks):
        """One row per token: the state AFTER reading it, from the story's own prefix."""
        k = tuple(toks)
        if k not in self.memo:
            ids = [self.perm[self.ix[t]] for t in toks]
            if self.emb is not None:                      # word embeddings only: no context
                self.memo[k] = self.emb[ids]
                return self.memo[k]
            x = np.asarray(self.m.run(ids + [ids[0]])["states"])
            self.memo[k] = x[1:len(ids) + 1]
        return self.memo[k]


def question(t):
    q = [i for i, w in enumerate(t) if w in (".",)]
    return t[q[-1] + 1:]


def feats(s, arm, base):
    """(story features, {position: quantity features}) as dicts of named values, or arrays for the base."""
    t = s["toks"]
    st, qu = {}, {p: {} for p in s["pos"]}
    if "words" in arm:
        for w in t:
            if w not in WORD:
                st["w:" + w] = 1.0
        for w in question(t):
            if w not in WORD:
                st["q:" + w] = 1.0
        for p in s["pos"]:
            for o in (-3, -2, -1, 1, 2, 3):
                if 0 <= p + o < len(t) and t[p + o] not in WORD:
                    qu[p][f"{o}:{t[p + o]}"] = 1.0
    if "match" in arm:
        q = set(question(t))
        for p in s["pos"]:
            a = max([i for i in range(p) if t[i] == "."], default=-1) + 1
            b = min([i for i in range(p, len(t)) if t[i] == "."] + [len(t)])
            qu[p]["m:sent"] = len(q & set(t[a:b])) / 3
            qu[p]["m:next"] = float(p + 1 < len(t) and t[p + 1] in q)
    sv = {k: None for k in qu}
    if "base" in arm:
        X = base.states(t)
        n = len(question(t))
        sv = {p: np.concatenate([X[p], X[min(p + 1, len(t) - 1)]]) for p in qu}
        return st, qu, np.concatenate([X.mean(0), X[-n:].mean(0)]), sv
    return st, qu, None, sv


def featurise(stories, arm, base, names=None):
    F = [feats(s, arm, base) for s in stories]
    if names is None:
        names = (sorted({k for f in F for k in f[0]}), sorted({k for f in F for q in f[1].values() for k in q}))
    i0, i1 = ({k: i for i, k in enumerate(n)} for n in names)

    def vec(d, ix):
        v = np.zeros(len(ix))
        for k, x in d.items():
            if k in ix:
                v[ix[k]] = x
        return v
    S = np.stack([np.concatenate([vec(f[0], i0), f[2] if f[2] is not None else []]) for f in F])
    Q = [{p: np.concatenate([vec(d, i1), f[3][p] if f[3][p] is not None else []]) for p, d in f[1].items()} for f in F]
    return S, Q, names


def assemble(stories, S, Q, run, norm=None):
    if norm is None:
        allq = np.stack([v for q in Q for v in q.values()])
        norm = (S.mean(0), S.std(0) + 1e-6, allq.mean(0), allq.std(0) + 1e-6)
    ms, ds, mq, dq = norm
    scale_s, scale_q = max(1, S.shape[1]) ** .5, max(1, len(mq)) ** .5
    rows = []
    for s, sv, q in zip(stories, S, Q):
        sv = np.append((sv - ms) / ds / scale_s * 4, 1.0)
        qv = {p: (v - mq) / dq / scale_q * 4 for p, v in q.items()}
        cand = [(op, i, j) for op in OPS for i, j in itertools.permutations(s["pos"], 2)]
        val = [run(op, WORD[s["toks"][i]], WORD[s["toks"][j]]) for op, i, j in cand]
        rows.append(dict(s=s, sv=sv, qv=qv, cand=cand, good=np.array([v == s["ans"] for v in val]), val=val))
    return rows, norm


class Model:
    def __init__(self, ns, nq):
        self.ns, self.nq, self.no = ns, nq, len(OPS)
        self.size = self.no * ns + 2 * nq + 2 * self.no * nq

    def scores(self, w, r):
        a = self.no * self.ns
        Wo, R = w[:a].reshape(self.no, self.ns), w[a:a + 2 * self.nq].reshape(2, self.nq)
        Ro = w[a + 2 * self.nq:].reshape(self.no, 2, self.nq)
        opv = Wo @ r["sv"]
        ps = list(r["qv"])
        B = np.stack([r["qv"][p] for p in ps]) if self.nq else np.zeros((len(ps), 0))
        g = B @ R.T                                   # position x role
        gop = np.einsum("pd,ord->opr", B, Ro)
        ix = {p: k for k, p in enumerate(ps)}
        O = np.array([OPS.index(c[0]) for c in r["cand"]])
        I, J = np.array([ix[c[1]] for c in r["cand"]]), np.array([ix[c[2]] for c in r["cand"]])
        z = opv[O] + g[I, 0] + g[J, 1] + gop[O, I, 0] + gop[O, J, 1]
        return z, (O, I, J, B)

    def grad(self, r, aux, dz):
        O, I, J, B = aux
        a = self.no * self.ns
        g = np.zeros(self.size)
        cnt = np.bincount(O, dz, self.no)
        g[:a] = np.outer(cnt, r["sv"]).ravel()
        n = len(B)
        pi, pj = np.zeros((self.no, n)), np.zeros((self.no, n))
        np.add.at(pi, (O, I), dz)
        np.add.at(pj, (O, J), dz)
        Ro = np.stack([pi @ B, pj @ B], 1)
        g[a:a + 2 * self.nq] = Ro.sum(0).ravel()
        g[a + 2 * self.nq:] = Ro.ravel()
        return g

    def fit(self, rows, lam):
        rows = [r for r in rows if r["good"].any()]

        def f(w):
            L, G = lam * (w @ w), 2 * lam * w
            for r in rows:
                z, aux = self.scores(w, r)
                m = z.max()
                p = np.exp(z - m)
                Z = p.sum()
                pg = p * r["good"]
                Zg = pg.sum() + 1e-300
                L += np.log(Z) - np.log(Zg)
                G = G + self.grad(r, aux, p / Z - pg / Zg)
            return L, G
        o = minimize(f, np.zeros(self.size), jac=True, method="L-BFGS-B", options=dict(maxiter=120))
        return o.x

    def test(self, w, rows):
        out = dict(n=len(rows), e2e=0, op=0, bind=0, op_oracle=0, bind_oracle=0, distract_n=0, distract_e2e=0)
        for r in rows:
            s, z = r["s"], self.scores(w, r)[0]
            right = r["val"]
            k = int(z.argmax())
            c = r["cand"][k]
            ok = right[k] == s["ans"]
            pair_ok = set(c[1:]) == set(s["pair"]) and (c[0] != "rem" or s["op"] != "rem" or c[1:] == s["pair"])
            out["e2e"] += ok
            out["op"] += c[0] == s["op"]
            out["bind"] += pair_ok
            m = np.array([x[0] == s["op"] for x in r["cand"]])
            out["op_oracle"] += right[int(np.where(m, z, -np.inf).argmax())] == s["ans"]
            m = np.array([tuple(x[1:]) == s["pair"] for x in r["cand"]])
            out["bind_oracle"] += right[int(np.where(m, z, -np.inf).argmax())] == s["ans"]
            if s["distract"]:
                out["distract_n"] += 1
                out["distract_e2e"] += ok
        by = {}
        for r in rows:
            k = int(self.scores(w, r)[0].argmax())
            by.setdefault(r["s"]["text"], []).append(int(r["val"][k] == r["s"]["ans"]))
        self.templates = {t: round(sum(x) / len(x), 2) for t, x in by.items()}
        return {k: (v if k in ("n", "distract_n") else round(v / max(1, out["distract_n"] if k == "distract_e2e" else out["n"]), 3)) for k, v in out.items()}


ARMS = {"floor": (), "words": ("words",), "words+match": ("words", "match"), "base": ("base",), "base+match": ("base", "match"), "shufbase+match": ("base", "match"), "oldbase+match": ("base", "match"),
        "embonly+match": ("base", "match"), "base+words+match": ("base", "words", "match")}
SIZES = [10, 25, 50, 100, 250, 1000]


def main():
    out = sys.argv[1]
    run = executor()
    bases = {"base": Base("ckpt/ctx100k-H1@3+K4@3"), "shuf": Base("ckpt/ctx100k-H1@3+K4@3", 1), "old": Base("ckpt/day-100k-BC-pen"), "emb": Base("ckpt/ctx100k-H1@3+K4@3", emb=True)}
    missing = {w for op in T for grp in T[op] for t in grp for w in t.split() if w not in "PROABD" and w not in bases["base"].ix} | {w for w in [*WORD, *NAMES, *NAMES2, *OBJS, *OBJS2] if w not in bases["base"].ix}
    assert not missing, missing
    res = dict(argv=sys.argv, sizes=SIZES, rows=[])
    lam = float(os.environ.get("G001_LAM", "0.1"))
    for seed in [int(x) for x in os.environ.get("G001_SEEDS", "100,101").split(",")]:
        r = random.Random(f"g001:{seed}")
        TT = folds(seed)
        train = [story(r, "train", TT) for _ in range(max(SIZES))]
        tests = {k: [story(random.Random(f"g001:{seed}:{k}:{i}"), k, TT) for i in range(300)] for k in ("G0", "G1", "G2", "G3")}
        bayes = {k: round(sum(any(run(op, WORD[s["toks"][i]], WORD[s["toks"][j]]) == s["ans"] for op in OPS for i, j in itertools.permutations(s["pos"], 2)) for s in v) / len(v), 3) for k, v in tests.items()}
        print("seed", seed, "reachable", bayes, flush=True)
        for arm, kinds in ARMS.items():
            b = bases["shuf" if "shuf" in arm else "emb" if "emb" in arm else "old" if "old" in arm else "base"] if "base" in kinds else None
            for n in SIZES:
                t0 = time.time()
                S, Q, names = featurise(train[:n], kinds, b)
                rows, norm = assemble(train[:n], S, Q, run)
                m = Model(S.shape[1] + 1, len(next(iter(Q[0].values()))))
                w = m.fit(rows, lam)
                rec = dict(seed=seed, arm=arm, n=n, lam=lam, secs=None, splits={})
                for k, v in tests.items():
                    S2, Q2, _ = featurise(v, kinds, b, names)
                    rec["splits"][k] = m.test(w, assemble(v, S2, Q2, run, norm)[0])
                    if k == "G3":
                        rec["g3_templates"] = m.templates
                rec["secs"] = round(time.time() - t0, 1)
                res["rows"].append(rec)
                print(seed, arm, n, {k: (x["e2e"], x["op"], x["bind"]) for k, x in rec["splits"].items()}, rec["secs"], flush=True)
                json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
