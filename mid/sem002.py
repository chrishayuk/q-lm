"""MID-SEM-002 (exploratory): what MID-SEM-001 lacked, added without touching its learners' documents' format or the frozen sem001.py.

1. APPLICABILITY CONDITIONS, acquired: for each role, if in EVERY training transition the role's count was known before (or in every one
   unknown/absent), that is recorded as the operation's condition and checked with definedness. Nothing says which operations have one.
2. EFFECTS THAT CALL ACQUIRED PROGRAMS: the term space gains one application of a capability from the computational library (mul, rem, max2,
   absdiff: programs acquired from input/output by their own learners), executed through mid/exec_modes.py with order (supplied, acquired):
   no native substitution; a call outside the program's contract is refused and the reading is undefined. Terms with only ADD/SUB are tried first.
3. A LATER LEARNER: D (times, leftover, q_max, q_gap) is acquired after A, B, C and merged with their documents.
4. KEEPING SEVERAL READINGS: a beam of executable readings, scored by summed log-odds; a reading that later makes a sentence undefined loses.
    python3 mid/sem002.py posthoc OUT.json          # set S again (now development) with conditions and the beam
    python3 mid/sem002.py freeze                    # document hashes for A, B, C, D
    python3 mid/sem002.py eval OUT.json             # set S2, once
"""
import hashlib, itertools, json, os, random, sys, threading
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import sem001 as S
import sem_teacher2 as T2
import exec_modes

S.T = T2
S.PACKS["D"] = ["times", "leftover", "q_max", "q_gap"]
CAPS = ["mul", "rem", "max2", "absdiff"]
ARM, LAM, N = "emb+words", 0.1, 50
EX, USE = None, dict(pre=True)


def executor():
    global EX
    if EX is None:
        import address001 as A
        lib = {c["name"]: c for c in A.build(100, CAPS, dict(libraries=[]), threading.Lock())}
        assert set(lib) == set(CAPS), lib.keys()
        EX = exec_modes.Executor(lib, order=("supplied", "acquired"))
    return EX


def terms():
    L = ["n", "x", "y"]
    prim = [(o, a, b) for o in ("ADD", "SUB") for a in L for b in L]
    cap = [(o, a, b) for o in CAPS for a in L for b in L]
    t2 = [(o, t, l) for o in ("ADD", "SUB") for t in prim for l in L] + [(o, l, t) for o in ("ADD", "SUB") for t in prim for l in L]
    return [(0, t) for t in L] + [(1, t) for t in prim] + [(1.5, t) for t in cap] + [(2, t) for t in t2]


def ev(t, env):
    if isinstance(t, str):
        v = env[t]
        if not isinstance(v, int):
            raise KeyError(t)
        return v
    a, b = ev(t[1], env), ev(t[2], env)
    if t[0] in ("ADD", "SUB"):
        return executor().call(t[0].lower(), a, b)
    v = executor().call(t[0], a, b) if a >= 0 and b >= 0 else None
    if v is None:
        raise KeyError("refused")
    return v


_apply, _transition = S.apply_effect, S.transition


def acquire(exs):
    """As sem001.acquire_effect, with two changes. (a) Among the hypotheses that fit, up to the size of the smallest (or one capability call),
    one that fits under EITHER assignment of people to roles in every example is preferred: it explains the examples with no latent choice. Without
    this the latent assignment absorbs a comparison: `the larger of two` is fitted by the term x with x chosen per example, which no sentence can bind.
    (b) Each role's applicability condition is read off the examples."""
    ar = max(set(len(S.people(e)) for e in exs), key=[len(S.people(e)) for e in exs].count)
    exs = [e for e in exs if len(S.people(e)) == ar]
    orients = [(0, 1), (1, 0)] if ar == 2 else [(0,)]
    query = "answer" in exs[0]

    def env(e, o):
        p = [S.people(e)[i] for i in o]
        g = lambda name: e["before"].get(name) if isinstance(e["before"].get(name), int) else None
        return dict(n=e["n"], x=g(p[0]), y=g(p[1]) if ar == 2 else None), p

    def ok(h, e, o, r):
        ev_, p = env(e, o)
        bef, aft = e["before"].get(p[r], S.ABSENT), e["after"].get(p[r], S.ABSENT)
        if h == "KEEP":
            return bef == aft
        if h == "UNKNOWN":
            return aft is None and bef is not None
        v = S.run_term(h, ev_)
        return v is not None and aft == v and not isinstance(aft, bool)
    fits = []
    if query:
        for size, t in S.TERMS:
            m = np.array([[S.run_term(t, env(e, o)[0]) == e["answer"] for o in orients] for e in exs])
            if m.any(1).all():
                fits.append((size, [t], m))
    else:
        H = [(0, "KEEP"), (0, "UNKNOWN")] + S.TERMS
        fit = {(hi, r): np.array([[ok(h, e, o, r) for o in orients] for e in exs]) for hi, (_, h) in enumerate(H) for r in range(ar)}
        for combo in sorted(itertools.product(range(len(H)), repeat=ar), key=lambda c: (sum(H[i][0] for i in c), c)):
            if all(H[i][1] == "KEEP" for i in combo):
                continue
            m = np.logical_and.reduce([fit[i, r] for r, i in enumerate(combo)])
            if m.any(1).all():
                fits.append((sum(H[i][0] for i in combo), [H[i][1] for i in combo], m))
                if len(fits) > 40:
                    break
    if not fits:
        return None, None, 0
    near = [f for f in fits if f[0] <= max(fits[0][0], 1.5)]
    size, terms_, m = next((f for f in near if f[2].all()), fits[0])
    roles = [env(e, orients[int(np.argmax(row))])[1] for e, row in zip(exs, m)]
    eff = dict(kind="query" if query else "update", arity=ar, terms=terms_, symmetric=bool(m.all()) and ar == 2, alternatives=len(fits))
    eff["pre"] = []
    for r in range(ar):
        known = [isinstance(e["before"].get(rl[r]), int) for e, rl in zip(exs, roles)]
        eff["pre"].append("known" if all(known) else "unknown" if not any(known) else None)
    return eff, roles, len(exs)


def apply(eff, state, names, n):
    if USE["pre"]:
        for name, p in zip(names, eff.get("pre", [])):
            if p and (p == "known") != isinstance(state.get(name), int):
                return None
    return _apply(eff, state, names, n)


def transition(x, r, names=S.L1):
    op = x["op"]
    if op not in S.PACKS["D"]:
        return _transition(x, r, names)
    t = x["text"].split()
    a, b = t[x["a"]], (t[x["b"]] if x.get("b") is not None else None)
    n = int(t[x["n"]]) if x.get("n") is not None else None
    before = {a: r.randint(0, 60)}
    if op == "times":
        before[a] = r.randint(0, 40)
        if r.random() < .5:
            before[b] = None
    if op in ("q_max", "q_gap"):
        before[b] = r.randint(0, 60)
        while before[b] == before[a]:
            before[b] = r.randint(0, 60)
    for name in r.sample([m for m in names if m not in t], r.randint(0, 2)):
        before[name] = r.choice([None] + [r.randint(0, 40)] * 5)
    out = T2.apply(before, op, a, b, n)
    ex = dict(toks=t, n=n, before=before, op=op)
    ex.update(answer=out) if op.startswith("q_") else ex.update(after=out)
    return ex


S.TERMS, S.ev, S.acquire_effect, S.apply_effect, S.transition = terms(), ev, acquire, apply, transition


class Beam(S.System):
    """Up to K readings of the story so far are kept. Each sentence extends a reading by every defined outcome above the background (both role
    assignments), or by nothing; a reading's score is the sum of the log-odds of what it applied. The answer is that of the best reading that has one."""
    K = 4

    def readings(self, toks, state, register):
        nums = [int(t) for t in toks if t.isdigit()]
        lex, outs = (self.ref["ref"]["lexicon"] if self.ref else []), []
        for lo, op, d in self.scores(toks):
            if lo < 0:
                break
            pos = self.bind(d, op, toks)
            for k, order in enumerate([pos, pos[::-1]] if len(pos) == 2 else [pos]):
                named, names = [toks[i] for i in order if toks[i] not in lex], []
                for i in order:
                    names.append(self.resolve(toks[i], toks, register, names + named))
                out = S.apply_effect(d["ops"][op]["effect"], state, names, nums[0] if nums else None) if len(set(names)) == len(names) else None
                if out is not None and all(out != o[2] for o in outs):
                    outs.append((lo - 0.5 * k, op, out, names))
        return outs

    def story(self, toks):
        beam = [(0.0, {}, [], None, [])]
        for idx in S.T.sentences(toks):
            st, nxt = [toks[i] for i in idx], []
            for score, state, register, ans, trace in beam:
                rd = self.readings(st, state, register)
                for lo, op, out, names in rd + [(0.0 if not rd else -2.0, "none", None, [])]:
                    s2, a2 = (out, ans) if isinstance(out, dict) else (state, out if out is not None else ans)
                    reg = list(register)
                    for p in [t for t in st if t in s2] + [p for p in names if p in s2 and p not in st]:
                        reg = [q for q in reg if q != p] + [p]
                    nxt.append((score + lo, s2, reg, a2, trace + [(op, dict(s2), a2, [o[2] for o in rd])]))
            nxt.sort(key=lambda h: -h[0])
            beam = []
            for h in nxt:
                if all((h[1], h[3]) != (g[1], g[3]) for g in beam):
                    beam.append(h)
                if len(beam) == self.K:
                    break
        best = next((h for h in beam if h[3] is not None), beam[0])
        return best[3], best[4]


def build(packs, bg, base, letters="ABCD", joint=False, arm=ARM, lam=LAM, n=N, seed=0):
    refs = packs["C"].get("ref", [])[:min(120, max(15, n * 12 // 5))]
    if joint:
        return [S.learn({op: packs[p][op] for p in letters for op in S.PACKS[p]}, refs if "C" in letters else None, bg, S.ARMS[arm], lam, base, seed, n, "joint")]
    return [S.learn({op: packs[p][op] for op in S.PACKS[p]}, refs if p == "C" else None, bg, S.ARMS[arm], lam, base, seed, n, p) for p in letters]


def run(out, path, letters, extra=True):
    base = S.Base()
    packs, bg = {p: S.load_pack(p) for p in letters}, S.background(base)[:200]
    docs = build(packs, bg, base, letters)
    if out == "freeze":
        print(json.dumps(dict(arm=ARM, lam=LAM, n=N, documents={d["learner"]: d["id"] for d in docs}, effects={op: d["ops"][op]["effect"] for d in docs for op in d["ops"]},
                              code={f: hashlib.sha256(open(f"{HERE}/{f}", "rb").read()).hexdigest()[:16] for f in ("sem001.py", "sem002.py", "exec_modes.py")})))
        return
    stories = [json.loads(l) for l in open(path)]
    by = {d["learner"]: d for d in docs}
    systems = {"merged": S.System(docs, base), "merged, reverse order": S.System(docs[::-1], base), "merged, beam": Beam(docs, base)}
    for p in letters:
        systems[f"without {p}"] = S.System([d for d in docs if d["learner"] != p], base)
    if extra:
        systems.update({"joint": S.System(build(packs, bg, base, letters, joint=True), base), "no definedness": S.System(docs, base, veto=False), "no exchange": S.System(docs, base, swap=False),
                        "no reference": S.System(docs, base, use_ref=False)})
    res = dict(arm=ARM, lam=LAM, n=N, letters=letters, set=path, set_sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(), documents={d["learner"]: d["id"] for d in docs},
               effects={op: d["ops"][op]["effect"] for d in docs for op in d["ops"]}, systems={},
               stories=[dict(id=x["id"], needs=S.needs(x)[0], pronoun=S.needs(x)[1], unseen=int(x["id"].split("-")[1]) > 80, ops=[g["op"] for g in x["sentences"]]) for x in stories])
    for k, sysm in systems.items():
        USE["pre"] = True
        res["systems"][k] = S.score_stories(sysm, stories)
        print(f"{k:24s} answer {S.mean(res['systems'][k], 'answer')} trace {S.mean(res['systems'][k], 'trace')} states {S.mean(res['systems'][k], 'step')}", flush=True)
    USE["pre"] = False
    for k in ("merged", "merged, beam"):
        res["systems"][k + ", no conditions"] = S.score_stories(systems[k], stories)
        print(f"{k + ', no conditions':24s} answer {S.mean(res['systems'][k + ', no conditions'], 'answer')} trace {S.mean(res['systems'][k + ', no conditions'], 'trace')}", flush=True)
    res["execution"] = executor().report()
    print(res["execution"])
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "posthoc":
        run(sys.argv[2], f"{S.SEM}/evalS/items.jsonl", "ABC")
    if sys.argv[1] == "freeze":
        run("freeze", None, "ABCD")
    if sys.argv[1] == "eval":
        run(sys.argv[2], f"{S.SEM}/evalS2/items.jsonl", "ABCD")
