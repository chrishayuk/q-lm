"""MID-SEM-004 (exploratory): operations acquired from STORIES AND ANSWERS ONLY, each one by means of the operations acquired before it.

SEM-001/002 show a learner the state before and after every training sentence. Here only a SEED (own, q_count) is learned that way. Every later
operation is taught by lessons: short stories with their answer, no state, no labels. In a lesson the library acquired so far reads what it can;
the state it has built stands in for the missing supervision. The new operation's effect is the smallest hypothesis under which the lesson stories
come out at their answers (the remaining known question being applied to the hypothesised state). Each acquired operation becomes ITS OWN document
and joins the library: the library grows one operation at a time and nothing already in it is refitted.

A lesson is: sentences establishing counts (own), one sentence of the new operation, one question. Supplied by the curriculum: the order of the
lessons, and that the new thing is either the sentence before the question or the question (which of the two is not told: both are tried and the
better explanation kept). Not supplied: which operation, its roles, its effect, its condition. The teacher (sem_teacher2) writes the lessons from the
packs' TRAINING sentences; `some` is not taught (an unstated amount leaves no trace in an answer).
    python3 mid/sem004.py OUT.json SET        # SET: evalS, evalS2 (after its primary scoring)
"""
import hashlib, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import sem002 as Z
S, T2 = Z.S, Z.T2
ORDER = ["gain", "lose", "q_total", "q_diff", "transfer", "more", "fewer", "total", "times", "leftover", "q_max", "q_gap"]
OF = {op: p for p, ops in S.PACKS.items() for op in ops}
NAN = float("nan")


def lesson(r, op, known, sents, names=S.L1):
    """One lesson story for `op`, made of training sentences: own sentences, the new sentence, a question (a known one unless op is a question)."""
    while True:
        a, b, c = r.sample(names, 3)
        roles, num, _ = T2.EFFECT[op]
        state, plan = {}, []
        two = "b" in roles
        told = op in ("more", "fewer", "total", "times")              # b gets its count from the sentence
        for p in [a] + ([b] if two and not told else []) + ([c] if r.random() < .3 else []):
            v = r.randint(2, 40)
            plan.append(("own", p, None, v))
            state = T2.apply(state, "own", p, None, v)
        r.shuffle(plan)
        n = None
        if num:
            n = {"lose": r.randint(1, max(1, state[a])), "transfer": r.randint(1, max(1, state[a])), "fewer": r.randint(1, max(1, state[a])), "total": state[a] + r.randint(1, 30),
                 "times": r.randint(2, 9), "leftover": r.randint(2, 12)}.get(op, r.randint(1, 30))
        if n is not None and n > 60:
            continue
        try:
            if op.startswith("q_"):
                if op == "q_diff" and state[a] <= state[b] or op in ("q_max", "q_gap") and state[a] == state[b]:
                    continue
                plan.append((op, a, b if two else None, None))
                ans = T2.apply(state, op, a, b if two else None, None)
            else:
                plan.append((op, a, b if two else None, n))
                state = T2.apply(state, op, a, b if two else None, n)
                qs = [q for q in known if q.startswith("q_")]
                q = r.choice(qs)
                ppl = [b] if told else [p for p in ([a, b] if two else [a]) if isinstance(state.get(p), int)]     # a lesson asks about what its sentence told
                if len(T2.EFFECT[q][0]) == 2:
                    others = [p for p in state if isinstance(state[p], int)]
                    if len(others) < 2:
                        continue
                    x = r.choice(ppl)
                    y = r.choice([p for p in others if p != x])
                    x, y = (x, y) if r.random() < .5 else (y, x)
                    if q == "q_diff" and state[x] <= state[y]:
                        x, y = y, x
                    if state[x] == state[y]:
                        continue
                    plan.append((q, x, y, None))
                else:
                    plan.append((q, r.choice(ppl), None, None))
                ans = T2.apply(state, *plan[-1])
        except (ValueError, KeyError, TypeError):
            continue
        toks = []
        for o, x, y, m in plan:
            it = r.choice(sents[o])
            t = it["text"].split()
            if any(w in S.L1 for i, w in enumerate(t) if i not in (it.get("a"), it.get("b"))):
                break
            if it.get("a") is not None:
                t[it["a"]] = x
            if it.get("b") is not None:
                t[it["b"]] = y
            if it.get("n") is not None:
                t[it["n"]] = str(m)
            toks += t
        else:
            return dict(toks=toks, answer=ans, op=op)


QTERM = {"x": lambda x, y: x, "y": lambda x, y: y, "ADD": lambda x, y: x + y, "SUB": lambda x, y: x - y, "absdiff": lambda x, y: np.abs(x - y), "max2": np.maximum}


def qvalue(eff, vals):
    """A known question's answer from the (array) counts of its bound people; NaN where undefined."""
    t = eff["terms"][0]
    if isinstance(t, str):
        return vals[0] if t == "x" else vals[1]
    g = lambda z: vals[0] if z == "x" else vals[1]
    return QTERM[t[0]](g(t[1]), g(t[2]))


def read_lesson(sysm, st, which):
    """Reads a lesson with the library so far. `which`: 'statement' (the sentence before the question is new) or 'question'. Returns the state before
    the new sentence, its tokens and number, and for a new statement the known question's reading (effect, people in both orders)."""
    toks, state, register = st["toks"], {}, []
    sents = [[toks[i] for i in idx] for idx in T2.sentences(toks)]
    new = len(sents) - (2 if which == "statement" else 1)
    if new < 1:
        return None
    for s in sents[:new]:
        op, names, out = sysm.sentence(s, state, register)
        if not isinstance(out, dict):
            return None                                        # the library cannot read the set-up: not a usable lesson
        state = out
        register = [q for q in register if q not in s] + [t for t in s if t in state]
    nums = [int(t) for t in sents[new] if t.isdigit()]
    rec = dict(toks=sents[new], n=nums[0] if nums else None, before=state, answer=st["answer"])
    if which == "statement":
        q = sents[-1]
        sc = [(lo, op, d) for lo, op, d in sysm.scores(q) if lo > 0 and d["ops"][op]["effect"]["kind"] == "query"]
        if not sc:
            return None
        _, op, d = sc[0]
        pos = sysm.bind(d, op, q)
        rec["question"] = (d["ops"][op]["effect"], [q[i] for i in pos])
    return rec


def people_of(rec):
    """The new sentence's people: its tokens that already have an entry in the state, or that the following question asks about."""
    keys = set(rec["before"]) | set(rec.get("question", (None, []))[1])
    out = []
    for t in rec["toks"]:
        if t in keys and t not in out:
            out.append(t)
    return out


def explain(recs, which):
    """The smallest hypothesis (within a tenth of the widest) that brings the most lessons to their answers. Returns (coverage, effect, examples)."""
    H = [(0, "KEEP"), (0, "UNKNOWN")] + S.TERMS
    by = {}
    for rec in recs:
        by.setdefault(len(people_of(rec)), []).append(rec)
    best = None
    for ar, rs in by.items():
        if ar not in (1, 2) or len(rs) < 4:
            continue
        orients = [(0, 1), (1, 0)] if ar == 2 else [(0,)]
        if which == "question":
            cov = []
            for size, t in S.TERMS:
                m = np.zeros((len(rs), len(orients)), bool)
                for i, rec in enumerate(rs):
                    for j, o in enumerate(orients):
                        p = [people_of(rec)[k] for k in o]
                        g = lambda nm: rec["before"].get(nm) if isinstance(rec["before"].get(nm), int) else None
                        m[i, j] = S.run_term(t, dict(n=rec["n"], x=g(p[0]), y=g(p[1]) if ar == 2 else None)) == rec["answer"]
                cov.append((int(m.any(1).sum()), size, [t], m))
        else:
            # value of every single-role hypothesis, for every lesson, assignment and role: V[h, lesson, assignment, role]
            V = np.full((len(H), len(rs), len(orients), ar), NAN)
            for i, rec in enumerate(rs):
                for j, o in enumerate(orients):
                    p = [people_of(rec)[k] for k in o]
                    g = lambda nm: rec["before"].get(nm) if isinstance(rec["before"].get(nm), int) else None
                    env = dict(n=rec["n"], x=g(p[0]), y=g(p[1]) if ar == 2 else None)
                    for hi, (_, h) in enumerate(H):
                        for r_ in range(ar):
                            v = g(p[r_]) if h == "KEEP" else None if h == "UNKNOWN" else S.run_term(h, env)
                            V[hi, i, j, r_] = NAN if v is None or v < 0 else v
            shape = (len(H),) * ar
            fit = np.zeros((len(rs), len(orients)) + shape, bool)
            for i, rec in enumerate(rs):
                eff, qp = rec["question"]
                for j, o in enumerate(orients):
                    p = [people_of(rec)[k] for k in o]

                    def after(nm):
                        if nm in p:
                            r_ = p.index(nm)
                            return V[:, i, j, r_].reshape([-1 if k == r_ else 1 for k in range(ar)])
                        v = rec["before"].get(nm)
                        return np.full((1,) * ar, v if isinstance(v, int) else NAN)
                    ok = np.zeros(shape, bool)
                    for order in ([qp, qp[::-1]] if len(qp) == 2 else [qp]):          # the known question, with its role assignment exchanged if undefined
                        with np.errstate(invalid="ignore"):
                            a = qvalue(eff, [after(nm) for nm in order]) + np.zeros(shape)
                        ok |= (a == rec["answer"])
                        if eff.get("symmetric") or len(qp) == 1:
                            break
                        ok &= True
                    fit[i, j] = ok
            anyfit = fit.any(1)                                                        # lessons x hypotheses
            count = anyfit.sum(0)
            size = sum(np.array([h[0] for h in H]).reshape([-1 if k == r_ else 1 for k in range(ar)]) for r_ in range(ar)) + np.zeros(shape)
            keepall = np.ones(shape, bool)
            keepall[(0,) * ar] = False                                                 # all KEEP explains nothing
            ident = [next(i for i, h in enumerate(H) if h[1] == v) for v in ("x", "y")]
            for r_ in range(ar):                                                       # x' = x is KEEP under another name
                sl = [slice(None)] * ar
                sl[r_] = ident[r_]
                keepall[tuple(sl)] = np.zeros(shape, bool)[tuple(sl)] | (ar == 2 and False)
            if ar == 2:                                                                # ... unless the other role does something
                keepall[ident[0], :] = keepall[0, :]
                keepall[:, ident[1]] = keepall[:, 0]
                keepall[ident[0], ident[1]] = False
            count = np.where(keepall, count, 0)
            top = count.max()
            cand = np.argwhere(count >= max(4, 0.9 * top))
            cand = sorted(cand.tolist(), key=lambda c: (size[tuple(c)], -count[tuple(c)], c))
            cov = [(int(count[tuple(c)]), float(size[tuple(c)]), [H[i][1] for i in c], fit[(slice(None), slice(None)) + tuple(c)]) for c in cand[:50]]
        if not cov:
            continue
        top = max(c[0] for c in cov)
        near = [c for c in cov if c[0] >= max(4, 0.9 * top)]
        if not near:
            continue
        small = min(c[1] for c in near)
        pool = [c for c in near if c[1] <= max(small, 1.5)]
        n_, size_, terms_, m = next((c for c in pool if m_all(c[3])), min(pool, key=lambda c: (c[1], -c[0])))
        exs = []
        for rec, row in zip(rs, m):
            if not row.any():
                continue
            o = orients[int(np.argmax(row))]
            p = [people_of(rec)[k] for k in o]
            ex = dict(toks=rec["toks"], n=rec["n"], before=rec["before"], roles=p)
            exs.append(ex)
        eff = dict(kind="query" if which == "question" else "update", arity=ar, terms=terms_, symmetric=bool(m_all(m)) and ar == 2, lessons=len(rs), explained=n_)
        eff["pre"] = []
        for r_ in range(ar):
            kn = [isinstance(e["before"].get(e["roles"][r_]), int) for e in exs]
            eff["pre"].append("known" if all(kn) else "unknown" if not any(kn) else None)
        if best is None or (n_ / len(recs), -size_) > (best[0], -best[3]):
            best = (n_ / len(recs), eff, exs, size_)
    return best[:3] if best else (0.0, None, [])


def m_all(m):
    rows = m[m.any(1)]
    return len(rows) > 0 and bool(rows.all())


def document(name, eff, exs, bg, kinds, lam, base, earlier=(), stage=0):
    """One operation's document from its explained lessons (recognition against the background, binding, the effect)."""
    doc = dict(learner=name, kinds=list(kinds), lam=lam, ops={name: dict(effect=eff, examples=len(exs))}, provenance="acquired from lessons with answers only (MID-SEM-004), by means of the library before it")
    pcols, feats = {}, []
    for e in exs:
        f = S.pos_feats(e["toks"], kinds, base)
        S.matrix(f, pcols, True)
        feats.append((f, [e["toks"].index(p) for p in e["roles"]]))
    doc["ops"][name]["bind"] = [S.fit_groups([S.matrix(f, pcols) for f, _ in feats], [pos[k] for _, pos in feats], lam).tolist() for k in range(eff["arity"])]
    bg = list(bg) + list(earlier)                      # the background, and the sentences of operations acquired earlier
    Sf = [S.sent_feats(e["toks"], kinds, base) for e in exs] + [S.sent_feats(t, kinds, base) for t in bg]
    scols = {}
    X = S.matrix(Sf, scols, True)
    doc.update(stage=stage, classes=[name], pcols=pcols, scols=scols, recog=S.fit_classes(X, np.array([0] * len(exs) + [1] * len(bg)), 2, lam).tolist())
    doc["id"] = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
    return doc


class Library(S.System):
    """Arbitration by ORDER OF ACQUISITION. A later operation's recogniser was fitted with the sentences of everything acquired before it as
    negatives (the learner's own earlier lessons; no earlier document is refitted), so its claim on a sentence is made in knowledge of the earlier
    operations, and theirs is not made in knowledge of it: among operations above the background, the later acquired is tried first."""

    def scores(self, toks):
        out = super().scores(toks)
        up = [c for c in out if c[0] > 0]
        return sorted(up, key=lambda c: -c[2].get("stage", 0)) + [c for c in out if c[0] <= 0]


def main():
    out, name = sys.argv[1], sys.argv[2]
    n_lessons = int(os.environ.get("SEM4_LESSONS", "50"))
    base = S.Base()
    packs, bg = {p: S.load_pack(p) for p in "ABCD"}, S.background(base)[:200]
    kinds = S.ARMS[Z.ARM]
    train = {op: packs[OF[op]][op][:50] for op in OF}
    seed = S.learn({op: packs["A"][op] for op in ("own", "q_count")}, None, bg, kinds, Z.LAM, base, 0, 50, "seed")          # the only state-supervised operations
    refdoc = S.learn({}, packs["C"]["ref"][:120], [["the"]], kinds, Z.LAM, base, 0, 0, "reference")                         # reference, as before (its own supervision)
    library, known, log = [seed], ["own", "q_count"], []
    memory = [x["text"].split() for op in ("own", "q_count") for x in packs["A"][op][:50]]
    plain = [seed]                                     # the same lessons, each document fitted against the background only
    for op in ORDER:
        r = random.Random(f"sem004:{op}")
        lessons = [lesson(r, op, known, train) for _ in range(n_lessons)]
        sysm = Library(library, base)
        best = None
        for which in ("statement", "question"):
            recs = [x for x in (read_lesson(sysm, st, which) for st in lessons) if x]
            cov, eff, exs = explain(recs, which) if recs else (0.0, None, [])
            cov = cov * len(recs) / len(lessons)
            if eff and (best is None or cov > best[0]):
                best = (cov, eff, exs, which)
        entry = dict(taught=op, lessons=len(lessons))
        if best and best[0] >= 0.5:
            cov, eff, exs, which = best
            library.append(document(f"L:{op}", eff, exs, bg, kinds, Z.LAM, base, earlier=memory, stage=len(library)))
            plain.append(document(f"L:{op}", eff, exs, bg, kinds, Z.LAM, base, stage=len(plain)))
            memory += [e["toks"] for e in exs]
            seen = [sysm.sentence(e["toks"], e["before"], [])[0] for e in exs]
            entry["library_read_them_as"] = {o: seen.count(o) for o in set(seen)}
            known.append(op)
            entry.update(read_as=which, explained=round(cov, 3), terms=eff["terms"], pre=eff["pre"], symmetric=eff["symmetric"])
        else:
            entry.update(read_as=None, explained=round(best[0], 3) if best else 0.0, note="not acquired")
        log.append(entry)
        print(entry, flush=True)
    stories = [json.loads(l) for l in open(f"{S.SEM}/{name}/items.jsonl")]
    sup = Z.build(packs, bg, base, "ABCD")
    res = dict(set=name, lessons=n_lessons, curriculum=log, documents={d["learner"]: d["id"] for d in library}, systems={})
    some = S.learn({"some": packs["C"]["some"]}, None, bg, kinds, Z.LAM, base, 0, 50, "some")       # `some` cannot be taught by answers; state-supervised, as a separate arm
    for k, docs, cls in (("lessons: fitted against earlier sentences, later first", library + [refdoc], Library), ("lessons: fitted against earlier sentences, by log-odds", library + [refdoc], S.System),
                         ("lessons: background only, by log-odds", plain + [refdoc], S.System), ("lessons: background only, later first", plain + [refdoc], Library), ("lessons: background only, later first + `some`", plain + [refdoc, some], Library), ("lessons (later first) + `some` (state-supervised)", library + [refdoc, some], Library),
                         ("state-supervised documents A+B+C+D", sup, S.System)):
        rr = S.score_stories(cls(docs, base), stories)
        res["systems"][k] = dict(answer=S.mean(rr, "answer"), states=S.mean(rr, "states"), rows=[dict(id=x["id"], answer=x["answer"], states=x["states"], ops=x["ops"], got=x["got"]) for x in rr])
        print(k, "answer", S.mean(rr, "answer"), "every state right", S.mean(rr, "states"), flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
