"""MID-SEM-003 (exploratory): the INVENTORY of operations induced, not supplied.

SEM-001/002 tell each learner which of its examples belong to one operation. Here a learner gets its pack's transitions POOLED and unlabelled:
(sentence, state before, state after) or (question, state, answer). It groups them by what they DO: repeatedly, the effect hypothesis that
explains the most still-unexplained examples (smallest first on ties) becomes an operation and takes those examples; a group under MIN examples
is left out. Recognition and binding are then fitted per induced operation as before. Two wordings with one effect (how many more / the gap)
become one operation; one wording family with two effects is split. Nothing else changes (sem002's conditions, capability terms, executor).
    python3 mid/sem003.py OUT.json SET [LETTERS]     # SET: evalS (development) or evalS2 (after its primary scoring)
"""
import collections, itertools, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import sem002 as Z
S, MIN = Z.S, 4


def fits(exs, ar, query):
    """[(size, terms, mask over examples)] for every hypothesis that fits at least MIN examples under some role assignment."""
    orients = [(0, 1), (1, 0)] if ar == 2 else [(0,)]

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
    out = []
    if query:
        for size, t in S.TERMS:
            m = np.array([any(S.run_term(t, env(e, o)[0]) == e["answer"] for o in orients) for e in exs])
            if m.sum() >= MIN:
                out.append((size, [t], m))
        return out
    H = [(0, "KEEP"), (0, "UNKNOWN")] + S.TERMS
    fit = {(hi, r): np.array([[ok(h, e, o, r) for o in orients] for e in exs]) for hi, (_, h) in enumerate(H) for r in range(ar)}
    live = [[hi for hi in range(len(H)) if fit[hi, r].any(1).sum() >= MIN] for r in range(ar)]
    for combo in itertools.product(*live):
        if all(H[i][1] == "KEEP" for i in combo):
            continue
        m = np.logical_and.reduce([fit[i, r] for r, i in enumerate(combo)]).any(1)
        if m.sum() >= MIN:
            out.append((sum(H[i][0] for i in combo), [H[i][1] for i in combo], m))
    return out


def fits_one(exs, ar, query, terms_):
    global MIN
    keep, MIN = MIN, 1
    try:
        return [f for f in fits(exs, ar, query) if f[1] == terms_]
    finally:
        MIN = keep


def induce(items, r):
    """Induced operations for one learner: {name: [items]}, and a record of what each group is."""
    exs = [(x, S.transition(x, r)) for x in items]
    groups, record = {}, []
    by = collections.defaultdict(list)
    for x, e in exs:
        by["answer" in e, len(S.people(e))].append((x, e))
    for (query, ar), pairs in sorted(by.items()):
        if ar not in (1, 2):
            continue
        cand = fits([e for _, e in pairs], ar, query)
        left = np.ones(len(pairs), bool)
        while True:
            top = max(((c[2] & left).sum() for c in cand), default=0)
            if top < MIN:
                break
            best = min((c for c in cand if (c[2] & left).sum() >= 0.9 * top), key=lambda c: (c[0], -(c[2] & left).sum()))   # the smallest hypothesis within a tenth of the widest
            take = best[2] & left
            for i in np.flatnonzero(take):          # an example kept only if the hypothesis also explains fresh transitions of its sentence (coincidences go back)
                again = [S.transition(pairs[i][0], r) for _ in range(3)]
                if not all(c[2].all() for c in [next((f for f in fits_one(again, ar, query, best[1])), (0, 0, np.zeros(1, bool)))]):
                    take[i] = False
            if take.sum() < MIN:
                cand = [c for c in cand if c is not best]
                continue
            name = f"{'q' if query else 'u'}{ar}:{json.dumps(best[1])}"
            groups[name] = [x for (x, _), t in zip(pairs, take) if t]
            record.append(dict(name=name, n=int(take.sum()), gold=dict(collections.Counter(x["op"] for x in groups[name]))))
            left &= ~take
        if left.any():
            record.append(dict(name=f"unexplained {'q' if query else 'u'}{ar}", n=int(left.sum()), gold=dict(collections.Counter(x["op"] for (x, _), t in zip(pairs, left) if t))))
    return groups, record


def main():
    out, name, letters = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "ABCD")
    base = S.Base()
    packs, bg = {p: S.load_pack(p) for p in letters}, S.background(base)[:200]
    refs = packs["C"].get("ref", [])[:120] if "C" in letters else None
    docs, res = [], dict(set=name, letters=letters, min=MIN, induced={})
    for p in letters:
        pool = [x for op in S.PACKS[p] for x in packs[p][op][:50]]
        random.Random(f"sem003:{p}").shuffle(pool)
        groups, record = induce(pool, random.Random(f"sem003:t:{p}"))
        res["induced"][p] = record
        print(p, [(g["name"], g["n"], g["gold"]) for g in record], flush=True)
        docs.append(S.learn(groups, refs if p == "C" else None, bg, S.ARMS[Z.ARM], Z.LAM, base, 0, 200, p + "-induced"))
    supplied = Z.build(packs, bg, base, letters)
    stories = [json.loads(l) for l in open(f"{S.SEM}/{name}/items.jsonl")]
    res["systems"] = {}
    for k, d in (("induced inventory", docs), ("supplied inventory", supplied)):
        rr = S.score_stories(S.System(d, base), stories)
        res["systems"][k] = dict(answer=S.mean(rr, "answer"), states=S.mean(rr, "states"), rows=[dict(id=x["id"], answer=x["answer"], states=x["states"]) for x in rr])
        print(k, "answer", S.mean(rr, "answer"), "every state right", S.mean(rr, "states"), flush=True)
    res["operations"] = {d["learner"]: {op: d["ops"][op]["effect"] and dict(terms=d["ops"][op]["effect"]["terms"], pre=d["ops"][op]["effect"]["pre"], examples=d["ops"][op]["examples"]) for op in d["ops"]} for d in docs}
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
