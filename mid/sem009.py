"""MID-SEM-009: recognition from STORIES WITH ANSWERS, and roles left unsaid.

SEM-008 consolidates recognition over documents' retained sentences. Here the further evidence is story text with its ANSWER only (no sentence
labels, no states): the library reads a training story keeping many readings, and a reading that EXECUTES TO THE STORY'S ANSWER supplies its
sentences as evidence (which capability, which positions fill its roles). Recognition is then refitted on the retained sentences plus that
evidence; effects and conditions are never changed. Two starting libraries, measured separately:
  seven      the seven state-supervised documents (SEM-007/008).
  answers    SEM-004's library: effects acquired from lessons with answers only, one document per operation (seed own/q_count and `some`
             state-supervised, as there). With a consolidated recogniser this is SEM-004's open arbitration problem again.
Systems per library (reader: beam of 4):
  own           each document's own recogniser (plain union)
  consolidated  one recogniser over the documents' retained sentences (SEM-008's global)
  stories-r     after round r of answer-verified story evidence (rounds 1, 2)
  +binder       and a further document acquired from the stories: for each capability a binding fitted on the verified readings (effect unchanged)
  +unsaid       and roles left unsaid: a role may be filled by the most recently mentioned person the sentence does not say (supplied interface, like
                the reference convention); what it costs, per capability and role, is learned from how often verified readings needed it
Training stories: the sets named in SEM009_TRAIN (spent sets; text and answer only are read for training. Their labels are read only to MEASURE the
evidence: how many sentences of the verified readings carry the right operation).
    SEM009_TRAIN=evalS,evalS2,evalS3,evalS4 python3 mid/sem009.py OUT.json TESTSET [TESTSET ...]      SEM009_LIBS=seven,answers
"""
import hashlib, json, math, os, random, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sem008 as M
import sem004 as L4
Z, S, V = M.Z, M.S, M.V
SEARCH = dict(K=16, MARGIN=3.0, TOP=5)
FLAT, UNSEEN = 2.0, 4.0
ARM = os.environ.get("SEM009_ARM", Z.ARM)            # representation arm of every fit (emb+words; words and shuf+words are the controls)


def refit(docs, evidence, bg, base, lam, extra=(), none=()):
    """One softmax over every capability of `docs`: retained sentences, story evidence (tokens, capability), background and sentences read as nothing."""
    kinds = next(iter(docs.values()))["kinds"]
    keys = sorted({M.sig(d, op) for d in docs.values() for op in d["classes"] if d["ops"][op]["effect"]})
    rows, y = [], []
    for p, d in docs.items():
        for toks, op in evidence.get(p, []):
            if op in d["ops"] and d["ops"][op]["effect"]:
                rows.append(M.feats(toks, kinds, base))
                y.append(keys.index(M.sig(d, op)))
    for toks, k in extra:
        rows.append(M.feats(toks, kinds, base))
        y.append(keys.index(k))
    for t in list(bg) + list(none):
        rows.append(M.feats(t, kinds, base))
        y.append(len(keys))
    cols = {}
    X = S.matrix(rows, cols, True)
    W = S.fit_classes(X, np.array(y), len(keys) + 1, lam)

    def score(toks):
        s = W @ S.matrix([M.feats(toks, kinds, base)], cols)[0]
        return {k: float(s[i] - s[-1]) for i, k in enumerate(keys)}
    return score


class Reader(M.Lib):
    """Beam reader that records, for each applied operation, its capability, the document whose binding was used and the positions of its roles
    (None: role not said, filled from the story so far). PEN: None (every role must be said), a number, or {(capability, role): cost}."""
    K, MARGIN, TOP, PEN = 4, 0.0, None, None

    def pen(self, key, k):
        return self.PEN.get((key, k), UNSEEN) if isinstance(self.PEN, dict) else self.PEN

    def readings(self, toks, state, register):
        nums = [int(t) for t in toks if t.isdigit()]
        n = nums[0] if nums else None
        lex, outs = (self.ref["ref"]["lexicon"] if self.ref else []), []
        for rank, (v, op, d) in enumerate(self.scores(toks)):
            if v < -self.MARGIN or (self.TOP and rank >= self.TOP):
                break
            pos, key = self.bind(d, op, toks), M.sig(d, op)
            cands = [(list(pos), 0.0)] + ([(pos[::-1], -0.5)] if len(pos) == 2 else [])
            if self.PEN is not None:
                if len(pos) == 1:
                    cands.append(([None], -self.pen(key, 0)))
                else:
                    cands += [(o, -self.pen(key, o.index(None))) for s in pos for o in ([None, s], [s, None])]
            for order, adj in cands:
                named = [toks[i] for i in order if i is not None and toks[i] not in lex]
                names = [None] * len(order)
                for j, i in enumerate(order):                       # roles that are said first
                    if i is not None:
                        names[j] = self.resolve(toks[i], toks, register, [x for x in names if x] + named)
                for j, i in enumerate(order):                       # then a role left unsaid: the most recent person the sentence does not say
                    if i is None:
                        c = [p for p in register[::-1] if p not in toks and p not in names]
                        names[j] = c[0] if c else None
                if None in names or len(set(names)) != len(names):
                    continue
                out = S.apply_effect(d["ops"][op]["effect"], state, names, n)
                if out is not None and all(out != o[2] for o in outs):
                    outs.append((v + adj, op, out, names, (key, d["learner"], tuple(order))))
        return outs

    def run(self, toks):
        beam = [(0.0, {}, [], None, [])]
        for idx in S.T.sentences(toks):
            st, nxt = [toks[i] for i in idx], []
            for score, state, register, ans, trace in beam:
                rd = self.readings(st, state, register)
                for lo, op, out, names, meta in rd + [(0.0 if not rd else -2.0, "none", None, [], None)]:
                    s2, a2 = (out, ans) if isinstance(out, dict) else (state, out if out is not None else ans)
                    reg = list(register)
                    for p in [t for t in st if t in s2] + [p for p in names if p in s2 and p not in st]:
                        reg = [q for q in reg if q != p] + [p]
                    nxt.append((score + lo, s2, reg, a2, trace + [(op, dict(s2), a2, [o[2] for o in rd], meta)]))
            nxt.sort(key=lambda h: -h[0])
            beam = []
            for h in nxt:
                if all((h[1], h[3]) != (g[1], g[3]) for g in beam):
                    beam.append(h)
                if len(beam) == self.K:
                    break
        return beam

    def story(self, toks):
        beam = self.run(toks)
        best = next((h for h in beam if h[3] is not None), beam[0])
        return best[3], [t[:4] for t in best[4]]


class Search(Reader):
    K, MARGIN, TOP = SEARCH["K"], SEARCH["MARGIN"], SEARCH["TOP"]


def harvest(reader, stories):
    """The best reading of each story that executes to its answer. Only text and answer are used; labels are read to measure the evidence."""
    ev, right, total, whole = [], 0, 0, 0
    for x in stories:
        toks = x["text"].split()
        h = next((h for h in reader.run(toks) if h[3] == x["answer"]), None)
        if h is None:
            continue
        sents = [[toks[i] for i in idx] for idx in S.T.sentences(toks)]
        ev.append([(st, t[4]) for st, t in zip(sents, h[4])])
        ok = [t[0] == g["op"] for t, g in zip(h[4], x["sentences"])]
        right, total, whole = right + sum(ok), total + len(ok), whole + all(ok)
    return ev, dict(stories=len(stories), verified=len(ev), sentences=total, sentence_operation_right=round(right / max(1, total), 3), stories_all_operations_right=whole)


def split(ev):
    extra = [(st, m[0]) for story in ev for st, m in story if m]
    none = [st for story in ev for st, m in story if not m]
    return extra, none


def penalties(ev):
    n, c = {}, {}
    for story in ev:
        for _, m in story:
            if m:
                for k, i in enumerate(m[2]):
                    n[(m[0], k)] = n.get((m[0], k), 0) + 1
                    c[(m[0], k)] = c.get((m[0], k), 0) + (i is None)
    return {k: -math.log((c[k] + 0.5) / (n[k] + 1)) for k in n}


def binder(ev, docs, base, lam, least=10):
    """A document acquired from the stories: per capability, a binding fitted on verified readings in which every role is said. Effects are copied."""
    kinds = next(iter(docs.values()))["kinds"]
    first = {}
    for p, d in docs.items():
        for op in d["classes"]:
            if d["ops"][op]["effect"]:
                first.setdefault(M.sig(d, op), (op, d["ops"][op]["effect"]))
    by = {}
    for story in ev:
        for st, m in story:
            if m and None not in m[2]:
                by.setdefault(m[0], []).append((S.pos_feats(st, kinds, base), list(m[2])))
    pcols, ops = {}, {}
    for fs in by.values():
        for f, _ in fs:
            S.matrix(f, pcols, True)
    for key, fs in by.items():
        if len(fs) >= least:
            op, eff = first[key]
            ops[op] = dict(effect=eff, examples=len(fs), bind=[S.fit_groups([S.matrix(f, pcols) for f, _ in fs], [pos[k] for _, pos in fs], lam).tolist() for k in range(eff["arity"])])
    dense = len(M.feats(["the"], kinds, base)[1])
    return dict(learner="stories", kinds=list(kinds), ops=ops, classes=sorted(ops), pcols=pcols, scols={}, recog=np.zeros((len(ops) + 1, dense)).tolist(),
                provenance="bindings from story readings verified by their answers (MID-SEM-009); effects copied from the library")


# ---------------------------------------------------------------- the two libraries
def seven(base, bg):
    packs = {p: S.load_pack(p) for p in M.LETTERS}
    docs = {p: V.learner(packs, p, bg, base, ARM) for p in M.LETTERS}
    return docs, {p: M.sentences(packs, p) for p in M.LETTERS}, {}


def answers(base, bg):
    """SEM-004's curriculum, unchanged in substance: each operation's effect from 50 lessons with answers, by means of the library before it."""
    packs = {p: S.load_pack(p) for p in "ABCD"}
    kinds = S.ARMS[ARM]
    of = {op: p for p in "ABCD" for op in S.PACKS[p]}
    train = {op: packs[of[op]][op][:50] for op in of}
    docs = {"seed": S.learn({op: packs["A"][op] for op in ("own", "q_count")}, None, bg, kinds, Z.LAM, base, 0, 50, "seed"),
            "reference": S.learn({}, packs["C"]["ref"][:120], [["the"]], kinds, Z.LAM, base, 0, 0, "reference"),
            "some": S.learn({"some": packs["C"]["some"]}, None, bg, kinds, Z.LAM, base, 0, 50, "some")}
    ev = {"seed": [(x["text"].split(), op) for op in ("own", "q_count") for x in packs["A"][op][:50]], "some": [(x["text"].split(), "some") for x in packs["C"]["some"][:50]]}
    library, known, log = [docs["seed"]], ["own", "q_count"], {}
    for op in L4.ORDER:
        r = random.Random(f"sem004:{op}")
        lessons = [L4.lesson(r, op, known, train) for _ in range(50)]
        sysm, best = L4.Library(library, base), None
        for which in ("statement", "question"):
            recs = [x for x in (L4.read_lesson(sysm, st, which) for st in lessons) if x]
            cov, eff, exs = L4.explain(recs, which) if recs else (0.0, None, [])
            cov = cov * len(recs) / len(lessons)
            if eff and (best is None or cov > best[0]):
                best = (cov, eff, exs, which)
        if best and best[0] >= 0.5:
            cov, eff, exs, which = best
            d = L4.document(op, eff, exs, bg, kinds, Z.LAM, base, stage=len(library))
            d["learner"] = "L:" + op
            library.append(L4.document(op, eff, exs, bg, kinds, Z.LAM, base, earlier=[t for p in ev for t, _ in ev[p] if p != "some"], stage=len(library)))
            docs["L:" + op], ev["L:" + op] = d, [(e["toks"], op) for e in exs]
            known.append(op)
            log[op] = dict(explained=round(cov, 3), terms=eff["terms"], pre=eff["pre"])
        else:
            log[op] = dict(explained=round(best[0], 3) if best else 0.0, note="not acquired")
    return docs, ev, log


def systems(docs, evidence, bg, base, train, log):
    out = {"own": Reader(docs, base)}
    score = refit(docs, evidence, bg, base, Z.LAM)
    out["consolidated"] = Reader(docs, base, score)
    ev = []
    for r in (1, 2):
        ev, m = harvest(Search(docs, base, score), train)
        log[f"round {r}"] = m
        print("  round", r, m, flush=True)
        extra, none = split(ev)
        score = refit(docs, evidence, bg, base, Z.LAM, extra, none)
        out[f"stories-{r}"] = Reader(docs, base, score)
    with_b = dict(docs, stories=binder(ev, docs, base, Z.LAM))
    log["binder"] = {op: o["examples"] for op, o in with_b["stories"]["ops"].items()}
    out["+binder"] = Reader(with_b, base, score)
    look = Search(with_b, base, score)
    look.PEN = FLAT
    ev3, m = harvest(look, train)
    m["sentences_with_an_unsaid_role"] = sum(1 for story in ev3 for _, x in story if x and None in x[2])
    log["round 3 (unsaid roles allowed)"] = m
    print("  round 3", m, flush=True)
    extra, none = split(ev3)
    pen = penalties(ev3)
    log["unsaid cost"] = sorted(round(v, 2) for v in pen.values())
    final = Reader(with_b, base, refit(docs, evidence, bg, base, Z.LAM, extra, none))
    final.PEN = pen
    out["+unsaid"] = final
    return out


def main():
    out, names = sys.argv[1], sys.argv[2:]
    base = S.Base()
    Z.USE["pre"] = True
    bg = S.background(base)[:200]
    tr = os.environ["SEM009_TRAIN"].split(",")
    train = [json.loads(l) for t in tr for l in open(f"{S.SEM}/{t}/items.jsonl")]
    res = dict(code={f: hashlib.sha256(open(f"{HERE}/{f}", "rb").read()).hexdigest()[:16] for f in ("sem001.py", "sem002.py", "sem004.py", "sem007.py", "sem008.py", "sem009.py")},
               train=tr, arm=ARM, search=SEARCH, libraries={}, sets={})
    libs = {}
    for name in os.environ.get("SEM009_LIBS", "seven,answers").split(","):
        print(name, flush=True)
        docs, evidence, log = (seven if name == "seven" else answers)(base, bg)
        log = dict(acquisition=log)
        for k, s in systems(docs, evidence, bg, base, train, log).items():
            libs[f"{name}: {k}"] = s
        res["libraries"][name] = log
    for name in names:
        path = f"{S.SEM}/{name}/items.jsonl"
        stories = [json.loads(l) for l in open(path)]
        res["sets"][name] = dict(sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(), systems={})
        for k, lib in libs.items():
            lib.memo = {}
            rr = S.score_stories(lib, stories)
            res["sets"][name]["systems"][k] = rr
            print(f"{name:7s} {k:24s} answer {S.mean(rr, 'answer')} states {S.mean(rr, 'states')} operations {S.mean(rr, 'op')}", flush=True)
        json.dump(res, open(out, "w"), indent=1)
    res["execution"] = Z.executor().report()
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
