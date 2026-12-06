"""MID-SEM-011 core: the reader with several conventions for an unsaid role, evidence bookkeeping, and the label-side MEASUREMENT of why a
story does not verify. Nothing here learns from sentence labels; `gold_steps` and `label_class` read them to measure (and for the Oracle arm).
See sem011.py for the systems and docs/mid/sem-011-protocol.md for the protocol.
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sem009 as N9
M, S, Z, V = N9.M, N9.S, N9.Z, N9.V
T2 = S.T
# Conventions for a role the sentence does not say (supplied interface; WHERE each applies, and at what cost, is learned from accepted evidence).
#   None     SEM-009's: the most recently mentioned person the sentence does not say
#   "prev"   the person the previous applied sentence was about: the first role of its operation
#   "first"  the first person of the story
CONVS = (None, "prev", "first")


class Memo:
    """Bindings memoised per (document, operation, sentence): the result is unchanged."""
    def bind(self, d, op, toks):
        if not hasattr(self, "bm"):
            self.bm = {}
        k = (d["learner"], op, tuple(toks))
        if k not in self.bm:
            self.bm[k] = super().bind(d, op, toks)
        return self.bm[k]


class AReader(Memo, N9.Reader):
    pass


class ASearch(Memo, N9.Search):
    pass


class XReader(Memo, N9.Reader):
    """SEM-009's reader, with (a) a set of conventions for an unsaid role, each with its own learned cost, (b) the roles' names kept in the trace,
    (c) the search exposed sentence by sentence so that one sentence can be opened to every capability and binding (localised repair).
    With CONV == (None,) and the same K, MARGIN, TOP, PEN it reads exactly as sem009.Reader (parity is asserted in sem011.py `parity`)."""
    CONV = (None,)

    def pen(self, key, k, conv=None):
        if isinstance(self.PEN, dict):
            return self.PEN.get((key, k) if conv is None else (key, k, conv), N9.UNSEEN)
        return self.PEN

    def fill(self, conv, toks, register, names, prev, first):
        if conv is None:
            c = [p for p in register[::-1] if p not in toks and p not in names]
            return c[0] if c else None
        p = prev if conv == "prev" else first
        return p if p is not None and p not in toks and p not in names else None

    def outcome(self, d, op, order, toks, state, register, prev, first, n):
        lex = self.ref["ref"]["lexicon"] if self.ref else []
        named = [toks[i] for i in order if isinstance(i, int) and toks[i] not in lex]
        names = [None] * len(order)
        for j, i in enumerate(order):
            if isinstance(i, int):
                names[j] = self.resolve(toks[i], toks, register, [x for x in names if x] + named)
        for j, i in enumerate(order):
            if not isinstance(i, int):
                names[j] = self.fill(i, toks, register, names, prev, first)
        if None in names or len(set(names)) != len(names):
            return None, names
        return S.apply_effect(d["ops"][op]["effect"], state, names, n), names

    def readings(self, toks, state, register, prev=None, first=None):
        nums = [int(t) for t in toks if t.isdigit()]
        n, outs = (nums[0] if nums else None), []
        for rank, (v, op, d) in enumerate(self.scores(toks)):
            if v < -self.MARGIN or (self.TOP and rank >= self.TOP):
                break
            pos, key = self.bind(d, op, toks), M.sig(d, op)
            cands = [(list(pos), 0.0)] + ([(pos[::-1], -0.5)] if len(pos) == 2 else [])
            if self.PEN is not None:
                for c in self.CONV:
                    if len(pos) == 1:
                        cands.append(([c], -self.pen(key, 0, c)))
                    else:
                        cands += [(o, -self.pen(key, o.index(c), c)) for s in pos for o in ([c, s], [s, c])]
            for order, adj in cands:
                out, names = self.outcome(d, op, order, toks, state, register, prev, first, n)
                if out is not None and all(out != o[2] for o in outs):
                    outs.append((v + adj, op, out, names, (key, d["learner"], tuple(order))))
        return outs

    @staticmethod
    def context(trace):
        prev = next((t[5][0] for t in trace[::-1] if t[5]), None)
        first = next((t[5][0] for t in trace if t[5]), None)
        return prev, first

    def extend(self, h, st, rd=None):
        """Every continuation of reading h over sentence st (rd: the readings to offer; default the reader's own)."""
        score, state, register, ans, trace = h
        if rd is None:
            rd = self.readings(st, state, register, *self.context(trace))
        out = []
        for lo, op, o, names, meta in rd + [(0.0 if not rd else -2.0, "none", None, [], None)]:
            s2, a2 = (o, ans) if isinstance(o, dict) else (state, o if o is not None else ans)
            reg = list(register)
            for p in [t for t in st if t in s2] + [p for p in names if p in s2 and p not in st]:
                reg = [q for q in reg if q != p] + [p]
            out.append((score + lo, s2, reg, a2, trace + [(op, dict(s2), a2, [x[2] for x in rd], meta, list(names))]))
        return out

    def prune(self, nxt, K=None):
        nxt.sort(key=lambda h: -h[0])
        beam = []
        for h in nxt:
            if all((h[1], h[3]) != (g[1], g[3]) for g in beam):
                beam.append(h)
            if len(beam) == (K or self.K):
                break
        return beam

    def run(self, toks, sents=None):
        beam = [(0.0, {}, [], None, [])]
        for st in sents or sentences(toks):
            beam = self.prune([g for h in beam for g in self.extend(h, st)])
        return beam

    # ------------------------------------------------------------ localised repair: one sentence opened
    def alternatives(self, st, h):
        """Every executable reading of sentence st after reading h that the reader's own search would NOT offer: any capability at any score,
        its roles bound to any of the positions that hold a person of the state, a referring word, or a member document's own choice, or left
        unsaid under any convention. One entry per (capability, names): [(v, op, out, names, meta, kind)], kind in operation, binding, implicit."""
        _, state, register, _, trace = h
        prev, first = self.context(trace)
        nums = [int(t) for t in st if t.isdigit()]
        n = nums[0] if nums else None
        lex = self.ref["ref"]["lexicon"] if self.ref else []
        own = self.readings(st, state, register, prev, first)
        std = {(m[0], tuple(names)) for _, _, _, names, m in own}
        near = {m[0] for _, _, _, _, m in own}
        sc = self.scores(st)
        near |= {M.sig(d, op) for rank, (v, op, d) in enumerate(sc) if v >= -self.MARGIN and not (self.TOP and rank >= self.TOP)}
        seen, out = set(std), []
        ent = [i for i, t in enumerate(st) if t in state or t in lex]
        for v, op, d in sc:
            pos, key = self.bind(d, op, st), M.sig(d, op)
            P = sorted(set(pos) | set(ent))
            if len(pos) == 1:
                orders = [(p,) for p in pos] + [(p,) for p in P if p not in pos] + [(c,) for c in CONVS]
            else:
                orders = [tuple(pos), tuple(pos[::-1])] + [(p, q) for p in P for q in P if p != q and [p, q] not in (pos, pos[::-1])]
                orders += [o for c in CONVS for p in P for o in ((c, p), (p, c))]
            for order in orders:
                o, names = self.outcome(d, op, order, st, state, register, prev, first, n)
                tag = (key, tuple(names))
                if o is None or tag in seen:
                    continue
                seen.add(tag)
                implicit = any(not isinstance(i, int) for i in order)
                kind = ("operation" if key not in near else "binding") if not implicit else ("implicit" if key in near else "operation+implicit")
                out.append((v, op, o, names, (key, d["learner"], tuple(order)), kind))
        return out


def sentences(toks):
    return [[toks[i] for i in idx] for idx in T2.sentences(toks)]


def reader(cls, docs, base, score, **kw):
    r = cls(docs, base, score)
    for k, v in kw.items():
        setattr(r, k, v)
    return r


# ---------------------------------------------------------------- evidence
def evidence_of(h, sents):
    """A reading as evidence: [(sentence, meta or None)], meta = (capability, document, order of positions; a non-integer marks an unsaid role)."""
    return [(st, t[4]) for st, t in zip(sents, h[4])]


def verify(rd, x):
    """The best reading of story x that executes to its answer (text and answer only), or None."""
    toks = x["text"].split()
    h = next((h for h in rd.run(toks) if h[3] == x["answer"]), None)
    return None if h is None else evidence_of(h, sentences(toks))


def said(ev):
    """Evidence in sem009's form for its binder: only readings' sentences, unsaid roles as None."""
    return [[(st, m and (m[0], m[1], tuple(i if isinstance(i, int) else None for i in m[2]))) for st, m in story] for story in ev]


def penalties(ev):
    """Cost of leaving role k of a capability unsaid under each convention: -log of how often accepted evidence needed it."""
    n, c = {}, {}
    for story in ev:
        for _, m in story:
            if m:
                for k, i in enumerate(m[2]):
                    n[(m[0], k)] = n.get((m[0], k), 0) + 1
                    if not isinstance(i, int):
                        kk = (m[0], k) if i is None else (m[0], k, i)
                        c[kk] = c.get(kk, 0) + 1
    out = {}
    for (key, k), tot in n.items():
        for conv in CONVS:
            kk = (key, k) if conv is None else (key, k, conv)
            out[kk] = -math.log((c.get(kk, 0) + 0.5) / (tot + 1))
    return out


# ---------------------------------------------------------------- measurement against the labels (never used to learn, except by the Oracle arm)
def gold_steps(x, docs):
    """The labelled reading replayed with the LIBRARY's effects: per sentence dict(st, op, key, names (in the effect's role order), order (positions,
    None where the name is not in the sentence), out, state, register, prev, first, ok). ok False: the library's effect does not give the teacher's outcome."""
    toks = x["text"].split()
    state, register, steps, prev, first = {}, [], [], None, None
    for st, g in zip(sentences(toks), x["sentences"]):
        op = g["op"]
        want = T2.apply(state, op, g.get("a"), g.get("b"), g.get("n"))
        step = dict(st=st, op=op, key=None, names=[], order=(), state=state, register=list(register), prev=prev, first=first, ok=True, want=want,
                    keys={M.sig(d, op) for d in docs.values() if op in d.get("ops", {}) and d["ops"][op].get("effect")})
        if op != "none":
            step["ok"] = False
            people = [p for p in (g.get("a"), g.get("b")) if p]
            for d in docs.values():
                if step["ok"] or not (op in d.get("ops", {}) and d["ops"][op].get("effect") and "bind" in d["ops"][op]):
                    continue
                eff = d["ops"][op]["effect"]
                for names in ([people, people[::-1]] if len(people) == 2 else [people]):
                    if len(names) != eff["arity"]:
                        continue
                    out = S.apply_effect(eff, state, names, g.get("n"))
                    if out is not None and out == want:
                        step.update(ok=True, key=M.sig(d, op), names=list(names), learner=d["learner"], order=tuple(st.index(p) if p in st else None for p in names))
                        break
        s2 = want if isinstance(want, dict) else state
        for p in [t for t in st if t in s2] + [p for p in step["names"] if p in s2 and p not in st]:
            register = [q for q in register if q != p] + [p]
        if step["names"]:
            prev, first = step["names"][0], first or step["names"][0]
        state = s2
        steps.append(step)
    return steps


def label_class(rd, x, docs):
    """Why the reader's search cannot follow the labelled reading: per sentence, from the labelled state before it, one of
    ok / effect (outside the library: its effect does not reproduce the step) / operation (the capability is outside the search's margin or top) /
    unsaid (a role's name is not in the sentence and no referring word stands for it) / reference (a referring word is resolved to someone else) /
    binding (names said, capability offered, positions wrong). Story: the sorted failing classes; `search` when every step is offered but no kept reading reaches the answer."""
    lex = rd.ref["ref"]["lexicon"] if rd.ref else []
    out = []
    for s in gold_steps(x, docs):
        if s["op"] == "none":
            out.append("ok")
            continue
        if not s["ok"]:
            out.append("effect")
            continue
        own = rd.readings(s["st"], s["state"], s["register"], s["prev"], s["first"])
        if any(o[2] == s["want"] for o in own):
            out.append("ok")
            continue
        sc = rd.scores(s["st"])
        near = {M.sig(d, op) for rank, (v, op, d) in enumerate(sc) if v >= -rd.MARGIN and not (rd.TOP and rank >= rd.TOP)}
        missing = [p for p in s["names"] if p not in s["st"]]
        prons = [t for t in s["st"] if t in lex]
        if len(missing) > len(prons):
            out.append("unsaid" if s["keys"] & near else "unsaid+operation")
        elif not s["keys"] & near:
            out.append("operation")
        else:
            out.append("reference" if missing else "binding")
    return out


def story_class(cl):
    bad = sorted(c for c in cl if c != "ok")
    if not bad:
        return "search"
    return bad[0] if len(bad) == 1 else ("several: same" if len(set(bad)) == 1 else "several: mixed")


def conv_coverage(stories, docs):
    """Measurement: for each labelled unsaid role, which convention names the right person."""
    rd = XReader(docs, None)
    tot, hit = 0, {c: 0 for c in CONVS}
    for x in stories:
        for s in gold_steps(x, docs):
            for j, p in enumerate(s["names"]):
                if p not in s["st"] and not any(t in T2.PRONOUNS for t in s["st"]):
                    tot += 1
                    others = [q for k, q in enumerate(s["names"]) if k != j]
                    for c in CONVS:
                        hit[c] += rd.fill(c, s["st"], s["register"], others, s["prev"], s["first"]) == p
    return dict(unsaid_roles=tot, **{str(c): v for c, v in hit.items()})
