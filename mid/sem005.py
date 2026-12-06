"""MID-SEM-005 (exploratory): which tokens can be an ENTITY is acquired, and binding is confined to them.

SEM-002's commonest failure on set S2: a role bound to a token that is no person ("mia found 3 more" read as "someone has 3 more than mia"), which
then gets a count. Here an entity recogniser is learned from the same training transitions: the keys of the states the teacher shows are the positive
tokens, every other token of those sentences is negative; the features are the token's frozen input embedding only (no word identity, so unseen
names can pass). A role may bind only to a token the recogniser accepts or a referring token of the reference part; an operation with fewer
admissible positions than roles is not a reading. Everything else is SEM-002's frozen system. The beam of 4 readings is the primary reader.
    python3 mid/sem005.py dev OUT.json            # sets S and S2 (both development now)
    python3 mid/sem005.py eval OUT.json SET       # a fresh set, once
"""
import json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import sem002 as Z
S = Z.S


def entity_model(packs, base, lam=Z.LAM, n=Z.N, shuffle=False):
    """Log-linear entity recogniser over a token's embedding, from the training transitions of every pack (state keys against other tokens)."""
    X, y, r = [], [], random.Random("sem005")
    for p in packs:
        for op in S.PACKS[p]:
            for x in packs[p][op][:n]:
                e = Z.transition(x, r) if p == "D" else S.transition(x, r)
                keys = set(e["before"]) | set(e.get("after", {}))
                emb = base.emb(e["toks"], shuffle)
                for t, v in zip(e["toks"], emb):
                    if not t.isdigit():
                        X.append(np.append(v, 1.0))
                        y.append(0 if t in keys else 1)
    W = S.fit_classes(np.array(X), np.array(y), 2, lam)
    return np.array(W)


class Entities:
    """Mixin for S.System / Z.Beam."""
    ent, shuffle, soft = None, False, False

    def admissible(self, toks):
        lex = self.ref["ref"]["lexicon"] if self.ref else []
        s = np.hstack([self.base.emb(toks, self.shuffle), np.ones((len(toks), 1))]) @ self.ent.T
        return np.array([(not t.isdigit()) and (s[i, 0] > s[i, 1] or t in lex) for i, t in enumerate(toks)])

    def odds(self, toks):
        lex = self.ref["ref"]["lexicon"] if self.ref else []
        s = np.hstack([self.base.emb(toks, self.shuffle), np.ones((len(toks), 1))]) @ self.ent.T
        return np.array([-np.inf if t.isdigit() else 0.0 if t in lex else min(0.0, s[i, 0] - s[i, 1]) for i, t in enumerate(toks)])

    def scores(self, toks):
        if self.soft:
            return super().scores(toks)
        k = int(self.admissible(toks).sum())
        return [c for c in super().scores(toks) if c[2]["ops"][c[1]]["effect"]["arity"] <= k]

    def bind(self, d, op, toks):
        P = S.matrix(S.pos_feats(toks, d["kinds"], self.base), d["pcols"])
        ok = self.admissible(toks)
        sc = [P @ np.array(w) + self.odds(toks) if self.soft else np.where(ok, P @ np.array(w), -np.inf) for w in d["ops"][op]["bind"]]   # soft: the recogniser's doubt is a penalty, not a gate
        if len(sc) == 1:
            return [int(np.argmax(sc[0]))]
        j = sc[0][:, None] + sc[1][None, :]
        np.fill_diagonal(j, -np.inf)
        return [int(v) for v in np.unravel_index(np.argmax(j), j.shape)]


class Greedy(Entities, S.System):
    pass


class Beam(Entities, Z.Beam):
    pass


class SoftBeam(Entities, Z.Beam):
    soft = True


class SoftGreedy(Entities, S.System):
    soft = True


def main():
    mode, out = sys.argv[1], sys.argv[2]
    base = S.Base()
    packs, bg = {p: S.load_pack(p) for p in "ABCD"}, S.background(base)[:200]
    docs = Z.build(packs, bg, base, "ABCD")
    Entities.ent = entity_model(packs, base)
    names = ["evalS", "evalS2"] if mode == "dev" else [sys.argv[3]]
    held = [w for w in S.L2 if w in base.ix]
    other = [w for w in "the has apples gives more than found how many does and of them in all now some together".split() if w in base.ix]
    Entities.base, Entities.ref = base, None
    acc = lambda ws: float(np.mean((np.hstack([base.emb(ws), np.ones((len(ws), 1))]) @ Entities.ent.T).argmax(1) == 0))
    res = dict(documents={d["learner"]: d["id"] for d in docs}, entity=dict(unseen_names_accepted=acc(held), n_unseen=len(held), common_words_accepted=acc(other)), sets={})
    print(res["entity"], flush=True)
    del Entities.base, Entities.ref
    Z.USE["pre"] = True
    for name in names:
        stories = [json.loads(l) for l in open(f"{S.SEM}/{name}/items.jsonl")]
        res["sets"][name] = {}
        systems = {"beam + soft entities": SoftBeam(docs, base), "greedy + soft entities": SoftGreedy(docs, base), "beam + entities (primary)": Beam(docs, base), "greedy + entities": Greedy(docs, base), "beam (SEM-002)": Z.Beam(docs, base), "greedy (SEM-002 primary)": S.System(docs, base),
                   "beam + entities, without D": Beam([d for d in docs if d["learner"] != "D"], base), "beam + entities, reverse order": Beam(docs[::-1], base)}
        for k, sysm in systems.items():
            rr = S.score_stories(sysm, stories)
            res["sets"][name][k] = rr
            print(f"{name:7s} {k:32s} answer {S.mean(rr, 'answer')} trace {S.mean(rr, 'trace')}", flush=True)
    res["execution"] = Z.executor().report()
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
