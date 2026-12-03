"""QLM-BLOCK-001 S2-joint (docs/qlm-block-001-s2-plan.md, revision 3): the shared-state block.

The block outputs a representation. Each sentence prefix is a working graph in the native
engine (qlm): one frozen content operation (w, w, v) with relevance as lift 1 + R(a, k) and at
most 4 addressed nodes. It writes the addressed nodes' features (v = w: their word; v = c:
their class) onto the current node, with weight alpha = R / (sum R + 1). Those reads coexist in
the node's state.

The decoder (v5/loglinear.py) reads the state as evidence features over every next token:
- f_cur(y)  = log P(y | a), the current word;
- f_read(y) = sum_b alpha_b [log P(y | a, b) - log P(y | a)], the reads.
Both join S0's components' log-probabilities in one signed log-linear decoder.

Controls (dist4, randmass) select reads by position or at random (v5/s2.py's rules), inside
the same decoder. cur: the current-word feature only, with no reads (it isolates the reads'
contribution from the extra current-word evidence). The relevance R and the counts P(y | a, b), P(y | a) are S2.0's
(cross-fitted relevance, v5/s2.py).
Prototype status: experiment harness; S2-joint: S2's relevance run as a working-graph content operation (lift 1 +
R); uses qlm-wgraph.
"""
import math, os, sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import s2 as _s2

BUDGET = 4


EMBED = None  # the embedding .npz for the emb arms


class Block:
    def __init__(self, enc, V, arm, cls, p_uni, wid, log=print):
        import qlm
        self.arm, self.V1, self.END = arm, V + 1, V
        if arm.startswith("emb"):  # QLM-EMBED-001 E2a: bilinear feature-addressed head (Python path); EMBED = the .npz
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v6"))
            import embaddr
            E = np.load(EMBED)["matrix"]
            if arm == "embrandom":  # control: random embeddings of the same shape and scale
                E = np.random.default_rng(0).normal(0, E.std(), E.shape)
            self.arm, self.V1, self.END = arm, V + 1, V
            self.s2 = embaddr.EmbAddr(enc, V, E, cls=cls, p_uni=p_uni, wid=wid, log=log)
            self.U = np.array([p_uni(y) for y in range(self.V1)])
            self.native, self.multi, self.no_reads = False, False, False
            return
        mode = {"identity": "identity", "class": "class", "dist4": "dist4", "randmass": "randmass", "cur": "identity",
                "multi": "identity", "classaddr": "identity"}[arm]
        self.s2 = _s2.S2(enc, V, mode, cls=cls, p_uni=p_uni, wid=wid, log=log)
        self.U = np.array([p_uni(y) for y in range(self.V1)])
        self.native = arm in ("identity", "class", "multi", "classaddr")
        self.multi = arm in ("multi", "classaddr")  # S2-multi (plan revision 4): class-level addressing reading words
        self.no_reads = arm == "cur"  # control: the block's current-word feature only, no reads
        if self.multi:
            self.s2c = _s2.S2(enc, V, "identity", cls=cls, p_uni=p_uni, wid=wid, log=log, address="class")
            cls_int = [int(x) for x in cls]
            lw = qlm.LiftTable({(a, k): 1.0 + r for (a, k), r in self.s2.R.items() if a >= 0})
            lc = qlm.LiftTable({(a, k): 1.0 + r for (a, k), r in self.s2c.R.items() if a >= 0})
            ops, lifts = ([["w", "w", "w"], ["c", "c", "w"]], [lw, lc]) if arm == "multi" else ([["c", "c", "w"]], [lc])
            self.prog = qlm.Program(ops, lifts, cls_int, self.END, True, "final", None, max_addr=BUDGET)
            self.types = ["p1", "p2"] if arm == "multi" else ["p1"]
        elif self.native:
            v = "w" if arm == "identity" else "c"
            lift = qlm.LiftTable({(a, k): 1.0 + r for (a, k), r in self.s2.R.items() if a >= 0})
            self.prog = qlm.Program([["w", "w", v]], [lift], [int(x) for x in cls], self.END, True, "final", None, max_addr=BUDGET)

    def merged_reads(self, prefix):
        """[(alpha, b)] merged over heads (S3's node state), cached for the last prefix."""
        key = tuple(prefix)
        if getattr(self, "_mr_key", None) != key:
            a, heads = self.reads(list(prefix))
            heads = heads if self.multi else [heads]
            m = {}
            for h in heads:
                for b, al in h:
                    m[b] = m.get(b, 0.0) + al
            self._mr_key, self._mr = key, [(al, b) for b, al in m.items()]
        return self._mr

    def reads(self, prefix):
        """(a, [(alpha, b)]) at the end of a sentence prefix (word ids)."""
        a = prefix[-1] if prefix else _s2.START
        if self.no_reads:
            return a, []
        if not self.native:
            return self.s2._reads(list(prefix))
        if len(prefix) < 2:
            return a, ([[] for _ in self.types] if self.multi else [])  # one (empty) read list per head
        g = self.prog.graph()
        for tok in prefix:
            g.add(tok)
        g.run()  # frozen: the current node's reads depend only on the prefix
        if self.multi:  # one read list per addressing operation
            return a, [list(g.features(len(prefix) - 1, t).items()) for t in self.types]
        return a, list(g.features(len(prefix) - 1, "p1").items())

    def features(self, prefix):
        """[f_cur, f_read], each over all V1 tokens."""
        a, reads = self.reads(prefix)
        s2 = self.s2
        pa = self.U * _s2.BETA
        for y, c in s2.C1[a].items():
            pa[y] += c
        pa /= s2.N1[a] + _s2.BETA
        lpa = np.log(pa)
        heads = [[(w, b) for b, w in r] for r in reads] if self.multi else [reads if not self.native else [(w, b) for b, w in reads]]
        out = [lpa]
        for hr in heads:  # one evidence feature per addressing operation
            f_read = np.zeros(self.V1)
            for al, b in hr:
                v = _s2.BETA * pa.copy()
                for y, c in s2.C2[(a, b)].items():
                    v[y] += c
                v /= s2.N2[(a, b)] + _s2.BETA
                f_read += al * (np.log(v) - lpa)
            out.append(f_read)
        return out

    def check_native(self, sents, log=print):
        """The native reads against v5/s2.py's own rule (identity arm): same nodes, same weights."""
        if self.arm != "identity":
            return
        worst, mism = 0.0, 0
        for s in sents:
            for t in range(2, len(s) + 1):
                _, nat = self.reads(s[:t])
                _, py = self.s2._reads(s[:t])
                agg = {}
                for al, b in py:
                    agg[b] = agg.get(b, 0.0) + al
                nd = dict(nat)
                if set(nd) != set(agg):
                    mism += 1
                    continue
                worst = max([worst] + [abs(nd[b] - agg[b]) for b in agg])
        log(f"native reads against v5/s2.py: {mism} prefixes with different read sets; worst weight difference {worst:.1e}")
