"""Structured evidence features for the native signed decoder (qlm.Decoder), exact.

For a sentence prefix, each component's log-probability over every token, as a compact
descriptor (cst, base_id, map_id, table, dense, override_tokens, override_values):
- **5-gram:** dense (knserve gives the full distribution).
- **class models:** P(y) = p(class(y) | history) P(y | class(y)). Log P(y) is
  log P(y | class(y)) (a registered base) + log pc[class(y)] (a per-position table over
  classes, through the registered class map). No overrides.
- **composite keys** (`generate.py` key_dist): two back-off levels over the model's unigram U.
  Outside the explicit entries, log P(y) = log U(y) + log(r1 r2). The explicit entries are
  overrides, computed exactly.
- **full-distribution models** (the HMM): dense.
- **S2-joint block** (v5/s2joint.py):
  - f_cur = log P(y | a): background log(BETA / (N1 + BETA)) + log U, with overrides at the
    current word's successors;
  - f_read = sum_b alpha_b [log P(y | a, b) - log P(y | a)]: background
    sum_b alpha_b log(BETA / (N2_b + BETA)), with overrides at the union of the reads'
    supports.
Same values as the dense code (`v5/loglinear.py` comps_at), up to floating-point order.
Prototype status: shared utility; structured evidence features (5-gram, class models, HMM) for the native signed
decoder; uses qlm-wgraph::decoder.
"""
import numpy as np


class Builder:
    def __init__(self, G, decoder, block=None, s3=None, s3_rules=(), e2c=None):
        self.G, self.dec, self.block = G, decoder, block
        self.e2c = e2c  # QLM-EMBED-001 E2c: construction-state code features (v6/e2c.py)
        self.s3, self.s3_rules = s3, list(s3_rules)  # S3.0 rule features (v5/s3.py), after the block's
        self.V1 = G["V"] + 1
        self.classes, self.models = G["classes"], G["models"]
        self.base_ids, self.class_info = {}, []
        for cm in self.classes:
            # P(y | class(y)) for every token, and each token's class index in class_dist's order
            cidx = np.empty(self.V1, dtype=np.int64)
            for y in range(self.V1 - 1):
                cidx[y] = cm.hard[y] if cm.hard[y] < cm.C else cm.UNK_C
            cidx[self.V1 - 1] = cm.END_C
            pw = cm.Pw[cidx, np.arange(self.V1)]
            self.class_info.append((self.dec.register_base(np.log(np.maximum(pw, 1e-300))), self.dec.register_map(cidx)))
        self.key_info = []
        for m in self.models:
            if hasattr(m, "full_dist") or getattr(m, "story", False):
                self.key_info.append(None)
                continue
            U = (np.array([m.uni.get(w, 0) for w in range(self.V1)]) + 0.01) / (m.N + 0.01 * self.V1)
            k = U.tobytes()
            if k not in self.base_ids:
                self.base_ids[k] = self.dec.register_base(np.log(U))
            self.key_info.append((self.base_ids[k], U))
        if block is not None:
            Ub = block.U
            k = Ub.tobytes()
            if k not in self.base_ids:
                self.base_ids[k] = self.dec.register_base(np.log(Ub))
            self.block_base = self.base_ids[k]

    def features(self, sent):
        G, out = self.G, []
        out.append((0.0, -1, -1, None, np.log(np.maximum(G["kn_dist"](sent), 1e-300)), None, None))
        for cm, (bid, mid) in zip(self.classes, self.class_info):
            hist = [cm.START_C, cm.START_C] + [cm.hard[w] for w in sent]
            pc = np.array([cm.p_tri(c, hist[-2], hist[-1]) for c in range(cm.C)] + [cm.p_tri(cm.UNK_C, hist[-2], hist[-1]), cm.p_tri(cm.END_C, hist[-2], hist[-1])])
            out.append((0.0, bid, mid, np.log(np.maximum(pc, 1e-300)), None, None, None))
        D_, START = G["D_"], G["START"]
        for m, info in zip(self.models, self.key_info):
            if info is None:
                out.append((0.0, -1, -1, None, np.log(np.maximum(m.full_dist(sent), 1e-300)), None, None))
                continue
            bid, U = info
            t = len(sent)
            v = sent[-1] if t else START
            r1, e1 = 1.0, {}
            if v in m.bt:
                tot, nd = m.bt[v]
                r1 = D_ * nd / tot
                e1 = {w: max(c - D_, 0) / tot for w, c in m.bi[v].items()}
            key = G["g"]["key_of"](m.tmpl, sent + [0], t) if m.tmpl else None
            r2, e2 = 1.0, {}
            if key is not None and key in m.ct:
                tot2, nd2 = m.ct[key]
                r2 = D_ * nd2 / tot2
                e2 = {w: max(c - D_, 0) / tot2 for w, c in m.c[key].items()}
            supp = sorted(set(e1) | set(e2))
            vals = [np.log(max(r2 * (r1 * U[w] + e1.get(w, 0.0)) + e2.get(w, 0.0), 1e-300)) for w in supp]
            out.append((float(np.log(r1 * r2)), bid, -1, None, None, np.array(supp, dtype=np.int64), np.array(vals)))
        if self.block is not None:
            out += self.block_features(list(sent))
        if self.s3 is not None:
            st = self.s3.state(list(sent), self.block.merged_reads(list(sent)))
            out += [self.s3.descriptor(r, st) for r in self.s3_rules]
        if self.e2c is not None:
            out += self.e2c.descriptors(list(sent))
        return out

    def block_features(self, prefix):
        b = self.block
        s2, B = b.s2, 1.0
        a, reads = b.reads(prefix)
        if getattr(b, "multi", False):  # one read feature per addressing operation (shared decoder counts)
            heads = [[(w, x) for x, w in r] for r in reads]
        else:
            heads = [[(w, x) for x, w in reads] if b.native else reads]
        U = b.U
        n1 = s2.N1[a]
        c1 = s2.C1[a]
        lpa_bg = np.log(B / (n1 + B))
        pa = lambda y: (c1.get(y, 0) + B * U[y]) / (n1 + B)
        cur = (float(lpa_bg), self.block_base, -1, None, None, np.array(sorted(c1), dtype=np.int64),
               np.array([np.log(pa(y)) for y in sorted(c1)]))
        out = [cur]
        for reads in heads:
            cst, supp = 0.0, set()
            for al, x in reads:
                cst += al * np.log(B / (s2.N2[(a, x)] + B))
                supp |= set(s2.C2[(a, x)])
            supp = sorted(supp)
            vals = []
            for y in supp:
                v = 0.0
                for al, x in reads:
                    n2 = s2.N2[(a, x)]
                    c = s2.C2[(a, x)].get(y)
                    v += al * (np.log((c + B * pa(y)) / (n2 + B)) - np.log(pa(y)) if c is not None else np.log(B / (n2 + B)))
                vals.append(v)
            out.append((float(cst), -1, -1, None, None, np.array(supp, dtype=np.int64), np.array(vals)))
        return out
