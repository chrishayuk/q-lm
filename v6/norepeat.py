"""ARCH-025 (generation setting only): a soft penalty on a token that would complete an n-gram already present in this
document. Teacher-forced TinyStories rewards restatement (ARCH-016), so this is a decoding term chosen by reading, never by
bits. Spec: {"base_spec", "rep_n", "rep_g"}."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class RepBackend:
    lossy_text = True

    def __init__(self, spec_path):
        sys.path.insert(0, HERE)
        import lamdev as LD
        self.spec = json.load(open(spec_path))
        self.inner = LD.load(self.spec["base_spec"])
        for k in ("END", "unk", "n_vocab", "empty_context_prefix", "encode", "decode", "words"):
            setattr(self, k, getattr(self.inner, k))
        self.model = getattr(self.inner, "model", None)
        self.n, self.g = int(self.spec["rep_n"]), float(self.spec["rep_g"])
        self.checkpoint_id = f"norepeat(n={self.n},g={self.g:g})+{self.inner.checkpoint_id}"
        self.path = spec_path

    def session(self, max_tokens):
        return _RS(self, self.inner.session(max_tokens))


class _RS:
    def __init__(self, be, inner):
        self.be, self.inner, self.hist, self.cont = be, inner, [], {}

    def next_log_probs(self):
        lp = np.asarray(self.inner.next_log_probs())
        k = self.be.n - 1
        nxt = self.cont.get(tuple(self.hist[-k:])) if len(self.hist) >= k else None
        if not nxt:
            return lp
        out = lp.copy(); out[list(nxt)] += self.be.g
        m = out.max(); return out - (m + np.log(np.exp(out - m).sum()))

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)]); self.push_unscored(tok); return lp

    def push_unscored(self, tok):
        t = int(tok); k = self.be.n - 1
        if len(self.hist) >= k:
            self.cont.setdefault(tuple(self.hist[-k:]), set()).add(t)
        self.hist.append(t); self.inner.push_unscored(t)
