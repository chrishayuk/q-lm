"""ARCH-023: online (per-document) copy calibration over any backend.

The copy class is the set of content words already seen in this document. At every position the wrapper compares
the mass the model put on that class with whether the next word was in it, and keeps running sums with a prior
(H + a) / (M + a). The ratio r then rescales the class: p'(seen) = r p / Z, p'(other) = p / Z, Z = r m + 1 - m.
This is online estimation of one mixture weight per document, not a learned layer. Content words are words outside
the `nfreq` most frequent words of the training text.

Spec: {"base_spec", "prior", "rmin", "rmax", "nfreq"}.
"""
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def frequent_ids(be, n, lines=40000):
    path = os.path.join(ROOT, "runs/explore/arch023-freq.npy")
    if os.path.exists(path):
        f = np.load(path)
    else:
        c = Counter()
        with open(os.path.join(ROOT, "data/ts/train.txt")) as fh:
            for k, line in enumerate(fh):
                if k >= lines:
                    break
                c.update(be.encode(line.strip()))
        f = np.array([t for t, _ in c.most_common(2000)])
        np.save(path, f)
    return f[:n]


class OCBackend:
    lossy_text = True

    def __init__(self, spec_path):
        sys.path.insert(0, HERE)
        import lamdev as LD
        cwd = os.getcwd(); os.chdir(ROOT)
        try:
            self.spec = json.load(open(spec_path if os.path.isabs(spec_path) else os.path.join(cwd, spec_path)))
            self.inner = LD.load(self.spec["base_spec"])
            for k in ("END", "unk", "n_vocab", "empty_context_prefix", "encode", "decode", "words"):
                setattr(self, k, getattr(self.inner, k))
            self.model = getattr(self.inner, "model", None)
            freq = frequent_ids(self, int(self.spec["nfreq"]))
        finally:
            os.chdir(cwd)
        self.content = np.ones(self.n_vocab, bool)
        self.content[freq] = False
        self.content[[self.unk, self.END]] = False
        self.a = float(self.spec["prior"])
        self.rmin, self.rmax = float(self.spec["rmin"]), float(self.spec["rmax"])
        self.checkpoint_id = f"onlinecopy(a={self.a:g},r=[{self.rmin:g},{self.rmax:g}],nfreq={self.spec['nfreq']})+{self.inner.checkpoint_id}"
        self.path = spec_path

    def session(self, max_tokens):
        return _OCS(self, self.inner.session(max_tokens))


class _OCS:
    def __init__(self, be, inner):
        self.be, self.inner = be, inner
        self.seen = np.zeros(be.n_vocab, bool)
        self.H = self.M = 0.0
        self.cache = None

    def _base(self):
        if self.cache is None:
            self.cache = np.asarray(self.inner.next_log_probs())
        return self.cache

    def ratio(self):
        return float(np.clip((self.H + self.be.a) / (self.M + self.be.a), self.be.rmin, self.be.rmax))

    def next_log_probs(self):
        lp = self._base()
        if not self.seen.any():
            return lp
        r = self.ratio()
        m = float(np.exp(lp[self.seen]).sum())
        out = lp - np.log(r * m + 1.0 - m)
        out[self.seen] += np.log(r)
        return out

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)])
        self.push_unscored(tok)
        return lp

    def push_unscored(self, tok):
        t = int(tok)
        lp = self._base()
        if self.seen.any():
            self.M += float(np.exp(lp[self.seen]).sum())
        self.H += float(self.seen[t])
        self.inner.push_unscored(t)
        self.cache = None
        if self.be.content[t]:
            self.seen[t] = True
