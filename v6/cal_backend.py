"""EXPLORATORY research backend (2026-12-07, QLM-ARCH-012): copy-channel calibration over an engine candidate.
S = the document's earlier content words (alphabetic, not <unk>, not in a fixed 30-word English function-word list).
At each position, the engine's mass m on S becomes m' = sigmoid((1 + a1) logit m + a0 + b d), where d is the
document's shrunk running (hit - mass) (needs the mass at every position, so b != 0 reads the engine at every push).
Distributions inside S and outside S are kept. Parameters (a0, a1, b, kappa) are fitted by max likelihood on TinyStories
dev stories (v6/copycal_fit.py); nothing is fitted on a benchmark.
Spec JSON: {"base_spec": ..., "a0": .., "a1": .., "b": .., "kappa": ..}"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from engine_candidate import CandidateBackend  # noqa: E402
ROOT = os.path.dirname(HERE)
STOP = set("the a an and to of in was he she it they his her i you that is on for with at as but had have be said not".split())


class CalBackend:
    lossy_text = True

    def __init__(self, spec_path):
        cwd = os.getcwd(); os.chdir(ROOT)
        try:
            self.spec = json.load(open(spec_path if os.path.isabs(spec_path) else os.path.join(cwd, spec_path)))
            self.inner = CandidateBackend(self.spec["base_spec"])
        finally:
            os.chdir(cwd)
        for k in ("END", "unk", "n_vocab", "empty_context_prefix", "encode", "decode", "words"):
            setattr(self, k, getattr(self.inner, k))
        M = self.inner.model
        self.content = np.array([w.isalpha() and w not in STOP for w in (M.word(i) for i in range(self.END))] + [False])
        self.content[self.unk] = False
        self.a0, self.a1 = float(self.spec["a0"]), float(self.spec["a1"])
        self.b, self.kappa = float(self.spec.get("b", 0.0)), float(self.spec.get("kappa", 5.0))
        self.checkpoint_id = f"copycal(a0={self.a0:g},a1={self.a1:g},b={self.b:g},kappa={self.kappa:g})+{self.inner.checkpoint_id}"
        self.path = spec_path

    def session(self, max_tokens):
        return _Session(self, self.inner.session(max_tokens))


class _Session:
    def __init__(self, be, inner):
        self.be, self.inner = be, inner
        self.S = []; self.inS = np.zeros(be.n_vocab + 1, bool)
        self.hs = self.ms = 0.0; self.n = 0; self._m = None

    def _mass(self, lp):
        if not self.S:
            return None
        return float(np.exp(lp[self.S]).sum())

    def next_log_probs(self):
        lp = np.asarray(self.inner.next_log_probs())
        m = self._mass(lp); self._m = m
        if m is None:
            return lp
        be = self.be; m = min(max(m, 1e-9), 1 - 1e-9)
        d = (self.hs - self.ms) / (self.n + be.kappa)
        z = (1 + be.a1) * np.log(m / (1 - m)) + be.a0 + be.b * d
        lm2 = -np.logaddexp(0, -z); l1m2 = -np.logaddexp(0, z)
        out = lp + (l1m2 - np.log(1 - m))
        out[self.S] = lp[self.S] + (lm2 - np.log(m))
        return out

    def _advance(self, tok):
        tok = int(tok)
        if self.S and self.be.b != 0.0:
            m = self._m
            if m is None:
                m = self._mass(np.asarray(self.inner.next_log_probs()))
            self.hs += float(self.inS[tok]); self.ms += m; self.n += 1
        self._m = None
        if tok < len(self.be.content) and self.be.content[tok] and not self.inS[tok]:
            self.inS[tok] = True; self.S.append(tok)

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)])
        self._advance(tok)
        self.inner.push_unscored(int(tok))
        return lp

    def push_unscored(self, tok):
        self._advance(tok)
        self.inner.push_unscored(int(tok))
