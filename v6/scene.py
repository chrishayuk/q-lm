"""ARCH-028 (generation setting): a minimal entity state. The scene is the set of entities introduced in this
document, names (name_mask) and character nouns (speaker_mask), each with its pronoun class estimated from the
training text (the class of the first pronoun after it, kept at >= 80% agreement and at least 10 counts). A pronoun
of a class no entity in the scene has gets `g_scene` (once the scene holds at least one classed entity).
Spec: {"base_spec", "g_scene"}."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def entity_classes(be, M, ents, thr=0.8):
    path = os.path.join(ROOT, "runs/explore/arch028-classes.npz")
    A = {M.index[w] for w in ("he", "his", "him") if w in M.index}
    B = {M.index[w] for w in ("she", "her") if w in M.index}
    pron = {t: 1 for t in A} | {t: 2 for t in B}
    if os.path.exists(path):
        return np.load(path)["g"], pron
    cnt = np.zeros((be.n_vocab, 3))
    for line in open(os.path.join(ROOT, "data/ts/train.txt")):
        last = None
        for w in line.lower().split():
            i = M.index.get(w)
            if i is None:
                continue
            if i < len(ents) and ents[i]:
                last = i
            elif i in pron and last is not None:
                cnt[last, pron[i]] += 1; last = None
    tot = cnt[:, 1] + cnt[:, 2]
    g = np.zeros(be.n_vocab, np.int8)
    ok = tot >= 10
    g[ok & (cnt[:, 1] >= thr * tot)] = 1
    g[ok & (cnt[:, 2] >= thr * tot)] = 2
    np.savez(path, g=g)
    return g, pron


class SceneBackend:
    lossy_text = True

    def __init__(self, spec_path):
        sys.path.insert(0, HERE)
        import lamdev as LD
        from entcons import name_mask, speaker_mask
        self.spec = json.load(open(spec_path))
        cwd = os.getcwd(); os.chdir(ROOT)
        try:
            self.inner = LD.load(self.spec["base_spec"])
        finally:
            os.chdir(cwd)
        for k in ("END", "unk", "n_vocab", "empty_context_prefix", "encode", "decode", "words"):
            setattr(self, k, getattr(self.inner, k))
        self.model = getattr(self.inner, "model", None) or self.inner.inner.model
        ents = name_mask(self) | speaker_mask(self)
        self.cls, self.pron = entity_classes(self, self.model, ents)
        self.byclass = {c: np.array([t for t, k in self.pron.items() if k == c]) for c in (1, 2)}
        self.g = float(self.spec["g_scene"])
        self.checkpoint_id = f"scene(g={self.g:g})+{self.inner.checkpoint_id}"
        self.path = spec_path

    def session(self, max_tokens):
        return _SS(self, self.inner.session(max_tokens))


class _SS:
    def __init__(self, be, inner):
        self.be, self.inner, self.present = be, inner, set()

    def next_log_probs(self):
        lp = np.asarray(self.inner.next_log_probs())
        if not self.present:
            return lp
        out = lp
        for c in (1, 2):
            if c not in self.present:
                out = out.copy() if out is lp else out
                out[self.be.byclass[c]] += self.be.g
        if out is lp:
            return lp
        m = out.max(); return out - (m + np.log(np.exp(out - m).sum()))

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)]); self.push_unscored(tok); return lp

    def push_unscored(self, tok):
        t = int(tok); self.inner.push_unscored(t)
        if t < len(self.be.cls) and self.be.cls[t]:
            self.present.add(int(self.be.cls[t]))
