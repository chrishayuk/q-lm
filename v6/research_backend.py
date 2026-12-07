"""RESEARCH-CODE BACKEND (2026-12-07 overnight): a q-lm numpy model behind BENCH-001's backend interface.

Not an engine result. It lets the benchmark track score a research state (the sentence model H2xL+R, the distance-aware
story read of QLM-BND-005 and the INT block, one state file) through the same adapter as engine checkpoints:
    encode(text) -> ids, decode(ids), session(max_tokens) -> push(tok) -> log p (nats), push_unscored(tok),
    next_log_probs() over the 8,526 entries (words + END); attributes END, unk, n_vocab, empty_context_prefix.
Text handling copies BENCH-001's QLMBackend (qlm.tokenize, END after . ! ? and a closing quote when more follows).
The story read sees the last `win` completed sentences of the session (as in generation, v6/hist.py GenModel).

    from research_backend import ResearchBackend            # with QLM_REPR=<engine module dir> set, cwd anywhere
    be = ResearchBackend("runs/explore/bnd005-dv3.npz")     # paths relative to the q-lm root
Options: bind=True for a binding-read state (v6/hist_bind.py, QLM-BND-006); read=False drops the story read (the sentence model + INT alone: the 'no memory' control)."""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TERMINAL = {".", "!", "?"}
NO_SPACE_BEFORE = re.compile(r" ([.,!?;:%)'])")
NO_SPACE_AFTER = re.compile(r"([($]) ")


class ResearchBackend:
    lossy_text = True

    def __init__(self, state="runs/explore/bnd005-dv3.npz", lm="H2xL+R", vp="runs/explore/bnd001-PREV@H2xLR.npy", read=True, bind=False):
        cwd, argv = os.getcwd(), sys.argv
        sys.path.insert(0, HERE)
        sys.argv = [argv[0] if argv else "research_backend"]
        try:
            import gen003 as G3  # chdirs to the q-lm root; loads the research frames (slow: minutes)
            import hist as HH
            import hist_bind as HB
        finally:
            sys.argv = argv
        self.G3 = G3
        root = os.getcwd()
        os.chdir(cwd)
        import qlm

        self.qlm = qlm
        self.vocab = open(os.path.join(root, G3.FRCK, "vocab.txt")).read().splitlines()
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.gm = (HB.GenModelBind if bind else HH.GenModel)(G3, lm, os.path.join(root, state), os.path.join(root, vp), len(self.vocab),
                              norm=os.path.join(root, "runs/explore/blk001-norm.npz"))
        if bind:
            self.gm.content = HB.content_mask(self.vocab)
        if not read:
            self.gm.win = 0
        self.END = G3.V
        self.unk = self.index.get("<unk>")
        self.n_vocab = self.END + 1
        self.empty_context_prefix = []
        self.checkpoint_id = f"research:{os.path.basename(state)}{'' if read else ':noread'}"
        self.path = os.path.join(root, state)

    def words(self, text):
        out = []
        ws = self.qlm.tokenize(text)
        for i, w in enumerate(ws):
            out.append(w)
            nxt = ws[i + 1] if i + 1 < len(ws) else None
            if w in TERMINAL and nxt is not None and nxt != '"':
                out.append(None)
            elif w == '"' and i > 0 and ws[i - 1] in TERMINAL and nxt is not None:
                out.append(None)
        return out

    def encode(self, text):
        return [self.END if w is None else self.index.get(w, self.unk) for w in self.words(text)]

    def decode(self, ids):
        words = ["\n" if i == self.END else self.vocab[i] for i in ids]
        text = " ".join(words).replace(" \n ", "\n").replace(" \n", "\n").replace("\n ", "\n")
        return NO_SPACE_AFTER.sub(r"\1", NO_SPACE_BEFORE.sub(r"\1", text))

    def session(self, max_tokens):
        return ResearchSession(self)


class ResearchSession:
    def __init__(self, be):
        self.be, self.gm, self.cur, self._lp = be, be.gm, [], None
        self.gm.reset()

    def next_log_probs(self):
        if self._lp is None:
            z = np.asarray(self.gm.logits(self.cur), dtype=float)
            z = z - z.max()
            self._lp = z - np.log(np.exp(z).sum())
        return self._lp

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)])
        self.push_unscored(tok)
        return lp

    def push_unscored(self, tok):
        tok = int(tok)
        if tok == self.be.END:
            if self.gm.win > 0:
                self.gm.push(self.cur)
            self.cur = []
        else:
            self.cur.append(tok)
        self._lp = None
