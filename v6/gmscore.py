"""PRE-01 / ARCH-S diagnostics for a BND-005-format state (v6/hist.py GenModel: sentence model H2xL+R, story read, INT,
readout), so research reads (ARCH-K contextual keys/values) are measured on the same gates as engine candidates.
Sentences are pushed to the story read one at a time; a candidate is scored as a whole sentence including its END.
    python3 v6/gmscore.py NAME=STATE.npz ...     env GM_N (PRE-01 items, 400), GM_CTX (orig,shuf,last), GM_OUT (jsonl)"""
import json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pre01 as P
import archs as S
_argv = sys.argv; sys.argv = ["gmscore"]
import gen003 as G3  # noqa: E402  (changes directory to the repository root)
sys.argv = _argv
import hist as HH  # noqa: E402
import core  # noqa: E402

VP = "runs/explore/bnd001-PREV@H2xLR.npy"
SPLIT = re.compile(r'(?<=[.!?]) (?!")|(?<=[.!?] ") ')


def ids(s):
    return [core.wid[w] for w in s.split() if w in core.wid]


class Scorer:
    def __init__(self, state):
        if "archd-" in state:  # ARCH-D: the second block on the frozen first (v6/archd.py)
            import archd
            self.gm = archd.GenModel2(state)
        else:
            self.gm = HH.GenModel(G3, "H2xL+R", state, VP, len(core.vocab))

    def set_ctx(self, ctx):
        """ctx: a list of sentences (protocol v3), or one string split at sentence ends (ARCH-S's single lines)."""
        self.gm.reset()
        for s in (ctx if isinstance(ctx, (list, tuple)) else SPLIT.split(ctx) if ctx else []):
            if s.strip():
                self.gm.push(ids(s))
        self.snap = list(self.gm.hist)

    def cand(self, text):
        self.gm.hist = list(self.snap)
        seq = ids(text) + [G3.V]
        Z = self.gm.logits(seq, all_positions=True)
        Z = Z - Z.max(1, keepdims=True)
        lp = Z - np.log(np.exp(Z).sum(1, keepdims=True))
        k = len(seq) - 1 if os.environ.get("GM_NOEND") else len(seq)  # GM_NOEND: the END token is not scored
        return float(sum(lp[t, x] for t, x in enumerate(seq[:k])))

    def score(self, ctx, text):
        self.set_ctx(ctx)
        return self.cand(text)


if __name__ == "__main__":
    n = int(os.environ.get("GM_N", "400")); its = P.items(n, int(os.environ.get("PRE01_SEED", "1")))
    for arm in sys.argv[1:]:
        name, state = arm.split("=", 1); sc = Scorer(state)
        if not os.environ.get("GM_NOARCHS"):
            S.evaluate(lambda c, x: sc.score(c, x), name)
        for mode in [m for m in os.environ.get("GM_CTX", "orig,last").split(",") if m]:
            P.MODE = mode; res = []
            for it in its:
                sc.set_ctx(P.sentences(it, mode)); raw = [sc.cand(c) for c in it["cand"]]
                sc.set_ctx(""); prior = [sc.cand(c) for c in it["cand"]]
                npr = []
                for nc in P.neutral(it):
                    sc.set_ctx(nc); npr.append([sc.cand(c) for c in it["cand"]])
                res.append(P.row(raw, prior, list(np.mean(npr, 0)), it))
            P.report(name, res)
            if os.environ.get("GM_OUT"):
                with open(os.environ["GM_OUT"], "a") as f:
                    for it, r in zip(its, res):
                        f.write(json.dumps({"arm": name, "ctx": mode, "story": it["story"], "t": it["t"], **r}) + "\n")
