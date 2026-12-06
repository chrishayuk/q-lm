"""MID-SEM-008, post hoc on spent set S6: the same arms with the input embeddings of other frozen checkpoints (development comparison, not a test).
Only the embedding table `ein` and the vocabulary are read from a checkpoint; no engine state is used by the emb+words arm.
    python3 mid/sem008_bases.py OUT.json SET CKPT [CKPT ...]
"""
import json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import sem008 as M
S, Z = M.S, M.Z
import ckpt


def init(self, path):
    _, arr, self.vocab = ckpt.load(path)
    self.m, self.ix, self.ein, self.memo = None, {w: i for i, w in enumerate(self.vocab)}, arr["ein"], {}
    self.perm = list(range(len(self.vocab)))
    random.Random(1).shuffle(self.perm)


S.Base.__init__ = init
out, name, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
stories = [json.loads(l) for l in open(f"{S.SEM}/{name}/items.jsonl")]
Z.USE["pre"] = True
res = {}
for p in paths:
    try:
        base = S.Base(p)
        libs, _ = M.build(base, ["merged", "local", "global"])
        res[p] = dict(dim=int(base.ein.shape[1]), **{k: S.mean(S.score_stories(lib, stories), "answer") for k, lib in libs.items()})
    except Exception as e:
        res[p] = dict(error=repr(e)[:200])
    print(p, res[p], flush=True)
    json.dump(res, open(out, "w"), indent=1)
