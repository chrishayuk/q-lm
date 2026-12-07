"""Parity of the engine's story read WITH CONTEXTUAL KEYS (qlm branch engine/story-read-context-keys) with the numpy
research model (v6/hist_bind.py GenModelBind, QLM-BND-006/008): at every position of some dev stories, the engine's story
session (base_logits: story read + interaction block + the state's readout, composed by v6/engine_candidate.py) equals
GenModelBind.logits. Usage: QLM_REPR=<dir whose qlm is the branch build> PYTHONPATH=<same> python3
tools/story_read_ctxkeys_parity.py --state runs/explore/bnd006-NAME.npz [--stories 6]
Prototype status: parity check (dev 0-999 stories only)."""
import argparse, json, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "v6"))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--stories", type=int, default=6)
ap.add_argument("--out", default=None)
args = ap.parse_args()
sys.argv = sys.argv[:1]
import gen003 as G3  # noqa: E402
import hist_bind as HB  # noqa: E402
import engine_candidate as EC  # noqa: E402

V = G3.V
vocab = open(os.path.join(G3.FRCK, "vocab.txt")).read().splitlines()
spec = EC.write_spec("parity-tmp", "ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xLR", args.state)
_, eng, _ = EC.build(spec)
gm = HB.GenModelBind(G3, "H2xL+R", args.state, "runs/explore/bnd001-PREV@H2xLR.npy", len(vocab))
gm.content = HB.content_mask(vocab)
dv = [list(map(int, s)) for s in G3.SRC["fit"]]
sid = [int(x) for x in open("data/ts/dev.txt.story")][:len(dv)]
stories, cur = [], []
for s, i in zip(dv, sid):
    if cur and i != cur[0][1]:
        stories.append([x for x, _ in cur])
        cur = []
    cur.append((s, i))
stories = [s for s in stories if len(s) >= 4][:args.stories]
worst, n, late = 0.0, 0, 0
for story in stories:
    se = eng.story_session(4000)
    gm.reset()
    for k, sent in enumerate(story[:6]):
        for t, tok in enumerate(sent):
            worst = max(worst, float(np.abs(np.asarray(se.base_logits()) - gm.logits(sent[:t])).max()))
            se.push_unscored(tok)
            n += 1
            late += k >= 1
        gm.push([w for w in sent if w != V])
os.remove(spec)
res = {"state": args.state, "positions": n, "positions_with_context": late, "logits_max_abs": worst, "engine": EC.__name__}
print(json.dumps(res))
if args.out:
    json.dump(res, open(args.out, "w"), indent=1)
ok = worst < 1e-9 and late > 0
print("contextual-key story read parity: " + ("passed" if ok else "FAILED"))
sys.exit(0 if ok else 1)
