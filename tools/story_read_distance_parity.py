"""Parity of the engine's DISTANCE-AWARE story read (qlm branch engine/story-read-distance: qlm.StoryRead with
value_maps / query_bias / bias) with the numpy research model of QLM-BND-005 (v6/hist.py), on a fitted state file
(runs/explore/bnd005-*.npz: Q, K, U, beta, M, INT, W, win; T must be zero: state transitions are not in the engine).
1. fit frame (dev 0-999): reads = hist.Hist.forward; the credit of Q, K, U, beta and M through the INT block and the
   state file's readout = hist.Hist.backward at v6/bnd005.py's Frame.fg credit (transcribed); the block's own credit.
2. generation (dev stories): at every position, the engine's story session (story read + interaction block + the
   state file's readout, inside the model) gives hist.GenModel.logits, every completed sentence pushed.
Prototype status: parity check (reads select-free dev 0-999 only; no confirm5).
Usage: QLM_REPR=<dir with the engine's qlm.so> python3 tools/story_read_distance_parity.py [--state F] [--stories 20]"""
import argparse, json, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "v6"))
ap = argparse.ArgumentParser()
ap.add_argument("--state", default="runs/explore/bnd005-dv3-int.npz")
ap.add_argument("--stories", type=int, default=20)
ap.add_argument("--out", default=None)
args = ap.parse_args()
sys.argv = sys.argv[:1]
import gen003 as G3  # noqa: E402  (changes directory to the repository root)
import block2 as K2  # noqa: E402
import hist as H  # noqa: E402

qlm, D, V = G3.qlm, G3.D, G3.V
BASE, CK = "H2xL+R", "ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xLR"
VPF = "runs/explore/bnd001-PREV@H2xLR.npy"
z = np.load(args.state)
st = {k: z[k] for k in z.files}
win = int(st["win"])
assert not np.any(st["T"]), "state transitions (T) are not in the engine"
VP = np.ascontiguousarray(np.load(VPF).reshape(V + 2, D))
nrm = np.load("runs/explore/blk001-norm.npz")
MU, SD = nrm["mu"], nrm["sd"]
nvocab = len(open(os.path.join(G3.FRCK, "vocab.txt")).read().splitlines())
W = np.ascontiguousarray(st["W"])
thb = K2.unpack("INT", st["INT"], m=len(st["INT"]) // (2 * H.DS + K2.DO))
res, fails = {"state": args.state, "window": win, "readout_is_checkpoint_readout": bool(np.array_equal(W, G3.readout(BASE)))}, []
c_ = np.ascontiguousarray


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


def rel(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / (np.abs(np.asarray(b)).max() + 1e-300))


m0 = qlm.BlockModel(os.path.join(ROOT, CK))
read = qlm.StoryRead(VP, c_(st["Q"]), c_(st["K"]), win, value_maps=c_(st["M"]), query_bias=c_(st["U"]), bias=c_(st["beta"]))
blk = qlm.Interaction(*(c_(thb[k]) for k in ("P", "R", "O")), MU, SD)
m = m0.with_readout(W).with_story_read(read).with_interaction(blk)

# 1. the fit frame on dev 0-999
dv = [list(map(int, s)) for s in G3.SRC["fit"]]
sid = [int(x) for x in open("data/ts/dev.txt.story")][:len(dv)]
F = G3.F_fit()
Xb, y = G3.X_of(F, G3.theta(BASE)), F["y"]
h = H.Hist(dv, sid, F["X0"][:, D:], (Xb - MU) / SD, VP, G3.EMB, nvocab, win)
first = c_(np.asarray(m0.first_pass_states(dv)))
cands = qlm.StoryCandidates(dv, sid, win, V)
check(cands.positions == h.n and cands.candidates * 0 == 0, f"{cands.positions} positions, {cands.candidates} candidate words, window {win}")
R, c = h.forward(st)
r_en = np.asarray(read.reads(m0, first, cands))
res["reads_max_abs"] = float(np.abs(r_en - R).max())
check(res["reads_max_abs"] < 1e-12, f"reads equal hist.Hist.forward's ({res['reads_max_abs']:.1e}; |read| max {np.abs(R).max():.2f})")
# bnd005.Frame.fg: credit through the readout and INT's bilinear form
X = Xb.copy()
X[:, D:2 * D] += R
S = (X - MU) / SD
o, ci, thi = K2.forward("INT", st["INT"], S, None, keep=True)
X2 = X.copy()
X2[:, :K2.DO] += o
_, g = qlm.linear_nll_grad_input(c_(X2), y, W, 0, H.DS)
g = np.asarray(g)
Go = g[:, :K2.DO]
dz = Go @ thi["O"].T
gX = g + ((dz * ci["a2"]) @ thi["P"].T + (dz * ci["a1"]) @ thi["R"].T) / SD
ref = h.backward(st, c, gX[:, D:2 * D], ("Q", "K", "U", "beta", "M"))
ref_int = K2.unpack("INT", K2.backward("INT", S, None, ci, thi, Go), m=thi["P"].shape[1])
gb = blk.grads(c_(X), c_(Go))
res["interaction_out_rel"] = rel(blk.outputs(c_(X)), o)
res["interaction_grad_rel"] = max(rel(gb["p"], ref_int["P"]), rel(gb["r"], ref_int["R"]), rel(gb["o"], ref_int["O"]))
g_en = g + np.asarray(gb["state"])
res["state_credit_rel"] = rel(g_en, gX)
check(max(res["interaction_out_rel"], res["interaction_grad_rel"], res["state_credit_rel"]) < 1e-9, f"interaction block at these states: outputs {res['interaction_out_rel']:.1e}, credit {res['interaction_grad_rel']:.1e}, state credit {res['state_credit_rel']:.1e}")
ge = read.grads(m0, first, cands, c_(g_en[:, D:2 * D]))
for name, key in (("q", "Q"), ("k", "K"), ("query_bias", "U"), ("bias", "beta"), ("value_maps", "M")):
    res[f"grad_{key}_rel"] = rel(ge[name], ref[key])
    check(res[f"grad_{key}_rel"] < 1e-9, f"the credit of {key} equals hist.Hist.backward's (relative {res[f'grad_{key}_rel']:.1e}; |ref| max {np.abs(ref[key]).max():.2e})")
Z = X2 @ W[:-1] + W[-1]
Z -= Z.max(1, keepdims=True)
res["dev_bits_numpy"] = float(-(Z[np.arange(len(Z)), y] - np.log(np.exp(Z).sum(1))).mean() / np.log(2))
print(f"  dev 0-999 bits of the numpy model at this state: {res['dev_bits_numpy']:.4f}")

# 2. generation: the engine's story session against hist.GenModel.logits
gm = H.GenModel(G3, BASE, args.state, VPF, nvocab)
stories, cur = [], []
for s, i in zip(dv, sid):
    if cur and i != cur[0][1]:
        stories.append([x for x, _ in cur])
        cur = []
    cur.append((s, i))
stories = [s for s in stories if len(s) >= 4][:args.stories]
worst, n, late = 0.0, 0, 0
for story in stories:
    se = m.story_session(4000)
    gm.reset()
    for k, sent in enumerate(story[:7]):
        for t, tok in enumerate(sent):
            worst = max(worst, float(np.abs(np.asarray(se.base_logits()) - gm.logits(sent[:t])).max()))
            se.push_unscored(tok)
            n += 1
            late += k >= win
        gm.push([w for w in sent if w != V])
res.update(generation_positions=n, generation_stories=len(stories), positions_with_a_full_window=late, logits_max_abs=worst)
check(worst < 1e-9 and late > 0, f"story-session logits equal hist.GenModel.logits at {n} positions of {len(stories)} dev stories, {late} with a full window (worst {worst:.1e})")
res["engine_module"], res["engine_revision"] = qlm.__file__, getattr(qlm, "ENGINE_REVISION", None)
if args.out:
    json.dump(res, open(args.out, "w"), indent=1)
print(json.dumps(res))
print("FAILED: " + "; ".join(fails) if fails else "distance-aware story read parity: all checks passed")
sys.exit(1 if fails else 0)
