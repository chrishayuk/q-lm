"""Parity of the engine's story read and interaction block (qlm branch engine/story-read: qlm.StoryRead,
qlm.StoryCandidates, qlm.Interaction, BlockModel.with_story_read / with_interaction / first_pass_states)
with the numpy research model of QLM-BND-001/002 and QLM-BLK-001, on the fitted artifacts:
  runs/explore/bnd001-PREV@H2xLR.npy (VP), bnd002-PQC@H2xLR.npy (Q, K), blk001-INT.npy, blk001-norm.npz,
  ckpt/...-story-open-g3H2xLR (the engine checkpoint of H2xL+R).
1. corpus kernel (dev 0-999): first-pass states = the frame's [r1 | H1 | K4]; reads = bnd002.Arm.X's addition;
   the credit of Q and K through the frozen readout = bnd002.Arm.fg's gradient; the value table's credit = the
   weighted scatter of the read credit (bnd001's B^T g with the addressed weights).
2. generation (dev stories): at every position of the sentences after a story's first, the engine's story session
   (story read + interaction block inside the model) gives the logits of storygen.py's lm_block2 (transcribed
   here), and its corrected distribution equals log_probs_from of those logits on the research session.
Prototype status: parity check (reads select-free dev 0-999 only; no confirm5).
Usage: QLM_REPR=<dir with the engine's qlm.so> python3 tools/story_read_parity.py [--stories 20]"""
import argparse, json, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "v6")
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--stories", type=int, default=20)
ap.add_argument("--out", default=None)
args = ap.parse_args()
os.environ["BND_BASE"] = "H2xL+R"
sys.argv = [sys.argv[0], "PQC"]  # bnd002's argument check (its main() is not run)
_src = open(os.path.join(HERE, "bnd002.py")).read()
B = {"__name__": "bnd002_defs", "__file__": os.path.join(HERE, "bnd002.py")}
exec(compile(_src[:_src.index("\nmain()")], "bnd002.py", "exec"), B)
import block2 as K2  # noqa: E402

G3, qlm, D, V = B["G3"], B["qlm"], B["D"], B["V"]
WF = np.ascontiguousarray(B["WF"])
ns1 = B["_ns"]
CK = "ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xLR"
VP = np.ascontiguousarray(B["VP"])
xq = np.load("runs/explore/bnd002-PQC@H2xLR.npy")
Q, Kk = np.ascontiguousarray(xq[:128 * 8].reshape(128, 8)), np.ascontiguousarray(xq[128 * 8:].reshape(D, 8))
xb, nrm = np.load("runs/explore/blk001-INT.npy"), np.load("runs/explore/blk001-norm.npz")
thb = K2.unpack("INT", xb)
res, fails = {}, []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


def rel(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / (np.abs(np.asarray(b)).max() + 1e-300))


m0 = qlm.BlockModel(os.path.join(ROOT, CK))
read = qlm.StoryRead(VP, Q, Kk, 1)
blk = qlm.Interaction(*(np.ascontiguousarray(thb[k]) for k in ("P", "R", "O")), nrm["mu"], nrm["sd"])
m = m0.with_story_read(read).with_interaction(blk)

# 1. the corpus kernel on dev 0-999
dv = [list(map(int, s)) for s in G3.SRC["fit"]]
sid = ns1["stories"]("data/ts/dev.txt.story", len(dv))
F = G3.F_fit()
h = B["Arm"](F, dv, ns1["prev_index"](sid, False), "PQC")
first = np.asarray(m0.first_pass_states(dv))
res["first_pass_vs_frame_max_abs"] = float(np.abs(first - F["X0"][:, D:]).max())
check(res["first_pass_vs_frame_max_abs"] < 1e-12, f"first-pass states equal the frame's [r1 | H1 | K4] ({res['first_pass_vs_frame_max_abs']:.1e})")
cands = qlm.StoryCandidates(dv, sid, 1, V)
check(cands.positions == len(F["y"]) and cands.candidates * 0 == 0, f"{cands.positions} positions, {cands.candidates} candidate words")
Xn, b = h.X(xq)
r_np = Xn[:, D:2 * D] - h.Xb[:, D:2 * D]
r_en = np.asarray(read.reads(m0, np.ascontiguousarray(first), cands))
res["reads_max_abs"] = float(np.abs(r_en - r_np).max())
check(res["reads_max_abs"] < 1e-12, f"reads equal bnd002.Arm.X's ({res['reads_max_abs']:.1e}; |read| max {np.abs(r_np).max():.2f})")
f_np, g_np = h.fg(xq, 0.0)
_, g = qlm.linear_nll_grad_input(Xn, h.y, WF, 0, 2 * D)
gr = np.ascontiguousarray(np.asarray(g)[:, D:])
ge = read.grads(m0, np.ascontiguousarray(first), cands, gr)
res["grad_q_rel"], res["grad_k_rel"] = rel(ge["q"], g_np[:128 * 8].reshape(128, 8)), rel(ge["k"], g_np[128 * 8:].reshape(D, 8))
check(max(res["grad_q_rel"], res["grad_k_rel"]) < 1e-9, f"the credit of Q and K equals bnd002.Arm.fg's (relative {res['grad_q_rel']:.1e}, {res['grad_k_rel']:.1e})")
gv = G3.sp.csr_matrix((b, (h.pos, h.w)), shape=(h.n, V + 2)).T @ gr
res["grad_values_rel"] = rel(ge["values"], gv)
check(res["grad_values_rel"] < 1e-9, f"the value table's credit equals the weighted scatter B^T g ({res['grad_values_rel']:.1e})")
# the interaction block's credit on the same states (blk001.fg)
o, c, th = K2.forward("INT", xb, (Xn - nrm["mu"]) / nrm["sd"], K2.Pairs([], [], len(Xn)), keep=True)
Xf = Xn.copy()
Xf[:, :K2.DO] += o
_, g2 = qlm.linear_nll_grad_input(np.ascontiguousarray(Xf), h.y, WF, 0, K2.DO)
ref = K2.unpack("INT", K2.backward("INT", (Xn - nrm["mu"]) / nrm["sd"], K2.Pairs([], [], len(Xn)), c, th, np.asarray(g2)))
gb = blk.grads(np.ascontiguousarray(Xn), np.ascontiguousarray(np.asarray(g2)))
res["interaction_out_rel"] = rel(blk.outputs(np.ascontiguousarray(Xn)), o)
res["interaction_grad_rel"] = max(rel(gb["p"], ref["P"]), rel(gb["r"], ref["R"]), rel(gb["o"], ref["O"]))
check(max(res["interaction_out_rel"], res["interaction_grad_rel"]) < 1e-10, f"the interaction block on these states: outputs {res['interaction_out_rel']:.1e}, credit {res['interaction_grad_rel']:.1e}")
Z = Xf @ WF[:-1] + WF[-1]
Z -= Z.max(1, keepdims=True)
res["dev_bits_numpy"] = float(-(Z[np.arange(len(Z)), h.y] - np.log(np.exp(Z).sum(1))).mean() / np.log(2))
print(f"  dev 0-999 bits of the numpy model at these artifacts: {res['dev_bits_numpy']:.4f} (BLK-001 recorded 4.0489)")

# 2. generation: the engine's story session against storygen.py's lm_block2 (transcribed)
th3, p2 = G3.theta("H2xL+R"), G3.p2_of("H2xL+R")


def lm_block2(prefix, prev):
    seq = list(prefix) + [V]
    Fr = G3.frame(G3.pairs_safe([seq]), [seq], G3.pF, p2=p2)
    X = G3.X_of(Fr, th3)
    if prev is not None and len(prev):
        sc = (Fr["X0"][:, D:] @ Q) @ (G3.EMB[prev] @ Kk).T
        bb = np.exp(sc - sc.max(1, keepdims=True))
        bb /= bb.sum(1, keepdims=True)
        X[:, D:2 * D] += bb @ VP[prev]
    S = (X - nrm["mu"]) / nrm["sd"]
    X[:, :K2.DO] += K2.forward("INT", xb, S, K2.Pairs(Fr["d"]["pos"], Fr["kn"], len(seq)))
    return X[len(prefix)] @ WF[:-1] + WF[-1]


stories, cur = [], []
for s, i in zip(dv, sid):
    if cur and i != cur[0][1]:
        stories.append([x for x, _ in cur])
        cur = []
    cur.append((s, i))
stories = [s for s in stories if len(s) >= 3][:args.stories]
worst_z, worst_lp, n = 0.0, 0.0, 0
ref_model = qlm.BlockModel(os.path.join(ROOT, CK))  # the same story memory; its sentence logits are replaced
for story in stories:
    se, sr = m.story_session(4000), ref_model.story_session(4000)
    prev = None
    for sent in story[:6]:
        for t, y in enumerate(sent):
            z = lm_block2(sent[:t], prev)
            worst_z = max(worst_z, float(np.abs(np.asarray(se.base_logits()) - z).max()))
            lp = np.asarray(sr.log_probs_from(np.ascontiguousarray(z)))
            worst_lp = max(worst_lp, float(np.abs(np.asarray(se.next_log_probs()) - lp).max()))
            se.push_unscored(y)
            sr.push_unscored(y)
            n += 1
        prev = np.asarray([w for w in sent if w < V], dtype=np.int64)
res.update(generation_positions=n, generation_stories=len(stories), logits_max_abs=worst_z, corrected_log_probs_max_abs=worst_lp)
check(worst_z < 1e-9, f"story-session logits equal lm_block2's at {n} positions of {len(stories)} dev stories (worst {worst_z:.1e})")
check(worst_lp < 1e-9, f"corrected log-probabilities equal log_probs_from(lm_block2) (worst {worst_lp:.1e})")
res["engine_module"], res["engine_revision"] = qlm.__file__, getattr(qlm, "ENGINE_REVISION", None)
if args.out:
    json.dump(res, open(args.out, "w"), indent=1)
print(json.dumps(res))
print("FAILED: " + "; ".join(fails) if fails else "story read and interaction parity: all checks passed")
sys.exit(1 if fails else 0)
