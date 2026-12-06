"""QLM-CORPUS-002: score the root's model (the v1 model in the real root, the v2-tail model in the shadow root) on BOTH
development texts, sentences 0-999 of each: v1's (data/ts/dev.txt, defective segmentation) and v2's (data/ts2/dev.txt, the corrected corpus).
Per sentence: tokens and bits, for the sentence model (H2xL, H2xL+R) and, when its files exist, the full stack
(H2xL+R + PREV/PQC previous-sentence read + INT). Development sentences 0-999 only; select and confirm5 are not read.

    QEXP_LOG=- python3 <ROOT>/runs-or-repo/.../compare.py LABEL OUT.json V1_DEV V2_DEV     (run with cwd-independent paths)
    python3 compare.py --summary A.json B.json          (the 2 x 2 table and the identical-sentence subset)
Evaluation only; nothing here feeds a model."""
import json, os, sys

import numpy as np

if sys.argv[1] == "--summary":
    R = [json.load(open(p)) for p in sys.argv[2:]]
    for arm in R[0]["arms"]:
        print(f"\n{arm}: mean bits per token on dev sentences 0-999 (all tokens) | identical sentences only")
        for dev in ("v1", "v2"):
            row = []
            for r in R:
                a = r["arms"].get(arm)
                if not a:
                    row.append(f"{r['label']}: -")
                    continue
                s = a[dev]
                other = set(r["text"]["v2" if dev == "v1" else "v1"])
                same = [i for i, t in enumerate(r["text"][dev]) if t in other]
                tb = sum(s["bits"])
                row.append(f"{r['label']}: {tb / sum(s['tokens']):.4f} | {sum(s['bits'][i] for i in same) / sum(s['tokens'][i] for i in same):.4f} ({len(same)} sentences, {sum(s['tokens'][i] for i in same)} tokens)")
            print(f"  dev {dev}: " + "   ".join(row))
    sys.exit(0)

label, out, devs = sys.argv[1], os.path.abspath(sys.argv[2]), {"v1": os.path.abspath(sys.argv[3]), "v2": os.path.abspath(sys.argv[4])}
ROOT = os.environ["CORPUS2_ROOT"]  # the root whose model is scored (its v6/, runs/explore/, data/ts)
sys.path.insert(0, os.path.join(ROOT, "v6"))
sys.argv = [os.path.join(ROOT, "v6", "blk001.py"), "INT"]
import gen003 as G3  # noqa: E402  (changes directory to ROOT)

D, V = G3.D, G3.V
wid = {w: i for i, w in enumerate(G3.G["e"].vocab)}
res = {"label": label, "root": ROOT, "text": {}, "arms": {}}
data = {}
for k, p in devs.items():
    lines = open(p).read().splitlines()[:1000]
    sid = [int(x) for x in open(p + ".story")][:1000]
    seqs = [[wid[w] for w in l.split()] + [V] for l in lines]
    data[k] = (seqs, sid, G3.frame(G3.pairs_safe(seqs), seqs, G3.pF))
    res["text"][k] = lines


def per_sentence(tb, seqs):
    off = np.r_[0, np.cumsum([len(s) for s in seqs])]
    return {"tokens": [len(s) for s in seqs], "bits": [float(tb[a:b].sum()) for a, b in zip(off, off[1:])]}


for arm in ("H2xL", "H2xL+R"):
    if os.path.exists(f"runs/explore/gen003-H2xL.npy") and (arm == "H2xL" or os.path.exists("runs/explore/gen003-H2xL+R-W.npy")):
        res["arms"][arm] = {k: per_sentence(G3.tok_bits(F, G3.theta(arm), G3.readout(arm)), seqs) for k, (seqs, sid, F) in data.items()}
        print(label, arm, {k: sum(v["bits"]) / sum(v["tokens"]) for k, v in res["arms"][arm].items()}, flush=True)
need = ["runs/explore/bnd001-PREV@H2xLR.npy", "runs/explore/bnd002-PQC@H2xLR.npy", "runs/explore/blk001-INT.npy", "runs/explore/blk001-norm.npz"]
if all(os.path.exists(p) for p in need):
    src = open(os.path.join(ROOT, "v6", "blk001.py")).read()
    B = {"__name__": "blk001_defs", "__file__": os.path.join(ROOT, "v6", "blk001.py")}
    exec(compile(src[:src.index("\ndef main():")], "blk001.py", "exec"), B)
    K, WF, nrm, xi = B["K"], B["WF"], np.load("runs/explore/blk001-norm.npz"), np.load("runs/explore/blk001-INT.npy")
    for name, with_int in (("H2xL+R+PQC", False), ("H2xL+R+PQC+INT", True)):
        res["arms"][name] = {}
        for k, (seqs, sid, F) in data.items():
            X, y, pr = B["state"](F, seqs, sid)
            X = X.copy()
            if with_int:
                X[:, :K.DO] += K.forward("INT", xi, (X - nrm["mu"]) / nrm["sd"], pr)
            Z = X @ WF[:-1] + WF[-1]
            Z -= Z.max(1, keepdims=True)
            tb = -(Z[np.arange(len(Z)), y] - np.log(np.exp(Z).sum(1))) / np.log(2)
            res["arms"][name][k] = per_sentence(tb, seqs)
        print(label, name, {k: sum(v["bits"]) / sum(v["tokens"]) for k, v in res["arms"][name].items()}, flush=True)
json.dump(res, open(out, "w"))
