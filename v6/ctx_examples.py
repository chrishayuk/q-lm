"""READING ONLY (contextual session 2026-12-01): mechanistic examples for the occurrence-role arm H1 of v6/ctx10k.py.
For a few frequent words, two select-split occurrences of the SAME word whose causal HMM role posteriors differ most:
the prefix, the top roles, and the next-token predictions under K0 (static current word, the 10k penalised BC) and
H1 (+ the occurrence role). Also: the share of the H1 feature's variance that is within-word (occurrence-specific)
rather than between-word. Output: docs/tables/explore/ctx-examples.json and docs/tables/explore/ctx-examples.md.
Prototype status: analysis or report; mechanistic examples of the occurrence role; uses qlm-block::model."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "ctx-examples", "--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v5"))
import hmm as hmmmod  # noqa: E402
import qexp  # noqa: E402

e, DATA, V, D, EMB = (G[k] for k in ("e", "DATA", "V", "D", "EMB"))
states = G["states"]
H = hmmmod.HMM.load("data-ts/hmm-10000-50.npz", qexp.core.wid)
L = np.log(np.maximum(H.A @ H.E, 1e-300))
L -= L.mean(0, keepdims=True)
U_, S_, _ = np.linalg.svd(L, full_matrices=False)
P = U_[:, :32] * S_[:32]
p = np.load("runs/explore/t10-BC-p.npy")
W0, W1 = np.load("runs/explore/t10-BC-W.npy"), np.load("runs/explore/ctx10k-H1-W.npy")
vocab = [w for w, _ in sorted(e.vocab.items(), key=lambda kv: kv[1])] if isinstance(e.vocab, dict) else list(e.vocab)
word = lambda i: vocab[i] if 0 <= i < len(vocab) else "<END>"


def cur_roles(seqs):
    out = []
    for s in seqs:
        post = np.asarray(H.forward(s)[0])
        out.extend([post[t - 1] if t > 0 else np.zeros(H.E.shape[0]) for t in range(len(s))])
    return np.asarray(out)


XB_ro, XB_sel = states(DATA["ro"], p), states(DATA["sel"], p)
base_rms = float(np.sqrt((XB_ro ** 2).mean(0)).mean())
R_ro, R_sel = cur_roles(e.train[:10000]) @ P, None
mu = R_ro.mean(0)
scl = base_rms / float(np.sqrt(((R_ro - mu) ** 2).mean(0)).mean())
roles_sel = cur_roles(e.sel)
X1_sel = np.hstack([XB_sel, (roles_sel @ P - mu) * scl])
cur_sel, y_sel = DATA["sel"]["cur"], DATA["sel"]["y"]
# within-word share of the H1 feature variance (readout split)
cur_ro = DATA["ro"]["cur"]
Z = (R_ro - mu) * scl
tot = float(((Z - Z.mean(0)) ** 2).sum())
wm = np.zeros((cur_ro.max() + 1, Z.shape[1]))
np.add.at(wm, cur_ro, Z)
c = np.bincount(cur_ro, minlength=len(wm)).astype(float)
wm[c > 0] /= c[c > 0, None]
within = float(((Z - wm[cur_ro]) ** 2).sum())
flat_sel = [w for s in e.sel for w in s]
starts = np.cumsum([0] + [len(s) for s in e.sel])


def prefix(i):
    si = int(np.searchsorted(starts, i, side="right") - 1)
    t = i - starts[si]
    return " ".join(word(w) for w in e.sel[si][:t])


def topk(x, W, k=5):
    z = np.r_[x, 1.0] @ W
    z -= z.max()
    pr = np.exp(z) / np.exp(z).sum()
    o = np.argsort(-pr)[:k]
    return [(word(j), round(float(pr[j]), 3)) for j in o], pr


out = {"note": __doc__.split("\n")[0], "within_word_variance_share_H1": within / tot, "examples": []}
md = [f"Within-word share of the H1 occurrence-role feature's variance (10k readout split): {within / tot:.3f}\n"]
for wname in ("like", "play", "saw", "back", "fly", "right", "love", "can"):
    if wname not in vocab:
        continue
    wi = vocab.index(wname)
    idx = np.flatnonzero(cur_sel == wi)
    if len(idx) < 2:
        continue
    R = roles_sel[idx]
    kl = lambda a, b: float((a * (np.log(a + 1e-12) - np.log(b + 1e-12))).sum())
    best = max(((kl(R[a], R[b]) + kl(R[b], R[a]), a, b) for a in range(min(len(idx), 150)) for b in range(a + 1, min(len(idx), 150))))
    ex = {"word": wname, "occurrences_in_select": int(len(idx)), "symmetric_KL_nats": best[0], "pair": []}
    md.append(f"### '{wname}' ({len(idx)} select occurrences; role symmetric KL {best[0]:.2f} nats)\n")
    for j in (best[1], best[2]):
        i = int(idx[j])
        tk0, pr0 = topk(XB_sel[i], W0)
        tk1, pr1 = topk(X1_sel[i], W1)
        roles_top = [(int(s), round(float(roles_sel[i][s]), 3)) for s in np.argsort(-roles_sel[i])[:3]]
        rec = {"prefix": prefix(i), "next": word(int(y_sel[i])), "top_roles": roles_top, "K0_top5": tk0, "H1_top5": tk1,
               "p_next_K0": float(pr0[y_sel[i]]), "p_next_H1": float(pr1[y_sel[i]])}
        ex["pair"].append(rec)
        md.append(f"- …{rec['prefix'][-80:]} → **{rec['next']}**  \n  roles {roles_top}; K0 {tk0}; H1 {tk1}; p(next) K0 {rec['p_next_K0']:.3f} → H1 {rec['p_next_H1']:.3f}\n")
    out["examples"].append(ex)
json.dump(out, open("docs/tables/explore/ctx-examples.json", "w"), indent=1)
open("docs/tables/explore/ctx-examples.md", "w").write("\n".join(md))
print("\n".join(md))
