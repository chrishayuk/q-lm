"""READING ONLY (contextual session 2026-12-01, pre-overnight): no-fit interventions on the converged H1 readout
(runs/explore/ctx10k-H1-W.npy; v6/ctx10k.py's features and normalisation). Lexical identity, attention read and readout
are held fixed; only the occurrence-role input of each select position is replaced:
  mean     the word's training-average role (removes the occurrence-specific deviation; a static role)
  swap     the role of a random OTHER select occurrence of the same word (deviation from another context)
  other    the role of a random select position (any word): breaks the word-role match
  zero     the feature at its training mean (no role information at all)
Reported: mean bits change against the unmodified H1 (story bootstrap) overall and by subgroup.
Targeted pair swaps: 3000 random pairs (i, j) of select occurrences of the same current word with different next
tokens. Giving i the role of j: change in log2 p(y_i) and in log2 p(y_j) at i (does the prediction move towards j's
usage?), and the Jensen-Shannon distance between i's distribution and j's, before and after.
Illustrative: the 'play' and 'can' pairs of docs/tables/explore/ctx-examples.md. Output: docs/tables/explore/ctx-swap.json.
Prototype status: analysis or report; no-fit role interventions on the H1 readout; uses qlm-block::model."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "ctx-swap", "--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v5"))
import hmm as hmmmod  # noqa: E402
import qexp, xdiag  # noqa: E402

e, DATA, V, D = (G[k] for k in ("e", "DATA", "V", "D"))
states = G["states"]
H = hmmmod.HMM.load("data-ts/hmm-10000-50.npz", qexp.core.wid)
K = H.E.shape[0]
L = np.log(np.maximum(H.A @ H.E, 1e-300))
L -= L.mean(0, keepdims=True)
U_, S_, _ = np.linalg.svd(L, full_matrices=False)
P = U_[:, :32] * S_[:32]
p = np.load("runs/explore/t10-BC-p.npy")
W1 = np.load("runs/explore/ctx10k-H1-W.npy")
vocab = [w for w, _ in sorted(e.vocab.items(), key=lambda kv: kv[1])] if isinstance(e.vocab, dict) else list(e.vocab)
word = lambda i: vocab[i] if 0 <= i < len(vocab) else "<END>"


def cur_roles(seqs):
    out = []
    for s in seqs:
        post = np.asarray(H.forward(s)[0])
        out.extend([post[t - 1] if t > 0 else np.zeros(K) for t in range(len(s))])
    return np.asarray(out)


XB_ro, XB = states(DATA["ro"], p), states(DATA["sel"], p)
base_rms = float(np.sqrt((XB_ro ** 2).mean(0)).mean())
Rro = cur_roles(e.train[:10000])
Zro = Rro @ P
mu = Zro.mean(0)
scl = base_rms / float(np.sqrt(((Zro - mu) ** 2).mean(0)).mean())
cur_ro, cur, ys = DATA["ro"]["cur"], DATA["sel"]["cur"], DATA["sel"]["y"]
# training-average role per current token (START included as its own token: its role is the zero vector)
avg = np.zeros((cur_ro.max() + 2, K))
cnt = np.bincount(cur_ro, minlength=len(avg)).astype(float)
np.add.at(avg, cur_ro, Rro)
avg[cnt > 0] /= cnt[cnt > 0, None]
R = cur_roles(e.sel)
n = len(ys)
POPS = xdiag.populations(e, 10000, ys)
feat = lambda roles: np.hstack([XB, (roles @ P - mu) * scl, np.ones((len(roles), 1))])


def logp_all(Xa, rows=4000):
    out = np.empty(len(Xa))
    for lo in range(0, len(Xa), rows):
        z = Xa[lo:lo + rows] @ W1
        z -= z.max(1, keepdims=True)
        lz = z - np.log(np.exp(z).sum(1, keepdims=True))
        out[lo:lo + rows] = lz[np.arange(len(lz)), ys[lo:lo + rows]]
    return out / np.log(2)


rng = np.random.default_rng(0)
seen = cnt[np.minimum(cur, len(cnt) - 1)] > 0
R_mean = np.where(seen[:, None], avg[np.minimum(cur, len(avg) - 1)], R)
R_swap = R.copy()
for tok in np.unique(cur):
    idx = np.flatnonzero(cur == tok)
    if len(idx) > 1:
        perm = rng.permutation(idx)
        # a derangement-ish shuffle: rotate by one so no position keeps its own role
        R_swap[perm] = R[np.r_[perm[1:], perm[:1]]]  # each occurrence gets the next one's role (never its own)
R_other = R[rng.permutation(n)]
tok0 = -logp_all(feat(R))
out = {"note": __doc__.split("\n")[0], "select_H1": float(tok0.mean()), "interventions": {}}
for name, RR in (("mean", R_mean), ("swap", R_swap), ("other", R_other)):
    t = -logp_all(feat(RR))
    rep = xdiag.report(e, t, tok0, POPS, ys)
    out["interventions"][name] = {"select": float(t.mean()), "vs_H1": rep}
    print(f"{name}: select {t.mean():.4f}; vs H1: {xdiag.line(rep)}")
Xz = np.hstack([XB, np.zeros((n, 32)), np.ones((n, 1))])
t = -logp_all(Xz)
out["interventions"]["zero"] = {"select": float(t.mean()), "vs_H1": xdiag.report(e, t, tok0, POPS, ys)}
print(f"zero: select {t.mean():.4f}; vs H1: {xdiag.line(out['interventions']['zero']['vs_H1'])}")


def dist(x):
    z = x @ W1
    z -= z.max()
    q = np.exp(z)
    return q / q.sum()


def js(a, b):
    m = (a + b) / 2
    kl = lambda u, v: float((u * (np.log2(np.maximum(u, 1e-300)) - np.log2(np.maximum(v, 1e-300)))).sum())
    return np.sqrt(max((kl(a, m) + kl(b, m)) / 2, 0.0))


# targeted pair swaps
byw = {}
for i, c in enumerate(cur):
    if 0 <= c < V:
        byw.setdefault(int(c), []).append(i)
words = [w for w, ix in byw.items() if len(ix) >= 2]
pairs = []
while len(pairs) < 3000:
    w = words[rng.integers(len(words))]
    i, j = rng.choice(byw[w], 2, replace=False)
    if ys[i] != ys[j]:
        pairs.append((int(i), int(j)))
F0 = feat(R)
d_own, d_other, js_before, js_after = [], [], [], []
for i, j in pairs:
    pi, pj = dist(F0[i]), dist(F0[j])
    xs = F0[i].copy()
    xs[2 * D:2 * D + 32] = F0[j][2 * D:2 * D + 32]
    ps = dist(xs)
    d_own.append(np.log2(ps[ys[i]]) - np.log2(pi[ys[i]]))
    d_other.append(np.log2(ps[ys[j]]) - np.log2(pi[ys[j]]))
    js_before.append(js(pi, pj))
    js_after.append(js(ps, pj))
d_own, d_other, jb, ja = map(np.asarray, (d_own, d_other, js_before, js_after))
out["pair_swaps"] = {"pairs": len(pairs), "mean_dlog2p_own_target": float(d_own.mean()), "mean_dlog2p_other_target": float(d_other.mean()),
                     "frac_other_target_up": float((d_other > 0).mean()), "frac_own_target_down": float((d_own < 0).mean()),
                     "js_to_other_before": float(jb.mean()), "js_to_other_after": float(ja.mean()), "frac_closer_to_other": float((ja < jb).mean())}
print("pair swaps:", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in out["pair_swaps"].items()}))
# illustrative pairs
starts = np.cumsum([0] + [len(s) for s in e.sel])


def prefix(i):
    si = int(np.searchsorted(starts, i, side="right") - 1)
    return " ".join(word(w) for w in e.sel[si][:i - starts[si]])


ex = json.load(open("docs/tables/explore/ctx-examples.json"))["examples"]
illus = []
for x in ex:
    if x["word"] not in ("play", "can", "like", "right"):
        continue
    idx = []
    for rec in x["pair"]:
        cands = [i for i in byw.get(vocab.index(x["word"]), []) if prefix(i) == rec["prefix"]]
        idx.append(cands[0] if cands else None)
    if None in idx:
        continue
    i, j = idx
    for a, b in ((i, j), (j, i)):
        xs = F0[a].copy()
        xs[2 * D:2 * D + 32] = F0[b][2 * D:2 * D + 32]
        top = lambda q: [(word(int(k)), round(float(q[k]), 3)) for k in np.argsort(-q)[:5]]
        rec = {"word": x["word"], "context": prefix(a)[-70:], "role_from": prefix(b)[-70:], "own": top(dist(F0[a])), "with_other_role": top(dist(xs))}
        illus.append(rec)
        print(f"'{x['word']}': …{rec['context']}  | own {rec['own']}\n      with the role from …{rec['role_from']}: {rec['with_other_role']}")
out["illustrative_swaps"] = illus
json.dump(out, open("docs/tables/explore/ctx-swap.json", "w"), indent=1)
