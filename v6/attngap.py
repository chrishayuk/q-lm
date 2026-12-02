"""QLM-ATTENTION-GAP-001 (docs/qlm-attention-gap-001-protocol.md) at 10k: (A) attention diagnostics
against a one-head transformer, then the normalisation (N-unit, N-soft) and utility (U-tf,
U-tf-unit, U-tf-top4) arms, each with the matched readout refit.

    <qlm venv python> -E -P -u v6/attngap.py
Prototype status: experiment harness; ATTENTION-GAP-001: attention normalisation and utility arms
(qlm-block::attention); uses qlm-block::model.
"""
import json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qexp  # noqa: E402

e = qexp.Exp("10k", "attngap-10k")
qlm = qexp.qlm
m = qlm.BlockModel("ckpt/fblock-F1-10k")
A = np.load("runs/attngap/att1-10k-s1.npz")
OUT = "runs/attngap/10k"
os.makedirs(OUT, exist_ok=True)
e.log(f"=== ATTENTION-GAP-001 10k at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; {m.id}; TF attention qualified gap {float(A['qualification_max_gap']):.1e}")
SPLITS = {"train": e.train, "fit": e.fit, "sel": e.sel}


def tf_att(split):
    """Per sentence, per position t: the head's weights over keys 0..t."""
    ptr, w = A[f"{split}_ptr"], A[f"{split}_w"]
    out, k = [], 0
    for s in SPLITS[split]:
        rows = []
        for t in range(len(s)):
            rows.append(w[ptr[k]:ptr[k + 1]])
            k += 1
        out.append(rows)
    assert k == len(ptr) - 1
    return out


ATT = {sp: tf_att(sp) for sp in SPLITS}


def qlm_scores(seqs):
    """Q-LM's candidate scores per position, recovered from the temperature-1 dense softmax (up to a
    per-position constant): log w_j = s_j + c."""
    md = m.with_reads(top=-1, weighting="softmax", temp=1.0)
    out = []
    for s in seqs:
        rt = md.run(s)["routes"]
        out.append([{node: math.log(w) for node, w in r} for r in rt])
    return out


# --- (A) diagnostics on select, and tau on train ---
sc_train = qlm_scores(e.train)
cent = [v for sent in sc_train for pos in sent if len(pos) > 1 for v in (np.array(list(pos.values())) - np.mean(list(pos.values())))]
TAU = float(np.sqrt(np.mean(np.square(cent))))
e.log(f"tau (pooled within-position sd of Q-LM candidate scores, train): {TAU:.4f}; score quantiles (centred) "
      + " ".join(f"{q}:{np.quantile(cent, q):+.3f}" for q in (0.01, 0.1, 0.5, 0.9, 0.99)))
band = lambda t: "0-1" if t <= 1 else "2-4" if t <= 4 else "5-9" if t <= 9 else "10+"
diag = {b: {"n": 0, "tf_start": 0.0, "tf_self": 0.0, "tf_cand": 0.0, "tf_cand_entropy": 0.0, "q_reads": 0.0, "q_mass": 0.0,
            "top1_agree": 0, "tf_mass_on_q_nodes": 0.0, "n_cand": 0} for b in ("0-1", "2-4", "5-9", "10+")}
for s, att in zip(e.sel, ATT["sel"]):
    rt = m.run(s)["routes"]
    for t in range(len(s)):
        a = att[t]
        d = diag[band(t)]
        d["n"] += 1
        d["tf_start"] += a[0]
        d["tf_self"] += a[t] if t >= 1 else 0.0
        cand = a[1:t] if t >= 2 else np.array([])  # keys 1..t-1 = words 0..t-2
        d["tf_cand"] += cand.sum()
        d["q_reads"] += len(rt[t])
        d["q_mass"] += sum(w for _, w in rt[t])
        if len(cand) >= 1 and cand.sum() > 0:
            p = cand / cand.sum()
            d["n_cand"] += 1
            d["tf_cand_entropy"] += float(-(p * np.log2(np.maximum(p, 1e-300))).sum())
            if rt[t]:
                q_top = max(rt[t], key=lambda x: x[1])[0]
                d["top1_agree"] += int(q_top == int(np.argmax(p)))
                d["tf_mass_on_q_nodes"] += float(sum(p[node] for node, _ in rt[t]))
for b, d in diag.items():
    n, nc = d.pop("n"), max(d["n_cand"], 1)
    for k in ("tf_start", "tf_self", "tf_cand", "q_reads", "q_mass"):
        d[k] /= n
    d["tf_cand_entropy"] /= nc
    d["top1_agree"] /= nc
    d["tf_mass_on_q_nodes"] /= nc
    d["positions"] = n
    e.log(f"  band {b:4s} n {n:5d}: TF mass START {d['tf_start']:.3f} self {d['tf_self']:.3f} candidates {d['tf_cand']:.3f} "
          f"(entropy {d['tf_cand_entropy']:.2f} bits) | Q-LM reads {d['q_reads']:.2f} mass {d['q_mass']:.3f} | top-1 agree {d['top1_agree']:.3f}, "
          f"TF candidate mass on Q-LM's nodes {d['tf_mass_on_q_nodes']:.3f}")
res = {"tau": TAU, "diagnostics": diag, "arms": {}}


# --- explicit routes from the head's attention ---
def tf_routes(split, mode):
    pols = []
    for s, att in zip(SPLITS[split], ATT[split]):
        rows = []
        for t in range(len(s)):
            cand = att[t][1:t] if t >= 2 else np.array([])
            r = [(j, float(cand[j])) for j in range(len(cand))]
            if mode == "top4":
                r = sorted(r, key=lambda x: (-x[1], x[0]))[:4]
                r.sort()
            elif mode == "unit" and r:
                z = sum(w for _, w in r)
                r = [(j, w / z) for j, w in r] if z > 0 else r
            rows.append(r)
        pols.append(("explicit", rows))
    return pols


ARMS = {"N-unit": ("model", m.with_reads(weighting="unit")),
        "N-soft": ("model", m.with_reads(top=-1, weighting="softmax", temp=TAU)),
        "U-tf": ("tf", "raw"), "U-tf-unit": ("tf", "unit"), "U-tf-top4": ("tf", "top4")}
W0 = m.readout()
XK0 = np.asarray(m.states(e.train)[0])  # K0's training states (for the warm-start scale)
tok = {"K0": np.load("runs/role001/10k/K0.tok.npy")}
assert abs(tok["K0"].mean() - 5.4790) < 1e-3
for name, (kind, spec) in ARMS.items():
    if kind == "model":
        mm, pol = spec, {sp: None for sp in SPLITS}
    else:
        mm, pol = m, {sp: tf_routes(sp, spec) for sp in SPLITS}
    X = {sp: mm.states(SPLITS[sp], pol[sp]) for sp in SPLITS}
    # warm start (fixed rule, revision 1): the read block of W0 rescaled by the ratio of mean read
    # norms on train, K0's over this arm's, so the start is on the same scale as K0's own fit
    Xtr = np.asarray(X["train"][0])
    d = Xtr.shape[1] // 2
    scale = float(np.linalg.norm(XK0[:, d:], axis=1).mean() / max(np.linalg.norm(Xtr[:, d:], axis=1).mean(), 1e-300))
    Wst = W0.copy()
    Wst[d:2 * d] *= scale
    W, rec = e.fit_linear(Xtr, X["train"][1], X["fit"][0], X["fit"][1], Wst, name)
    rec["warm_start_read_scale"] = scale
    rec["converged"] = "ITERATIONS REACHED LIMIT" not in rec["stop"]
    Xs, ys = np.asarray(X["sel"][0]), np.asarray(X["sel"][1])
    lp = []
    for lo in range(0, len(Xs), 2000):
        z = Xs[lo:lo + 2000] @ W[:-1] + W[-1]
        z -= z.max(1, keepdims=True)
        lp.append(z[np.arange(len(z)), ys[lo:lo + 2000]] - np.log(np.exp(z).sum(1)))
    tok[name] = -np.concatenate(lp) / math.log(2)
    np.save(f"{OUT}/{name}.tok.npy", tok[name])
    res["arms"][name] = {"refit": rec, "select": e.breakdown(tok[name])}
    e.log(f"{name:10s} dev 0-999 {rec['dev_fit_bits']:.4f}  select {tok[name].mean():.4f}")
res["contrasts"] = {f"{k} - K0": e.contrast(tok[k], tok["K0"]) for k in ARMS}
res["contrasts"]["U-tf-top4 - U-tf"] = e.contrast(tok["U-tf-top4"], tok["U-tf"])
for k, c in res["contrasts"].items():
    e.log(f"{k:18s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] counts {c['counts']}  "
          + " ".join(f"{g_}={v_:+.3f}" for g_, v_ in c["by_group"].items() if g_.startswith("pos") or g_.startswith("retr") or g_.startswith("not")))
res["reference"] = {"TF-ATT-1 seed 1 select": 5.468028, "TF-ATT-1 3-seed mean": 5.410, "K0": float(tok["K0"].mean())}
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(res, open("docs/tables/attngap-10k.json", "w"), indent=1)
e.log("written docs/tables/attngap-10k.json")
