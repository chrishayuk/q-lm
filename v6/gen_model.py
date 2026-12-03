"""EXPLORATORY (overnight 2026-12-03): story generation with a different base readout, matched to v6/gen_bind.py (same
prompts, 3 sentences, 8 samples, T = 1, the same common-random-number seeds). The model's features are rebuilt in
numpy exactly as v6/ctx10k.py builds them (CTXCELL=100k): x = [e(cur); r; H1; K4], H1 = the current word's causal HMM
occurrence role, K4 = the attention-weighted average roles of the read tokens, each centred and scaled with the
readout split's constants (15k sentences). Parity: the numpy model's select bits must reproduce the fit's recorded
select bits (docs/tables/explore/ctx100k-H1K4.json) to 1e-6, else the script stops.
Arms (suffix @<model>): none, cache, signed. The memory betas are H1@10's dev fits (bind-night-100k.json),
TRANSFERRED, not refitted for this model.
GENMODEL_COOP=FR (with GENMODEL_RO=30000; 2026-12-03): COOP-ATTN-001's FR (runs/explore/coop100k-FR-{p,W}.npy) -- the
features use FR's attention, the role normalisers stay at the base BCh attention's constants (as v6/coop_attn.py froze
them), and parity is against coop-attn-100k.json's FR select bits.
Usage: [GENMODEL_RO=30000 [GENMODEL_COOP=FR]] python3 v6/gen_model.py H1@3+K4@3 [arms...] (GENMODEL_RO: the 30k-readout fit, its own constants). Output: docs/stories/gen-bind/<arm>@<model>.jsonl.
Prototype status: experiment harness; generation with the H1+K4 readout (prototype features of v6/ctx10k.py: H1 ->
qlm-block::role; K4 not ported)."""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARM_MODEL = sys.argv[1]
WANT = sys.argv[2:] or ["none", "cache", "signed"]
GB = os.path.join(HERE, "gen_bind.py")
G3 = {"__file__": GB, "__name__": "gen_bind_defs"}
exec(compile(open(GB).read().split("\nchunks = [tuple(")[0], GB, "exec"), G3)
G2 = G3["G2"]
e, END, V1, vocab, story = G3["e"], G3["END"], G3["V1"], G3["vocab"], G3["story"]
np_attend, np_split, np_pairs, EMB, DATA = G2["np_attend"], G2["np_split"], G2["np_pairs"], G2["EMB"], G2["DATA"]
import hmm as hmmmod, qexp  # noqa: E402

H = hmmmod.HMM.load("data/ts/hmm-100000-50.npz", qexp.core.wid)
K = H.E.shape[0]
L_ = np.log(np.maximum(H.A @ H.E, 1e-300))
L_ -= L_.mean(0, keepdims=True)
U_, S_, _ = np.linalg.svd(L_, full_matrices=False)
P = U_[:, :32] * S_[:32]
p = np.load("runs/day100k/BCh-p.npy")
NRO = int(os.environ.get("GENMODEL_RO", "15000"))  # (2026-12-03) readout exposure of the fit: 15000, or 30000 (CTXRO)
RO_TAG = "" if NRO == 15000 else f"ro{NRO}-"
COOP = os.environ.get("GENMODEL_COOP", "")
assert not COOP or NRO == 30000, "COOP-ATTN-001's arms are on the 30k readout"
W = np.load(f"runs/explore/coop100k-{COOP}-W.npy" if COOP else f"runs/explore/ctx100k-{RO_TAG}{ARM_MODEL}-W.npy")
pa = np.load(f"runs/explore/coop100k-{COOP}-p.npy") if COOP else p  # the model's attention (p: the normalisers' base)
blocks = [b.split("@")[0] for b in ARM_MODEL.split("+")]
RO = e.train[:NRO]


def comp(seqs, d_, avg_after=None, pp=None):
    post_l, cur_role = [], []
    for s in seqs:
        post = np.asarray(H.forward(s)[0])
        post_l.append(post)
        cur_role.extend([post[t - 1] if t > 0 else np.zeros(K) for t in range(len(s))])
    post_f = np.vstack(post_l)
    toks = np.concatenate([np.asarray(s) for s in seqs])
    if avg_after is not None:
        post_f = avg_after[toks]
    keys, off = [], 0
    for s in seqs:
        for t in range(len(s)):
            keys.extend(range(off, off + max(t - 1, 0)))
        off += len(s)
    al, r = np_attend(d_, *np_split(p if pp is None else pp))
    keys = np.asarray(keys, dtype=np.int64)
    rr = np.stack([np.bincount(d_["pos"], al * post_f[keys, c], minlength=d_["n"]) for c in range(K)], 1) if len(al) else np.zeros((d_["n"], K))
    return np.hstack([EMB[d_["cur"]], r]), np.asarray(cur_role), rr


T0 = time.time()
dro = DATA["ro"] if NRO == 15000 else np_pairs(RO)  # the fit's readout split, rebuilt for a larger one
XB_ro, cr_ro, _ = comp(RO, dro)
tok_ro = np.concatenate([np.asarray(s) for s in RO])
post_ro = np.vstack([np.asarray(H.forward(s)[0]) for s in RO])
avg_after = np.zeros((V1 + 2, K))
ca = np.bincount(tok_ro, minlength=V1 + 2).astype(float)
np.add.at(avg_after, tok_ro, post_ro)
avg_after[ca > 0] /= ca[ca > 0, None]
_, _, k4_ro = comp(RO, dro, avg_after)
base_rms = float(np.sqrt((XB_ro ** 2).mean(0)).mean())
RAW_RO = {"H1": cr_ro @ P, "K4": k4_ro @ P}
NORM = {}
for b in blocks:
    mu = RAW_RO[b].mean(0)
    NORM[b] = (mu, base_rms / max(float(np.sqrt(((RAW_RO[b] - mu) ** 2).mean(0)).mean()), 1e-12))
print(f"normalisation from {NRO} readout sentences in {time.time() - T0:.0f}s", flush=True)


def feats(seqs, d_):
    xb, cr, _ = comp(seqs, d_, pp=pa)
    parts = [xb]
    for b in blocks:
        raw = cr @ P if b == "H1" else comp(seqs, d_, avg_after, pa)[2] @ P
        parts.append((raw - NORM[b][0]) * NORM[b][1])
    return np.hstack(parts + [np.ones((d_["n"], 1))])


def logits(seqs, d_):
    return feats(seqs, d_) @ W


# parity against the fit's recorded select bits
ds = DATA["sel"]
Z = logits(e.sel, ds)
Z -= Z.max(1, keepdims=True)
lp = Z[np.arange(ds["n"]), ds["y"]] - np.log(np.exp(Z).sum(1))
sel_bits = float(-lp.mean() / np.log(2))
rec = json.load(open("docs/tables/explore/coop-attn-100k.json"))["arms"][COOP]["select_bits"] if COOP else json.load(open(f"docs/tables/explore/ctx100k-H1K4-ro{NRO // 1000}k.json" if NRO != 15000 else "docs/tables/explore/ctx100k-H1K4.json" if "K4" in ARM_MODEL
                    else f"docs/tables/explore/ctx100k-{ARM_MODEL}.json"))["arms"][ARM_MODEL]["select"]
print(f"parity: numpy select bits {sel_bits:.9f}, recorded {rec:.9f}, diff {abs(sel_bits - rec):.2e}", flush=True)
assert abs(sel_bits - rec) < 1e-6, "feature rebuild does not reproduce the fit"
del Z
G3["M"] = {"seqs": logits}  # next_dist reads M["seqs"] from gen_bind's namespace

chunks = [tuple(map(int, l.split("\t")[:4])) for l in open("data/ts/story001/select-chunks.tsv").read().splitlines()[1:]]
chunks = [c[:3] for c in chunks if c[3] == 0]
W_ = lambda s: [w for w in s if w != END]  # noqa: E731
items = [(sid, [W_(e.sel[first - 1000]), W_(e.sel[first - 999])]) for sid, first, n in chunks if n >= 2 and first - 999 < len(e.sel)]
for arm in WANT:
    path = f"docs/stories/gen-bind/{arm}@{ARM_MODEL}.jsonl"
    if os.path.exists(path):
        continue
    with open(path + ".tmp", "w") as fh:
        for i, (sid, prompt) in enumerate(items):
            for smp in range(G3["NSAMP"]):
                seeds = [700000 + sid * 100 + smp * 10 + j for j in range(G3["NS"])]
                sents, _ = story(prompt, seeds, arm)
                fh.write(json.dumps({"story": sid, "sample": smp, "seeds": seeds, "prompt": [[vocab[w] for w in s] for s in prompt],
                                     "gen": [[vocab[w] for w in s] for s in sents[2:]], "mean_gate": None}) + "\n")
            if i % 30 == 0:
                print(f"{arm}@{ARM_MODEL} {i}/{len(items)} {time.time() - T0:.0f}s", flush=True)
    os.replace(path + ".tmp", path)
print("done", flush=True)
