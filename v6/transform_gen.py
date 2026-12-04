"""EXPLORATORY (2026-12-03): QLM-TRANSFORM-001 stage 1, the 10k generation path (docs/qlm-transform-001-stage1-protocol.md,
registered f8c41cc). Free generation with the frozen FR at 10k, optionally corrected by an M0 arm's frozen tables
(runs/transform/m0-10k.npz, written by v6/transform_m0.py).

Every feature is recomputed from the current prefix, as the fit computes it (v6/coop_attn.py's state):
  x = [e(cur); r; H1; K4], r and K4 under FR's attention (lcurve.py's pairs/attend), H1 = (post(cur) P - mu) s from the
  HMM forward pass over the sentence so far, K4 = (sum_j a_j T[k_j] P - mu) s; logits = x W[:-1] + W[-1].
M0 keys from the same prefix: s = top state of post(cur); rs = top state of sum_j a_j T[k_j]; k-means keys = the nearest
centroid of the standardised state columns. The correction adds each table's frozen row (w log ratio) to the log
probabilities; an unseen key adds nothing. Controls use their own (permuted-at-build) tables with the true key.
Qualification (before any generation): the path's per-token bits over all select sentences equal coop_attn.py's
numpy FR select bits to 1e-9 (and the recorded mean to 1e-6); with an M0 arm, the path's per-token bits equal
transform_m0.py's batch computation for that arm on dev 0-999 to 1e-5 (float32 tables).
Memory settings: "none" (sentence-level model alone; prompts unused) and "cache" (the saturating story cache
z_w += beta * log(1 + n_w) with beta_c / beta_s for content / stop words; betas TRANSFERRED from the 100k H1@10 dev fit,
bind-night-100k.json "cache + trigger (mean)", trigger term omitted; identical for every arm).
Prompts, sampling: GEN-BIND's (121 select story starts, 2 prompt sentences, 3 generated, cap 40, 8 samples, T = 1,
common random numbers: seed 700000 + story*100 + sample*10 + sentence). Select prompts are a repeated consultation.
Usage: TDCELL=10k python3 v6/transform_gen.py qualify|gen ARM[:MEM] ...  (ARM: C0 or an M0 arm in the npz)
Output: docs/stories/transform-001/<ARM>-<MEM>.jsonl, manifest.json, human.jsonl.
Prototype status: experiment harness (numpy); M0 is a mechanism prototype, not ported."""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = os.environ.get("TDCELL", "10k")
os.environ["COOPCELL"] = CELL
MODE, WANT = sys.argv[1], sys.argv[2:]
T0 = time.time()
sys.argv = [os.path.join(HERE, "coop_attn.py"), "tgen"]
G2 = {"__file__": os.path.join(HERE, "coop_attn.py"), "__name__": "coop_defs"}
exec(compile(open(os.path.join(HERE, "coop_attn.py")).read().split('\nif STAGE == "check":')[0], os.path.join(HERE, "coop_attn.py"), "exec"), G2)
G = G2["G"]
H, K, P, D, V1, EMB, TP, NORM, avg_after, e, SRC = (G2[k] for k in ("H", "K", "P", "D", "V1", "EMB", "TP", "NORM", "avg_after", "e", "SRC"))
pairs, attend_np, split = G["pairs"], G2["attend_np"], G2["split"]
pFR, WFR = np.load(f"runs/explore/coop{CELL}-FR-p.npy"), np.load(f"runs/explore/coop{CELL}-FR-W.npy")
PS = split(pFR)
END = int(e.sel[0][-1])
OUTD = "docs/stories/transform-001"
os.makedirs(OUTD, exist_ok=True)
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)  # noqa: E731
NPZ = f"runs/transform/m0-{CELL}.npz"
Z_ = dict(np.load(NPZ)) if os.path.exists(NPZ) else {}


def features(seqs):
    """State rows for every position of seqs (lists of ids, each ending in END), plus the M0 key inputs."""
    d_ = pairs(seqs)
    al, r = attend_np(d_, *PS)
    rr = np.zeros((d_["n"], K))
    if len(al):
        np.add.at(rr, d_["pos"], al[:, None] * avg_after[d_["k"]])
    post = []
    for s in seqs:
        f = np.asarray(H.forward(s)[0])
        post.append(np.vstack([np.zeros((1, K)), f[:-1]]))
    post = np.vstack(post)
    X = np.hstack([EMB[d_["cur"]], r, (post @ P - NORM["H1"][0]) * NORM["H1"][1], (rr @ P - NORM["K4"][0]) * NORM["K4"][1]])
    return X, post, rr


def top(A):
    k = A.argmax(1)
    k[A.sum(1) <= 0] = K
    return k


def arm_tables(arm):
    out, j = [], 0
    while f"{arm}|{j}|u" in Z_:
        name = str(Z_[f"{arm}|{j}|name"])
        out.append((name.replace("CC-", ""), Z_[f"{arm}|{j}|u"], Z_[f"{arm}|{j}|L"]))
        j += 1
    assert out, f"no tables for {arm} in {NPZ}"
    return out


def keys_of(kname, X, post, rr):
    if kname == "M2":
        return top(post) * (K + 1) + top(rr)
    c = {f: Z_[f"cent|{kname}|{f}"] for f in ("cols", "mu", "sd", "C")}
    A = ((X[:, c["cols"]] - c["mu"]) / c["sd"]).astype(np.float32)
    return ((A ** 2).sum(1)[:, None] - 2 * A @ c["C"].T + (c["C"] ** 2).sum(1)[None]).argmin(1)


def logprobs(seqs, tabs):
    X, post, rr = features(seqs)
    Z = X @ WFR[:-1] + WFR[-1]
    for kname, u, L in tabs:
        q = keys_of(kname, X, post, rr)
        i = np.minimum(np.searchsorted(u, q), len(u) - 1)
        f = u[i] == q
        Z[f] += L[i[f]]
    Z -= Z.max(1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))


if MODE == "qualify":
    out = {}
    ref = G2["tok_bits"]("sel", pFR, WFR, False)
    lp = logprobs(SRC["sel"], [])
    tb = -lp[np.arange(len(lp)), G2["DATA"]["sel"]["y"]] / np.log(2)
    rec = json.load(open(f"docs/tables/explore/coop-attn-{CELL}.json"))["arms"]["FR"]["select_bits"]
    out["C0 select per-token max abs diff vs coop_attn numpy"] = float(np.abs(tb - ref).max())
    out["C0 select mean vs recorded"] = [float(tb.mean()), rec]
    assert out["C0 select per-token max abs diff vs coop_attn numpy"] < 1e-9 and abs(tb.mean() - rec) < 1e-6, out
    m0 = json.load(open(f"docs/tables/explore/transform-m0-{CELL}.json")) if Z_ else None
    PAD3 = [END, END, END]
    for arm in WANT:  # incremental (generation-time, one prefix at a time) = batch, on 40 dev sentences
        tabs = [] if arm == "C0" else arm_tables(arm)
        sents = SRC["fit"][:40]
        lb = logprobs(sents, tabs)
        mx, off = 0.0, 0
        for s in sents:
            s = [int(w) for w in s]
            for t in range(len(s)):
                li = logprobs([s[:t] + [END], PAD3], tabs)[t]
                mx = max(mx, float(np.abs(li - lb[off + t]).max()))
            off += len(s)
        out[f"{arm} incremental vs batch max abs diff (log-probs, 40 dev sentences)"] = mx
        assert mx < 1e-9, (arm, mx)
    for arm in [a for a in WANT if a != "C0"]:
        lp = logprobs(SRC["fit"], arm_tables(arm))
        tb = -lp[np.arange(len(lp)), G2["DATA"]["fit"]["y"]] / np.log(2)
        out[f"{arm} dev bits via the generation path"] = float(tb.mean())
        out[f"{arm} final config"] = m0["arms"][arm]["final (all dev)"]
        log(arm, tb.mean())
    json.dump({"note": __doc__.split("\n")[0], "qualification": out, "seconds": time.time() - T0}, open(f"{OUTD}/qualification.json", "w"), indent=1)
    log(json.dumps(out))
    sys.exit(0)

# ---- generation
BJ = json.load(open("docs/tables/explore/bind-night-100k.json"))
bc, bs, _bt = BJ["B_stoptrig_emb_stoplast_signed"]["H1@10"]["cache + trigger (mean)"]["betas"]
vocab = [w for w, _ in sorted(e.vocab.items(), key=lambda kv: kv[1])] if isinstance(e.vocab, dict) else list(e.vocab)
LEX = json.load(open("data/ts/story001/lexicons.json"))
STOP = set(LEX["stopwords"]) | {w for w in vocab if not any(ch.isalpha() for ch in w)}
is_stop = np.array([w in STOP for w in vocab] + [True] * (V1 - len(vocab)))
NS, CAP, NSAMP = 3, 40, 8
PAD3 = [END, END, END]


def story(prompt, seeds, tabs, mem):
    sents = [list(s) for s in prompt]
    hist = {}
    for s in sents:
        for w in s:
            hist[w] = hist.get(w, 0) + 1
    for j in range(NS):
        u = np.random.default_rng(seeds[j]).random(CAP + 1)
        ids = []
        while len(ids) < CAP:
            t = len(ids)
            z = logprobs([ids + [END], PAD3], tabs)[t]
            if mem == "cache" and hist:
                ws = np.fromiter(hist.keys(), int, len(hist))
                z[ws] += np.where(is_stop[ws], bs, bc) * np.log1p(np.fromiter(hist.values(), float, len(hist)))
            z -= z.max()
            p = np.exp(z)
            nxt = int(min(np.searchsorted(np.cumsum(p), u[t] * p.sum()), len(p) - 1))
            if nxt == END:
                break
            ids.append(nxt)
        sents.append(ids)
        for w in ids:
            hist[w] = hist.get(w, 0) + 1
    return sents


chunks = [tuple(map(int, l.split("\t")[:4])) for l in open("data/ts/story001/select-chunks.tsv").read().splitlines()[1:]]
chunks = [c[:3] for c in chunks if c[3] == 0]
Wd = lambda s: [w for w in s if w != END]  # noqa: E731
items = []
for sid, first, n in chunks:
    li = first - 1000
    if n < 2 or li + 1 >= len(e.sel):
        continue
    items.append((sid, [Wd(e.sel[li]), Wd(e.sel[li + 1])], [Wd(e.sel[li + k]) for k in range(2, min(n, 2 + NS)) if li + k < len(e.sel)]))
if os.environ.get("TGEN_SMOKE"):
    items = items[:int(os.environ["TGEN_SMOKE"])]
    OUTD = OUTD + "/smoke"
    os.makedirs(OUTD, exist_ok=True)
with open(f"{OUTD}/human.jsonl", "w") as fh:
    for sid, prompt, human in items:
        fh.write(json.dumps({"story": sid, "prompt": [[vocab[w] for w in s] for s in prompt], "gen": [[vocab[w] for w in s] for s in human]}) + "\n")
json.dump({"note": __doc__.split("\n")[0], "cell": CELL, "prompts": len(items), "samples_per_prompt": NSAMP, "sentences": NS, "cap": CAP,
           "temperature": 1.0, "cache_betas_transferred": {"content": bc, "stop": bs, "source": "bind-night-100k.json H1@10 cache + trigger (mean); trigger omitted"},
           "m0_tables": NPZ}, open(f"{OUTD}/manifest.json", "w"), indent=1)
for spec in WANT:
    arm, mem = (spec.split(":") + ["none"])[:2]
    tabs = [] if arm == "C0" else arm_tables(arm)
    path = f"{OUTD}/{arm}-{mem}.jsonl"
    if os.path.exists(path):
        continue
    with open(path + ".tmp", "w") as fh:
        for i, (sid, prompt, _) in enumerate(items):
            for smp in range(NSAMP):
                seeds = [700000 + sid * 100 + smp * 10 + j for j in range(NS)]
                sents = story(prompt, seeds, tabs, mem)
                fh.write(json.dumps({"story": sid, "sample": smp, "seeds": seeds, "prompt": [[vocab[w] for w in s] for s in prompt],
                                     "gen": [[vocab[w] for w in s] for s in sents[2:]], "mean_gate": None}) + "\n")
            if i % 20 == 0:
                log(f"{arm}-{mem} {i}/{len(items)}")
    os.replace(path + ".tmp", path)
log("done")
