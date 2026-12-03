"""EXPLORATORY (2026-12-03, GEN-BIND screening): do the learned copy pointer and the signed previous-sentence memory
help in free generation, not only in controlled prediction (docs/results/bind-2026-12-02.md)?
Model: the 100k H1@10 readout (runs/explore/ctx100k-H1@10-W.npy, BCh attention), frozen, sentence-level; every sentence
starts afresh at START. Story memory lives outside the block, as in v6/bind_night.py, with ALL parameters taken from
the dev 0-999 fits recorded in docs/tables/explore/bind-night-100k.json (nothing is fitted here):
  none     the model alone
  cache    the saturating cache + content trigger (bind-night part B "cache + trigger (mean)"; the baseline):
           z_w += beta_c|beta_s * log(1 + n_w) over earlier-sentence words, + beta_t * mean PMI(trigger words -> w)
  ptr      cache + the learned copy pointer (part D, rho(current word, earlier word), within the sentence's own
           attention reads): p = (1 - beta g) p + beta g c
  signed   cache + the signed previous-sentence class-preserving trigger (part B "stoplast", signed PMI, 64 k-means
           classes of the PPMI-SVD vectors): mass moves only within each class, class masses unchanged
  both     cache + signed, then the pointer. Its betas come from the separate dev fits (no joint refit): exploratory.
Prompts: the 121 STORY-CONTEXT-001 select chunks (dev 1000-2999; select is read here, a repeated consultation; it
was not used for any choice). The prompt is each chunk's first two sentences; each arm writes the next three
sentences (cap 40 tokens), 8 samples per story at T = 1 (the temperature the betas were fitted at). Sampling uses
common random numbers: one fixed uniform stream per (story, sample, sentence), shared by all arms, so arms differ
only where their distributions differ. The human continuation (sentences 3-5) is saved as a reference.
Lexicons (names, pronouns) are used by the measurement script only; no arm uses them.
Output: docs/stories/gen-bind/<arm>.jsonl (raw, with seeds) and docs/stories/gen-bind/manifest.json.
Scoring (judges, separate process): v6/gen_bind_score.py.
Usage: python3 v6/gen_bind.py
Prototype status: experiment harness; generation with the story cache, the learned copy pointer and the signed
previous-sentence trigger (prototypes in v6/bind_night.py, not ported); uses qlm-block::fit::attention,
qlm-block::readout::linear, qlm-block::hmm through v6/bind_night.py's models."""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BN = os.path.join(HERE, "bind_night.py")
os.environ["BIND_SIGNED"] = "1"
sys.argv = [BN, "100k", "none"]
G2 = {"__file__": BN, "__name__": "bind_defs"}
src = open(BN).read()
cut = "\nt0 = time.time()\nfor part"
assert cut in src
exec(compile(src.split(cut)[0], BN, "exec"), G2)
MODELS, trigger_pmi, np_pairs, EMB = G2["MODELS"], G2["trigger_pmi"], G2["np_pairs"], G2["EMB"]
e, DATA, V1, END, vocab, is_stop = (G2[k] for k in ("e", "DATA", "V1", "END", "vocab", "is_stop"))
MNAME = "H1@10"
M = MODELS[MNAME]
OUTD = "docs/stories/gen-bind"
os.makedirs(OUTD, exist_ok=True)

# ---- recorded dev-fitted parameters (bind-night-100k.json)
BJ = json.load(open("docs/tables/explore/bind-night-100k.json"))
Bs = BJ["B_stoptrig_emb_stoplast_signed"][MNAME]
bc, bs, bt = Bs["cache + trigger (mean)"]["betas"]
kcp = [k for k in Bs if k.startswith("cache + trigger (mean) + class-preserving trigger (stoplast")]
assert len(kcp) == 1
b2 = Bs[kcp[0]]["extra_beta"]
bptr = BJ["D"][MNAME]["rho(current word, earlier word)"]["beta"]
print(f"betas: cache {bc:.3f}/{bs:.3f}, trigger {bt:.3f}, signed stoplast {b2:.3f}, pointer {bptr:.3f}", flush=True)

# ---- memories (same estimators as v6/bind_night.py)
PMI = trigger_pmi()
PMI2 = trigger_pmi(stop_sources=True)  # signed (BIND_SIGNED=1)
Xw = EMB[:V1] / np.maximum(np.linalg.norm(EMB[:V1], axis=1, keepdims=True), 1e-12)
rk_ = np.random.default_rng(0)
Cn = Xw[rk_.choice(len(Xw), 64, replace=False)]
for _ in range(25):
    asg = np.argmax(Xw @ Cn.T, 1)
    for j in range(64):
        if (asg == j).any():
            v_ = Xw[asg == j].mean(0)
            Cn[j] = v_ / max(np.linalg.norm(v_), 1e-12)
CLS = np.argmax(Xw @ Cn.T, 1)

dr = DATA["ro"]  # copy-pointer statistics (part D)
hit = (dr["k"] == dr["y"][dr["pos"]]).astype(float)
cur_ro = dr["cur"][dr["pos"]]
r0 = hit.mean()
nk = np.bincount(dr["k"], minlength=V1 + 1).astype(float)
ck = np.bincount(dr["k"], hit, minlength=V1 + 1)
rk = (ck + r0) / (nk + 1.0)
key = (cur_ro.astype(np.int64) + 1) * (V1 + 2) + dr["k"]
uk, inv = np.unique(key, return_inverse=True)
n_ck = np.bincount(inv).astype(float)
c_ck = np.bincount(inv, hit)
A_PTR = 5.0


def rho_of(cur, kk):
    q = (int(cur) + 1) * (V1 + 2) + kk
    i = np.minimum(np.searchsorted(uk, q), len(uk) - 1)
    f = uk[i] == q
    return (np.where(f, c_ck[i], 0.0) + A_PTR * rk[kk]) / (np.where(f, n_ck[i], 0.0) + A_PTR)


PAD3 = [END, END, END]
ARMS = {"none": (0, 0, 0), "cache": (1, 0, 0), "ptr": (1, 0, 1), "signed": (1, 1, 0), "both": (1, 1, 1)}
NS, CAP, NSAMP = 3, 40, 8


def next_dist(ids, mem, sg, ptr, hist, gtrig, gstop):
    seq = ids + [END]
    d_ = np_pairs([seq, PAD3])  # PAD3: a 3-token filler so pairs() is never empty (no reads before position 2)
    t = len(ids)
    z = M["seqs"]([seq, PAD3], d_)[t].astype(float)
    if mem and hist:
        ws = np.fromiter(hist.keys(), int, len(hist))
        z[ws] += np.where(is_stop[ws], bs, bc) * np.log1p(np.fromiter(hist.values(), float, len(hist)))
        if gtrig is not None:
            z += bt * gtrig
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    if sg and gstop is not None:
        q = p * np.exp(b2 * gstop)
        cm, qm = np.bincount(CLS, p, minlength=64), np.bincount(CLS, q, minlength=64)
        p = q * (cm / np.maximum(qm, 1e-300))[CLS]
        p /= p.sum()
    g = 0.0
    if ptr:
        sel = d_["pos"] == t  # rows of the filler sequence have pos >= len(seq)
        if sel.any():
            kk = d_["k"][sel]
            rho = rho_of(d_["cur"][t], kk)
            g = 1.0 - float(np.prod(1.0 - np.minimum(rho, 0.999)))
            c = np.bincount(kk, rho, minlength=V1)[:V1]
            c /= c.sum()
            p = (1 - bptr * g) * p + bptr * g * c
    return p, g


def story(prompt, seeds, arm):
    mem, sg, ptr = ARMS[arm]
    sents = [list(s) for s in prompt]
    hist, hsent = {}, {}
    for k, s in enumerate(sents):
        for w in s:
            hist[w] = hist.get(w, 0) + 1
            hsent[w] = k
    gates = []
    for j in range(NS):
        k = len(sents)
        trig = [w for w in hist if not is_stop[w]]
        gtrig = np.asarray(PMI[trig].mean(0)).ravel() if trig else None
        sl = [w for w in hist if is_stop[w] and w != END and hsent.get(w) == k - 1]
        gstop = np.asarray(PMI2[sl].mean(0)).ravel() if sl else None
        u = np.random.default_rng(seeds[j]).random(CAP + 1)
        ids = []
        while len(ids) < CAP:
            p, g = next_dist(ids, mem, sg, ptr, hist, gtrig, gstop)
            nxt = int(min(np.searchsorted(np.cumsum(p), u[len(ids)] * p.sum()), len(p) - 1))
            if ptr:
                gates.append(g)
            if nxt == END:
                break
            ids.append(nxt)
        sents.append(ids)
        for w in ids:
            hist[w] = hist.get(w, 0) + 1
            hsent[w] = k
    return sents, gates


chunks = [tuple(map(int, l.split("\t")[:4])) for l in open("data-ts/story001/select-chunks.tsv").read().splitlines()[1:]]
chunks = [c[:3] for c in chunks if c[3] == 0]  # story starts only (145 chunks, 121 stories; later chunks continue a story)
W = lambda s: [w for w in s if w != END]  # noqa: E731
items = []
for story_id, first, n in chunks:
    li = first - 1000
    if n < 2 or li + 1 >= len(e.sel):
        continue
    prompt = [W(e.sel[li]), W(e.sel[li + 1])]
    human = [W(e.sel[li + k]) for k in range(2, min(n, 2 + NS)) if li + k < len(e.sel)]
    items.append((story_id, prompt, human))
if os.environ.get("GEN_BIND_SMOKE"):  # smoke test: 2 prompts into a scratch directory
    items, OUTD = items[:2], os.environ["GEN_BIND_SMOKE"]
    os.makedirs(OUTD, exist_ok=True)
print(f"{len(items)} prompts; arms {list(ARMS)}", flush=True)
T0 = time.time()
with open(f"{OUTD}/human.jsonl", "w") as fh:
    for sid, prompt, human in items:
        fh.write(json.dumps({"story": sid, "prompt": [[vocab[w] for w in s] for s in prompt], "gen": [[vocab[w] for w in s] for s in human]}) + "\n")
for arm in ARMS:
    path = f"{OUTD}/{arm}.jsonl"
    if os.path.exists(path):
        continue
    with open(path + ".tmp", "w") as fh:
        for i, (sid, prompt, _) in enumerate(items):
            for smp in range(NSAMP):
                seeds = [700000 + sid * 100 + smp * 10 + j for j in range(NS)]
                sents, gates = story(prompt, seeds, arm)
                fh.write(json.dumps({"story": sid, "sample": smp, "seeds": seeds, "prompt": [[vocab[w] for w in s] for s in prompt],
                                     "gen": [[vocab[w] for w in s] for s in sents[2:]], "mean_gate": float(np.mean(gates)) if gates else None}) + "\n")
            if i % 20 == 0:
                print(f"{arm} {i}/{len(items)} {time.time() - T0:.0f}s", flush=True)
    os.replace(path + ".tmp", path)
json.dump({"note": __doc__.split("\n")[0], "model": MNAME, "engine": G2["MAN"].get("engine_module"), "prompts": len(items),
           "samples_per_prompt": NSAMP, "sentences": NS, "cap": CAP, "temperature": 1.0,
           "betas": {"cache_content": bc, "cache_stop": bs, "trigger": bt, "signed_stoplast": b2, "pointer": bptr},
           "source_of_betas": "docs/tables/explore/bind-night-100k.json (dev 0-999 fits; 'both' combines separately fitted betas)",
           "arms": {a: dict(zip(("cache+trigger", "signed stoplast", "pointer"), map(bool, v))) for a, v in ARMS.items()},
           "seconds": time.time() - T0}, open(f"{OUTD}/manifest.json", "w"), indent=1)
print("done", flush=True)
