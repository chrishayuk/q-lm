"""EXPLORATORY (overnight 2026-12-03, GEN-MIX screening): the jointly fitted memory/copy betas and the learned
mechanism selection in free generation, matched to v6/gen_bind.py (same model, prompts, 3 sentences, 8 samples, T = 1,
the same common-random-number seeds, so the new arms pair with gen_bind's none/cache/ptr/signed/both outputs).
Arms:
  both-joint   cache + signed + pointer with the jointly dev-fitted b2, beta (docs/tables/explore/bind-mix-joint.json)
  sel3         p = pi_base(cell) p_base + pi_cache(cell) p_cache + pi_copy(cell) q: the EM-estimated selection between
               mechanisms (v6/bind_mix.py part 3; tables in runs/explore/bind-mix-sel3.pkl, dev 0-999)
  sel3-signed  sel3 with the signed previous-sentence reallocation applied to the cache component (the selection
               weights were estimated without it: not refitted)
Output: docs/stories/gen-bind/<arm>.jsonl (then v6/gen_bind_score.py with GEN_BIND_ARMS).
Usage: python3 v6/gen_mix.py [arms...]
Prototype status: experiment harness; generation with the jointly fitted memory and the learned mechanism selection
(prototypes in v6/bind_mix.py, not ported)."""
import json, os, pickle, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WANT = sys.argv[1:] or ["both-joint", "sel3", "sel3-signed"]
GB = os.path.join(HERE, "gen_bind.py")
G3 = {"__file__": GB, "__name__": "gen_bind_defs"}
exec(compile(open(GB).read().split("\nchunks = [tuple(")[0], GB, "exec"), G3)
M, PMI, PMI2, CLS, rho_of, np_pairs = (G3[k] for k in ("M", "PMI", "PMI2", "CLS", "rho_of", "np_pairs"))
e, END, V1, is_stop, vocab, next_dist = (G3[k] for k in ("e", "END", "V1", "is_stop", "vocab", "next_dist"))
NS, CAP, NSAMP, PAD3 = G3["NS"], G3["CAP"], G3["NSAMP"], G3["PAD3"]
import hmm as hmmmod, qexp  # noqa: E402

HM = hmmmod.HMM.load("data/ts/hmm-100000-50.npz", qexp.core.wid)
KH = HM.E.shape[0]
J = json.load(open("docs/tables/explore/bind-mix-joint.json"))["arms_for_generation"]["both-joint"]["betas"]
SEL = pickle.load(open("runs/explore/bind-mix-sel3.pkl", "rb"))
OUTD = "docs/stories/gen-bind"


def sel3_dist(ids, sents_prev, hist, gtrig, gstop, signed):
    seq = ids + [END]
    t = len(ids)
    z = M["seqs"]([seq, PAD3], np_pairs([seq, PAD3]))[t].astype(float)
    pb = np.exp(z - z.max())
    pb /= pb.sum()
    bump = np.zeros(V1)
    if hist:
        ws = np.fromiter(hist.keys(), int, len(hist))
        bump[ws] = np.where(is_stop[ws], G3["bs"], G3["bc"]) * np.log1p(np.fromiter(hist.values(), float, len(hist)))
    if gtrig is not None:
        bump += G3["bt"] * gtrig
    zc = z + bump
    pc = np.exp(zc - zc.max())
    pc /= pc.sum()
    if signed and gstop is not None:
        qq = pc * np.exp(G3["b2"] * gstop)
        cm, qm = np.bincount(CLS, pc, minlength=64), np.bincount(CLS, qq, minlength=64)
        pc = qq * (cm / np.maximum(qm, 1e-300))[CLS]
        pc /= pc.sum()
    cur = ids[-1] if t > 0 else -1
    k = len(sents_prev)
    cand = [(w, k_) for k_, s in enumerate(sents_prev) for w in s] + [(w, k) for w in ids[:max(t - 1, 0)]]
    role = int(np.argmax(np.asarray(HM.forward(ids)[0])[-1])) if t > 0 else KH
    ent = float(-(pb * np.log2(np.maximum(pb, 1e-300))).sum())
    q = np.zeros(V1)
    if cand:
        cw = np.array([w for w, _ in cand], dtype=np.int64)
        csn = np.array([k_ for _, k_ in cand])
        rr = rho_of(cur, cw)
        sup, inv = np.unique(cw, return_inverse=True)
        qv = np.bincount(inv, rr) / rr.sum()
        last_s = np.full(len(sup), -1)
        np.maximum.at(last_s, inv, csn)
        top = int(np.argmax(qv))
        qs = np.sort(qv)[::-1]
        feat = (role, ent, float(rr.max()), min(k - int(last_s[top]), 2), int(cur in set(cw.tolist())) if cur >= 0 else 0, int(len(qs) > 1 and qs[1] >= 0.5 * qs[0]))
        q[sup] = qv
    else:
        feat = (role, ent, 0.0, 2, 0, 0)
    rest = (int(np.searchsorted(SEL["cut_e"], feat[1])), int(np.searchsorted(SEL["cut_v"], feat[2])), feat[3], feat[4], feat[5])
    pi = SEL["pf3"].get((feat[0],) + rest, SEL["pr3"].get(rest, SEL["p03"]))
    p = pi[0] * pb + pi[1] * pc + pi[2] * q
    return p / p.sum(), float(pi[2])


def story(prompt, seeds, arm):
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
            if arm == "both-joint":
                saved = (G3["b2"], G3["bptr"])
                G3["b2"], G3["bptr"] = J["b2"], J["bptr"]
                try:
                    p, g = next_dist(ids, 1, 1, 1, hist, gtrig, gstop)
                finally:
                    G3["b2"], G3["bptr"] = saved
            else:
                p, g = sel3_dist(ids, sents, hist, gtrig, gstop, arm == "sel3-signed")
            gates.append(g)
            nxt = int(min(np.searchsorted(np.cumsum(p), u[len(ids)] * p.sum()), len(p) - 1))
            if nxt == END:
                break
            ids.append(nxt)
        sents.append(ids)
        for w in ids:
            hist[w] = hist.get(w, 0) + 1
            hsent[w] = k
    return sents, gates


chunks = [tuple(map(int, l.split("\t")[:4])) for l in open("data/ts/story001/select-chunks.tsv").read().splitlines()[1:]]
chunks = [c[:3] for c in chunks if c[3] == 0]
W_ = lambda s: [w for w in s if w != END]  # noqa: E731
items = [(sid, [W_(e.sel[first - 1000]), W_(e.sel[first - 999])]) for sid, first, n in chunks if n >= 2 and first - 999 < len(e.sel)]
T0 = time.time()
for arm in WANT:
    path = f"{OUTD}/{arm}.jsonl"
    if os.path.exists(path):
        continue
    with open(path + ".tmp", "w") as fh:
        for i, (sid, prompt) in enumerate(items):
            for smp in range(NSAMP):
                seeds = [700000 + sid * 100 + smp * 10 + j for j in range(NS)]
                sents, gates = story(prompt, seeds, arm)
                fh.write(json.dumps({"story": sid, "sample": smp, "seeds": seeds, "prompt": [[vocab[w] for w in s] for s in prompt],
                                     "gen": [[vocab[w] for w in s] for s in sents[2:]], "mean_gate": float(np.mean(gates)) if gates else None}) + "\n")
            if i % 30 == 0:
                print(f"{arm} {i}/{len(items)} {time.time() - T0:.0f}s", flush=True)
    os.replace(path + ".tmp", path)
print("done", flush=True)
