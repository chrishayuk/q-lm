"""READING ONLY / COMPARATOR (2026-12-03): the story-trained one-block transformers (STORY-CONTEXT-001 ST, TF-ATT-1 and
TF-ATT-4, 1 layer, no MLP, d 128, seeds 1-3) given EXACTLY the statistical story memory that Q-LM H1@3+K4@3 used in
v6/story_vs_tf.py, so "Q-LM + memory ~ TF-ATT-4-ST" can be split into the architecture's share and the memory's share.
Memory = v6/refit_h1k4.py's table() and bits(), executed from that file's own source with the model's logits replaced
by the transformer's (mapped word by word to Q-LM's vocabulary; the two vocabularies are the same 8,525 words + END;
the ST story-end class stays in the normaliser and is never a target, as in the saved dumps of transformer/train.py):
cache (bc, bs), content trigger (bt), signed previous-sentence class-preserving reallocation (b2, 64 classes),
in-sentence repetition term (b_in). Two fits per model and seed on the protocol's dev 0-999 chunks (prompts.tsv), as
for Q-LM: (bc, bs, bt, b2) and all five. Evaluated on the 25,781 story-level select tokens (select-chunks.tsv order).
Parity: the transformer without memory must reproduce its saved per-token select dumps
(data/ts/llama-L1-nomlp*-story-b5-st5891-sel-100000-s*.tok.npy), else the script stops.
Paired story bootstrap (10,000) against Q-LM's saved arms (runs/explore/story-h1k4-*.tok.npy).
Usage: [TFMEM_QSFX=-dev256|-ro30k-dev256] python3 v6/tf_memory_h1k4.py [1|4 ...] (the Q-LM arms of v6/story_vs_tf.py with that suffix). Output: docs/tables/explore/tf-memory-h1k4.json; runs/explore/tfmem-*.tok.npy.
Prototype status: comparator or judge (neural, evaluation only); Q-LM's story memory applied to the transformer
references; no neural code on the Q-LM path."""
import json, math, os, sys, time

os.environ.setdefault("AMEND", "")
sys.modules["torchvision"] = None
HEADS = [int(a) for a in sys.argv[1:]] or [4, 1]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0]]
sys.path.insert(0, HERE)
import gen001 as g  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

T0 = time.time()
GB = os.path.join(HERE, "gen_bind.py")
NS_ = {"__file__": GB, "__name__": "gen_bind_defs"}
exec(compile(open(GB).read().split("\nchunks = [tuple(")[0], GB, "exec"), NS_)
vocab, END, V1 = NS_["vocab"], NS_["END"], NS_["V1"]
V0 = len(g.vocab)
# Q-LM id -> transformer id (END -> the transformer's EOS); the transformer's PAD/<S> columns are dropped
q2tf = np.array([g.index[w] for w in vocab[:END]] + [g.EOS])
assert len(q2tf) == V1 and len(set(q2tf.tolist())) == V1
CUR = {}


def logits(S, _pairs):
    """Transformer logits for a chunk of sentences S (Q-LM ids, END-terminated), in ST format, rows = S's tokens."""
    x = []
    for s in S:
        x += [g.BOS] + [g.index[vocab[w]] for w in s if w != END]
    assert len(x) <= 256, "chunk longer than the transformer's context"
    with torch.no_grad():
        lg = g.predict(CUR["m"], torch.tensor([x], device=g.device))[0].float().cpu().double().numpy()
    assert lg.shape[1] == V0 + 1, "an ST model has the story-end class"
    rows, p0 = [], 0
    for s in S:
        n = sum(1 for w in s if w != END)
        rows += list(range(p0, p0 + n + 1))
        p0 += n + 1
    # Story-end convention of the saved dumps (transformer/train.py): the story-end class is never a target but STAYS in
    # the normaliser; it is carried as one extra column (index V1) that the memory never touches. PAD/<S> are dropped
    # (their mass is reported).
    Z = np.hstack([lg[rows][:, q2tf], lg[rows][:, [V0]]])
    L = lg[rows] - lg[rows].max(1, keepdims=True)
    CUR["dropped"] = max(CUR.get("dropped", 0.0), float(np.max(np.exp(L[:, [g.PAD, g.BOS]]).sum(1) / np.exp(L).sum(1))))
    return Z


RF = os.path.join(HERE, "refit_h1k4.py")
src = open(RF).read()
a0, a1 = src.index("\ndef chunks_of"), src.index("\nTF, TS = table(\"fit\"), table(\"sel\")")
NS_["logits"] = logits
NS_["math"] = math
# the extra story-end column: its own class (never reallocated), no trigger mass, never in a history
import scipy.sparse as _sp  # noqa: E402
NS_["V1"] = V1 + 1
NS_["CLS"] = np.r_[NS_["CLS"], NS_["CLS"].max() + 1]
NS_["is_stop"] = np.r_[NS_["is_stop"], True]
NS_["PMI"] = _sp.hstack([NS_["PMI"], _sp.csr_matrix((NS_["PMI"].shape[0], 1))]).tocsr()
NS_["PMI2"] = _sp.hstack([NS_["PMI2"], _sp.csr_matrix((NS_["PMI2"].shape[0], 1))]).tocsr()
exec(compile("\n" * src[:a0].count("\n") + src[a0:a1], RF, "exec"), NS_)
table, bits = NS_["table"], NS_["bits"]
# dev: Q-LM fitted on whole stories (prompts.tsv), which can exceed the transformer's 256-token context; the transformer
# is fitted on v6/story001.py's 256-token chunks of the same dev 0-999 stories (as v6/tf_trigger_night.py does), with the
# memory history restarting at each chunk, as in its select chunks. Chunks still over 256 tokens are dropped from the fit.
_chunks_of_q = NS_["chunks_of"]


def _chunks_of_tf(split):
    if split == "sel":
        return _chunks_of_q(split)
    rows, sents, l0 = _chunks_of_q(split)
    out = []
    for story, first, n in rows:
        cur, used = [], 0
        for k in range(n):
            need = len(sents[first + k - l0]) + (1 if k == n - 1 else 0)  # [START] + words per sentence; story end
            if cur and used + need > 256:
                out.append((story, cur[0], len(cur)))
                cur, used = [], 0
            cur.append(first + k)
            used += need
        if cur:
            out.append((story, cur[0], len(cur)))
    keep = [r for r in out if sum(len(sents[r[1] + k - l0]) for k in range(r[2])) <= 256]
    CUR["dev_chunks"] = [len(out), len(keep)]
    return keep, sents, l0


NS_["chunks_of"] = _chunks_of_tf

story = None
res = {"note": __doc__.split("\n")[0], "models": {}, "pooled": {}, "contrasts": {}}
QSFX = os.environ.get("TFMEM_QSFX", "")  # (2026-12-03) Q-LM arrays to compare: "" (15k, whole-story dev fit), "-dev256", "-ro30k-dev256"
OUT = f"docs/tables/explore/tf-memory-h1k4{QSFX}.json"
pooled = {}
for h in HEADS:
    acc = {}
    for s in (1, 2, 3):
        name = f"llama-L1-nomlp{'-H1' if h == 1 else ''}-story-b5-st5891-sel-100000-s{s}"
        g.vocab.append("<STORY_END>")
        try:
            m = g.TF(1, h, "mlp")
        finally:
            del g.vocab[V0:]
        m.load_state_dict(torch.load(f"{g.DIR}/{name}.pt", map_location="cpu"), strict=True)
        CUR["m"] = m.to(g.device).eval()
        TFd, TSs = table("fit"), table("sel")
        if story is None:
            story = np.array([t[0] for t in TSs])
        b0 = bits(TSs, [0, 0, 0, 0, 0])
        ref = np.abs(np.load(f"data/ts/{name}.tok.npy"))
        assert len(ref) == len(b0), f"{len(ref)} saved vs {len(b0)} tokens"
        par = float(np.abs(b0 - ref).max())
        print(f"TF-ATT-{h}-ST s{s}: {len(TFd)} dev / {len(TSs)} select tokens; parity max |diff| {par:.2e} bits; "
              f"dropped PAD/<S> mass <= {CUR['dropped']:.1e}; {time.time() - T0:.0f}s", flush=True)
        np.save(f"runs/explore/tfmem-parity-{name}.npy", np.vstack([b0, ref]))
        assert par < 1e-3, "transformer rebuild does not reproduce its saved select costs"
        f = lambda x: float(bits(TFd, x).mean())  # noqa: E731
        o4 = minimize(lambda x: f(list(x) + [0.0]), [0.0, 0.0, 0.0, 0.0], method="L-BFGS-B", bounds=[(-2, 5), (-2, 5), (-2, 10), (0, 10)], options={"maxiter": 25})
        o5 = minimize(f, list(o4.x) + [0.0], method="L-BFGS-B", bounds=[(-2, 5), (-2, 5), (-2, 10), (0, 10), (-3, 5)], options={"maxiter": 25})
        arms = {"alone": [0, 0, 0, 0, 0], "signed memory": list(o4.x) + [0.0], "signed memory + in-sentence term": list(o5.x)}
        rec = {"parity_max_abs_bits": par, "dropped_mass_max": CUR["dropped"], "dev_chunks (made, kept)": CUR["dev_chunks"]}
        for a, x in arms.items():
            b = b0 if a == "alone" else bits(TSs, x)
            acc.setdefault(a, []).append(b)
            rec[a] = {"params (bc, bs, bt, b2, b_in)": [float(v) for v in x], "dev_bits": f(x), "select_bits": float(b.mean())}
        res["models"][f"TF-ATT-{h}-ST s{s}"] = rec
        print(json.dumps(rec), flush=True)
        del TFd, TSs
        CUR.pop("m", None)
        CUR.pop("dropped", None)
    for a, v in acc.items():
        pooled[f"TF-ATT-{h}-ST {a}"] = np.mean(v, 0)
        np.save(f"runs/explore/tfmem-ATT{h}-{a.replace(' ', '_')}.tok.npy", pooled[f"TF-ATT-{h}-ST {a}"])
    json.dump(res, open(OUT, "w"), indent=1)

Q = {"Q-LM H1@3+K4@3 alone": "model_alone", "Q-LM H1@3+K4@3 signed memory": "signed", "Q-LM H1@3+K4@3 signed memory + in-sentence term": "signed_+_in-sentence_term"}
for k, f_ in Q.items():
    pooled[k] = np.load(f"runs/explore/story-h1k4{QSFX}-{f_}.tok.npy")
assert all(len(v) == len(story) for v in pooled.values())
res["pooled"] = {k: float(v.mean()) for k, v in pooled.items()}
ug, inv = np.unique(story, return_inverse=True)
BOOT = np.random.default_rng(0).integers(0, len(ug), size=(10000, len(ug)))


def boot(d):
    S_, C_ = np.bincount(inv, d), np.bincount(inv)
    bs_ = S_[BOOT].sum(1) / C_[BOOT].sum(1)
    return [float(d.mean()), float(np.quantile(bs_, 0.025)), float(np.quantile(bs_, 0.975))]


pairs = []
for h in HEADS:
    t = f"TF-ATT-{h}-ST"
    pairs += [("Q-LM H1@3+K4@3 signed memory + in-sentence term", f"{t} signed memory + in-sentence term"),
              ("Q-LM H1@3+K4@3 signed memory", f"{t} signed memory"), ("Q-LM H1@3+K4@3 alone", f"{t} alone"),
              (f"{t} signed memory + in-sentence term", f"{t} alone")]
pairs.append(("Q-LM H1@3+K4@3 signed memory + in-sentence term", "Q-LM H1@3+K4@3 alone"))
for a, b in pairs:
    res["contrasts"][f"{a} - {b}"] = boot(pooled[a] - pooled[b])
    print(f"{a} - {b}: {res['contrasts'][f'{a} - {b}']}", flush=True)
json.dump(res, open(OUT, "w"), indent=1)
print("done", time.time() - T0, flush=True)
