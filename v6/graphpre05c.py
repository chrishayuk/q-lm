"""GRAPH-PRE-05C (2026-12-08): does the predicted next state help GENERATION? Same prompts, sampler and measures as
v6/archgen.py (numpy GenModel, the frozen base; 6 sentences; nucleus 0.9; one rng stream per prompt).

The predicted state m_hat of the next sentence comes from GRAPH-PRE-05's STATE operator (ridge, closed form) applied to
the states of the last two sentences (observed for the prompt, the model's own for generated sentences).

Arms (no narrative rule; every parameter is closed form or fixed in advance):
  base      sample from the model.
  rerank    sample R candidate sentences; keep the one with the highest log p_LM(sentence)/len + alpha * cos(m_hat, m(c))
            (alpha fixed in advance from the PRE-01 combination; R = 8). The feasibility test: sentences exist.
  cond      token prediction conditioned on m_hat directly: logits += beta * u_w with u_w = cos(m_hat, C_w), where C_w
            is word w's CENTROID next-state (the mean state of training sentences containing w; counted, closed form).
  incr      as cond, but the target is updated as the sentence is generated: after k words with mean state m_k, the
            remaining part should move the mean to m_hat, so the target for the next word is
            r = (L m_hat - k m_k) / (L - k) with L the expected sentence length (training mean); logits += beta * cos(r, C_w).
  rerank-ctl / cond-ctl  the same with m_hat replaced by the mean next state (no context): the control for "any steering".
  cond-cur   cond with the CURRENT (last completed) sentence's state as the target: contextual retention, no prediction.
  cond-doc   cond with the DOCUMENT state (mean of all sentence states so far) as the target.
  incr-cur / incr-doc   the same targets with the incremental update.
  condg      PRED-GATE: cond with a confidence-dependent strength beta_t = beta * clip(exp(med - log e_hat), 0.25, 2), where
             e_hat is the operator's expected squared error for this context, a closed-form ridge from the operator's
             features to log ||m_next - m_hat||^2 on the training triples (med is its training median). A context the
             operator predicts badly is steered less.
  condg-shuf the same strengths, each drawn from a random training context: same distribution, uninformative (control).
Measures: archgen's restatement / near-restatement / caps, and the GPT-2 judge (in-story vs alone, nats/token) via
v6/archgen_judge.py on the jsonl. Plus the transition consistency: cos(m_hat, m(generated)) per sentence.
    python3 v6/graphpre05c.py N ARM ... [--beta B] [--alpha A]   -> runs/graphpre/gen-ARM.jsonl"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("n", type=int); ap.add_argument("arms", nargs="+")
ap.add_argument("--beta", type=float, default=4.0); ap.add_argument("--alpha", type=float, default=20.0)
ap.add_argument("--R", type=int, default=8); ap.add_argument("--tag", default="")
A = ap.parse_args()
_argv = sys.argv; sys.argv = ["archgen"]
import graphpre05 as G5  # noqa: E402  (changes directory to the repository root)
import archgen as AG  # noqa: E402
sys.argv = _argv
GM, core, G3 = G5.GM, G5.core, G5.G3
BASE = G5.BASE
OUT = os.environ.get("GP_OUT", "runs/graphpre")


def centroids():
    """C_w: mean NEXT-sentence state of training sentences containing w (as the next sentence). Counted."""
    tr = np.load(f"{OUT}/states-train.npz"); Mn = tr["Mn"]
    # the triples' next sentences: rebuild their token lists in the same order as G5.train_triples
    lines = open("data/ts/train.txt").read().split("\n")[150000:170000]
    sids = [int(x) for x in open("data/ts/train.txt.story")][150000:170000]
    toks, sid = [], []
    for l, s_ in zip(lines, sids):
        ws = l.split()
        if ws and all(w in core.wid for w in ws):
            toks.append([core.wid[w] for w in ws]); sid.append(s_)
    sid = np.asarray(sid); i = np.flatnonzero((sid[1:-1] == sid[:-2]) & (sid[1:-1] == sid[2:])) + 1
    assert len(i) == len(Mn)
    V = G3.V; S = np.zeros((V + 1, Mn.shape[1])); c = np.zeros(V + 1)
    for j, m in zip(i, Mn):
        for w in set(toks[j + 1]):
            S[w] += m; c[w] += 1
    C = S / np.maximum(c, 1)[:, None] - Mn.mean(0)  # centred: what the word adds to the average next state
    C[c < 5] = 0.0
    L = float(np.mean([len(toks[j + 1]) for j in i]))
    return C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9), L


def main():
    os.makedirs("runs/graphpre", exist_ok=True)
    tr = np.load(f"{OUT}/states-train.npz")
    W = G5.ridge(np.stack([G5.feats(a, b) for a, b in zip(tr["Mp"], tr["Mc"])]), tr["Mn"]); mean_next = tr["Mn"].mean(0)
    C, L = centroids()
    Ftr = np.stack([G5.feats(a, b) for a, b in zip(tr["Mp"], tr["Mc"])])
    le = np.log(((tr["Mn"] - Ftr @ W) ** 2).sum(1) + 1e-9); Werr = G5.ridge(Ftr, le); le_tr = Ftr @ Werr; med = float(np.median(le_tr))
    gate = lambda f: float(np.clip(np.exp(med - f @ Werr), 0.25, 2.0))
    beta_now = [A.beta]
    sc = GM.Scorer(BASE); gm = sc.gm
    state_gm = G5.AD.GenModel2(G5.STATE)  # the frozen block that defines the state (same first block as the base)

    def m_of(ids):
        _, X2 = state_gm._block1(list(ids) + [G3.V])
        return ((X2[1:len(ids) + 1] - state_gm.mu2) / state_gm.sd2)

    def draw(z, rng):
        z = z - z.max(); p = np.exp(z); p /= p.sum()
        o = np.argsort(-p); cs = np.cumsum(p[o]); keep = o[:int(np.searchsorted(cs, 0.9)) + 1]
        q = p[keep] / p[keep].sum(); return int(keep[np.searchsorted(np.cumsum(q), rng.random())]), p

    def sentence(rng, target, mode, cap=30):
        seq, lp, rows_sum = [], 0.0, None
        while True:
            z = gm.logits(seq).copy()
            if mode in ("cond", "incr", "condg"):
                t = target
                if mode == "incr" and seq:
                    k = len(seq); mk = m_of(seq).mean(0); t = (L * target - k * mk) / max(L - k, 1.0)
                tn = t / (np.linalg.norm(t) + 1e-9)
                z[:len(C) - 1] += beta_now[0] * (C[:len(C) - 1] @ tn)
            x, p = draw(z, rng)
            if x == G3.V or len(seq) >= cap:
                return seq, lp / max(len(seq), 1), len(seq) >= cap and x != G3.V
            lp += float(np.log(p[x])); seq.append(x)

    ps = AG.prompts(A.n)
    for arm in A.arms:
        mode = arm.split("-")[0]; tgt = arm.split("-")[1] if "-" in arm else "pred"; t0 = time.time()
        tot = np.zeros(3); k = 0; cons = []; gates = []
        with open(f"{OUT}/gen-{arm}{A.tag}.jsonl", "w") as f:
            for pi, (si, ctx) in enumerate(ps):
                rng = np.random.default_rng([1, pi]); gm.reset(); state_gm.reset(); ms = []
                for s in ctx:
                    ids = GM.ids(s); ms.append(m_of(ids).mean(0)); gm.push(ids); state_gm.push(ids)
                gen, caps = [], 0
                for _ in range(6):
                    mh = {"ctl": mean_next, "cur": ms[-1], "doc": np.mean(ms, 0)}.get(tgt)
                    if mh is None:
                        mh = G5.feats(ms[-2], ms[-1]) @ W
                    beta_now[0] = A.beta
                    if mode == "condg":
                        beta_now[0] = A.beta * (gate(G5.feats(ms[-2], ms[-1])) if tgt != "shuf"
                                                else float(np.clip(np.exp(med - le_tr[int(np.random.default_rng([7, pi, len(gen)]).integers(len(le_tr)))]), 0.25, 2.0)))
                        gates.append(beta_now[0] / A.beta)
                    if mode == "rerank":
                        best = None
                        for r in range(A.R):
                            seq, lpn, cp = sentence(rng, mh, "base")
                            s_ = lpn + A.alpha * G5.cos(mh, m_of(seq).mean(0)) if seq else -1e9
                            if best is None or s_ > best[0]:
                                best = (s_, seq, cp)
                        _, seq, cp = best
                    else:
                        seq, _, cp = sentence(rng, mh, mode)
                    caps += cp
                    m = m_of(seq).mean(0) if seq else mh
                    cons.append(G5.cos(G5.feats(ms[-2], ms[-1]) @ W, m))
                    ms.append(m); gm.push(seq); state_gm.push(seq)
                    gen.append(" ".join(core.vocab[i] for i in seq))
                e, nr = AG.measures(ctx, gen); tot += (e, nr, caps); k += len(gen)
                f.write(json.dumps({"arm": arm + A.tag, "story": si, "prompt": ctx, "gen": gen, "exact": e, "near": nr, "caps": caps}) + "\n")
        print(f"{arm + A.tag:12s} sentences {k}: exact {tot[0] / k:.3f} near {tot[1] / k:.3f} caps {tot[2] / k:.3f} "
              f"| transition consistency cos {np.mean(cons):.3f}" + (f" | gate mean {np.mean(gates):.2f} sd {np.std(gates):.2f}" if gates else "") +
              f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
