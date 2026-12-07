"""EXPLORATORY (2026-12-07, QLM-ARCH-003): entity-addressed COPY. ARCH-001 found the read's values semantic: even the
oracle value of the answer word prefers it only ~73% of the time. The story cache copies word identity. So: keep the
identity-preserving copy channel and change only its ADDRESSING.

    p'(w) = (1 - lam) p_model(w) + lam q(w),   q(w) = sum_j a_j [w_j = w] over the story's earlier tokens (not '.')
  ptr   a_j uniform over all earlier tokens (a plain cache: no addressing)
  eptr  a_j = sentence weight of j's sentence (ARCH-001's entity match: exact identity of rarity-weighted words shared
        with the current prefix, softmax over sentences), uniform within the sentence
  eptr2 the same with TWO successive reads: the sentences read 1 finds supply words to read 2's query; a_j sums both
Mixture of a model and a copy distribution with weights from an explicit match: a cache LM with graph addressing.
Probe: ARCH-001's dev items (margins and accuracy). TinyStories: ARCH-002's dev stories (paired bits).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch001 as A1  # noqa: E402

GM, G3, index, vocab = A1.GM, A1.G3, A1.index, A1.vocab
DOT = index["."]
LAMS = [float(x) for x in os.environ.get("ARCH_LAMS", "0.05,0.1,0.2").split(",")]


def sent_weights(ctx, prefix_ids, hops):
    sents = [A1.content(s) for s in ctx]
    q = {w: A1.SAL[w] for w in prefix_ids if w < len(vocab)}
    tot = np.zeros(len(sents))
    for hop in range(hops):
        m = np.array([sum(q.get(w, 0.0) for w in set(s)) for s in sents])
        wt = np.exp(m - m.max()) * (m > 0)
        wt = wt / wt.sum() if wt.sum() > 0 else wt
        tot += wt
        for i, s in enumerate(sents):
            for w in set(s):
                q[w] = q.get(w, 0.0) + wt[i] * A1.SAL[w]
    return tot / tot.sum() if tot.sum() > 0 else tot


def copy_dist(ctx, prefix_ids, mode):
    V1 = len(vocab) + 1
    q = np.zeros(V1)
    sents = [[w for w in A1.ids(s) if w != DOT] for s in ctx]
    if not sents:
        return None
    if mode == "ptr":
        for s in sents:
            for w in s:
                q[w] += 1.0
    else:
        sw = sent_weights(ctx, prefix_ids, 1 if mode == "eptr" else 2)
        if sw.sum() == 0:
            return None
        for i, s in enumerate(sents):
            for w in s:
                q[w] += sw[i] / len(s)
    return q / q.sum()


RHO = float(os.environ.get("ARCH_RHO", "0.5"))  # a later read's weight relative to the read before it (fixed)


def sent_weights_T(ctx, prefix_ids, hops, rho=1.0):
    """successive reads with a STATE TRANSITION: read k+1 looks only for words that are new in what read k found, in
    sentences not yet read (inhibition of return). Weights are softmax probabilities (they sum to 1 per read), so a
    name found in one sentence gives that sentence 1, a name found in n sentences gives each about 1/n."""
    sents = [set(A1.content(s)) for s in ctx]
    q = {w: A1.SAL[w] for w in prefix_ids if w < len(vocab)}
    seen_w, read = set(q), np.zeros(len(sents), dtype=bool)
    tot = np.zeros(len(sents))
    for hop in range(hops):
        m = np.array([sum(q.get(w, 0.0) for w in s) if not read[i] else -np.inf for i, s in enumerate(sents)])
        if not np.isfinite(m).any() or np.nanmax(np.where(np.isfinite(m), m, np.nan)) <= 0:
            break
        wt = np.where(np.isfinite(m), np.exp(m - m[np.isfinite(m)].max()), 0.0) * (m > 0)
        wt = wt / wt.sum()
        tot += (rho ** hop) * wt
        nq = {}
        for i, s in enumerate(sents):
            if wt[i] > 0:
                for w in s - seen_w:
                    nq[w] = nq.get(w, 0.0) + wt[i] * A1.SAL[w]
        read |= wt > 0.5
        seen_w |= set(nq)
        q = nq
    return tot


def boost_scores(ctx, prefix_ids, mode):
    """s(w) for the log-linear copy: max weight of an earlier sentence containing w (eboost/eboost2), or 1 for any
    earlier word (boost: an unaddressed cache, the control)."""
    V1 = len(vocab) + 1
    sc = np.zeros(V1)
    sents = [[w for w in A1.ids(s) if w != DOT] for s in ctx]
    if not sents:
        return None
    if mode == "boost":
        for s in sents:
            sc[s] = 1.0
        return sc
    if mode.startswith("eboostD"):
        sw = sent_weights_T(ctx, prefix_ids, 2, RHO)
    elif mode.startswith("eboostS"):
        sw = sent_weights_T(ctx, prefix_ids, 2 if mode.endswith("2") else 1)
    else:
        sw = sent_weights(ctx, prefix_ids, 1 if mode == "eboost" else 2)
        sw = sw / sw.max() if sw.max() > 0 else sw
    for i, s in enumerate(sents):
        sc[s] = np.maximum(sc[s], sw[i])
    return sc


def loglin(lp, sc, g):
    if sc is None:
        return lp
    z = lp + g * sc[:len(lp)]
    m = z.max()
    return z - (m + np.log(np.exp(z - m).sum()))


def mix(lp, q, lam):
    if q is None:
        return lp
    return np.log((1 - lam) * np.exp(lp) + lam * q[:len(lp)] + 1e-300)


MODES = [m for m in os.environ.get("ARCH_MODES", "ptr,eptr,eptr2").split(",")]
GAMMAS = [float(x) for x in os.environ.get("ARCH_GAMMAS", "1,2,3").split(",")]


def variants(ctx, prefix_ids, lp):
    """(name, log-probs) for every mode and strength."""
    for mode in MODES:
        if "boost" in mode:
            sc = boost_scores(ctx, prefix_ids, mode)
            for g in GAMMAS:
                yield f"{mode} {g:g}", loglin(lp, sc, g)
        else:
            q = copy_dist(ctx, prefix_ids, mode)
            for lam in LAMS:
                yield f"{mode} {lam:g}", mix(lp, q, lam)


def probe(n):
    rng = np.random.default_rng(20261207)
    res = {}
    for cls, k, ctx, prefix, ans, foil, sup in A1.items(rng, n):
        a, f = index[ans], index[foil]
        lp = A1.logp(ctx, prefix)
        res.setdefault((cls, "base"), []).append((k, lp[a] - lp[f]))
        for name, m in variants(ctx, A1.ids(prefix), lp):
            res.setdefault((cls, name), []).append((k, m[a] - m[f]))
    for (cls, c), v in sorted(res.items()):
        m = np.array([x[1] for x in v])
        pairs = {}
        for k, x in v:
            pairs.setdefault(k, []).append(x > 0)
        print(f"{cls:6s} {c:11s} acc {(m > 0).mean():.3f} pair {np.mean([all(p) for p in pairs.values()]):.3f} "
              f"margin {m.mean():+.2f} ± {m.std(ddof=1) / np.sqrt(len(m)):.2f}", flush=True)


def ts(nstories):
    import arch002 as A2  # noqa: F401  (loads the dev stories)
    bits = {"base": []}
    for story in A2.picked[:nstories]:
        ctx = []
        for _, line in story:
            if any(w not in index for w in line.split()):
                continue
            ids = A1.ids(line)
            targets = ids + [G3.V]
            for t in range(len(targets)):
                if not ctx:
                    continue
                lp = A1.logp(ctx, " ".join(vocab[w] for w in ids[:t]))
                y = targets[t]
                bits["base"].append(-lp[y] / np.log(2))
                for name, m in variants(ctx, ids[:t], lp):
                    bits.setdefault(name, []).append(-m[y] / np.log(2))
            ctx.append(line)
    base = np.array(bits["base"])
    print(f"TS dev: {nstories} stories, {len(base)} tokens with earlier sentences; base {base.mean():.4f} bits/token")
    for c in [c for c in bits if c != "base"]:
        d = np.array(bits[c]) - base
        print(f"  {c:11s} {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f} bits/token", flush=True)


if __name__ == "__main__":
    if os.environ.get("ARCH_PART", "probe") == "probe":
        probe(int(os.environ.get("ARCH_N", "60")))
    else:
        ts(int(os.environ.get("ARCH_STORIES", "40")))
