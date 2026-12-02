"""What do the HMM's contextual roles represent? (BLOCK-001: a representation diagnostic, not a test.)

Run with the native engine (qlm.Hmm) on the training sentences:
1. **Utilisation:** how many of the K states carry mass, and the mean posterior entropy.
2. **Contextual ambiguity:** for words used both as noun and verb, the role posterior after
   reading the word in noun contexts (after a, the, his, her, my, their) against verb
   contexts (after to, they, we, i, you, will, can). The divergence between the two means,
   against a split-half baseline within each context (the divergence expected from sampling
   alone).
3. **Agreement:** after "the NOUN" with a singular or a plural noun, the HMM's predicted
   P(was) and P(were) (and is/are). Does the state carry number?

    <qlm venv python> v5/hmm_probe.py DIR N HMM.npz
Prototype status: analysis or report; diagnostics of the HMM's contextual roles; uses qlm-train::hmm.
"""
import collections, math, os, random, sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "v2"))
import core  # noqa: E402
import qlm  # noqa: E402

d, n, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
core.setup(d, n)
z = np.load(path)
h = qlm.Hmm(z["pi"], z["A"], z["E"])
wid, END = core.wid, core.END
K = z["A"].shape[0]
sents = core.enc[: min(len(core.enc), 20000)]

# 1. utilisation and entropy
mass, ent, ntok = np.zeros(K), 0.0, 0
for s in sents[:3000]:
    post, _ = h.forward(s + [END])
    mass += post.sum(0)
    ent += float(-(post * np.log2(np.maximum(post, 1e-300))).sum())
    ntok += len(post)
used = int((mass / ntok > 1e-3).sum())
top10 = float(np.sort(mass)[::-1][:10].sum() / mass.sum())
print(f"{d} n={n} {os.path.basename(path)}: K = {K}")
print(f"1. utilisation: {used} of {K} states carry mean posterior above 1e-3; the 10 heaviest carry {top10:.1%}; "
      f"mean posterior entropy {ent / ntok:.3f} bits (a hard class model would be 0)")


def js(p, q):
    m = (p + q) / 2
    kl = lambda a, b: float((a * np.log2(np.maximum(a, 1e-300) / np.maximum(b, 1e-300))).sum())
    return (kl(p, m) + kl(q, m)) / 2


# 2. contextual ambiguity
NOUN_CTX, VERB_CTX = {"a", "the", "his", "her", "my", "their"}, {"to", "they", "we", "i", "you", "will", "can"}
words = ["walk", "play", "help", "dance", "hug", "smile", "swing", "ride", "jump", "run", "kiss", "fish", "drink", "look", "dream", "rest", "work", "nap"]
occ = collections.defaultdict(lambda: {"n": [], "v": []})
for s in sents:
    post = None
    for i in range(1, len(s)):
        w = core.vocab[s[i]] if s[i] < len(core.vocab) else None
        if w in words:
            prev = core.vocab[s[i - 1]]
            kind = "n" if prev in NOUN_CTX else "v" if prev in VERB_CTX else None
            if kind:
                if post is None:
                    post, _ = h.forward(s + [END])
                occ[w][kind].append(post[i])
rng = random.Random(1)
print("2. contextual ambiguity: role posterior after the word, noun contexts against verb contexts "
      "(JS divergence in bits between the two mean posteriors; split-half baseline within contexts)")
rows = []
for w in words:
    a, b = occ[w]["n"], occ[w]["v"]
    if len(a) < 10 or len(b) < 10:
        continue
    between = js(np.mean(a, 0), np.mean(b, 0))
    base = []
    for xs in (a, b):
        xs = xs[:]
        rng.shuffle(xs)
        base.append(js(np.mean(xs[: len(xs) // 2], 0), np.mean(xs[len(xs) // 2:], 0)))
    top_n, top_v = int(np.argmax(np.mean(a, 0))), int(np.argmax(np.mean(b, 0)))
    rows.append((w, len(a), len(b), between, max(base), top_n, top_v))
    print(f"   {w:<6} noun {len(a):4d}, verb {len(b):4d}: between {between:.3f}, split-half {max(base):.3f}; "
          f"top state noun {top_n}, verb {top_v}{' (same)' if top_n == top_v else ''}")
if rows:
    sep = sum(r[3] > 3 * r[4] for r in rows)
    print(f"   {sep} of {len(rows)} words: noun and verb roles differ by more than 3x the sampling baseline; "
          f"{sum(r[5] != r[6] for r in rows)} of {len(rows)} have different top states")

# 3. agreement
pairs = [("dog", "dogs"), ("cat", "cats"), ("bird", "birds"), ("boy", "boys"), ("girl", "girls"), ("friend", "friends"),
         ("tree", "trees"), ("flower", "flowers"), ("toy", "toys"), ("kid", "kids"), ("bunny", "bunnies"), ("child", "children")]
print("3. agreement: after 'the NOUN', the HMM's log2 P(was)/P(were) and log2 P(is)/P(are) (positive: singular verb preferred)")
ok = 0
for sg, pl in pairs:
    if sg not in wid or pl not in wid:
        continue
    out = []
    for w in (sg, pl):
        dist = h.full_dist([wid["the"], wid[w]])
        out.append((math.log2(dist[wid["was"]] / dist[wid["were"]]), math.log2(dist[wid["is"]] / dist[wid["are"]])))
    right = out[0][0] > out[1][0] and out[0][1] > out[1][1]
    ok += right
    print(f"   {sg}/{pl}: was/were {out[0][0]:+.2f} / {out[1][0]:+.2f}; is/are {out[0][1]:+.2f} / {out[1][1]:+.2f}"
          f"{'' if right else '  (number not reflected)'}")
print(f"   number reflected (singular prefers was and is more than the plural does) for {ok} of {len(pairs)} pairs")
