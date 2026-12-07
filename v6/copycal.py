"""Diagnostic (ARCH-011): per document, the realised rate at which the next token is an earlier content word of the
document (hit), against the engine's probability on that set (mass), over all positions. If the two diverge in a domain,
an online per-document calibration of the copy channel could close the gap. TinyStories dev vs LAMBADA dev passages."""
import sys
import numpy as np
sys.path.insert(0, "v6")
from engine_candidate import CandidateBackend
import lamdev as LD
be = CandidateBackend(sys.argv[1]); M = be.model
stop = set("the a an and to of in was he she it they his her i you that is on for with at as but had have be said not".split())
lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
st = {}
for i, (s, l) in enumerate(zip(sid, lines)):
    st.setdefault(s, []).append((i, l))
ts = [" ".join(l for _, l in v) for v in st.values() if v[0][0] >= 3000][:100]


def doc(text):
    ids = be.encode(text); s = be.session(len(ids) + 8); S = set(); H, Mm = [], []
    for t, y in enumerate(ids):
        if S:
            lp = np.asarray(s.next_log_probs()); m = np.exp(lp[list(S)]).sum()
            H.append(y in S); Mm.append(m)
        s.push_unscored(y)
        if y != be.unk and y != be.END and M.word(y).isalpha() and M.word(y) not in stop:
            S.add(y)
    return np.array(H), np.array(Mm)


for name, docs in (("TS dev", ts[:60]), ("LAMBADA dev (passage positions)", [r.rsplit(" ", 1)[0] for r in LD.rows[:200]])):
    hh, mm = zip(*[doc(d) for d in docs])
    H = np.concatenate(hh); Mm = np.concatenate(mm)
    late = np.concatenate([np.arange(len(h)) >= len(h) // 2 for h in hh])
    print(f"{name}: positions {len(H)} hit {H.mean():.3f} mass {Mm.mean():.3f} | second half hit {H[late].mean():.3f} mass {Mm[late].mean():.3f}"
          f" | per-doc corr(hit-mass first half, second half) {np.corrcoef([h[:len(h)//2].mean()-m[:len(m)//2].mean() for h,m in zip(hh,mm)], [h[len(h)//2:].mean()-m[len(m)//2:].mean() for h,m in zip(hh,mm)])[0,1]:.2f}")
