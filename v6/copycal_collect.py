"""ARCH-012 collection: per position (in S, lp(y), mass on S, mass on stop-set T): S = the document's earlier content
words, T = its earlier stopwords. Fit stories: TS dev stories starting before line 3000; held-out: the usual 100."""
import pickle, sys
import numpy as np
sys.path.insert(0, "v6")
from engine_candidate import CandidateBackend
be = CandidateBackend(sys.argv[1]); M = be.model
stop = set("the a an and to of in was he she it they his her i you that is on for with at as but had have be said not".split())
lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
st = {}
for i, (s, l) in enumerate(zip(sid, lines)):
    st.setdefault(s, []).append((i, l))
fit = [" ".join(l for _, l in v) for v in st.values() if v[0][0] < 3000][:200]
held = [" ".join(l for _, l in v) for v in st.values() if v[0][0] >= 3000][:100]


def doc(text):
    ids = be.encode(text + " ."); s = be.session(len(ids) + 8); S = set(); out = []
    for y in ids:
        lp = np.asarray(s.next_log_probs())
        if S:
            m = float(np.exp(lp[list(S)]).sum()); out.append((y in S, float(lp[y]), m))
        s.push_unscored(y)
        if y != be.unk and y != be.END and M.word(y).isalpha() and M.word(y) not in stop:
            S.add(y)
    return out


pickle.dump({"fit": [doc(d) for d in fit], "held": [doc(d) for d in held]}, open(sys.argv[2], "wb"))
