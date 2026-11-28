"""Continue Baum-Welch on a saved HMM with the native engine (qlm.Hmm, parity with v5/hmm.py to 1e-12).

    <qlm venv python> v5/hmm_continue.py DIR N IN.npz ITERS OUT.npz
"""
import math, os, sys, time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "v2"))
import core  # noqa: E402
import qlm  # noqa: E402

d, n, src, iters, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
core.setup(d, n)
z = np.load(src)
h = qlm.Hmm(z["pi"], z["A"], z["E"])
sents = [s + [core.END] for s in core.enc]
dev = [[core.wid[w] for w in s] + [core.END] for s in core.dev[:1000]]
ntr, ndev = sum(map(len, sents)), sum(map(len, dev))
for it in range(iters):
    t0 = time.time()
    ll = h.baum_welch(sents, 1)[0]
    if it % 5 == 4 or it == iters - 1:
        dl = h.log_likelihood(dev)
        print(f"  native iteration {it + 1}: train {-ll / ntr / math.log(2):.4f} bits, dev 0-999 {-dl / ndev / math.log(2):.4f} bits ({time.time() - t0:.1f}s)", flush=True)
np.savez(out, pi=h.pi, A=h.a, E=h.e)
print(f"saved {out}")
