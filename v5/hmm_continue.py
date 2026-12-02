"""Baum-Welch with the native engine (qlm.Hmm, parity with v5/hmm.py to 1e-12).

IN.npz is a saved HMM to continue, or "init" to start from v5/hmm.py's class-initialised
parameters (v2's first class model, plus an end state). With --run DIR, progress can be
watched from outside (v2/runlog.py).

    <qlm venv python> v5/hmm_continue.py DIR N IN.npz|init ITERS OUT.npz [--run DIR]
Prototype status: experiment harness; Baum-Welch training runs on the engine HMM; uses qlm-block::hmm.
"""
import math, os, sys, time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "v2"))
sys.path.insert(0, here)  # v5 (hmm.py), for the init path
import core  # noqa: E402
import runlog  # noqa: E402
import qlm  # noqa: E402

d, n, src, iters, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
RUN = runlog.Run(sys.argv[sys.argv.index("--run") + 1], script="hmm_continue.py", args=" ".join(sys.argv[1:])) if "--run" in sys.argv else runlog.Null()
core.setup(d, n)
if src == "init":
    import hmm as pyhmm
    hard, C, _ = core.learn(np.arange(core.V), 256, 1)
    pi0, A0, E0 = pyhmm.train(core.enc, core.V, hard, C, 0, log=lambda *a: None)
    h = qlm.Hmm(pi0, A0, E0)
else:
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
        RUN.event("iteration", iteration=it + 1, train_bits=round(-ll / ntr / math.log(2), 4), dev_bits=round(-dl / ndev / math.log(2), 4))
    RUN.status(stage="Baum-Welch", iteration=it + 1, of=iters)
    if RUN.cancelled():
        break
np.savez(out, pi=h.pi, A=h.a, E=h.e)
print(f"saved {out}")
RUN.finish("completed", saved=out)
