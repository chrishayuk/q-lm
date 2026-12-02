"""Per-token log2 probabilities of a FBLOCK checkpoint on the select split (dev 1000-2999), in
corpus order with END, through the native engine (QLM-BLOCK-PARITY-001). Qualified against the
engine's own summed evaluation. Writes OUT.tok.npy (float64).

    <qlm venv python> -E -P -u v6/tokdump.py CKPT DIR N OUT
Prototype status: shared utility; per-token select dumps of a checkpoint; uses qlm-block::model.
"""
import hashlib, math, os, sys

import numpy as np
import qlm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "..", "v2"))
import ckpt  # noqa: E402
import core  # noqa: E402

CK, DDIR, N, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
man, _, vocab = ckpt.load(CK)
core.setup(DDIR, N)
assert hashlib.sha256(open(os.path.join(DDIR, "vocab.txt"), "rb").read()).hexdigest() == man["data"]["vocab_sha256"]
m = qlm.BlockModel(CK)
END = len(vocab)
seqs = [[core.wid[w] for w in core.dev[i]] + [END] for i in range(1000, 3000)]
dump = np.concatenate([m.run(s)["logp"] for s in seqs]) / math.log(2)
e = m.evaluate(seqs)
gap = abs(-dump.mean() - e["bits"])
assert gap < 1e-9, gap
np.save(OUT + ".tok.npy", dump)
print(f"{CK}: {len(dump)} tokens, {-dump.mean():.6f} bits (engine evaluation {e['bits']:.6f}; gap {gap:.1e}) -> {OUT}.tok.npy")
