"""READING ONLY (overnight 2026-12-02, generation diagnostics): the transformers' own calibration. For each one-block
transformer reference (TF-ATT-1 / TF-ATT-4, seeds 1-3, at 10k and 100k sentences), fit one temperature T* on dev 0-999
(the fit split; never select or confirm5) by minimising dev bits per token (END included, as gen001's tf_token_bits), and
report dev bits at T = 1 and T*, plus mean predictive entropy - NLL (dispersion). The Q-LM readouts' T* are in
docs/tables/explore/day-temp.json and docs/tables/day100k-ckpts.json. Output: docs/tables/explore/tf-temp.json.
Prototype status: comparator or judge (neural, evaluation only); transformer references' own temperature
calibration; no qlm engine use."""
import json, math, os, sys

import numpy as np
from scipy.optimize import minimize_scalar

os.environ.setdefault("AMEND", "")
sys.modules["torchvision"] = None  # the global torchvision 0.21 does not match torch 2.14; transformers works without it
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen001 as g  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

dev = g.read(f"{g.DIR}/dev.txt")[:1000]
out = {"note": __doc__.split("\n")[0], "arms": {}}
for n in (10000, 100000):
    for heads, tag in ((1, "TF-ATT-1"), (4, "TF-ATT-4")):
        for s in (1, 2, 3):
            name = f"llama-L1-nomlp{'-H1' if heads == 1 else ''}-sel-{n}-s{s}"
            if not os.path.exists(f"{g.DIR}/{name}.pt"):
                continue
            m = g.load_tf((name, 1, heads, "mlp"))
            Z, Y = [], []
            with torch.no_grad():
                for i in range(0, len(dev), 256):
                    seqs = [[g.BOS] + [g.index[w] for w in x] + [g.EOS] for x in dev[i:i + 256]]
                    L = max(len(x) for x in seqs)
                    ids = torch.tensor([x + [g.PAD] * (L - len(x)) for x in seqs], device=g.device)
                    lg = g.predict(m, ids[:, :-1]).float().cpu().double()
                    y = ids[:, 1:].cpu()
                    keep = y != g.PAD
                    Z.append(lg[keep].numpy())
                    Y.append(y[keep].numpy())
            Z, Y = np.vstack(Z), np.concatenate(Y)
            Z[~np.isfinite(Z)] = -1e30

            def bits(t):
                z = Z / t
                z = z - z.max(1, keepdims=True)
                return float((np.log(np.exp(z).sum(1)) - z[np.arange(len(Y)), Y]).mean() / math.log(2))

            def ent(t):
                z = Z / t
                z = z - z.max(1, keepdims=True)
                P = np.exp(z)
                P /= P.sum(1, keepdims=True)
                return float(-(P * np.log2(np.maximum(P, 1e-300))).sum(1).mean())

            o = minimize_scalar(lambda lt: bits(math.exp(lt)), bounds=(-1.0, 1.0), method="bounded", options={"xatol": 1e-6})
            T = math.exp(o.x)
            r = {"T_star": T, "dev_T1": bits(1.0), "dev_Tstar": bits(T), "entropy_minus_nll_T1": ent(1.0) - bits(1.0), "tokens": int(len(Y))}
            out["arms"][f"{tag} {n} s{s}"] = r
            print(f"{tag} {n} s{s}: T* {T:.4f}; dev {r['dev_T1']:.4f} -> {r['dev_Tstar']:.4f}; entropy - NLL {r['entropy_minus_nll_T1']:+.3f}", flush=True)
json.dump(out, open("docs/tables/explore/tf-temp.json", "w"), indent=1)
