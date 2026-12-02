"""EXPLORATORY (daytime programme 2026-12-01): checkpoint the penalised-readout 100k models of v6/day100k.py
and check the engine reproduces their per-token select scores (max gap < 1e-8).

  ckpt/day-100k-U-pen   uniform attention (ckpt/fblock-F1-100k-att-uniformU-refit3's arrays), penalised readout
  ckpt/day-100k-BC-pen  day100k's BC if a learned round was chosen, else BCh (the historical round-3 attention of
                        ckpt/fblock-F1-100k-att-learnBC) under the penalised readout
  ckpt/day-100k-B-pen   the same for B (source ckpt/fblock-F1-100k-att-learnB)

Only arms day100k has finished are written. Index: docs/tables/day100k-ckpts.json (select, source arm, gap).
Prototype status: experiment harness; checkpoint derivation and engine verification; uses qlm-block::model."""
import json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt, qexp  # noqa: E402

e = qexp.Exp("100k", "derive-day")
qlm = qexp.qlm
R = json.load(open("docs/tables/day100k.json"))
OUT = "runs/day100k"
IDX = "docs/tables/day100k-ckpts.json"
idx = json.load(open(IDX)) if os.path.exists(IDX) else {}
q1 = 17
for out, src, cands in (("ckpt/day-100k-U-pen", "ckpt/fblock-F1-100k-att-uniformU-refit3", ("U",)),
                        ("ckpt/day-100k-BC-pen", "ckpt/fblock-F1-100k-att-learnBC", ("BC", "BCh")),
                        ("ckpt/day-100k-B-pen", "ckpt/fblock-F1-100k-att-learnB", ("B", "Bh"))):
    arm = next((a for a in cands if a in R and "select" in R[a]), None)
    if arm is None or out in idx:
        continue
    p, W, tok = (np.load(f"{OUT}/{arm}{x}") for x in ("-p.npy", "-W.npy", ".tok.npy"))
    M, bb, qb = p[:q1 * q1].reshape(q1, q1), p[q1 * q1:q1 * q1 + 4], p[q1 * q1 + 4:].reshape(4, q1)
    if not os.path.exists(out):
        ckpt.derive(src, out, note=f"EXPLORATORY daytime 2026-12-01: day100k arm {arm} (penalised readout lam {R['lam']})",
                    readout=W, replace={"m": M, "bb": bb, "qb": qb})
    mc = qlm.BlockModel(out)
    got = np.concatenate([mc.run(s)["logp"] for s in e.sel]) / -math.log(2)
    gap = float(np.abs(got - tok).max())
    e.log(f"{out} ({arm}): engine select {got.mean():.6f}; numpy {tok.mean():.6f}; max per-token gap {gap:.1e}")
    assert gap < 1e-8, gap
    idx[out] = {"arm": arm, "select": float(tok.mean()), "engine_select": float(got.mean()), "max_token_gap": gap, "source": src}
    json.dump(idx, open(IDX, "w"), indent=1)
print("REPRODUCED", sorted(idx))
