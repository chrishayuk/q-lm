"""EXPLORATORY (2026-12-05, QLM-GEN-003): a learned value table as an engine checkpoint (feature "values/1", qlm branch
research/gen003-values), derived from FR-story-open (ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story-open; unchanged): the
array `values` = ein + dV (v6/gen003.py arm C/E's table), and with ARM "+R" the refitted readout w. Story memory and the
opening operator are FR-story-open's (not refitted). Checks: the engine's sentence states and logits equal v6/gen003.py's
numpy frame on dev sentences; story bits on dev lines 1000-2999 (as derive_story_open.py), overall and at copy events.
Usage: QLM_REPR=<engine with values/1> python3 v6/gen003_derive.py ARM  (ARM: C, C+R, ...)."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import storygen as sg  # noqa: E402
import ckpt  # noqa: E402
import gen002_ctx as g2  # noqa: E402

ARM = sys.argv[1]
SRC = sg.FRS + "-open"
OUT = f"{sg.FRS}-open-g3{ARM.replace('+', 'R')}"


def main():
    os.chdir(ROOT)
    base = sg.Model(SRC)
    man, arrays, vocab = ckpt.load(SRC)
    ein = arrays["ein"]
    th = np.load(f"runs/explore/gen003-{ARM.split('+')[0]}.npy")
    D = ein.shape[1]
    dV = th[: ein.size].reshape(ein.shape)
    if ARM.split("+")[0] not in ("C", "Cr"):
        raise SystemExit("contextual values (U) are not engine-expressible yet")
    rep = {}
    if ARM.endswith("+R"):
        W = np.load(f"runs/explore/gen003-{ARM}-W.npy")
        assert W.shape == arrays["w"].shape
        rep["w"] = W
    if not os.path.isdir(OUT):
        ckpt.derive(SRC, OUT, f"FR-story-open with the GEN-003 arm {ARM} learned value table (values/1)" + (" and refitted readout" if rep else ""),
                    replace=rep, add={"values": ein + dV},
                    config_replace={"requires": list(man["config"]["requires"]) + ["values/1"]},
                    provenance_add={"gen003": {"arm": ARM, "code": "v6/gen003.py, v6/gen003_derive.py", "status": "exploratory"}})
    m = sg.qlm.BlockModel(os.path.join(ROOT, OUT))
    res = {"checkpoint": OUT, "checkpoint_id": m.id, "source": SRC, "source_id": base.m.id}
    # parity: the engine's read is sum_j w_j (ein + dV)[seq[j]] over its own routes; other state blocks are FR's
    Vt = ein + dV
    worst = 0.0
    for line in open("data/ts/dev.txt").read().splitlines()[:200]:
        seq = base.ids(line.split()) + [base.END]
        o, ob = m.run(seq), base.m.run(seq)
        X, Xb = np.asarray(o["states"]), np.asarray(ob["states"])
        R = np.asarray([sum(w * Vt[seq[k]] for k, w in rt) if rt else np.zeros(D) for rt in o["routes"]])
        worst = max(worst, float(np.abs(X[:, D:2 * D] - R).max()), float(np.abs(np.delete(X, np.s_[D:2 * D], 1) - np.delete(Xb, np.s_[D:2 * D], 1)).max()))
        Z = np.hstack([X, np.ones((len(X), 1))]) @ (rep["w"] if rep else arrays["w"])
        worst = max(worst, float(np.abs(Z - np.asarray(o["logits"])).max()))
    res["parity_max_abs_diff_200_dev_sentences"] = worst
    print("parity", worst, flush=True)
    assert worst < 1e-9, worst
    # story bits, dev lines 1000-2999
    st = g2.dev_stories(base, 1000, 3000)
    maxt = max(sum(len(s) for s in x) for x in st) + 1
    la = np.concatenate([np.asarray(x) for x in base.m.score_stories(st, maxt)])
    lb = np.concatenate([np.asarray(x) for x in m.score_stories(st, maxt)])
    ln2 = np.log(2)
    res["story_bits_dev1000_2999"] = {"tokens": int(len(la)), "fr_story_open": float(-la.mean() / ln2), "arm": float(-lb.mean() / ln2)}
    print(json.dumps(res), flush=True)
    json.dump(res, open(f"docs/tables/explore/gen003-derive-{ARM.replace('+', 'R')}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
