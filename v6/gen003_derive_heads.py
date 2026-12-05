"""EXPLORATORY (2026-12-05, QLM-GEN-003 native port): H2x-type research models as engine checkpoints (qlm branch
engine/heads-context: features values/1, heads/1, context-value/1), derived from FR-story-open (unchanged).
  values      = ein + dV                      (the primary head's learned value table)
  context     = Ux                            (the primary head's contextual value: first-pass state -> value)
  head2       = FR's relevance with +H2_LOCAL on band 0, FR's attention rule; head2_values = V2
  w           = FR's readout, or the refitted one (ARM ending in "+R")
Checks against v6/gen003.py's numpy model (sentence_lm): logits on dev sentences; story bits on dev lines 1000-2999
through the engine's own story path (score_stories) against gen003-story-bits.json; native throughput.
Usage: QLM_REPR=<engine with heads/1> python3 v6/gen003_derive_heads.py ARM   (ARM: H2x, H2xL, H2xL+R)"""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
ARM = sys.argv[1]
import storygen as sg  # noqa: E402
import ckpt  # noqa: E402
import gen002_ctx as g2  # noqa: E402

SRC = sg.FRS + "-open"
OUT = f"{sg.FRS}-open-g3{ARM.replace('+R', 'R')}"


def main():
    os.chdir(ROOT)
    import gen003 as G3
    base = sg.Model(SRC)
    man, arrays, vocab = ckpt.load(SRC)
    th = G3.theta(ARM)
    assert set(th) == {"dV", "V2", "Ux"}, sorted(th)
    p = G3.pF
    Q1 = arrays["m"].shape[0]
    M, bb, qb = p[:Q1 * Q1].reshape(Q1, Q1), p[Q1 * Q1:Q1 * Q1 + 4], p[Q1 * Q1 + 4:].reshape(4, Q1)
    assert np.allclose(M, arrays["m"], atol=0) and np.allclose(bb, arrays["bb"], atol=0) and np.allclose(qb, arrays["qb"], atol=0), "pF is FR's relevance"
    p2 = G3.p_head2(p)
    bb2 = p2[Q1 * Q1:Q1 * Q1 + 4]
    rep = {}
    if ARM.endswith("+R"):
        rep["w"] = np.load(f"runs/explore/gen003-{ARM}-W.npy")
    att = man["config"]["attention"]
    if not os.path.isdir(OUT):
        ckpt.derive(SRC, OUT, f"FR-story-open with the GEN-003 {ARM} learned value transformation (values/1, heads/1, context-value/1)",
                    replace=rep,
                    add={"values": arrays["ein"] + th["dV"], "context": th["Ux"], "head2_m": M, "head2_bb": bb2, "head2_qb": qb, "head2_values": th["V2"]},
                    config_add={"heads": [{"prefix": "head2", "attention": att, "note": "FR's relevance, +3 on band 0 (fixed); values learned"}]},
                    config_replace={"requires": list(man["config"]["requires"]) + ["values/1", "heads/1", "context-value/1"]},
                    provenance_add={"gen003": {"arm": ARM, "code": "v6/gen003.py, v6/gen003_derive_heads.py", "status": "exploratory"}})
    m = sg.qlm.BlockModel(os.path.join(ROOT, OUT))
    res = {"checkpoint": OUT, "checkpoint_id": m.id, "source": SRC, "source_id": base.m.id, "arm": ARM}
    lm = G3.sentence_lm(ARM)
    worst, n = 0.0, 0
    for line in open("data/ts/dev.txt").read().splitlines()[:200]:
        seq = base.ids(line.split()) + [base.END]
        Z = np.asarray(m.run(seq)["logits"])
        Zr = lm.sentence(seq)
        worst = max(worst, float(np.abs(Z - Zr[:len(Z)]).max()))
        n += len(seq)
    res["parity_logits_max_abs_diff_200_dev_sentences"] = worst
    res["parity_positions"] = n
    print("parity", worst, n, flush=True)
    assert worst < 1e-9, worst
    st = g2.dev_stories(base, 1000, 3000)
    maxt = max(sum(len(s) for s in x) for x in st) + 1
    t0 = time.time()
    lb = np.concatenate([np.asarray(x) for x in m.score_stories(st, maxt)])
    sec = time.time() - t0
    t0 = time.time()
    la = np.concatenate([np.asarray(x) for x in base.m.score_stories(st, maxt)])
    sec0 = time.time() - t0
    ln2 = np.log(2)
    ref = json.load(open("docs/tables/explore/gen003-story-bits.json")).get(ARM, {}).get("story_bits")
    res["story_bits_dev1000_2999"] = {"tokens": int(len(la)), "fr_story_open": float(-la.mean() / ln2), "arm_engine": float(-lb.mean() / ln2), "arm_numpy": ref}
    res["score_stories_tokens_per_s"] = {"fr_story_open": len(la) / sec0, "arm": len(lb) / sec, "note": "parallel score_stories, this machine, shared"}
    print(json.dumps(res), flush=True)
    json.dump(res, open(f"docs/tables/explore/gen003-derive-{ARM.replace('+R', 'R')}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
