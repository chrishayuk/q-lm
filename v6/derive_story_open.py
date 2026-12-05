"""EXPLORATORY (2026-12-05, QLM-GEN-002): the sentence-opening operator ported to the engine (qlm-block::story::Opening,
feature "story-opening/1") and the derived checkpoint ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story-open: FR-story (unchanged,
still the exploratory story model) plus config.story_opening {weight "1.0"} and the array story_opening = delta, where
delta(t) = log P(t opens a later sentence) - log P(t opens any sentence), add-one smoothed, from the training stories
(v6/storygen.py's opening_delta: data/ts/train-100000.txt by data/ts/story001/train-100000-chunks.tsv; no dev, select
or confirm5 data). Weight 1.0 is GEN-001's screening value (open1), not refitted.

Checks:
  parity  the engine's story distribution of the derived checkpoint equals FR-story's distribution with the harness's
          open_prior step (lp + w delta at the first token of every sentence after the story's first, renormalised),
          at every position of dev stories (lines 1000-1999), max |diff| of log-probabilities;
  bits    story-level bits per token, FR-story vs the derived checkpoint, on dev lines 1000-2999 (as GEN-002 F) and
          on sentence-opening tokens alone (first tokens of sentences after the first).
Usage: QLM_REPR=<engine with story-opening/1> python3 v6/derive_story_open.py. Output: docs/tables/explore/story-open.json.
Prototype status: experiment harness; derived checkpoint of the ported operator; parity reference: v6/storygen.py."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import storygen as sg  # noqa: E402
import ckpt  # noqa: E402
import gen002_ctx as g2  # noqa: E402

SRC = sg.FRS
OUT = sg.FRS + "-open"
WEIGHT = 1.0


def main():
    os.chdir(ROOT)
    base = sg.Model(SRC)
    delta = sg.opening_delta(base)
    assert np.isfinite(delta).all() and len(delta) == base.END + 1
    if not os.path.isdir(OUT):
        man = ckpt.load(SRC)[0]
        sec = {"version": 1, "weight": repr(WEIGHT),
               "source": "v6/storygen.py opening_delta (add-one smoothed, training stories data/ts/train-100000.txt by "
                         "data/ts/story001/train-100000-chunks.tsv); weight 1.0 = QLM-GEN-001 screening open1"}
        ckpt.derive(SRC, OUT, "FR-story plus the sentence-opening operator (config.story_opening, story-opening/1); "
                    "sentence model and story memory unchanged",
                    add={"story_opening": delta}, config_add={"story_opening": sec},
                    config_replace={"requires": list(man["config"]["requires"]) + ["story-opening/1"]},
                    provenance_add={"story_opening": {"code": "v6/derive_story_open.py", "status": "exploratory"}})
    m = sg.qlm.BlockModel(os.path.join(ROOT, OUT))
    res = {"checkpoint": OUT, "checkpoint_id": m.id, "source_id": base.m.id, "engine_module": sg.qlm.__file__}
    # parity with the harness step, every position of dev stories (lines 1000-1999)
    stories = g2.dev_stories(base, 1000, 2000)
    worst, n = 0.0, 0
    for st in stories:
        a, b = base.m.story_session(4000), m.story_session(4000)
        k = 0
        for sent in st:
            for i, t in enumerate(sent):
                la, lb = np.asarray(a.next_log_probs()), np.asarray(b.next_log_probs())
                if k > 0 and i == 0:
                    la = la + WEIGHT * delta
                    mx = la.max()
                    la = la - (mx + np.log(np.exp(la - mx).sum()))
                worst = max(worst, float(np.abs(la - lb).max()))
                n += 1
                a.push_unscored(t)
                b.push_unscored(t)
            k += 1
    res["parity"] = {"positions": n, "max_abs_logp_diff": worst}
    print("parity", res["parity"], flush=True)
    assert worst < 1e-10, worst
    # bits, dev lines 1000-2999
    st = g2.dev_stories(base, 1000, 3000)
    maxt = max(sum(len(s) for s in x) for x in st) + 1
    la = np.concatenate([np.asarray(x) for x in base.m.score_stories(st, maxt)])
    lb = np.concatenate([np.asarray(x) for x in m.score_stories(st, maxt)])
    opening = np.concatenate([np.asarray([k > 0 and i == 0 for k, s in enumerate(x) for i in range(len(s))]) for x in st])
    ln2 = np.log(2)
    res["bits"] = {"tokens": int(len(la)), "fr_story": float(-la.mean() / ln2), "fr_story_open": float(-lb.mean() / ln2),
                   "delta": float((la - lb).mean() / ln2),
                   "opening_tokens": int(opening.sum()), "opening_fr_story": float(-la[opening].mean() / ln2),
                   "opening_fr_story_open": float(-lb[opening].mean() / ln2)}
    print("bits", res["bits"], flush=True)
    json.dump(res, open(os.path.join(ROOT, "docs/tables/explore/story-open.json"), "w"), indent=1)
    print("written docs/tables/explore/story-open.json")


if __name__ == "__main__":
    main()
