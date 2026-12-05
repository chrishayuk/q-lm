"""EXPLORATORY (2026-12-05, QLM-GEN-003): story-level bits of a v6/gen003.py arm under FR-story-open's story memory and
opening operator (the engine's StorySession.log_probs_from applied to the arm's numpy sentence logits), on dev lines
1000-2999 (the measure of v6/derive_story_open.py: FR-story-open 4.0661 bits/token). Also bits at copy events (target a
content word that occurred earlier in the same story) and at story positions after the first sentence.
Usage: QLM_REPR=<engine with log_probs_from> python3 v6/gen003_story_bits.py ARM [ARM ...]  (ARM A = FR's own sentence
model through the numpy path; it must reproduce the engine)."""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
ARMS_ = sys.argv[1:]
import storygen as sg  # noqa: E402
import gen002_ctx as g2  # noqa: E402

os.chdir(ROOT)
base = sg.Model(sg.FRS + "-open")
import gen003  # noqa: E402

OUT = "docs/tables/explore/gen003-story-bits.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
stories = g2.dev_stories(base, 1000, 3000)
alpha = np.array([w.isalpha() for w in base.vocab] + [False])
for arm in ARMS_:
    t0 = time.time()
    lm = gen003.sentence_lm(arm)
    lps, copy, later, eng = [], [], [], 0.0
    for st in stories:
        s = base.m.story_session(4000)
        seen = set()
        for k, sent in enumerate(st):
            Z = lm.sentence(sent)
            for i, t in enumerate(sent):
                lp = np.asarray(s.log_probs_from(np.ascontiguousarray(Z[i], dtype=float)))
                if arm == "A":
                    eng = max(eng, float(np.abs(lp - np.asarray(s.next_log_probs())).max()))
                lps.append(lp[t])
                copy.append(bool(t in seen and t < len(alpha) and alpha[t]))
                later.append(k > 0)
                s.push_unscored(t)
                seen.add(t)
    a, c, l_ = np.asarray(lps) / -np.log(2), np.asarray(copy), np.asarray(later)
    res[arm] = {"tokens": int(len(a)), "story_bits": float(a.mean()), "copy_events": int(c.sum()), "copy_bits": float(a[c].mean()),
                "later_sentences_bits": float(a[l_].mean()), "seconds": time.time() - t0}
    if arm == "A":
        res[arm]["engine_max_abs_diff"] = eng
        assert eng < 1e-9, eng
    json.dump(res, open(OUT, "w"), indent=1)
    print(arm, json.dumps(res[arm]), flush=True)
