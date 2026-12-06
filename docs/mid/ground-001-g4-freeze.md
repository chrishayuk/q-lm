# MID-GROUND-001: freeze before G4 is opened (2026-12-06; committed before any process opens a G4 file)

Authority: the user's decision of 2026-12-06: audit F; if the marks stand, freeze the selected round-2 system and open G4 once under the existing protocol, thresholds unchanged, lexical controls and acquired
execution coverage reported separately. Rule: [ground-001-stopping-rule.md](ground-001-stopping-rule.md). Audit: [ground-001-f-audit.md](ground-001-f-audit.md) (200 of 200 answers agree, no label wrong; marks stand).
Round 2: [ground-001-round2.md](ground-001-round2.md). Seal: [ground-001-g4-seal.md](ground-001-g4-seal.md).

## The frozen learner (the one named by round 2's rule and frozen for F at 01:02Z; nothing changed since)

- `mid/ground004.py` sha256 56fb4bb9fd93fca11acb0847f2cba86350c52eb9593f5e3eb46bcd9a961969e7, `ground003.py` 1a3cbb6f52d2c4acf20d0ad09934f5d53b08d68eb34399460d6a1ee6ed49cc38,
  `ground002.py` a8a4162ff26ba7fba720c971ed885c8452bb7041ac7098328c7ec309175a2bcb, `ground001.py` b52e8970a583ce45aaba548ab942671ad61f08f3f545778cb87910d50b327ca4 (checked today: equal to the recorded ones).
- `G004_REPS=h2xl+words G004_KINDS=direct G004_LAMB=0.1`; lam 0.1; 120 L-BFGS iterations; candidates, features and supervision (answers only) as ground003.
- Representation: `ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xL`, id 1d79f06acbeb0889ccd6d23f39c6aaa60422cda53304d82f385bb15ca2fe098f (frozen, read only); engine `qlm.so` sha256
  565614e2d43c8200eb576d8daa2c760d075734c2821c3e51085d25b7b44b91fa (heads/1 build, an unmerged engine; checked today).
- Training: dev-authored 10a1fd0e…df76b0, A bcccbc9b…2abf7, B 996f3609…ff83, E b723ccb5…fddb: 1,000 stories. **Set F is not added.** Seeds 1 to 5 (order of the training stories).

## The evaluation

- File: `data/mid/g4-audit/items-v2.jsonl`, sha256 26fa2b30bd9a999cb8e643974e41e4c9625a80e695c75ec2200aaafe7ff5f5ee (the audited version; verified by hash only before the run). 200 items: 120 single, 80 double.
- **Primary (the number for the record):** the frozen learner, execution as declared for F (native: `ground003.calc`), single and double separately, exact answers and reference expressions, mean of seeds 1 to 5.
- **Reported separately, each run once, none of them a candidate:**
  - (a) *acquired execution coverage:* the same learner, seed 1, through `mid/exec_modes.py` with order (supplied, acquired), nothing substituted (`ground004_acquired.py`): its scores, and calls by mode with the refused calls.
  - (b) *lexical control:* words alone, direct, same training, seed 1, native. The stopping rule says alternatives are not run on G4; this one control is run on the user's explicit instruction of 2026-12-06.
    **Authorised deviation from the rule,** recorded here before the run. It cannot replace the primary.
  - (c) *random candidate:* the chance of a uniformly drawn candidate having the answer (`ground004.chance`), as the G4 audit asked.
- Expression accuracy is against the reference expression, as in round 2. The G4 audit found eight items with a second natural operation: **no rescoring afterwards** for those or anything else.
- **Every item of the file is in the denominator** (120 and 80). An item the loader drops (more than five quantities; the brief allows two to five) counts as a failure in both measures.
- Standard errors are binomial on 120 and 80 items; the five seeds are expected to be identical (as on F) and add nothing to them.
- **Nothing is changed or rerun afterwards, whatever the result. G4 is spent after this run** and is development data from then on. No item text and no per-item result is read by the session; per-item
  booleans go to `tables/ground001/g4-*.items.json`, and only aggregates by kind, operation and operation pair are read.
- **The marks are not for G4.** 0.44 and 0.25 were the condition for opening; G4's result is a measurement with no pass mark. The G4 brief differs from the training briefs since round 1 (number words up to twenty;
  E and F use digits up to 60, dev-authored uses G4's format), so a lower figure than F's is to be expected and is not to be explained away afterwards.

## How it is run (adapter, tested on F first)

- `mid/ground005_eval.py`: a wrapper that runs `ground004.main` (or `ground004_acquired`) with the same command line and environment and records ids and booleans. It changes nothing in the learner.
- `ground003.py` and `ground004.py` refuse any path containing "g4" (the seal's guard). The learner's files are not edited: the evaluation directory is a link under a neutral name,
  `data/mid/sealed-eval-v2/items.jsonl` -> `../g4-audit/items-v2.jsonl`, made after this commit. The loader already reads the number-word format (dev-authored has it).
- Dry run of the three commands on set F (development data), before this commit: see the line added below.
- If a G4 run fails on file format, only the wrapper or the link may be fixed, recorded as a deviation, without reading item text or per-item output.

**Dry run on F (09:5xZ, before this commit; logs in the session scratchpad):** the three commands through the wrapper reproduce round 2 exactly: primary, seeds 1 to 5 identical, single 0.600 / 0.5375, double 0.5833 / 0.5083;
acquired-only, seed 1: 0.600 / 0.525 and 0.5667 / 0.5083, calls 112,275 supplied, 439,780 acquired, 56 refused; words: 0.625 / 0.5125 and 0.5333 / 0.4833. All 200 items loaded.
The G4 commands are these three with the evaluation directory replaced, and nothing else.
