# QLM-NAME-RECALL-001: does the read recall *which* name, or only that a name comes next?

**Status:** frozen 2026-11-30T23:31Z, before any run of this design.

**Background:** in the attention video's Lily example on BC-100k ("the girl named lily had a red
ball , and every day the girl named"), the read raises lily (+2.594) and tim (+2.601) almost
equally. That suggests the read carries "a name comes next", not "lily". One example can't
separate the two. This control holds the sentence fixed and substitutes the earlier name.

**Scope:** BC-100k only (`ckpt/fblock-F1-100k-att-learnBC`, 43e608f2…). Diagnostic, development
only; no data split is read. Execution is the `qlm` CLI (qlm main aa0c986), `qlm block explain`,
on one thread. Its logit parts are the engine's own (`Model::explain`), contract-tested.

## Design (fixed)

**Names:** STORY-CONTEXT-001's registered name lexicon (`data-ts/story001/lexicons.json`, 57
entries) minus three non-names, excluded now, before any result: "the" (an article, already
flagged by that lexicon's spot check), "mr" (a title) and "blue" (a colour). That leaves 54
names. All are single in-vocabulary tokens.

**Frames:** five single-sentence frames, each with an earlier name slot X and ending in the query
word "named". The model is sentence-level, so no frame crosses a sentence boundary:

| frame | text | X's distance from the query |
|---|---|---|
| F1 | the girl named X had a red ball , and every day the girl named | 11 |
| F2 | a boy named X went to the park , and there the boy named | 10 |
| F3 | once there was a dog named X , and everyone loved the dog named | 7 |
| F4 | the cat named X liked to sleep , so the cat named | 8 |
| F5 | my friend named X came to play , and my friend named | 8 |

**For each frame f and name N** (270 runs), from `explain --top 9000` (every class):
- `read[f,N](M)`: the read's logit part for every name M;
- the logit with the read and without it (recomputed with r = 0), for every name M;
- the attention weight on X's position, and X's score parts.

**Quantities:**
- **Specific boost:** S(f,N) = read[f,N](N) − mean over the other names M of read[f,N](M).
  Positive means the read pushes the earlier name more than other names. Zero means it pushes
  names generically.
- **Generic boost:** G(f,N) = mean over names of read[f,N](M) − mean over all words of
  read[f,N](·).
- **Rank among names:** N's rank among the 54 names by full logit, with the read and without it.

## Readings (registered)

1. **Specific recall:** mean S over all (f, N), with a 95% bootstrap interval over the 54 names
   (frames averaged within a name; 10,000 resamples, seed 0). It counts as identity-specific
   recall if the interval excludes 0 and mean S is at least 0.25 (logit units).
2. **Specific against generic:** mean S / mean G. How much of the read's push on names is
   specific to the earlier name.
3. **Rank:** the share of (f, N) where the read improves N's rank among names, and the share where
   N is the top name with the read, against without it.
4. **By frame:** readings 1 and 3 per frame. Descriptive.
5. **Attention:** the mean weight on X, and X's content score's rank among the candidates.
   Descriptive, linking to the Lily inspection.

## Outputs

`v6/namerecall001.py`; `docs/tables/namerecall001.{json,log}`; `docs/results/name-recall-001.md`.
