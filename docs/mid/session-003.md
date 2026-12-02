# Mid-training session 003: reasoning over possible worlds (2026-12-01, MID-SEMANTICS)

Autonomous session, about 23:28Z to 01:00Z. **Status: EXPLORATORY.**
- Frozen base v1, input embeddings only. Pre-training untouched.
- Combines MID-STATE-002 (symbolic unknowns), MID-BEAM-001 (alternative interpretations) and
  MID-CONSTRAINT-001 (later facts resolve earlier unknowns).
- Compute: single-threaded, nice 10, every job time-bounded.
- The MID-COMPUTE pilot started in this session is reported separately: [compute-001.md](compute-001.md).

## 0. Summary

1. **First independently authored evaluation.** 120 stories written by a fresh agent with no
   access to the generator, sealed (sha256 `634184…6ebb72`, commit 3e53647) before scoring.
   - Sealed result: symbolic unknowns + beam 0.433 against the hard check's 0.283 (19 stories
     gained, 1 lost). The gain is in stories where a count is stated late (0.10 → 0.65) and
     unanswerable ones (0 → 0.47).
   - That run had a generator bug, found by inspecting failures on the sealed stories: the
     new-scenario training mix lacked comparisons, halving and sharing. After the fix the beam
     scores 0.550 against 0.358 (hard) and 0.367 (session-002 system). That second number is
     **post-inspection** and not a clean held-out result.
   - Contradictions: 0 in every arm. Pronoun stories: 0.13 in every arm.
2. **Unknowns help where stories need them, and cost elsewhere** (§2, eqcf trace).
   - On new scenarios in held-out families: +0.07 over this session's hard check [+0.03, +0.12],
     but only +0.03 over the session-002 system [−0.03, +0.09].
   - On trained families: 0.90 against 0.52.
   - **On the old stories in held-out families, they lose.** 0.47 against 0.71 for the session-002
     system: −0.13 from the new training mix, then −0.11 from allowing unknowns.
3. **Search finds the right reading; selection doesn't pick it.** Widening the beam from 1 to 16
   keeps the correct reading alive far more often, but full-trace accuracy does not move.
   - Where the gold reading survives but isn't chosen, the chosen reading has a higher classifier
     probability (median 1.9 nats), and unknowns make it consistent. Examples: "tim owned 3
     flowers" read as a loss from an unknown count; "tom 's dad brought him 6 more" read as a
     transfer from "dad".
   - An assumption penalty cuts both ways, because real late introductions need an unknown.
4. **A learned trajectory evaluator does not fix selection yet** (§4). Scored only on partitions
   2–9, which were not inspected: +0.02 trace [−0.03, +0.06]. Two earlier versions, tried on
   partitions 0–1, were worse than raw probability or unstable.
5. **Trace equivalence was tightened after review.**
   - Readings now count as equivalent only if every intermediate state matches on the story's
     numbers and on three counterfactual number sets.
   - Contradiction stories get no equivalence credit.
   - Strict, single-example and counterfactual traces are reported side by side. Counterfactual
     agreement is an empirical test, not a proof of equivalence.

## 1. Design

**Possible-worlds executor** (`mid/worlds.py`):
- Exact linear expressions over unknowns, with Fractions.
- Reading a count never stated creates an unknown in symbolic mode, and is invalid in hard mode
  (the session-002 check).
- "Now E has N" asserts equality: solved when linear in one unknown, a contradiction when false.
- Counts that become known constants must be ≥ 0.
- Answers: a number when ANS has no free unknown, "unknown" when it does, and "contradiction" when
  every branch is eliminated.

**New scenarios:**

| scenario | share | what happens |
|---|---|---|
| regular | 45% | the original generator, restricted to the partition's families |
| now_ok | 15% | a consistent "now E has N" |
| late_resolved | 20% | the first count is never stated; a later "now" fixes it; questions include "at first" |
| late_unknown | 10% | never fixed; answer "unknown", or a determined answer about the other child |
| contra | 10% | a "now" that contradicts the story |

- New phrasing families: 6 for "now", 4 for "at first". They are split per partition like the old
  ones, and the old partition split is unchanged.

**Arms** (one classifier, emb, trained per partition on 1,000 mixed stories in training families):

| arm | what it does |
|---|---|
| hard-old | the session-002 system: classifier trained on old stories only, hard check |
| hard | hard check, new classifier |
| greedy-sym | first candidate that executes without contradiction, unknowns allowed |
| beam-sym | beam of 8, unknowns allowed, highest probability wins |
| beam-det | as beam-sym, but prefer branches whose answer is determined |
| beam-pen | as beam-sym with a penalty λ per unknown (λ chosen on training-family dev stories) |
| slots | state-only control: no semantic features |

## 2. Main run (8 partitions, 400 test stories per split)

- 8 partitions, 400 test stories per split per partition.
- **Primary metric: "eqcf" trace.** Every intermediate state is identical to gold on the story's
  numbers and on three counterfactual number sets.
- Also reported:
  - "trace": the strict frame sequence;
  - "eq1": states equal on the story's own numbers only;
  - answer accuracy;
  - "alive": the gold reading survives in the beam but is not chosen.
- Full output: `tables/session003/main-summary.txt`.

**New scenarios, held-out phrasing families:**

| arm | answer | strict | eq1 | **eqcf** | "unknown" precision / recall | contradiction recall |
|---|---|---|---|---|---|---|
| hard-old (session 002) | 0.476 | 0.278 | 0.328 | **0.278** | n/a / 0 | 0 |
| hard | 0.432 | 0.163 | 0.289 | **0.236** | n/a / 0 | 0 |
| greedy-sym | 0.471 | 0.186 | 0.353 | **0.310** | 0.43 / 0.90 | 0 |
| beam-sym | 0.468 | 0.184 | 0.349 | **0.306** | 0.42 / 0.91 | 0 |
| beam-det | 0.461 | 0.172 | 0.360 | **0.313** | 0.63 / 0.27 | 0 |
| beam-pen (λ = 0 chosen on dev in 8/8) | 0.468 | 0.184 | 0.349 | **0.306** | 0.42 / 0.91 | 0 |
| slots + beam-pen (no semantics) | 0.119 | 0.031 | 0.031 | 0.031 | | |

- **Paired comparisons (eqcf, partition bootstrap):**
  - beam-pen − hard: +0.070 [+0.026, +0.116], up 7/8;
  - greedy-sym − hard: +0.074 [+0.028, +0.121];
  - beam-sym − greedy-sym: −0.004;
  - beam-pen − hard-old: **+0.028 [−0.028, +0.088], not significant**.
- **By scenario (eqcf):** unknowns help where the story needs them.
  - late-unknown: 0 → 0.48 eqcf, answer 0.14 → 0.89;
  - late-resolved: 0 → 0.22;
  - regular stories cost: 0.60 → 0.48 (hard-old: 0.73).
- **eq1 and eqcf differ by about 5 points.** On a single example, about 5 points of state
  equivalence are coincidental.

**Trained phrasing families** (new scenarios; checks that the mechanism works when interpretation
is right):

| arm | eqcf | answer |
|---|---|---|
| hard-old | 0.369 | 0.588 |
| hard | 0.516 | 0.656 |
| greedy-sym, beam-sym, beam-pen | **0.899** | 0.899 |
| beam-det | 0.804 | 0.804 |

- The 0.101 left is the contradiction stories (10%). Their gold trace contradicts itself, so
  they get no trace credit by design, and no arm answers "contradiction" for them: every reading
  that contradicts is eliminated, and some other surviving reading answers instead.
- beam-det loses 0.095 because it forces a number on stories that are genuinely unanswerable.

**Regression: old stories, held-out phrasing families:**

| arm | eqcf | answer |
|---|---|---|
| **hard-old (session 002)** | **0.706** | 0.752 |
| hard (new training mix) | 0.577 | 0.626 |
| greedy-sym / beam-sym / beam-pen | 0.467–0.470 | 0.518–0.522 |
| beam-det | 0.517 | 0.571 |

- Two separate regressions:
  - **the new training mix costs −0.129** [−0.187, −0.067], 8/8 (hard − hard-old). "Now has"
    frames compete with first-mention readings on unseen phrasings;
  - **unknowns cost another −0.11** [−0.163, −0.057], 7/8 (beam-pen − hard). They legitimise
    misreading a first mention as a change.
- Together, the new system is 0.238 below the session-002 system on old stories.

**Search versus selection, new held-out families (beam-pen):**

| width K | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| gold reading alive at the end | 0.185 | 0.268 | 0.349 | 0.447 | 0.551 |
| eqcf trace | 0.308 | 0.308 | 0.306 | 0.306 | 0.306 |
| expansions per story | 9 | 31 | 115 | 442 | 965 |

- Per-sentence gold-frame recall in the classifier's candidates: top-1 0.65, top-2 0.82, top-4 0.91,
  top-8 0.996.
- The right interpretation is usually available. Selection by summed log-probability never picks
  it more often as the search widens.

**λ (diagnostic only, never used for selection):**
- On new held-out families the trace peaks at λ = 1.0 (0.319, against 0.306 at λ = 0).
- On old families it rises monotonically to 0.575 at λ = 8.
- The dev split (training families) cannot see this, so it always picks λ = 0.
- No fixed penalty serves both. The prior on positing an unknown has to depend on the sentence.

## 3. Why the beam doesn't help: selection, not search

Partitions 0–1, width 16, new-family test stories: 248 stories where the correct reading
survived to the end of the search but was not chosen.
- About a third are not errors: a first mention read as "now has" gives identical states.
- In the rest, the chosen reading has a higher classifier probability (median 1.9 nats above the
  gold reading), and nothing in the state rules it out once unknowns are allowed.
- Per-sentence candidate recall is high (partition 0: top-1 0.79, top-2 0.96, top-8 1.00), so
  the semantic candidates usually contain the answer. What's missing is evidence that tells
  them apart: whether a sentence posits a new quantity or changes a known one. That is a
  language-to-state relation, not an aggregate property of the trajectory.

## 4. Learned trajectory evaluator (MID-EVALUATE pilot, `mid/rerank003.py`)

**Training, without any test family:**
- Each partition's training families are split in half.
- A frame classifier fitted on one half decodes stories in the other half.
- Beam members are labelled correct when counterfactually state-equivalent to gold.
- The evaluator is fitted on those labels and used to rerank the main classifier's beam.

**Features** (generic): log-probabilities, candidate ranks, unknowns posited, answer determinacy,
pending constraints, and counts of (operation, posited an unknown).

| version | where scored | result |
|---|---|---|
| v1 pointwise logistic | partition 0 (inspected) | trace 0.50 → 0.31 (only 4% of training members were correct) |
| v2 pairwise within beam | partitions 0–1 (inspected) | −0.24 and +0.07: unstable, with large operation-specific weights |
| **v3** pairwise, 4 pooled inner splits, C = 0.1 | **partitions 2–9 only** | new families: trace 0.284 → 0.307, +0.022 [−0.025, +0.064], up 6/8; old families +0.003 [−0.116, +0.093] |

- v3 predicts "unknown" less often (0.33 → 0.16 of stories) but also gets fewer of the true ones
  (0.10 → 0.07).
- These partitions share families with partitions 0–1, so a fresh confirmation set is still
  required.
- **Conclusion:** aggregate statistics of a trajectory do not identify the right interpretation.
  The evaluator would need the relation between each sentence and the step chosen for it.

## 5. Independent stories (sealed, `mid/indep003.py`)

| arm | ALL | ordinary | late intro | unanswerable | contradiction | pronoun | distractor | same answer |
|---|---|---|---|---|---|---|---|---|
| **sealed run** | | | | | | | | |
| hard-old (session 002) | 0.367 | 0.725 | 0.15 | 0.00 | 0.00 | 0.13 | 0.50 | 0.50 |
| hard | 0.283 | 0.550 | 0.10 | 0.00 | 0.00 | 0.07 | 0.40 | 0.50 |
| greedy-sym | 0.425 | 0.550 | 0.60 | 0.47 | 0.00 | 0.07 | 0.40 | 0.50 |
| beam-sym / beam-pen | 0.433 | 0.550 | 0.65 | 0.47 | 0.00 | 0.07 | 0.40 | 0.50 |
| beam-det | 0.417 | 0.575 | 0.65 | 0.27 | 0.00 | 0.07 | 0.40 | 0.50 |
| slots + beam-pen | 0.125 | 0.075 | 0.05 | 0.40 | 0.00 | 0.00 | 0.20 | 0.30 |
| **after the generator fix (post-inspection)** | | | | | | | | |
| hard-old | 0.367 | 0.725 | 0.15 | 0.00 | 0.00 | 0.13 | 0.50 | 0.50 |
| hard | 0.358 | 0.725 | 0.10 | 0.00 | 0.00 | 0.13 | 0.40 | 0.60 |
| greedy-sym | 0.542 | 0.750 | 0.75 | 0.40 | 0.00 | 0.13 | 0.50 | 0.70 |
| beam-sym / beam-pen | 0.550 | 0.750 | 0.80 | 0.40 | 0.00 | 0.13 | 0.50 | 0.70 |
| beam-det | 0.558 | 0.800 | 0.85 | 0.13 | 0.00 | 0.13 | 0.60 | 0.80 |
| slots + beam-pen | 0.125 | 0.000 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 |

- **Paired comparisons:**
  - sealed: beam-pen − hard, 19 gained, 1 lost (sign p = 4e-5); beam-pen − hard-old, 21 gained,
    13 lost (p = 0.23);
  - post-inspection: beam-pen − hard-old, 24 gained, 2 lost.
- **"Unknown" precision matters.** The state-only control answers "unknown" to everything after
  the fix (recall 1.0, precision 0.14). The beam's "unknown" answers are right 0.55 of the time.
- **No gold traces:** the independent stories give answers only, so they cannot check
  reasoning steps.

## 6. What this means

- **Symbolic unknowns are the useful part.** Search over interpretations adds almost nothing over
  greedy symbolic execution, because the beam is ranked by the same probabilities.
- **Unknowns remove the local veto that gave session 002 its +0.20.** Without a learned sense of
  when a sentence introduces a quantity, they also legitimise misreadings (see §2 on the old
  families).
- **Contradiction detection is unsolved.** Some consistent misreading almost always survives.
- **Coreference is unsolved:** pronoun stories score 0.13 everywhere.

**Next for MID-SEMANTICS:**
1. Entity binding and coreference.
2. An evaluator that relates each sentence to its step, for example whether a sentence introduces
   or changes a quantity, rather than whole-trajectory statistics.
3. Fresh sealed confirmation stories, with gold traces.
4. In line with review: prefer acquired rules and prototype matching to more parametric
   components. See compute-001.md and the agreed direction for MID-COMPUTE.

## 7. Reproduce

```sh
python3 mid/run003.py OUT.json --partitions 8 --test-n 400 --clfs emb,slots   # §2
python3 mid/sum003.py OUT.json
python3 mid/rerank003.py OUT.json --start 2 --partitions 8                    # §4 (v3)
python3 mid/indep003.py OUT.json                                              # §5 (checks the seal)
```

The tables are in `docs/mid/tables/session003/`.
