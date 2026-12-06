# MID-SEM-002: conditions, effects that call acquired programs, a later learner, several readings (protocol, 2026-12-06)

Written after MID-SEM-001's single scoring of set S and its failure reading, and before pack D or set S2 was delivered. Script `mid/sem002.py` (it does not change
`mid/sem001.py`; it replaces the term space, the effect search and the effect application by wrapping them). Status: EXPLORATORY.

## Why

On set S, 13 of the 17 stories with a wrong trace took the reading `own` ("this person has n") for a sentence about a person whose count was already known
(a loss or a gift), usually after a pronoun was bound wrongly: `own` reads nothing, so it always executes. Definedness cannot reject a reading that is always defined.

## What is added

1. **Applicability conditions, acquired.** For each role of an operation: if the role's count was known before in every training transition, or unknown/absent in
   every one, that is recorded in the document and checked together with definedness. Whether an operation has a condition is not supplied; it is whatever
   its examples show. (The teacher's transitions give `own` and `some` a person with no count, and `more`, `fewer`, `total` a told person with no count: the
   condition is a regularity of the world the examples come from.)
2. **Effects that call acquired programs.** One application of a capability of the computational library (mul, rem, max2, absdiff, each a program acquired from
   input/output by its own learner, `address001.build` seed 100) may appear in an effect term. ADD/SUB-only terms of the same or smaller size are tried first.
   Executed through `mid/exec_modes.py` with order (supplied, acquired): **no native arithmetic is substituted**; a call outside the program's own contract is
   refused and the reading is undefined. Per-mode call counts are reported.
3. **A later learner.** D (times, leftover, q_max, q_gap; pack by a fifth author, model fable, brief `briefs/sem-pack-d.md`) is acquired separately and merged with A, B, C.
4. **Several readings.** A beam of 4 executable readings scored by summed log-odds (a skipped sentence costs 2 when something was executable); the answer is that of the
   best reading that has one. Secondary: session 003 found that widening a beam ranked by the same probabilities did not help.

## Evaluation

- **Post hoc on set S** (development now): conditions and beam, with A, B, C refitted in the widened term space. Not a held-out result.
- **Set S2** (160 stories by a sixth author, model opus; brief `briefs/sem-eval-s2.md`: longer stories, same-gender pronouns decided by recency in at least 25, 110 stories
  needing D's operations with the others, 50 needing none of D's). Scored ONCE. **Primary system:** A+B+C+D merged, emb+words, penalty 0.1, 50 examples per operation, conditions on,
  greedy (first defined reading). The beam is secondary unless the post-hoc run on S shows it ahead of greedy by at least 0.02 in whole traces, in which case it is primary;
  that choice is recorded in the freeze below before S2 is opened.
- Measures as SEM-001 (answers, state transitions, whole traces, separately), plus: **pack removal** (each of A, B, C, D left out); **retention** (the 50 stories that need none of D's
  operations, with and without D's document; and set S's figures with D added); reverse order; joint refitting; no definedness, no exchange, no reference, no conditions;
  sentences with more than one executable reading; execution modes.
- **D counts as cumulatively acquired** if the stories needing it are answered with it and not without it, and the stories not needing it are answered as well with it as without.

Supplied, beyond SEM-001: the capability library's names as the term space's extra operations and its executables; the beam width and skip cost. Limits as SEM-001: one kind of thing
per story, one number per sentence, singular pronouns under one stated convention, authors are Claude models briefed by the learner's author.

## Development between the protocol and the freeze (set S and pack D's held-out sentences only)

- Post hoc on set S (`tables/sem001/posthoc-s-sem002.json`): conditions take merged answers from 0.912 to 0.931 and whole traces from 0.894 to 0.906; the beam adds 0.000 and 0.006. Below the
  0.02 set above, so **greedy is primary**.
- **A flaw in effect acquisition, found on pack D and fixed before S2 was delivered.** With the assignment of people to roles latent, "the larger of two" was fitted by the term `x` (x chosen per example)
  and "the gap" by `SUB(x, y)` (larger first per example): exact on every example, and unbindable from any sentence. Now, among fitting hypotheses up to the size of the smallest (or one capability
  call), one that fits under either assignment in every example is preferred. Result: q_max = max2(x, y), q_gap = absdiff(x, y), and q_diff becomes absdiff(x, y) too (equal on every valid story).
- Acquired by D, all four through acquired programs: times: y' = mul(n, x); leftover: x' = rem(x, n); q_max = max2(x, y); q_gap = absdiff(x, y). Held-out sentences (10 per operation): recognised 0.8 to 1.0,
  transition right 0.9 to 1.0 (`tables/sem001/dev-sem002-held.json`). Set S with D's document added: 0.931 answers, 0.906 traces, the same as without it.

## Freeze (before set S2 was opened by anyone but its author)

Primary: A+B+C+D merged, emb+words, penalty 0.1, 50 examples per operation, conditions on, greedy. Documents: A `0637c73c48c8…`, B `ec4422b54472…`, C `23d4ad08b866…`, D `361ab7d53827…`;
code sha256 (first 16): sem001.py `55d4a0eb1ce5564d`, sem002.py `521be5680388e1ca`, exec_modes.py `5284afd76b2dbd4c`. Exposure: pack D's author's report (its weaknesses: indirect phrasings,
`leftover` sentences with giving verbs, q_gap wordings near q_diff and q_max); nothing of S2.
