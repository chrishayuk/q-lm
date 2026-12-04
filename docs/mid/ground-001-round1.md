# MID-GROUND-001 round 1: authored training, sentence-local operations (development, 2026-12-04)

**G4 is still sealed.** The learner chosen beforehand gets 0.588 of one-operation and 0.300 of two-operation answers on set E. The two-operation
reference-expression mark (0.25) is met at 0.275; the answer mark (0.44) is not, so round 1 does not open G4 ([rule](ground-001-stopping-rule.md)).

## Review of the earlier MID-SEMANTICS sessions: what was carried over

- Sessions 001 and 002 learned one frame PER SENTENCE and gained 0.20 from letting executable state veto readings that cannot run (definedness, not language rules).
- Session 003: unknowns help only where stories need them; searching more readings does not help, choosing among them is the limit; pronouns unsolved.
- Those learners were told the frame of each sentence. GROUND-001 is told answers only. So what is tested here is the SHAPE: an operation expressed by one
  latent sentence, which cannot precede its quantities, with one relation matrix shared or not between first and second steps.

## Data

Training: dev-authored (300), A (250, model opus, people), B (250, model sonnet, the world). Evaluation: E (200, model fable; 80 one-, 120 two-operation). Different briefs; numbers in
A, B and E are digits from 2 to 400. All authors are Claude models and their briefs were written by the learner's author. E's author reports a light re-read; nobody else checked E's labels. B's
distractor sentences were partly spliced in by script; B's step annotations are approximate. SHA256 of items.jsonl: dev-authored 10a1fd0e…, A bcccbc9b…, B 996f3609…, E b723ccb5….

Every quantity is a typed value at a position; the base sees one fixed number word for all of them (supplied). Values over 60 are computed natively; the acquired
programs agree with that on a grid up to 60 (checked at start), because their step contracts do not reach 400. **So on these sets execution is NOT by the acquired programs at larger values.**

## Choosing the learner: leave one author out (train on two sources, test on the third, mean of three)

Answers only, two-operation answers / expressions; one-operation answers:

| representation | direct | shared story | local | local, shared |
|---|---|---|---|---|
| words | .240/.185; .372 | .211/.139; .429 | .241/.190; .362 | .246/.181; .395 |
| embeddings | .170/.112; .315 | .159/.105; .357 | .137/.100; .321 | .145/.101; .298 |
| base | .212/.126; .410 | .207/.128; .379 | .184/.122; .365 | .204/.135; .370 |
| shuffled | .113/.065; .229 | .111/.058; .247 | .132/.084; .244 | .111/.062; .246 |
| emb+words | .242/.178; .392 | .244/.177; .444 | **.260/.205; .381** | .260/.188; .388 |

- Chosen by the declared rule: **emb+words, local, answers only.**
- **The decomposition is not established.** Local against direct: +0.018 for emb+words, +0.001 words, −0.033 embeddings, −0.028 base in two-operation answers. Sharing the relation
  matrix changes the sign by representation. No difference here is larger than the spread between held-out authors.
- **Mixed-author folds flatter.** With every author in training (dev-v2-cv-mixed-partial.json, run stopped after part of one seed): words 0.33 to 0.34 two-operation, against
  0.24 here. So about a third of that gain is the author's own habits.
- **Embeddings alone are the worst pre-trained arm across authors; contextual states beat them in every comparison here (+0.04 to +0.06 two-operation).** The earlier template
  result (embeddings ahead) reverses on authored language. Words remain the best single representation; adding embeddings to words is at most a small gain.
- Told the expression: better on one operation (words 0.50 against 0.37), not on two.

## Set E, round 1 (training on all 800; one fit per learner, deterministic)

| learner | one: answer / expression | two: answer / expression | number of operations | second operation |
|---|---|---|---|---|
| **emb+words, local (chosen)** | **.588 / .550** | **.300 / .275** | .835 | .433 |
| emb+words, direct | .550 / .487 | .392 / .325 | .820 | .608 |
| words, direct | .550 / .475 | .350 / .317 | .840 | .592 |
| words, local | .537 / .512 | .325 / .283 | .850 | .492 |
| base, direct | .438 / .400 | .367 / .325 | .830 | .550 |
| base, local | .375 / .350 | .333 / .275 | .845 | .517 |
| embeddings, direct / local | .450 / .438 | .192 / .225 | .860 / .865 | .417 / .450 |
| shuffled, direct / local | .425 / .338 | .200 / .217 | .840 / .825 | .475 / .475 |
| random candidate | .134 | .030 | | |

- Other learners beat the chosen one on E at two operations (0.392). They were not chosen and are not used for the rule. E and the authors are few; with 120 two-operation
  stories the standard error at 0.30 to 0.39 is about 0.04, so most of these differences are noise.
- Against the earlier authored two-operation figures (0.10 to 0.22, other set, small numbers) this is larger, mostly from more and more varied authored training: the number of operations and
  the set E differ, so no size is claimed for the improvement.
- Expressions and answers are close here (larger numbers leave fewer coincidences). Binding with the operations supplied is 0.76 to 0.82.
- The number of operations is right in 0.82 to 0.87 in every arm, shuffled included: still mostly the count of quantities.
- The latent sentence agrees with the author's annotation for 0.83 to 0.84 of one-right-operation items with words, 0.42 to 0.52 with the pre-trained states alone. The annotation is approximate.

## Next round

1. More authors rather than more items each; contextual states joined to words (untried) with separate penalties per block; the second operation is the weakest step (0.43 to 0.61).
2. A relation learned with gold per-sentence steps, as sessions 001 and 002 did, as a supervised diagnostic ceiling. Retaining relations as reusable capabilities was not started.
3. Entity grounding (whose quantity) was measured only through the set of quantities used (0.71 to 0.79).
