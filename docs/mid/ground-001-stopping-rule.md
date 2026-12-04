# MID-GROUND-001: when G4 is opened (fixed 2026-12-04, before any result on authored set E)

Set E (`data/mid/authored/e`, 200 stories, its own author and brief, not read by the learner's author) is the development evaluation. Learners are
chosen by cross-validation on the training stories (dev-authored, A, B); E is scored for each **round**, where a round is a declared batch of learner changes.
Set E is development data after the first round: its scores then guide decisions, so later rounds need a fresh set by another author.

- **Open G4 when** one frozen learner, named beforehand, gets on a fresh authored set: two-operation exact answers **at least 0.44** and two-operation reference expressions **at least 0.25**
  (twice the best earlier figures, 0.22 and 0.12), in the mean of five seeds. Those earlier figures were on another set and with numbers of 20 or less, so the marks are fixed targets, not a comparison.
- **Or after four rounds** without it, counting round 1 as the first evaluation on E: G4 is then opened once, with the best learner by cross-validation, and reported as a baseline with the failed target.
- In either case one learner is frozen (code hash, seed list, training sets, hyperparameters) before G4 is opened, one evaluation is run, single and double reported
  separately, and nothing is changed afterwards. Alternatives worse on E are not run on G4.
- Nothing about G4 in the audit report (operation pairs, plot types) may be used to choose training stories, briefs or features. The briefs for A, B and E
  ([ground-authored-a](briefs/ground-authored-a.md), [b](briefs/ground-authored-b.md), [e](briefs/ground-authored-e.md)) were written after that report and ask for all natural pairs.

**Round 1 selection (added before E was scored, after mixed-author cross-validation was seen):** learners are chosen by leave-one-author-out (train on two of
dev-authored, A, B; test on the third), mean of two-operation reference-expression accuracy, then one-operation; mixed-author folds are reported but share each author's habits.
