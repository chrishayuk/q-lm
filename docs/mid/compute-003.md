# MID-COMPUTE-003: generalising rules to unobserved cases, by competing hypotheses and discriminating queries (2026-12-02, pilot)

**Status: PILOT.** 5 seeds, protocol written alongside the run. The learner is
`mid/compute_rules.py`'s, unchanged apart from two things: validation is held back by **whole
traces** (every 10th) rather than transitions, and the fitting traces use MID-COMPUTE-002's
random unused registers. No neural network, no gradient. Code: `mid/compute003.py`.

## Question

When a learned rule never saw a case (list maximum: "loaded value = current maximum"), can the
learner fill it correctly without a special case? Can it do so where merging the case with a
neighbour would be wrong, and refuse where no observed behaviour fits?

## Mechanism (generic)

- **Hypotheses.** Every unobserved cell of every accepted rule gets, in turn, the action of one of
  that rule's observed cells. Nothing is invented. A hypothesis is one choice per unobserved cell.
- **Discriminating queries (active).** The learner samples its own small inputs (lists of 2–6)
  and runs every surviving hypothesis. Only where the hypotheses **disagree** does it ask an
  oracle for the correct final answer. The oracle gives input/output only, never a trace, and
  every query is counted. Inconsistent hypotheses are eliminated.
- **Verification (verify).** Then 10 oracle queries on random inputs. Any mismatch falsifies the
  survivor, and the learner abstains rather than answer.
- **Refinement (refine).** On falsification, it searches one extra comparison (any register pair,
  any of < = >), giving the new case an action already present in the task's rules. Candidates
  must stay consistent with all fitting traces and all oracle answers, and are then discriminated
  and verified.
- **Controls:**
  - none: unobserved cells stay empty;
  - merge: each unobserved cell takes its most frequent observed neighbour in < = >, with no
    evidence consulted;
  - random: oracle queries on random inputs until the survivors agree on 300 probe inputs.

**Tasks.** Training never shows the equal case in any of them.

| task | computes | what the equal case needs |
|---|---|---|
| max | list maximum | both fills are correct |
| count_ge | #{x ≥ t} | "=" must behave like ">" |
| count_gt | #{x > t} | "=" must behave like "<" |
| count_eq | #{x = t} | an action no observed cell has |

**Tests.** 40 lists each of length 2–5, 20 and 100. Half the lists contain an equality, and spare
registers are random. Budgets are fixed independently of the teacher: 8 × length + 20.

## Results

Exact answers at length 100, mean of 5 seeds, with mean oracle queries
(`tables/overnight/compute003*.json`):

| task | none | merge | active | verify | random control |
|---|---|---|---|---|---|
| max | 0.36 | 1.00 | 1.00 (0 queries) | 1.00 (10) | 1.00 (0) |
| count_ge | 0.22 | 0.52 | **1.00 (1 query)** | 1.00 (11) | 1.00 (1.2 boosted / **20.2 natural**) |
| count_gt | 0.18 | 0.18 | **1.00 (1 query)** | 1.00 (11) | 1.00 (2.6 boosted / **7.8 natural**) |
| count_eq | 0.14 | 0.14 | 0.14 (0) | **abstains** in 5/5 (boosted) | 0.14 |

1. **Indiscriminate merging is wrong where it matters.** It is right on max, where either fill
   works, and on count_ge in some seeds, but wrong on count_gt. So merging cells cannot be the
   generalisation mechanism by itself.
2. **Discriminating queries resolve the case with one oracle answer** on count_ge and count_gt
   (1.00 at length 100, 5/5 seeds). On max the hypotheses never disagree in output, so no query
   is needed: they are empirically equivalent.
3. **Targeted beats random when the informative case is rare.**
   - The learner's domain is "natural" when values are uniform, so an equality occurs in about
     3–5% of small lists. There, random queries need 20.2 (count_ge) and 7.8 (count_gt) answers
     on average, against 1 for discriminating queries.
   - When the domain is "boosted" (equality planted in half the inputs), random needs 1.2–2.6.
   - The advantage is the rarity of the discriminating case, as expected.
4. **Discrimination cannot detect an error that every hypothesis shares.**
   - On count_eq the learner saw only "skip" after loading, so it learned "always skip": no
     unobserved cell, no hypotheses to discriminate, confidently wrong.
   - Verification detects this and the learner abstains (5/5 seeds when its verification inputs
     contain equalities; much less often on the natural domain, where 10 random queries rarely
     contain one).
   - Refinement finds no candidate. The needed action ("count") was never observed, and it would
     also need a follow-on rule. Supplying that is program synthesis from input/output, which is
     MID-COMPUTE-004.

## Supplied versus learned

| supplied | learned |
|---|---|
| hypothesis space (observed actions only; one-comparison splits) | which fill |
| sampler of small inputs | whether to query |
| an input/output oracle, counted | |
| verification count (10) | |

## Caveats

- 5 seeds; a pilot. The tasks were written alongside the mechanism.
- The oracle is a reference function. Its cost is counted, but it is assumed correct.
- "Empirically equivalent on the sampled domain" is not a proof. Either max fill is in fact
  correct, but the learner only knows that 200 sampled inputs agreed.

## Reproduce

```sh
python3 mid/compute003.py OUT.json boosted
python3 mid/compute003.py OUT.json natural
```
