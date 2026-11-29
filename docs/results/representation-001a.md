# QLM-REPRESENTATION-001A: results at 1k (2026-11-29)

**Protocol:** `docs/qlm-representation-001-protocol.md`, revision 1, and the conduct notes.

**Setup:**
- F1-1k; addressing, routes and readout frozen;
- value table learned by graph walk (row L-BFGS sweeps over colour classes);
- choices made on dev 0-999; report on select (25,865 tokens); confirm5 sealed.

**Tables:** `docs/tables/rep001-1k.json` and `.log`.

## Result: learned independent values do not improve held-out prediction at 1k

| arm | sweeps | dev 0-999 | select | select − K0 [95%] | counts |
|---|---|---|---|---|---|
| K0 (unchanged) | — | 6.2331 | 6.5365 | — | — |
| R3, λ = 1 | 6 | 6.4288 | 6.7417 | +0.2052 [+0.1834, +0.2284] | yes (worse) |
| **R3, λ = 10 (chosen)** | 4 | 6.2783 | 6.5843 | +0.0478 [+0.0388, +0.0576] | no (under 0.05) |
| REF (joint L-BFGS, λ = 10) | — | — | 6.5843 | +0.0478 | no |
| K1 (λ = 10 changes, permuted) | — | — | 6.5380 | +0.0015 [+0.0002, +0.0029] | no |

## What the trajectory shows

**Training improves and held-out loss does not.**

At λ = 1:
- training bits per position (including the penalty) went 4.00 → 3.68 → 3.66;
- dev 0-999 was 6.42 after the first sweep, and rose slowly after that.

At λ = 10:
- training went 4.00 → 3.88;
- dev was 6.280 after one sweep, then stayed flat.

Almost all of the change, harm included, arrives in the first sweep.

**Where it hurts.** For λ = 1 against K0:
- positions 10 and later, +0.52; positions 0-1, unchanged (no reads there);
- rarer target words, +0.40;
- retrieval-eligible targets, +0.30.

**Which rows move.** The most-read rows move the most:
- rows with 1,000 or more consumers: mean change 1.02, about the norm of the embedding itself;
- rows with 100-999 consumers: 0.64;
- rows with 1-9 consumers: 0.07.

The overfitting is not rare rows memorising a few contexts. It is frequent rows reshaped to fit
the training positions exactly.

**Token-specific.** The same changes permuted among the moved rows (K1) do almost nothing
(+0.0015). The harm comes from what each row learned, not from a shared shift.

## The graph walk is exact, and slower

**Qualification:** the joint reference converged, stalling at the floating-point floor with
gradient 2.7e-4, under the 1e-3 allowance. The walk's F is within 6.5e-7 relative of it, and both
score 6.5843 on select. The walk solves the convex problem exactly. The held-out result belongs to
the objective, not to the optimiser.

**Cost at this size:**
- the walk at λ = 10 took 4 sweeps, 994 s in total, with 96,265 row evaluations and 11.9M products;
- joint L-BFGS took 76 evaluations, about 40 s.

For a table of about 1,000 read rows, graph-walk learning is not computationally advantageous.
Its potential advantages lie elsewhere, and are unmeasured here: incremental and local updates,
very large tables, and prioritised revisits.

## Reading

At 1k, with frozen addressing, routes and readout, free per-token value rows fit the training
contexts but do not generalise. A stronger anchor only limits the damage.

This does not test:
- value learning at 10k or 100k, where rows have far more consumers;
- shared or structured values (REP-001D);
- joint value and readout learning (stage C, deferred).

Per the review, REP-001B (10k independent values) is not run next. REP-001D's shared class
corrections come first.
