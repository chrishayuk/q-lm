# QLM-CONTEXT-001: how much context can the block use?

**Status:** frozen 2026-11-29, committed 19:04:07Z, about a minute after stage 1 was launched and before any of its output was read. This is a lightweight diagnostic, kept
independent of REPRESENTATION-001. Representations are fixed here.

**Why:** BLOCK-PARITY-001 found the F1 − ATT-4 gap at 100k is +0.84 bits. The gap grows with
position (+0.26 at positions 0-1, +0.92 at 5+). Even one-head attention, which weights every
eligible position, is 0.55 bits ahead. Q-LM reads at most 4 earlier nodes, and only those with a
positive score, through four distance bands. Four explanations are possible:
- too few reads;
- the wrong nodes;
- insufficiently useful representations (REPRESENTATION-001);
- lossy combination.

This experiment tests the first, and how much prefix is used.

## Stage 1: frozen (no training)

**Models:** the qualified `ckpt/fblock-F1-{1k,10k,100k}`, with embedding, addressing and readout
as fitted. Only the routing rule changes.

**Read budget** (whole prefix): the top k positively scored candidates, k ∈ {1, 4 (the fitted
rule), 8, 16, all}. The weights stay s/(Σs + 1) over the chosen set.

**Prefix window** (budget 4): only candidates within w tokens before the current node,
w ∈ {4, 8, 16}. The full sentence is the fitted rule.

**Measurements on select** (dev 1000-2999):
- bits per word, by position band, frequency and retrieval eligibility;
- reads and read mass per position, overall and by position band;
- dev 0-999 bits;
- paired differences against top-4, with 95% story-bootstrap intervals.

## Stage 2: refit the readout (distribution shift against limitation)

A frozen readout was fitted to 4-read states. A worse frozen score at a larger budget can be shift
rather than a limit. Configurations get the same readout refit as their top-4 control.
- **The refit:** FBLOCK's ML rule from the checkpoint's W. L-BFGS-B, at most 300 iterations, early
  stopping on dev 0-999.
- **Which configurations:** top-all and top-16 always, at 1k and 10k (the user's 2×2 below). Any
  other configuration whose frozen dev 0-999 is within 0.05 bits of, or better than, top-4.
- The refit top-4 is the control for every refit arm.

## The 2×2 (with REPRESENTATION-001, at 1k then 10k)

| | static values | learned values |
|---|---|---|
| 4 reads | S4 | L4 |
| all positive reads | SA | LA |

- Each cell gets the same readout refit after its values are fixed.
- Learned values come from REP-001's graph walk at REP-001A's chosen λ. They are learned against
  that cell's own routes, with the readout frozen during the walk.
- **Reported:** select bits, reads and mass per position, the paired differences (SA − S4,
  L4 − S4, LA − S4, LA − SA, LA − L4), and the interaction (LA − SA) − (L4 − S4).

## Readings

A difference counts if its 95% interval excludes 0 and its size is at least 0.05 bits.
- **Stage 1:** a budget or window "limits" the block if removing the constraint improves select
  after the refit. A frozen-only improvement is reported as such.
- **The 2×2:**
  - SA − S4 counting means retrieval capacity binds;
  - L4 − S4 counting means representation quality binds;
  - an interaction counting means they combine non-additively.

**Not in scope:** training new routing, learned budgets, story-level context. confirm5 stays sealed.
