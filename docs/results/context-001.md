# QLM-CONTEXT-001: results (closed 2026-11-29)

**Protocol:** `docs/qlm-context-001-protocol.md`.

**Data:**
- the qualified F1 checkpoints;
- reported on the select split (dev 1000-2999, 25,865 tokens);
- every choice made on dev 0-999;
- confirm5 sealed.

**Tables:**
- `docs/tables/context001-{1k,10k,100k}.json` (stage 1, frozen);
- `docs/tables/context002x2-{1k,10k}.json` (stage 2, matched readout refits).

## Stage 1: frozen readout (bits per word)

| setting | 1k | 10k | 100k | reads per position at 100k (10+) |
|---|---|---|---|---|
| top 1 | 6.5629 | 5.5718 | 5.1072 | 0.82 (1.0) |
| **top 4 (fitted)** | **6.5365** | **5.4990** | **5.0163** | 2.50 (3.89) |
| top 8 | 6.5296 | 5.4985 | 5.0101 | 3.39 (6.41) |
| top 16 | 6.5274 | 5.5010 | 5.0098 | 3.65 (7.34) |
| all positive | 6.5272 | 5.5012 | 5.0098 | 3.68 (7.42) |
| window 4 | 6.5441 | 5.5479 | 5.0409 | 1.93 |
| window 8 | 6.5306 | 5.5019 | 5.0201 | 2.44 |
| window 16 | 6.5342 | 5.4979 | 5.0148 | 2.50 |

No change from top 4 counts at 1k, 10k or 100k, except top 1, which is worse by 0.073 at 10k and
0.091 at 100k.

## Stage 2: refitted readouts (bits per word)

Every configuration gets the same FBLOCK ML refit, and the refit top 4 is the control.

| setting | 1k | 10k |
|---|---|---|
| **top 4** | **6.4431** | **5.4790** |
| top 1 | 6.4818 | — |
| top 8 | 6.4528 | 5.4794 |
| top 16 | 6.4546 | 5.4791 |
| all positive | 6.4517 | 5.4787 |
| window 4 | 6.4683 | — |
| window 8 | 6.4626 | 5.4786 |
| window 16 | 6.4593 | 5.4772 |

Top 1 and window 4 at 10k were not refitted: they failed the protocol's rule (frozen dev 0-999
within 0.05 of top 4).

No difference from refit top 4 counts. At 10k every refit is within 0.002 bits of top 4. At 1k the
refits are 0.009 to 0.039 worse. Those differences are at the resolution of the early-stopped
refit, which checks every 10 iterations.

## Readings

**The four-read budget does not limit the current block, at 1k or 10k, frozen or refitted.**
- The positivity threshold of the addressing admits only about 3.5 to 3.9 nodes per position even
  when every positive candidate is allowed. The extra reads carry little weight: read mass goes
  from 0.047 to 0.054 at 100k.
- The prefix is used mostly near the current word. Restricting to 8 candidates costs at most
  0.004 bits frozen; restricting to 4 costs 0.025 to 0.049.
- What this does not rule out:
  - a larger budget becoming useful with better addressing or representations;
  - a dense softmax over all candidates, including negatively scored ones. That would be a
    separate control of the positivity restriction.

**A side finding that matters for every comparison: the checkpoint readouts are short of their
best.** Refitting the readout alone, from the checkpoint's own W with FBLOCK's rule, improves
select from 6.5365 to 6.4431 at 1k (−0.093) and from 5.4990 to 5.4790 at 10k (−0.020).
- BLOCK-PARITY-001's Q-LM numbers carry this as an open qualification, alongside the pending
  40k-readout sensitivity control.

**Not run:** the learned-value cells of the 2×2 (L4, LA).
- The 2×2 asked whether better representations make more reads useful. They were deferred
  because REP-001A's independent value tables made held-out loss worse at both λ.
- Deferring is a priority call, not a result. A negative main effect of learned values does not
  rule out an interaction with read capacity, so **the interaction remains unknown**.
- It can be run with any value table that helps on its own (for example from REP-001D or ROLE-001).
