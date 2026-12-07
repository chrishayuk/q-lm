# Overnight 2026-12-07: from remembering context to binding it (pre-training side)

Five-hour benchmark-driven pre-training run (about 01:10 to 06:10 GMT), set by the user. Pre-training only; BENCH-001
(qlm-bench worktree, a separate session) is the independent evaluator and reports aggregates only. Status: EXPLORATORY.
Development data only: TinyStories dev and synthetic probes written here. No public benchmark item was read by this side.

## Pre-registered prediction (written 02:20, before any bAbI run of a binding candidate)

A read that BINDS (selects the remembered word whose sentence is about the entity asked for) should raise bAbI-where
task 1 (retrieval and update) and task 2 (one composition step) and leave task 3 ("before", frequency-like) unchanged.
Its synthetic signature: owner and location binding above 50%, chain (two hops across sentences) above 50%, copy kept.
bAbI is scored once per frozen candidate by BENCH-001; it is not used for selection or tuning.

## Findings so far

1. **Story memory is lexical reuse (COMP-001, `v6/comp001.py`).** Synthetic stories in TinyStories vocabulary, every item
   with a counterbalanced twin (answer and foil exchanged, final sentence unchanged: a model ignoring earlier
   sentences scores exactly 50% and 0 margin). 128 items per task:

   | model | copy | owner binding | location binding | one hop | two hops (one sentence) | kinship |
   |---|---|---|---|---|---|---|
   | FR-story, G3H2xL, G3H2xLR (story cache) | 0.98 (+5.4 nats) | 0.50 (0.00) | 0.50 | 0.50 | 0.50 | 0.50, copies "mom" |
   | dv3-engine (cache + BND-005 read) | 0.98 (+9.5) | 0.50 | 0.50 | 0.50 | 0.50 | 0.51, copies "mom" |

   The context gain (BENCH-001's measure) is +2 to +8 nats on every task, including the ones at exactly 50%: **context
   gain does not measure composition.** dv3's owner binding is 70% when the answer was said two sentences back and 30%
   when it was said last: a distance preference, not binding.

2. **Where the information is lost (frozen-state probes, 16 names, chance 6%).** The owner is decodable from a
   remembered place's own first-block state at 100% (lexical control, the place's embedding: 6%). The asked-about
   name is decodable from the query state at 100%. Which earlier sentence holds the answer is NOT decodable from the
   state after the read (50%). **Bottleneck: the read's addressing (lexical keys), not the representation, not the
   readout.**

3. **Learned contextual keys do not learn binding from TinyStories (BND-006, negative).** Keys from each remembered
   token's contextual state (bilinear, rank 16, 5,120 parameters, fitted through the frozen INT block and readout on
   sentences 60,000 to 89,999): dev 3.9496 → 3.9402 bits, binding unchanged (0.49 / 0.50 / 0.50).

4. **Explicit mention links bind (BND-007, hand-set capability check).** A sentence graph: a remembered word gets the
   addressing bonus G1 when its sentence shares a content word with the current prefix (G2 at two hops). With G1 = 3,
   G2 = 1.5 set by hand (not fitted): owner binding 0.78 (+4.2 nats), location binding 0.74 (+3.3); a two-hop chain across
   separate sentences 0.54 (+0.76). **Fitted on TinyStories, the links stay at G = 0** (L-BFGS converges there), and
   TinyStories dev bits worsen monotonically with hand-set strength: 3.9496 (G1 0) → 3.9507 (0.5) → 3.9584 (1.5) →
   3.9738 (3). The copy class gains, cross-sentence classes lose: in natural stories nearly every sentence mentions the
   protagonist, so sentence-level links pull in too much. Not a candidate.

5. **Engine candidates (BENCH-001's results).** dv3 runs in the published engine (0.2.2) by composition
   (`v6/engine_candidate.py`; parity with numpy 2.8e-14 over 490 positions). Against G3H2xL: smoke TS ppl 33.5 vs 35.5;
   full LAMBADA 1.07% vs 0.45% (+0.62 pp ± 0.14); ARC-E no change; bAbI-where task 1 29.3 vs 34.5 (a retrieval
   regression); throughput no regression in a controlled test. The story cache supplies the whole cross-sentence gain
   of the lineage (FR → FR-story); the read alone gives LAMBADA earlier-gain 0.34 nats.

6. **Diagnosis: the corpus objective, not capacity.** The information is present (probes 100%), the read can carry
   binding to the output (hand-set links 78%), but next-word prediction on TinyStories selects neither the fine learned
   keys (BND-006) nor coarse links (BND-007). Hypothesis under test (BND-008): a pre-training corpus that demands
   binding teaches the learned keys to bind, with transfer to held-out entities and phrasings, at no TinyStories cost.

7. **Reference context use (BENCH-001, earlier-sentence gain in nats, n = 200).** LAMBADA: GPT-2 6.35, SmolLM2 6.94,
   Qwen3-0.6B-Base 7.37, against G3H2xLR 1.92 (about a quarter of GPT-2's). ARC-E: 6.1 / 10.6 / 9.6 against 0.95.
   CLUTRR and PrOntoQA do not separate models of this size (Qwen also copies on CLUTRR; PrOntoQA ≈ 0 for all).

(continued below as results arrive)

**Exposure note (02:25).** BENCH-001 shared aggregate bAbI passage statistics (task 1: the subject's last location
sentence is within the last 3 sentences in 86.6% of items; task 2: median 14 sentences, both needed sentences within
the last 3 in about 20%). Any later change of the read's window is therefore design-exposed for bAbI task 2. A window
change must be justified on TinyStories alone, and bAbI task 2 results for it are marked exposed.
