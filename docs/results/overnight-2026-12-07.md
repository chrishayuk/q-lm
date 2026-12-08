# Overnight 2026-12-07: from remembering context to binding it (pre-training side)

Five-hour benchmark-driven pre-training run (about 01:10 to 06:10 GMT), set by the user. Pre-training only; BENCH-001
(qlm-bench worktree, a separate session) is the independent evaluator and reports aggregates only. Status: EXPLORATORY.
Development data only: TinyStories dev and synthetic probes written here. No public benchmark item was read by this side.

## Morning summary (joint with BENCH-001)

Rows marked BENCH-001 were checked by BENCH-001 against its records; the other rows are this track's own
measurements (in-domain, blind reading, COMP-001), not verified by BENCH-001.

**Before:** G3H2xL (the night's starting checkpoint). **After:** dv3-ro100k-engine = the BND-005 distance-aware story
read + INT block (from 06 Dec) with its readout refitted on ~100k sentences tonight. Runs on released qlm 0.2.2 by
composition (`v6/engine_candidate.py`, spec `docs/tables/explore/candidates/dv3-ro100k-engine.json`).

| measure | G3H2xL | dv3 | **dv3-ro100k** | how measured |
|---|---|---|---|---|
| TinyStories ppl, BENCH smoke-r2 (same vocabulary; FR 62.6) | 35.5 | 33.5 | **29.7** | BENCH-001 |
| TinyStories story ppl, in domain (dev, story memory on) | 17.56 | 16.09 | **14.07** | `v6/ctxgain_ts.py` |
| TinyStories dev bits (research protocol) | — | 3.950 | **3.725** | `v6/bnd005.py eval` |
| Blind coherent horizon (sentences; 2 readers × 2 passes) | 0.83 to 0.88 | 1.60 to 1.67 | **1.81** | `v6/blind.py`, 55 fresh prompts |
| Stories keeping the same characters | 59 to 62% | 70 to 74% | **81%** | blind readers |
| Story progress (of 8) | 1.30 | 2.08 | **2.39** | blind readers |
| LAMBADA accuracy (full) | 0.45% | 1.07% | **1.26%** (+0.8 ± 0.1 pp vs G3H2xL) | BENCH-001, paired |
| ARC-Easy (full split) | 25.8% | 25.6% | 26.1% (+0.3 ± 0.4 pp; no change) | BENCH-001 |
| bAbI-where forced choice, tasks 1 / 2 / 3 (%) | 34.5 / 27.4 / 19.3 | 29.3 / 24.2 / 17.5 | 34.7 / 29.3 / 20.1 | BENCH-001; recency control 52.7 / 39.9 / 14.0, chance 16.7 |
| LAMBADA earlier-sentence gain (nats) | 1.90 | 1.95 ± 0.16 | 2.04 ± 0.15, within noise of 1.90 (GPT-2 6.35) | BENCH-001 |
| In-domain earlier-sentence gain (nats/token) | 0.377 | 0.548 | **0.572** | `v6/ctxgain_ts.py` |
| Binding / composition (COMP-001, held out) | 0.50 | 0.50 | 0.50 | `v6/comp001.py` |
| Throughput score / generate (tok/s) | 892 / 886 | 963 / 993 | 1023 / 1004 | BENCH-001, back to back |
| Training cost of tonight's step | — | — | 1 h 45 min, 13 cores, readout only | |

**What helped:** scale of the readout fit (30k → 100k sentences) on top of the story read. It improves every
in-domain measure and the blind reading, adds +0.8 pp LAMBADA, and recovers dv3's bAbI retrieval regression
(+5.4 / +5.1 / +2.6 pp on tasks 1 / 2 / 3 vs dv3; vs G3H2xL +0.2 ± 1.3 / +1.9 ± 1.1 / +0.8 ± 0.8, none significant).

bAbI caveats (BENCH-001):
- The forced-choice format is a BENCH diagnostic built after QLM scored 0% on standard generative bAbI, to remove the
  answer-format confound. Standard bAbI is still 0% for every QLM checkpoint.
- Every story model is below the recency control on tasks 1 and 2. On task 3 all are above recency (14.0) and below
  frequency (24.9).
- With three tasks and several comparisons, treat single ±1 se differences cautiously.
- No candidate trained on the bAbI-like binding stories was scored, so tonight's bAbI numbers carry no design exposure.
  The 02:25 window-change exposure note still applies to future window changes.

PrOntoQA, CLUTRR and ARC-E do not move; GSM8K and SVAMP stay at the floor (tracked only).

**What failed (all recorded below, with negative results kept):**
- dv3's read on its own regressed retrieval (bAbI task 1 −2.9 pp vs its parent). Readout scale recovered it; the read
  did not fix it.
- Learned contextual keys trained on TinyStories (BND-006).
- Fitted mention links (BND-007; they bind when set by hand but cost TinyStories bits).
- A binding corpus mixture: it memorises 11 training names (S2: in-distribution 0.73 / 0.68), learns nothing with 100
  diverse names at rank 16 or 64, and never transfers to held-out entities (BND-008).
- Fixed prefix-similarity addressing: it binds held out (location 0.61, one hop 0.74), but costs +0.13 to +2 bits on
  TinyStories.

**Measurement controls worked.** Two evaluation errors were caught and corrected during the night: a reported 5×
throughput regression (a load artefact, withdrawn after a back-to-back test) and a dv3 comparison against the wrong
parent.

**Architectural finding.** Story memory is lexical reuse, not binding. The information needed to bind is present:
frozen-state probes decode the owner at 100% and the asked-about name at 100%. What fails is addressing. Every
addressing signal that binds the probe is too coarse for natural stories, where almost every sentence mentions the
protagonist and most prefixes look alike. Next-word prediction on TinyStories does not select a finer signal.

**Next step towards completing TinyStories (recommended).**
1. Keep scaling the readout and INT fit (100k converged, then the full corpus): the cheapest measured gain on every axis.
2. Attack the dominant remaining failure in blind reading: restatement loops (46 of 165 breaks) and sentence-level
   nonsense (46). A distance-aware "already said" penalty is in the read's family (M_d exists; it is not yet fitted
   against loops).
3. For binding: address by the **entity** the prefix is about (the name is decodable at 100% from the query state), not
   by the whole prefix. A probe-first experiment, outside the pre-training critical path until 1 and 2 land.

**Representative stories** (same prompt, seed 701; all arms in `docs/stories/overnight-1207/`):

    prompt     tom and lily were twins who liked to play outside .
    G3H2xL     they are twins . they are twins . they are twins . they are twins .
    dv3        they had many toys and books . they were very happy . they had a lot of fun . they were happy and thanked lily .
    dv3-ro100k they liked to play hide and seek . they had fun and play hide in the park . they played hide and seek .
               they played together and had fun .

**Reproduce** (q-lm root, released qlm 0.2.2 unless noted; bound each job, e.g. `perl -e 'alarm 3600; exec @ARGV' ...`):

    python3 v6/bnd005.py refit dv3-ro100k --from runs/explore/bnd005-dv3.npz --slice 0:100000   # the readout refit (budget-stopped; --slice added 2026-12-08: it was run on 0:100000, as its continuation records)
    python3 v6/bnd005.py eval runs/explore/bnd005-dv3-ro100k.npz                 # dev bits by class
    python3 v6/engine_candidate.py                                               # writes the dv3 specs; ro100k: write_spec(...) as in finding 12
    python3 v6/ctxgain_ts.py --spec docs/tables/explore/candidates/dv3-ro100k-engine.json --out docs/tables/explore/ctxts-dv3-ro100k-engine.json
    python3 v6/comp001.py --spec docs/tables/explore/candidates/dv3-ro100k-engine.json
    python3 v6/gen_candidates.py --rows 64:128 --out docs/stories/overnight-1207 --model dv3ro100k=spec:docs/tables/explore/candidates/dv3-ro100k-engine.json
    python3 v6/blind.py prep docs/stories/overnight-1207/jsonl OUT g3H2xL dv3 dv3ro100k --seed 11; python3 v6/blind.py score OUT C=... D=... --base dv3
    # binding experiments (need the contextual-keys engine build, qlm branch engine/story-read-context-keys):
    python3 v6/bnd006.py fit S2 --from runs/explore/bnd005-dv3.npz --groups Qc,C --slice 60000:70000 --synth 2000 --snapshots
    python3 v6/bnd006.py fit S5 ... --rc 64 --synth 3000 --synth-v2 --snapshots ; python3 v6/synth_check.py SPEC 100 (SYNTH_V2=1 for v2)

Prompt-pool use logged: training-corpus `pretrain/releases/devprompts-v1-use.tsv` rows 64 to 127. Nothing pushed, no
PR opened, nothing merged. Checkpoints and earlier results untouched (all new state files are new names under
`runs/explore/`).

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

8. **BND-008: a corpus that demands binding (03:30, in progress).** Learned contextual keys (BND-006's mechanism) fitted
   on TinyStories sentences 60,000 to 69,999 plus generated binding stories (`v6/synth_bind.py`; names, objects, places
   and verbs disjoint from the probe; no bAbI location word), every 5th iterate kept (dev bits alone cannot select under
   a mixture). Engine port of contextual keys: qlm branch `engine/story-read-context-keys` (2fd590d), parity with numpy
   2.7e-14 over 434 positions; snapshots are probed through the engine (`v6/comp001.py --spec`, `v6/synth_check.py`).
   - S2 (2,000 stories, 11 names): in distribution binding is learned (iteration 15: location 0.69, +1.9 nats; chain
     0.67, +1.7; dv3 0.51 / 0.50), held out it is not (0.50 on every probe task). TinyStories dev +0.006 to +0.014 bits.
   - S3 (500 stories): no TinyStories cost (3.9457 to 3.9508), no binding at iterations 5 and 10.
   - Reading: with 11 training names the bilinear keys learn those names, not "the same entity". S4 uses 100 names mined
     from TinyStories ("named X"), 22 places, 29 objects and varied verbs (`docs/tables/explore/synth-bind-entities-v2.json`).

9. **In-domain context use (QLM-CTX-TS-001, `v6/ctxgain_ts.py`).** 300 TinyStories dev stories (first sentence at index
   >= 3000), last sentence scored after its own earlier sentences, after another story's (fixed derangement) and after
   none; whole-story perplexity with story memory on (END included; not comparable with BENCH-001's smoke ppl, which
   uses the validation split, `<unk>` handling and its own boundaries).

   | model | story ppl | earlier gain (nats/token) | gain vs none |
   |---|---|---|---|
   | FR | 25.63 | 0.000 | 0.000 |
   | FR-story | 19.98 | 0.398 ± 0.017 | 0.307 |
   | G3H2xL | 17.56 | 0.377 ± 0.016 | 0.294 |
   | G3H2xLR | 17.38 | 0.380 ± 0.016 | 0.295 |
   | dv3-engine-nocache | 17.52 | 0.317 ± 0.016 | 0.211 |
   | **dv3-engine** | **16.09** | **0.548 ± 0.025** | 0.315 |

   In domain, the BND-005 read on top of the cache is a real step over its parent: ppl −7.4%, earlier-sentence context
   use +44%. On public benchmarks it shows only as +0.7 pp LAMBADA and −3 pp bAbI retrieval (anti-recency).

10. **Generation (fresh prompts rows 64-127, 55 distinct, T 0.6, top-p 0.8, seed 701).** With the engine's scoring
   story coefficients the cache produces degenerate loops ("leo leo leo ...") for every model: generation needs the
   BND-005 setting (in_sentence 6.0, cache_content 0). With it: distinct bigrams G3H2xL 0.25, G3H2xLR 0.24, dv3 0.28;
   repeated sentences 46%, 48%, 33%. No model writes coherent stories; dv3 loops less (restatement: "they are friends").
   - S4 (3,000 entity-diverse stories, rank 16) and S5 (the same, rank 64, 20,480 parameters): no binding even IN
     distribution by iteration 15 to 20 (fresh v2 stories: location 0.54 to 0.55, chain 0.51; dv3 the same), TS cost
     +0.004 to +0.009 bits. So the rank was not the bottleneck: S2's in-distribution binding was memorisation of 11
     names, and a general "same entity" match was not found by local credit through the frozen readout in this budget.
     **No binding candidate tonight.** Stopped at 04:00 to give the scale run the machine.
   - **Prefix-similarity addressing (fixed, not learned; 04:05).** Contextual keys set by hand to a scaled identity:
     the query's within-sentence read of the current prefix (first-pass dims 0-63) against the read of the prefix that
     predicted each remembered word (state dims 64-127, standardised), one scalar γ. Held-out probe:
     γ 1: bind 0.52 / loc 0.51; γ 3: 0.56 / 0.54, hop1 0.61; γ 10: 0.58 / 0.60, hop1 0.68, chain 0.54; γ 30: loc 0.61,
     hop1 0.74, chain 0.56. **The first held-out binding of the night, from structure alone**, but TinyStories dev
     bits 4.082 at γ 1 (+0.13) and 5.95 at γ 10: in natural stories most prefixes resemble each other ("he went to the"),
     so the score overrides lexical addressing. Same lesson as BND-007 (links): a binding signal that ignores *which*
     entity the prefix is about is too coarse. Not a candidate. The useful version would match the prefix's entity
     (the name decoded at 100% from the query state, finding 2), not the whole prefix: next step, not tonight.

11. **Blind reading (the primary objective's measure; 04:20).** 165 stories (55 fresh prompts × G3H2xL, G3H2xLR, dv3),
   mixed with neutral ids, two independent readers (forward and reverse order; exact agreement 78%, within one 91%).
   Files: `docs/stories/overnight-1207/blind/`.

   | arm | coherent horizon (sentences) | first-sentence breaks | well-formed of first 5 | same character | progress (of 8) | main break types |
   |---|---|---|---|---|---|---|
   | G3H2xL | 0.88 | 56% | 84% | 62% | 1.33 | nonsense 47, character 29, loop 15 |
   | G3H2xLR | 0.86 | 49% | 87% | 57% | 1.37 | nonsense 38, character 32, loop 22 |
   | **dv3** | **1.67** | **26%** | 83% | **74%** | **2.09** | nonsense 52, loop 40, character 7 |

   Paired by prompt against G3H2xL: dv3 horizon **+0.79 ± 0.27** (better on 36, worse on 13 of 55), progress +0.76 ± 0.20;
   G3H2xLR −0.02 ± 0.20 (no difference). **dv3 roughly doubles the coherent horizon and cuts character breaks by 4×**
   (29 → 7), trading them for loops (15 → 40), as BND-005 found. No arm writes a complete coherent story: the
   ceiling is still sentence-level well-formedness (~84%) and restatement.

12. **dv3-ro100k: scale the readout (the scorecard candidate; 04:30).** dv3 with only its readout W refitted on ~100k
   TinyStories train sentences (from 30k; `v6/bnd005.py refit dv3-ro100k --from runs/explore/bnd005-dv3.npz`, 148
   L-BFGS iterations, budget-stopped, not converged; about 1 h 45 min on 13 cores). Spec
   `docs/tables/explore/candidates/dv3-ro100k-engine.json` (sha256 ddca9149…2dde), runs on released qlm 0.2.2.
   - TS dev bits (dev.txt, disjoint from train) 3.9496 → **3.7253 (−0.224)**; every class improves (copy 6.34 → 5.80,
     cross-sentence 5.9 to 6.0, new words 5.87).
   - In-domain (finding 9's protocol): story ppl 16.09 → **14.07** (−12.6%; G3H2xL 17.56); earlier-sentence gain
     0.548 → 0.572 ± 0.028; gain vs none 0.315 → 0.373.
   - COMP-001: copy 1.00 (+11.6 nats); binding, hops, kinship 0.50 (unchanged; the readout cannot change addressing).
   - Blind reading 2 (two new readers, G3H2xL / dv3 / dv3-ro100k on the same 55 prompts, exact agreement 85%):

     | arm | horizon | first-sentence breaks | same character | progress | breaks |
     |---|---|---|---|---|---|
     | G3H2xL | 0.83 | 54% | 59% | 1.30 | nonsense 43, character 28, loop 18 |
     | dv3 | 1.60 | 23% | 70% | 2.08 | nonsense 43, loop 40, character 12 |
     | **dv3-ro100k** | **1.81** | **21%** | **81%** | **2.39** | nonsense 46, loop 46, character 7; one story judged coherent throughout |

     Paired against dv3: horizon +0.21 ± 0.24 (not significant), progress **+0.31 ± 0.17** (31 better, 16 worse),
     same character +0.11 ± 0.07. The dv3-vs-G3H2xL step **replicates** with new readers (−0.77 ± 0.22). Reading the
     stories: ro100k writes more varied, more on-topic sentences ("they liked to play hide and seek . they played hide
     and seek . they played together and had fun ."), with the residual failure being restatement and tense/agreement
     slips. Distinct bigrams 0.28 → 0.30; repeated sentences 33% → 27%.
   - Public benchmarks: scored once by BENCH-001 (pending at 04:30).

### Engine branch status
`engine/story-read-context-keys` (qlm, 2fd590d, local): `cargo fmt --check`, `cargo clippy --all-targets -D warnings`
and the workspace tests (release, excluding qlm-python) pass. Not pushed: the mechanism it carries (learned contextual
keys) did not produce a candidate tonight, so it is a parked, qualified port rather than a PR to merge. Build-stamp
note: a wheel built before the commit reports ENGINE_REVISION 3fecaa7-dirty; rebuild from the commit before any use.

13. **Readout refit, continued (05:30).** `v6/bnd005.py refit dv3-ro100k-c --from runs/explore/bnd005-dv3-ro100k.npz
   --slice 0:100000 --minutes 52`: 95 more iterations, still budget-stopped. Dev bits 3.7253 → 3.7170 (−0.008): the fit
   is near its plateau at 100k sentences, so further gains need more data (the full corpus), not more iterations.
   Spec `docs/tables/explore/candidates/dv3-ro100k-c-engine.json` (sha256 2d742ad6…d7bc). Scored once by BENCH-001
   (below). By prior agreement it does **not** replace dv3-ro100k as the scorecard's "after", whatever its test scores:
   a −0.008-bit change is selected on dev alone.
   BENCH-001, scored once, paired vs dv3-ro100k on the full splits: LAMBADA 0.0 ± 0.0; ARC-E −0.3 ± 0.2; bAbI-where
   1 / 2 / 3 −1.2 ± 0.9 / −2.5 ± 0.9 / −1.1 ± 0.9; smoke ppl 29.6 vs 29.7; LAMBADA earlier gain 2.04 for both. **No
   public gain.** Task 2's drop (about 2.8 se, one of 5 comparisons) is suggestive, not established. If real, continued
   readout fitting at fixed data trades passage use for TinyStories bits, which is a reason to scale data rather than
   iterations (recommendation 1). dv3-ro100k stays the "after", as agreed before this result.

Run closed 05:45 (both tracks; no compute running). Nothing pushed, no PR opened, nothing merged.
