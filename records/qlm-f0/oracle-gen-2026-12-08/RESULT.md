# ORACLE-GEN (2026-12-08 night): does QLM generate better continuations than it can select?

## Setup
- **Prompts:** 40 fresh dev stories from dev lines 13000–13958, a range no earlier experiment used. The prompt is the first two true sentences; each continuation is three sentences.
- **Arms**, 8 samples each, with the same decoding rule (T 0.7, top-k 20) and common seeds:
  - QLM dv3c (`dv3c-ro100k-engine`, through the engine's story session);
  - the matched transformer (`llama-L1-nomlp-story-b5-st5891-sel-100000-s1`, evaluation only).
- **Selection**, one continuation per story by each rule:
  - random: the expectation over the 8;
  - native: the arm's own log-probability per token;
  - doc: conditional minus unconditional log-probability per token;
  - oracle: GPT-2 small;
  - ceiling: GPT-2 medium itself (circular, labelled).
- **Evaluation:** every selection is scored by the held-out GPT-2 medium (`j_eval`, nats/token; lower is better), beside its repeated-trigram rate. Both judges are evaluation only.
- **Code and data:** `gen.py`, `judge.py`, `analyze.py`, `run.sh`; `judged.jsonl`; full tables in `analysis.txt`.

## Results (non-degenerate candidates, rep3 ≤ 0.10; story-level bootstrap 95% intervals)

| comparison | Δ j_eval (nats/token) |
|---|---|
| QLM oracle − QLM native (selection headroom) | −0.114 [−0.194, −0.041] |
| QLM native − QLM random (QLM's own ranking) | −0.365 [−0.470, −0.259] |
| QLM doc − QLM random (document support) | +0.018 [−0.111, +0.148] |
| QLM random − TF random | −0.265 [−0.359, −0.169] |
| QLM oracle − TF native | −0.385 [−0.528, −0.246] |

**Levels:**

| continuation | j_eval |
|---|---|
| true continuation | 2.53 |
| QLM: random | 3.21 |
| QLM: native | 2.84 |
| QLM: oracle | 2.73 |
| QLM: ceiling | 2.70 |
| TF: random | 3.47 |
| TF: native | 3.12 |
| TF: oracle | 2.96 |

Within-story rank correlation between the model's own score and judge quality:

| score | QLM | TF |
|---|---|---|
| native | +0.48 | +0.50 |
| doc | +0.03 | −0.16 |

## Findings
1. **QLM's own likelihood is a reasonable selector of fluency.** It recovers about three quarters of the best-of-8 gain over a random sample. An independent oracle adds only 0.11 nats/token more, so the selection headroom is real but small.
2. **But likelihood ranking selects degenerate loops.** Ranking on all candidates, QLM's own top pick repeats (rep3 > 0.10) 47% of the time, against 25% of its samples (TF: 28% against 12%). The GPT-2 judges reward loops too: "green green green …" scored 1.56, better than the true continuation's 2.21. Any reranker needs a repetition guard.
3. **The document-support score does not select better continuations.** Conditional minus unconditional likelihood is uncorrelated with judge quality for QLM, and negative for TF.
4. **Even best-of-8 under the ceiling judge does not reach real text.** QLM's ceiling is 2.70 against 2.53 for the true continuation. Read side by side, the oracle picks are fluent but generic: they keep the characters (names kept about 0.66–0.79) but do not follow the prompt's plot. The bottleneck is mainly what is generated, the content and plan, not how it is ranked.
5. **Against this matched transformer** (one layer, no MLP), QLM scores better on judged plausibility at the same decoding rule. This holds within length bands (QLM 3.14 vs TF 3.43 at 25–35 tokens; 3.25 vs 3.43 at 35–45). Judge NLL measures plausibility, not coherence or plot.

## Caveats
- 40 stories and one decoding rule.
- The judges are GPT-2 family language models: they reward generic and repetitive text, and do not measure plot coherence.
- No human or plot-level coherence judgement was made.

## Implication for tomorrow
- **Selection is not the main lever.** Reranking is worth about 0.1 nats/token, and only with a repetition guard.
- **The highest-leverage work is content and plan:** what the next sentence should be about. This agrees with EXP-ORACLE, where novel-content words raised recall but not fluency, and with DRIFT, where generated context costs the true next sentence up to 1.5 bits/token after 4 sentences.
- **A cheap immediate gain:** a repetition guard in decoding and selection.
