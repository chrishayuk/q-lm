# ADMIT-001: which generated sentences should the story memory admit? (2026-12-09)

Model: dv3c (CandidateBackend) on engine e955b97. Stories: 60 fresh dev stories (5000-6999), 3 samples each per arm
(T 0.7, top-k 20, 2-sentence prompt, 4 generated sentences). Nothing was fitted; every arm is the same frozen model with a
different admission policy, applied by rebuilding the session from the admitted text at each sentence boundary.
Files: admit.py, analyze.py, run.sh, admit.jsonl, analysis.txt, story_metrics.txt, j1.txt, samples/, blind/.

Arms: full (all sentences admitted); prompt (prompt only); recent1 / recent2 (prompt + the last 1 / 2 generated sentences);
no_read (story read off); no_cache (content cache off); no_read_cache (both off).
Not run: the discounted generated memory (needs R14, sentence-level admission weight; gated on the simple controls).

## 1. Genuine context (policy applied to TRUE context; bits/token of the true sentence vs full)
- prompt-only costs +0.47 to +0.72; recent2 +0.08 to +0.09 at k=6-7; recent1 +0.10 to +0.18.
- story read off +0.11 to +0.17; cache off +0.01 to +0.10; both off +0.27 to +0.35 (super-additive: they back each other up).
- So on real text, memory beyond the last two sentences is worth about 0.08 bits/token, and both components earn their keep.

## 2. Free running (true sentence k given the arm's OWN generated context; vs full on TRUE context)
- At k=7: full +3.16; recent2 +2.73; recent1 +1.64; no_read +0.96; prompt +0.63; no_cache +0.65; no_read_cache +0.49.
- Every restriction beats full by k=5, and the gap grows with k. Under full memory, generated content admitted to memory
  costs about 2.5 bits/token by k=7, five times the price prompt-only pays on true context.
- Bounded recency helps only partly (recent1 -1.53 at k=7); the cache is the larger source (no_cache -2.51).

## 3. Generated text (per 4-sentence continuation)
| arm | rep3 | repeated sent. | names kept | new names | topical | J1 bits (mean, tok-wt) | restarts/story | name persistence |
|---|---|---|---|---|---|---|---|---|
| full | 0.189 | 0.083 | 0.71 | 0.44 | 0.46 | 4.51, 5.21 | 0.60 | 0.625 |
| prompt | 0.134 | 0.044 | 0.81 | 0.49 | 0.50 | 3.53, 3.53 | 2.01 | 0.653 |
| recent1 | 0.150 | 0.078 | 0.77 | 0.44 | 0.46 | 4.34, 4.93 | 0.66 | 0.630 |
| recent2 | 0.185 | 0.094 | 0.74 | 0.45 | 0.46 | 4.48, 5.18 | 0.61 | 0.621 |
| no_read | 0.113 | 0.028 | 0.44 | 0.70 | 0.31 | 3.79, 4.21 | 0.19 | 0.410 |
| no_cache | 0.038 | 0.000 | 0.77 | 0.77 | 0.34 | 3.31, 3.35 | 0.72 | 0.620 |
| no_read_cache | 0.017 | 0.000 | 0.45 | 0.98 | 0.20 | 3.17, 3.23 | 0.22 | 0.395 |
| true text | | | | | | 3.74, 3.73 | 0.82 | 0.657 |

(J1 = TinyStories Llama proxy, evaluation only; it rewards short simple sentences, so the no-memory arms score below true text.)
Story-level 95% CIs vs full: prompt rep3 -0.056 [-0.107, -0.012], topical +0.042 [+0.004, +0.080]; no_cache rep3 -0.151,
topical -0.115, new names +0.32; no_read topical -0.153, names kept 0.44.

## 4. Blind narrative coherence (evaluation only)
A fresh subagent read 40 anonymised, order-randomised pairs (the first sample of 20 random stories per comparison), given
only the 2-sentence beginning, and scored follows-on, progression and loops (blind/summary.txt).
- full vs no_cache: no_cache preferred 15 to 5. Progression 1.05 vs 0.35 (0-2); loops 5% vs 40%; follows-on about equal
  (1.10 vs 1.20).
- full vs recent1: 9 to 6, with 5 ties. No clear difference (loops 35% vs 40%).
This is one reader on 20 pairs per comparison: a direction, not a measurement.

## Reading
- The content cache is the loop engine: off, repeated sentences go to 0 and J1 improves by 1.2 bits, but topicality falls
  and new names appear (it is also what keeps content on topic).
- The story read carries entity consistency: off, names kept falls 0.71 to 0.44 and persistence 0.63 to 0.41.
- Prompt-only keeps the best of both (names kept 0.81, topical +0.04, rep3 down) but restarts the story 2.0 times per
  story (it does not know it already began).
- No simple policy wins on every axis. The headroom is real (2.5 bits/token of free-running drift, and repetition),
  and it is per component: the cache wants generated text excluded and the read wants it admitted.

## Next (not run)
- ADMIT-002, still simple controls: per-component admission, the cache restricted to the prompt (or to true text)
  while the story read admits everything, and the converse. That needs only the existing session rebuild per component;
  if the engine cannot rebuild one component alone, that is the narrowly scoped integration change.
- Learned admission (R14) only if ADMIT-002 leaves a gap between the best split policy and true context.
