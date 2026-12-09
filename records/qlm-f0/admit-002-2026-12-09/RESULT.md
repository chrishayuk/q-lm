# ADMIT-002: per-component memory admission (2026-12-09)

Model: dv3c on engine e955b97; nothing fitted, no engine change. The content memory (the story-memory corrections:
content cache, trigger, signed and in-sentence terms) and the story read admit different earlier sentences. Two story
sessions of the same engine run side by side: R holds what the read admits and M what the content memory admits. At each
position R's block logits (which carry the story read) get M's corrections through the engine's own
`StorySession.log_probs_from`. The base arm is checked bit-identical to a single session.
Files: admit2.py, analyze.py, run.sh, confirm.sh, CONFIRM-PREREG.md, admit.jsonl, analysis.txt, story_metrics.txt,
j1.txt, samples/, blind/, confirm/.

| arm | content memory admits | story read admits |
|---|---|---|
| base | everything | everything |
| A | prompt only | everything |
| B | prompt + last generated sentence | everything |
| C | everything | prompt only |
| D | prompt only | prompt + last generated sentence |
| cache_off | (cache off; ADMIT-001 reference) | everything |

Stories: development = usable stories 60-119 of dev 5000-6999 (60 stories, S=3; ADMIT-001 used 0-59);
confirmation = usable stories 120+ (47 stories, S=3, base/A/D), pre-registered in CONFIRM-PREREG.md before it ran.
dev.txt has no lines above 13958, so there was no other fresh range.

## Development (60 stories)
| arm | genuine price k=7 | free-running drift k=7 | rep3 | repeated sent. | names kept | new names | topical | restarts | J1 mean |
|---|---|---|---|---|---|---|---|---|---|
| base | 0 | +3.05 | 0.185 | 0.111 | 0.72 | 0.44 | 0.47 | 0.64 | 4.64 |
| A | +0.19 | +0.96 | 0.069 | 0.006 | 0.81 | 0.57 | 0.46 | 0.66 | 4.08 |
| B | +0.10 | +2.16 | 0.161 | 0.089 | 0.73 | 0.44 | 0.47 | 0.64 | 4.40 |
| C | +0.36 | +1.94 | 0.247 | 0.067 | 0.78 | 0.46 | 0.53 | 1.98 | 4.14 |
| D | +0.31 | +0.73 | 0.078 | 0.000 | 0.89 | 0.56 | 0.47 | 0.83 | 3.98 |
| cache_off | +0.09 | +0.69 | 0.044 | 0.000 | 0.81 | 0.68 | 0.36 | 0.73 | 3.46 |
| true text | | | | | | | | 0.87 | 3.74 |
(genuine price: bits/token of the true sentence with the policy applied to true context, minus base; drift: bits/token of
the true sentence given the arm's own generated context, minus base on true context; J1 = TinyStories Llama proxy,
evaluation only, rewards short simple sentences.)

Blind pairwise reading (one fresh reader, 20 anonymised pairs per comparison, evaluation only; blind/summary.txt):
- base vs A: A 16, base 4 (progression 0.70 vs 0.40; loops 10% vs 45%; follows-on 1.25 vs 0.95).
- A vs D: D 13, A 7 (progression 0.65 vs 0.55; follows-on about equal).
- A vs cache_off: cache_off 13, A 7 (progression 0.80 vs 0.45; loops 5% vs 25%; follows-on 1.20 vs 1.10).

## Confirmation (47 unseen stories; pre-registered predictions for A vs base)
1. rep3 lower: -0.098 [-0.138, -0.062]. CONFIRMED.
2. topicality not lower by more than 0.03: -0.000 [-0.033, +0.035]. NOT CONFIRMED at the margin (the lower bound misses
   by 0.003; the point estimate is 0).
3. free-running drift at k=7 lower: -1.76 [-2.58, -1.08]. CONFIRMED.
4. restarts within 0.2 of base: 0.54 vs 0.52. CONFIRMED.
Also: genuine price +0.13 to +0.21 bits/token; names kept 0.91 vs 0.86; new names +0.06 [-0.03, +0.16].
D on the same stories: rep3 -0.100, topical +0.025 [-0.006, +0.058], drift -1.89, restarts 0.62, genuine price up to +0.36.

## Reading
- Splitting admission works. Keeping generated text out of the content memory, while the story read still sees the
  whole story, removes most repetition (rep3 0.17-0.19 to 0.07, repeated sentences to near 0) and about 1.8-2.1 bits/token
  of free-running drift, and keeps topicality, names and progression. Prompt-only memory's restarts (ADMIT-001) do not
  come back: arm C shows they come from restricting the story read, which carries the story's position.
- The cost is on real text: +0.13 to +0.21 bits/token, because the cache no longer sees true later sentences either.
  That is the price an admission rule pays for not knowing which context is reliable; a generation-only policy pays it
  only in generation.
- The blind reader still prefers cache_off to A (13-7): A keeps some loops (25%). The cache's prompt-only content still
  feeds repetition of prompt words. Topicality is the cache's remaining value (cache_off loses 0.11).
- D (read also bounded) gains a little more on repetition and names in generation, at twice the genuine price.

## What this leaves for learned admission (R14)
The simple split captures most of the free-running headroom: drift at k=7 goes from +2.5 to +0.7 bits/token over true
context. What remains is (a) the +0.15 genuine price, (b) A's residual loops. A learned per-sentence weight for the
content memory is now a narrow question: can it recover the genuine price on true text without readmitting the loops?
It needs R14 (a sentence-level admission weight in the engine); it should be judged against A, not base.
Not started.
