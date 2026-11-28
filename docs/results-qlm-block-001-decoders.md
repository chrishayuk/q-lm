# QLM-BLOCK-001: why the decoder helps, and what multi-head addressing changed

100,000 training sentences; select split (development 1000-2999, 25,865 tokens); 1,000
unrestricted generated sentences per arm (seed 1, top-p 1.0); the judge is the 4-layer
sentence-level Llama. Breaks: tokens costing more than 12 bits after a context whose three
words are unseen in training, bootstrap 95% intervals over sequences.

## 1. Decoders on identical evidence

| decoder | bits per token | positions 5+ | output entropy (same 4,506 positions) | top-1 calibration error | novel-context breaks [95%] | novel-context rate | quality proxy |
|---|---:|---:|---:|---:|---:|---:|---:|
| EM mixture | 4.0236 | 3.7936 | 4.1173 | 0.0381 | 23.3% | 24% | 5.694 |
| EM mixture, tempered to the signed decoder's entropy (T 0.958) | 4.0209 | 3.7880 | 3.8434 | 0.0264 | 19.4% [17.9, 20.9] | 19% | 5.194 |
| S0, positive-only | 4.0131 | 3.7853 | 3.8879 | 0.0186 | 16.9% [15.5, 18.4] | 19% | 5.174 |
| S0, signed | 3.9832 | 3.7497 | 3.8434 | 0.0144 | 18.8% [17.3, 20.3] | 20% | 5.131 |
| class block, positive-only | 3.9994 | 3.7646 | 3.8591 | 0.0193 | 16.8% [15.2, 18.3] | 18% | 5.049 |
| class block, signed | 3.9615 | 3.7231 | | | 18.4% | | 4.984 |

- **Convergence.** Every positive-only bucket met the KKT tolerance (residual at most 7.4e-07)
  after the optimiser fix: stopping on the KKT residual, a projected-gradient fallback, and no
  non-improving steps. Before the fix, bucket 0 stopped at 0.27.
- **Negative weights carry most of the prediction gain:** positive-only recovers 0.011 of the
  signed decoder's 0.040 bits over the mixture.
- **But positive-only breaks less after novel contexts:** about 2 points lower in both pairs,
  with intervals that barely overlap. Signed decoding is better on prediction and on the
  quality proxy. Anti-evidence (a negative weight raises tokens that a component finds
  unlikely) may sharpen discrimination while adding occasional bad samples.
- **Not yet established as better generalisation:** positive-only also produces fewer novel
  contexts (18-19% against 20%).
- **Calibration** (top-1 reliability; this is not whole-distribution calibration):
  - The mixture is underconfident: stated 0.6-0.7 is right 0.78 of the time, stated 0.7-0.8
    is right 0.88.
  - Both decoders halve the calibration error, and the signed decoder is the best calibrated.
  - The earlier "entropy equals loss, so calibrated" argument was withdrawn. It does not show
    calibration.
- **Sharpening alone recovers most of the generation gain.**
  - Tempering the mixture to the signed decoder's entropy (T 0.958; no new evidence) moves breaks
    from 23.3% to 19.4% and the quality proxy from 5.694 to 5.194.
  - That leaves the decoders a small generation edge: signed 18.8%, with intervals that overlap
    the tempered mixture's, and positive-only 16.9%.
  - What the decoders add beyond sharpening: prediction (4.021 to 3.983), top-1 calibration
    (0.026 to 0.014), and, for positive-only, a modest further drop in breaks.
  - *Same-sampler check:* the untempered mixture, regenerated through `loglinear.py`'s
    sampler, gives the same 23.3% [21.8, 24.9] and 5.694. The comparison holds on one sampler.
- **Both decoders stay selectable in S3** (`--nonneg`); neither is declared the winner.

## 2. Feature-level addressing (S2-multi, plan revision 4)

| arm | tokens after novel contexts with any read | mean attention mass | a read supports the generated token | bits per token | novel-context breaks [95%] | quality proxy |
|---|---:|---:|---:|---:|---:|---:|
| no attention (S0, signed) | | | | 3.9832 | 18.8% [17.3, 20.3] | 5.131 |
| word head (S2J identity) | 30.9% | 0.093 | 24.5% | 3.9555 | 20.7% | 5.117 |
| class head only | 40.2% | 0.090 | 18.2% | 3.9651 | 20.4% [18.8, 22.1] | 5.112 |
| word and class heads | 50.8% | 0.193 | 29.7% | 3.9558 | 20.5% [18.9, 22.1] | 5.064 |

- **Class-level relevance fixes much of the coverage problem:** with both heads, coverage rises
  from 31% to 51% and attention mass doubles.
- **Generation reliability does not improve:** every attention arm breaks slightly more than no
  attention. The outcome-table row that now applies is **"reads found but not used:
  transformation may be the missing mechanism"**, so S3 is the direct test.
- **The two-head arm reads up to 8 nodes,** against the controls' 4. Its quality-proxy edge
  (5.064) is not credited to class relevance without a matched 8-read control.

## The gap on this metric

Novel-context breaks (point estimates; novelty rates differ between models):

| model | breaks |
|---|---:|
| original Q-LM | 23.3% |
| signed decoder | 18.8% |
| best positive-only arm | 16.8% |
| attention-only transformer | 12.1% |
| 1-layer transformer | 10.6% |
| real TinyStories | 5.7% |

About half the gap to the 1-layer transformer is closed. The S2 acceptance criterion is not met.

## Still open (not blocking S3)

- fixed-prefix comparisons;
- blind sentence labels;
- repeat seeds;
- the matched 8-read control.
