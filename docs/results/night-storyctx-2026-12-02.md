# Night 2026-12-02: sentence-trained Q-LM blocks given the rest of the story (EXPLORATORY, OUT-OF-DISTRIBUTION)

**EXPLORATORY / OUT-OF-DISTRIBUTION. These are not STORY-CONTEXT-001 results.**
- Every model here was trained on sentences, each starting from START. At test time its attention is
  allowed to read earlier sentences of the same story. It was never trained to do that.
- The registered Q-LM arms of STORY-CONTEXT-001 are fitted in ST. They wait for the penalised readout's
  qualification and were not run.
- Nothing was fitted tonight: these are no-fit diagnostics. The attention parameters, readouts and HMM are
  used exactly as saved.
- Some interventions are oracles (forced attention, substituted reads). They are diagnostics, not
  capabilities.

**Data:** re-uses the protocol's data.
- Story-level select: the 121 stories wholly inside dev 1000-2999, chunked at 256 targets
  (`data-ts/story001/select-chunks.tsv`): 145 chunks, 25,781 tokens.
- The per-token metadata and lexicons of `v6/story001.py`: sentence index, retrieval classes (a)/(b)/(c),
  the 57-word name lexicon and the pronouns. Tonight's metadata is asserted equal to `select-tokens.npz`.
- A dev replication on the 82 stories wholly in dev 0-999, chunked by the same rule (84 chunks, 14,060
  tokens). No choice was made on either split. Every variant is reported.
- confirm5 was not read.
- **Select was consulted** for all readings. It was already consulted for the transformer interim.

**Code and results:**
- `v6/storyctx_pred.py`: questions 1 and 3. Results in `docs/tables/explore/storyctx-pred-{100k,10k}.json`.
- `v6/storyctx_hmm.py`: question 2. Results in `docs/tables/explore/storyctx-hmm.json`.
- Run 2026-12-02 00:57Z to 01:11Z: 4 Rayon threads, 2 OMP threads, nice 10, each job under `alarm`. About 2
  to 3 minutes per job.

**Bootstrap:** paired over the 121 stories, 95%, 10,000 resamples, ratio of sums, as in `v6/story001.py`.
- "Counts" follows the protocol: the interval excludes 0 and |diff| ≥ 0.05.
- Buckets under 100 tokens are descriptive only (*).

**Engine:**
- The S and ST conditions run on the native `qlm.AttentionStep` (`attn_queries` with `end=END` for chunks).
- The other candidate sets and every per-key diagnostic use a dense per-chunk numpy path. It was checked
  against the native path on S and ST: max state difference < 1e-10 (asserted).
- **Reproduction:** S reproduces every model's saved per-token select scores (max gap ≤ 8.4e-15).
- **Execution-equivalence gate (in the spirit of 0a):** in every variant, every chunk's first sentence
  scores exactly as under S (max difference 0.0). That covers the 1,678 index-1 tokens and 278 tokens of
  index ≥ 2 sentences that open a chunk.

## Models

| model | attention | readout | S select (story tokens) |
|---|---|---|---|
| 100k BC-pen (`ckpt/day-100k-BC-pen` = BCh) | `runs/day100k/BCh-p.npy` | `BCh-W.npy` (15k, penalised) | 4.6532 |
| 100k BCh40 | the same attention | `BCh40-W.npy` (40k) | 4.5525 |
| 100k U-pen (control) | uniform | `U-W.npy` | 4.7618 |
| 10k K0 | `runs/explore/t10-BC-p.npy` | `t10-BC-W.npy` | 5.1942 |
| 10k K0-tied (control) | the same attention (`ckpt/explore-10k-BC-pen-tied`) | soft-tied readout of NAME-RECALL 10k | 5.1949 |
| 10k H1@10 (question 2) | K0's attention | `ctx10k-H1@10-W.npy` plus the HMM role block | 5.0807 |

## Conditions: which earlier keys the attention may read

The mechanism is unchanged: bilinear score, distance bands (1, 3, 7), softmax, a weighted read of
`EMB[key]`, and the log-linear readout. Only the candidate set changes.

| condition | candidates at position t (query = START at a sentence start, else the previous token) |
|---|---|
| **S** | keys j < t-1 in the same sentence (training) |
| **ST** | the protocol's construction: keys j < t-1 anywhere earlier in the chunk, END keys included, bands by chunk distance |
| **ST-noEND** | ST without END keys |
| **ST-far** | ST-noEND with every cross-sentence key in the furthest band (8+), whatever its distance |
| **ST-prev** | ST-noEND, keeping cross-sentence keys from the immediately preceding sentence only |

## Q1. Does reading earlier sentences help a sentence-trained block?

**No. Every model and every variant gets worse.** Cross-sentence names do not improve detectably.

### ST − S on select (bits per token)

| | 100k BC-pen | 100k BCh40 | 100k U-pen | 10k K0 | 10k K0-tied |
|---|---|---|---|---|---|
| all | +0.235 [+0.220, +0.250] | +0.261 [+0.248, +0.275] | +0.332 [+0.316, +0.348] | +0.230 [+0.208, +0.251] | +0.227 [+0.205, +0.248] |
| index 1 (gate) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| **index ≥ 2** (24,103) | **+0.251 [+0.235, +0.269]** | **+0.280 [+0.264, +0.296]** | +0.355 [+0.337, +0.374] | **+0.246 [+0.222, +0.270]** | +0.242 [+0.218, +0.267] |
| index 2 (1,488) | +0.050 [+0.019, +0.081] | +0.088 [+0.060, +0.117] | +0.246 [+0.196, +0.295] | +0.083 [+0.046, +0.120] | +0.079 [+0.042, +0.116] |
| index 3-5 (5,329) | +0.231 [+0.209, +0.252] | +0.255 [+0.234, +0.275] | +0.395 [+0.367, +0.424] | +0.255 [+0.229, +0.279] | +0.252 [+0.226, +0.277] |
| index 6+ (17,286) | +0.275 [+0.252, +0.301] | +0.304 [+0.283, +0.327] | +0.352 [+0.331, +0.376] | +0.257 [+0.225, +0.292] | +0.254 [+0.221, +0.289] |
| (a) same sentence (1,511) | +0.229 [+0.190, +0.268] | +0.238 [+0.201, +0.273] | +0.307 [+0.264, +0.352] | +0.210 [+0.166, +0.252] | +0.218 [+0.173, +0.260] |
| **(b) earlier sentence only** (10,943) | **+0.162 [+0.140, +0.186]** | +0.186 [+0.163, +0.208] | +0.232 [+0.211, +0.254] | +0.156 [+0.127, +0.184] | +0.146 [+0.117, +0.175] |
| (c) new (11,334) | +0.358 [+0.339, +0.377] | +0.393 [+0.376, +0.411] | +0.502 [+0.479, +0.525] | +0.361 [+0.340, +0.383] | +0.362 [+0.340, +0.384] |
| END (1,993) | −0.063 [−0.077, −0.046] | −0.055 [−0.067, −0.041] | −0.069 [−0.084, −0.051] | −0.092 [−0.120, −0.063] | −0.092 [−0.120, −0.063] |
| **names, earlier sentence only, no "the"** (714) | **−0.012 [−0.129, +0.114]** | +0.023 [−0.081, +0.129] | +0.004 [−0.130, +0.147] | **−0.078 [−0.178, +0.028]** | −0.101 [−0.202, +0.008] |
| names, first mention, no "the" (185) | +0.137 [+0.014, +0.267] | +0.152 [+0.037, +0.276] | +0.163 [+0.016, +0.318] | +0.054 [−0.052, +0.165] | +0.063 [−0.047, +0.177] |
| pronouns, index ≥ 2 (1,374) | +0.023 [−0.017, +0.066] | −0.017 [−0.058, +0.025] | +0.020 [−0.030, +0.073] | +0.051 [+0.005, +0.098] | +0.052 [+0.005, +0.098] |

### Names by sentence distance k to the previous mention (ST − S, no "the"; reading-6 style)

| k (tokens) | 100k BC-pen | 100k BCh40 | 10k K0 | TF-ATT-1 / TF-ATT-4, for scale (interim) |
|---|---|---|---|---|
| 1 (283) | −0.078 [−0.229, +0.090] | −0.045 [−0.173, +0.091] | −0.222 [−0.357, −0.079] | −2.71 / −3.00 |
| 2 (196) | −0.081 [−0.227, +0.067] | −0.050 [−0.175, +0.078] | −0.095 [−0.219, +0.032] | −2.09 / −2.47 |
| 3-4 (133) | −0.165 [−0.347, +0.052] | −0.134 [−0.307, +0.054] | −0.135 [−0.340, +0.077] | −1.65 / −2.00 |
| 5-9 (78*) | +0.334 [−0.016, +0.645] | +0.396 [+0.101, +0.667] | +0.310 [+0.027, +0.622] | −0.43 / −0.72 |
| 10+ (24*) | +1.052 [+0.738, +1.468] | +1.067 [+0.741, +1.457] | +0.810 [+0.416, +1.234] | −0.01 / +0.13 |

### Variants (index ≥ 2; names = earlier sentence only, no "the")

| | 100k BC-pen index ≥ 2 | 100k BC-pen names | 10k K0 index ≥ 2 | 10k K0 names |
|---|---|---|---|---|
| ST | +0.251 | −0.012 | +0.246 | −0.078 |
| ST-noEND | +0.252 [+0.236, +0.269] | −0.049 [−0.162, +0.073] | +0.248 [+0.224, +0.272] | −0.078 [−0.180, +0.030] |
| ST-far | +0.226 [+0.210, +0.243] | −0.068 [−0.178, +0.050] | +0.242 [+0.218, +0.265] | −0.093 [−0.195, +0.015] |
| ST-prev | **+0.137 [+0.126, +0.148]** | −0.045 [−0.125, +0.038] | +0.137 [+0.118, +0.155] | +0.020 [−0.060, +0.108] |

With BCh40, ST-far gives names −0.109 [−0.204, −0.010]. It counts, the only name cell that does, and at
k = 1 it is −0.250 [−0.362, −0.130].

### Dev 0-999 replication (ST − S)

| | 100k BC-pen | 100k BCh40 | 100k U-pen | 10k K0 | 10k K0-tied |
|---|---|---|---|---|---|
| index ≥ 2 | +0.236 [+0.216, +0.255] | +0.261 [+0.242, +0.279] | +0.353 [+0.332, +0.376] | +0.279 [+0.256, +0.301] | +0.275 [+0.253, +0.297] |
| names, earlier sentence only (433) | −0.086 [−0.221, +0.046] | −0.085 [−0.197, +0.024] | −0.040 [−0.168, +0.083] | +0.079 [−0.042, +0.201] | +0.062 [−0.063, +0.186] |

**Reading:**
- **Free cross-sentence reading costs about a quarter of a bit per token from the second sentence on.**
  - It is +0.23 to +0.28 for every learned model, at both 10k and 100k, on select and on dev.
  - It is worse with uniform attention (+0.36).
  - Restricting to the previous sentence (ST-prev) halves the cost but does not remove it.
  - END keys and the band placement of cross keys matter little: ST-far is 0.02 to 0.03 better than ST.
- **Even words seen only in an earlier sentence (class b) get dearer:** +0.15 to +0.19.
  - The transformers trained in ST get them cheaper (−0.15 and −0.26).
  - New words get dearer by +0.36 to +0.39.
- **Cross-sentence name recall is within noise.** Point estimates are −0.01 to −0.10 bits, against −2.0 and
  −2.3 for the ST-trained transformers.
  - Only BCh40's ST-far cell, and k = 1 at 10k, count. Those gains are 0.1 to 0.27 bits.
  - Names 5 or more sentences back get dearer (descriptive only). That is consistent with dilution.
- **Pronouns:** no effect at 100k; +0.05 at 10k (counts on the interval only, under the 0.05 threshold).
- **The 40k readout (BCh40) is better in S** (4.55 against 4.65) **but degrades slightly more under ST**
  (+0.28 against +0.25 at index ≥ 2).

## Q2. HMM state carry-over for H1@10

The HMM forward state is carried across sentence boundaries; the readout is unchanged. Two recursions:
- **carry-END:** END is absorbed, then A is applied out of the end state;
- **carry-skip:** END is predicted but not absorbed.

In both, the role input at a sentence's first position stays zero, as in training. `reset` reproduces the
saved H1@10 per-token scores (gap 7.1e-15).

| select | carry-END − reset | carry-skip − reset |
|---|---|---|
| all | +0.016 [+0.013, +0.019] | +0.015 [+0.012, +0.018] |
| index ≥ 2 | +0.017 [+0.014, +0.020] | +0.016 [+0.013, +0.019] |
| index ≥ 2, position 1 (the first role after the boundary; 1,488 tokens) | **+0.201 [+0.161, +0.248]** | +0.191 [+0.148, +0.242] |
| index ≥ 2, positions ≥ 2 | +0.002 [+0.001, +0.003] | +0.002 [+0.001, +0.003] |
| (b) earlier sentence only | +0.019 [+0.015, +0.023] | +0.017 [+0.013, +0.022] |
| names, earlier sentence only, no "the" (714) | +0.024 [+0.004, +0.050] | +0.022 [+0.003, +0.047] |
| pronouns, index ≥ 2 | +0.012 [+0.004, +0.022] | +0.009 [−0.001, +0.020] |
| with the ST read as well, minus reset with the ST read | +0.022 [+0.020, +0.026] (all +0.021) | +0.021 [+0.018, +0.025] |
| **the HMM alone as a predictor**, all | +0.556 [+0.510, +0.598] | +1.242 [+1.156, +1.326] |
| the HMM alone, index ≥ 2, positions ≥ 2 | +0.001 [−0.001, +0.003] | +0.002 [+0.001, +0.003] |

H1@10 with the protocol's cross-sentence read (reset roles), against S: +0.218 [+0.192, +0.243] at index ≥ 2.
That is the same degradation as K0.

**Reading: the occurrence role does not benefit from story context.**
- Carrying the state is slightly harmful (+0.016; below the 0.05 threshold).
- The whole effect sits on the first word after the boundary.
- From the second position of a sentence the carried and reset states agree to within 0.002 bits. The
  first-order HMM's posterior forgets the previous sentence after one word, so a carried state cannot hold
  a character or object.
- The end state's transition row is not π: total-variation distance 0.99, and 70% of its mass goes to one
  state. Carry-over therefore enters a state distribution the model never started a sentence from.
  - Used as a predictor on its own, the carried HMM pays heavily on names seen in an earlier sentence:
    +2.4 bits (carry-END) and +6.4 (carry-skip).
  - On pronouns it pays +3.2 and +7.1. Pronouns are mostly sentence-initial, where the carried state does
    its harm.

## Q3. Why previous-sentence name recall fails: addressing or reading/readout?

**Units:** the 714 select name tokens (no "the") seen only in an earlier sentence of the chunk (class b),
under ST. Each has at least one earlier occurrence among its keys.

**Interventions (oracle diagnostics):**
- move attention mass a onto the earlier occurrence(s): r' = (1 − a)·r + a·EMB[name];
- with a = 1, the read *is* the name's vector;
- an identity control forces the same read onto a different, random lexicon name.

**Reference:** in-sentence retrieval (class a) under S, in distribution.

| | 100k BC-pen | 100k BCh40 | 100k U-pen | 10k K0 | 10k K0-tied |
|---|---|---|---|---|---|
| keys per position | 102 | 102 | 102 | 102 | 102 |
| **mass on the earlier name** (uniform baseline) | **0.048 [0.043, 0.053]** (0.038) | 0.048 (0.038) | 0.038 (0.038) | 0.043 [0.039, 0.048] (0.038) | 0.043 (0.038) |
| mass on cross-sentence keys / on END keys | 0.85 / 0.07 | 0.85 / 0.07 | 0.96 / 0.07 | 0.90 / 0.07 | 0.90 / 0.07 |
| the name key is the top-scoring key | 0.0% | 0.0% | n/a | 0.0% | 0.0% |
| rank of the best name key (0 = top) | 12.0 | 12.0 | n/a | 12.7 | 12.7 |
| content score, name key minus the others' mean | +0.56 | +0.56 | 0 | +0.19 | +0.19 |
| cost: S / ST | 7.08 / 7.07 | 7.20 / 7.22 | 7.14 / 7.14 | 8.22 / 8.14 | 8.22 / 8.12 |
| cost, forced a = 0.25 | 6.88 | 6.89 | 6.84 | 7.69 | 7.57 |
| cost, forced a = 0.5 | 6.89 | 6.78 | 6.74 | 7.40 | 7.17 |
| **cost, forced a = 1 (oracle read)** | **7.64** | 7.30 | 7.28 | **7.37** | **6.94** |
| best forced − ST | −0.19 [−0.29, −0.09] (a = .25) | −0.45 (a = .5) | −0.40 (a = .5) | −0.77 (a = 1) | **−1.18 [−1.45, −0.91]** (a = 1) |
| a = 1: target − another name (identity-specific) | −1.43 [−1.77, −1.09] | −1.34 [−1.59, −1.08] | −1.28 [−1.62, −0.94] | −0.80 [−1.04, −0.57] | −1.06 [−1.27, −0.87] |
| tokens with an oracle-read cost under 1 bit | 0% | 0% | 0% | 0% | 0% |
| failures (ST cost ≥ 4 bits) that the oracle read brings under 2 bits | 0 of 699 | 0 of 703 | 0 of 701 | 0 of 714 | 0 of 714 |

For scale: the ST-trained transformers pay 4.86 (TF-ATT-1) and 4.35 (TF-ATT-4) on these name tokens (735
with the protocol's definition), against 6.87 and 6.66 in S.

**In-distribution reference (class a, S):**
- The 100k BC-pen puts 0.129 on the earlier same-sentence occurrence, against a uniform baseline of 0.144.
- Forcing the read onto it *raises* cost: +0.07 at a = .25 and +1.41 [+1.27, +1.55] at a = 1.
- The 10k K0 shows the same: +0.10 and +1.52.

**Reading:** both stages fail, and the readout bounds what better addressing could give.
1. **Addressing is near uniform.**
   - The learned content score does prefer the earlier name: +0.56 over the other keys at 100k, +0.19 at 10k.
   - But with about 100 keys that is worth 0.01 of attention mass above uniform.
   - The name key is never the top-scoring key.
   - 85-90% of the mass goes across sentences in general, which is the dilution behind Q1's +0.25.
2. **The readout cannot turn a perfect read into the name.**
   - Even the oracle read (a = 1) leaves every name above 1 bit. It averages 6.9 to 7.6 bits, far above
     the ST transformers' 4.4 to 4.9.
   - The untied 100k readout gets worse with a pure name read (+0.56 against ST). Its best partial oracle
     gains only 0.19 bits.
   - An identity-specific signal exists: 1.3 to 1.4 bits at 100k, between the right name and a wrong one.
     It is small against the 2 to 3 bits the transformers recover.
   - The soft-tied 10k readout decodes it best: the oracle gains −1.18 bits. That agrees with NAME-RECALL
     10k: tying is what gives the readout a copy direction.
3. **In-distribution, the same blocks use their reads as context summaries, not as copies.** Forcing the
   read onto an earlier same-sentence occurrence makes prediction worse.
   - Identity-specific recall within a sentence (NAME-RECALL) is a small effect on top of a contextual read.
   - It is not a copy mechanism that cross-sentence context could feed.

**The most important failure mode:**
- A sentence-trained block has no way to put weight on one remote key. Its softmax spreads over every
  candidate, so the read becomes a story-wide average.
- Even if addressing were perfect, its untied readout cannot decode the read as "say this word again."
- Better addressing alone would buy at most about 0.2 to 0.45 bits on these names at 100k (1.2 with a
  tied readout at 10k).

## Limitations

- **Out of distribution by construction.** Nothing here estimates what BC-ST or U-ST, fitted in ST, would
  do (STORY-CONTEXT-001, gated).
  - The degradation in Q1 is the cost of an untrained input distribution: more keys, cross-sentence bands
    and START queries with keys.
  - It is not evidence that Q-LM cannot use context.
- **The forced-attention oracle replaces the read.** It is an upper bound on addressing only under the
  current readout and state. A readout fitted on such reads could do better.
- **"Failure" uses an arbitrary threshold** (cost ≥ 4 bits) for the taxonomy. The continuous costs are the
  primary numbers.
- **Name metrics:**
  - The lexicon contains the flagged "the", which is excluded in every row here.
  - Name rows are lexicon-defined: 714 tokens on select and 433 on dev.
  - Distance buckets under 100 tokens are descriptive.
  - The "names, earlier sentence" count here (714, the last mention in an earlier sentence) differs from
    the interim's 735 (`name_earlier_sentence`, which includes names also mentioned earlier in the same
    sentence).
- **Identity control on class a:** this control targets non-name words with a random name. It is only a
  rough reference there.
- **Story-end token:** not used. The sentence-trained readouts have no class for it.
- **HMM carry-over:** tested only with the saved HMM, which was trained on sentences, and with zero roles
  at sentence starts. A story-trained HMM was not tried: no fitting was done tonight.
- **Select reuse:** select was consulted for every reading. Dev 0-999 replicates the main contrasts in
  sign and size.
