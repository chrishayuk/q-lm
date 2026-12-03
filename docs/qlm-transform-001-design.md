# QLM-TRANSFORM-001: contextual transformation after the read (DESIGN DRAFT)

**Status: DESIGN (2026-12-03), amended after the advisor's review the same evening (see "Amendments"). Stage 1 (10k) is approved and registered: `docs/qlm-transform-001-stage1-protocol.md`. M4 is dropped from the active queue (stage 0, section 4; negative result kept).** Stage 0
diagnostics are approved and run (`docs/results/transform-001-stage0.md`). No model has been fitted, and nothing here is
registered. Each stage's protocol is
registered before that stage runs. The 10k screens are cheap and stay within the standing rules. Any 100k workload
needs the user's explicit approval. confirm5 stays sealed.

## Question

Attention now finds and reads information well:

- the BCh addressing;
- the embedding read r;
- the attended role read K4;
- cooperative learning of the addressing, which stopped at one round (COOP-ATTN-001).

The readout is log-linear in the state x = [e; r; H1; K4]. So it can only add evidence from each column. It cannot
derive a quantity that depends on a **combination** of columns: "this role, read in this context, predicts that". In
a transformer, the FFN does that job. At 100k it is worth 0.50 bits with one head and 0.22 with four
(`docs/tables/block-001-tf-L1-*-ablations.txt`).

**Which statistically learned transformation of the state recovers part of that, and does it improve sentence
construction as well as prediction?**

## What has already been tried (survey of the repository, 2026-12-03; numbers on select)

| mechanism | scale | result | source |
|---|---|---|---|
| e ⊙ r (T1) and its matched-count control r ⊙ r (T1q) | 10k | null overall: T1 − T1q +0.004 [−0.008, +0.016]. T1 helps retrieval-eligible tokens (−0.083) and hurts novel bigrams (+0.115). λ was not re-chosen | `docs/results/ctx-2026-12-01.md` |
| T2 outer products, T3/T3s random ReLU | 10k | T2 was not run (budget). T3/T3s are excluded (AGENTS.md) | same |
| learned tanh gates on the read (G1/G2); read normalisation (N1/N2) | 1k | negative: G1 +0.069 [+0.059, +0.080]. The gates got around the L2 penalty, and once normalised they were not chosen | `integrate-1k.json` |
| shared ReLU corrections (SI/SV) | 1k | null; excluded as a shallow network | `shared-1k.json` |
| **k-means key-value memory on [e; r] (F3 vs F1)** | 1k / 10k / 100k | **−0.045 / −0.170 / −0.139**. At 100k it saves 0.140 against the transformer FFN's 0.222 on retrieval: a shortfall of +0.082 [+0.062, +0.104]. Without the read (F2 vs F0) it saves only 0.020. A 40k readout made F3 another −0.126 better | `docs/results/block-parity-001-{primary,controls}.md` |
| working-graph conjunctions (BC) | 100k, lexical line | +0.013 (small; not on retrieved tokens) | `docs/results-qlm-working-graph-003*.md` |
| class-conditioned signed decoder | 100k, lexical line | class signed 3.9615 vs S0 3.9832 | `docs/results-qlm-block-001-decoders.md` |
| HMM role features (H1, K4): features, not transforms | 10k, 100k | the largest contextual gains: H1 −0.105 (10k); K4 −0.031 more at 100k | `ctx10k-roles.json`, night-2026-12-03 |

**Lessons the records support:**

1. **The only transformation with a recorded gain is a statistical memory conditioned on the state** (F3).
   It works on top of the read, not without it. It has **never been tried on the role-enriched state** [e; r; H1; K4].
2. **Multiplicative gates on the read overfit** by getting around the penalty. Avoid free multiplicative
   parameters.
3. **Element-wise e ⊙ r trades novel bigrams for retrieval.** A transformation has to be read by population, not
   only overall.
4. **The readout's budget is a confound as large as the effects.** 15k → 30k moved H1+K4 by −0.077, and 40k moved F3
   by −0.126. A weak readout once reversed F3's sign. Every arm needs the same readout split and penalty choice.
5. **Minimal pairs don't separate models** (68-74% for all of them). Generation has to be measured with GEN-BIND and
   the J1 proxy.

## Frozen base and cells

- **Frozen base:** FR, COOP-ATTN-001's cooperative attention plus readout refit, at each scale:
  - 10k: `runs/explore/coop10k-FR-{p,W}.npy` (select 5.0130). On the case-insensitive disk these files are listed as
    `coop10k-Fr-*`, but they hold FR: they are identical to `coop10k-C-*`, since round 2 was not kept;
  - 100k: `ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR` (select 4.4106; native, qualified).
- **The attention is frozen** in every arm: one block, one attention channel. Only the transformation and the readout
  are learned.
- **Screens run at 10k:** d 32, the 10k HMM, readout split 10k. Only the stage-2 winner goes to 100k, with approval.
- Every choice is made on dev 0-999. Select is read once per stage, for all arms together.

## Candidate mechanisms (all permitted by AGENTS.md: statistics, clustering, log-linear, explicit conjunctions)

| id | mechanism | why | learned by |
|---|---|---|---|
| **M1** | **state-keyed statistical memory.** F3's k-means key-value memory, keyed on the full state [e; r; H1; K4] (or [r; K4]). Values: the mean residual target distribution of each centroid's training positions, projected to d. The read is soft top-k. | the only recorded positive, never tried on roles | k-means (Lloyd) and class-conditional means; the readout is refitted |
| **M2** | **sparse role conjunctions.** Indicator features for (top HMM state of the current word) × (top HMM state of the read). Pairs are kept by training count and PPMI with the target. Optionally projected to 32 dimensions by the SVD of the pair-by-target PPMI. | "this role, read in this context": the combination the readout cannot form | counts, PPMI and SVD; the readout is refitted |
| **M3** | **conditional readout.** A log-linear readout with offsets per discrete context class. The class is the current word's top HMM state (K = 257 HMM states; the "-50" in the HMM file names is not the state count), or (state, read state). Rows are soft-tied to the shared readout. | a statistical "expert" selected by the state, with no learned gate | the penalised grouped readout, with tying |
| **M4** | **role forecast.** (post(cur) · A) P, the HMM's predicted next-role distribution, as a block | grammar-like next-structure evidence from the statistical grammar the model already has (the HMM) | none (derived from the fitted HMM) |
| M5 | working-graph conjunctions over the read (qlm-wgraph) | small positive in the lexical line | deferred to after M1-M4 |
| M6 | latent-state transitions (a story-level state updated by the read) | persistent entity and event state | deferred; needs its own design |

`qlm-grammar` (the French Q-systems grammar) does not apply to TinyStories. The statistical grammar mechanism already
present is the HMM, which M4 uses. No hand-coded grammar is used.

## Controls (each candidate is compared with all of these)

- **C0: the frozen FR.**
- **CR: readout-only refit of FR,** with the same readout split, penalty search and iteration rule as the candidate.
  At 10k and 100k, COOP-ATTN-001 showed this refit returns FR (0 iterations). It is still run.
- **CC: feature-capacity control.** The same number of added inputs with the information removed:
  - M1: the centroid assignments permuted among positions of the same current word;
  - M2: conjunction pairs permuted (same counts, wrong pairing);
  - M3: context classes assigned by a random hash of the current word, with matched class sizes;
  - M4: the forecast taken from a shuffled transition matrix.
- **Penalty choice:** the readout penalty on the new rows is chosen on dev for each arm, from the same grid. This
  answers the "λ was not re-chosen" gap of T1.

## Measures

**Prediction:**
- dev and select bits;
- the paired story-bootstrap contrast against C0 and against CC;
- populations: retrieval-eligible, novel bigrams, unseen and common vocabulary, positions ≤ 4 and > 4.

A candidate counts only if it beats CC as well as C0, and does not lose novel bigrams. Lesson 3 is the reason.

**Generalisation:**
- the train–dev gap;
- the share of the gain on novel bigrams and on rare contexts.

**Generation** (GEN-BIND, 121 prompts × 8 samples, common random numbers; with and without the story memory):
- J1 bits;
- pronoun agreement;
- name recall;
- repeated bigrams;
- ST coherence gain;
- `tools/gen_breaks.py` sentence breaks.

Prediction and generation have diverged before (the 30k readout gained 0.08 bits at story level with unchanged J1), so
**generation is a co-primary reading.**

## Stages

0. **Diagnostics (no training; minutes).** On FR at 10k and 100k (dev):
   - Where is FR's remaining loss, by population?
   - The **conjunction headroom** for each candidate key. For each discrete context (current state, read state), how
     much lower is the empirical conditional entropy of the target than FR's loss on those positions? This is
     measured on a train/dev split of the counts.
   - This ranks M1-M4 before anything is fitted.
1. **10k screens** (each about minutes to 1 h on 4 cores; run one at a time; protocol registered first):
   - M1-M4 against C0, CR and the matching CC;
   - dev selects the penalty and the variant;
   - select is read once for all arms.
2. **10k combination and generation:**
   - the best one or two mechanisms together;
   - GEN-BIND on both cells' generations.
3. **100k (approval needed):**
   - the stage-2 winner on the FR checkpoint, with the same controls;
   - a native engine port only after a positive 100k result. `qlm-block`'s stage pipeline already has a transform
     slot: `memory.rs` (the F2/F3 memory).

## Amendments (2026-12-03, after the advisor's review; these govern where they differ from the text above)

1. **Order.** M1 (state-keyed memory) first, on F3's record. M2 (sparse conjunctions) second, as a distinct
   mechanism for deriving new evidence from combinations. Stage 0's measured headroom may reorder these; any reordering
   is reported with its numbers.
2. **M3 accounting.** For each conditional-readout arm, report its parameter count, storage, the penalty and the
   effective capacity (the number of class-specific rows that move by more than the tying tolerance). The CC control
   (hashed classes, matched sizes) has the same parameter count.
3. **M4 controls.** H1 = hP and M4 = hAP are both linear maps of the same posterior h, so [H1; M4] W = h(PW1 + APW2).
   M4 is compared with: wider-H1 (the SVD components P drops), the full posterior h, and a forecast through a shuffled
   transition matrix. Only a gain beyond wider-H1 and full-h can be read as anticipation rather than recovery of
   information lost in the projection.
4. **With and without attention, separately.** Every mechanism is also measured on the attention-free state [e; H1]
   (as F2 was against F3). The transformer's FFN is worth 1.076 bits without attention and 0.50 / 0.22 after one /
   four heads: different responsibilities, reported separately, never added.
5. **Causal controls.** Every control is a function of the current word and earlier words only. Permutations are
   among positions sharing a causal group (same current word, same HMM state), never conditioned on the target.
6. **Diagnostics are held-out.** Headroom is measured as held-out predictive cross-entropy with smoothing and backoff
   (cross-fitted on two halves of dev 0-999). It is not described as an upper bound; empirical conditional entropy is
   not used as one.
7. **Generation acceptance criteria are registered before fitting**, in the stage-1 protocol: paired comparisons
   (common random numbers) against C0 and the arm's CC on J1 bits, pronoun agreement, name recall, repeated bigrams
   and ST coherence gain, with story-bootstrap intervals over prompts, and a stated direction for "improves",
   "unchanged" and "worse".
8. **Blinded samples.** Each stage writes human-readable sentence and story samples from C0 and each arm, with the arm
   labels replaced by random codes kept in a separate key file.
9. **Cost.** Each arm reports training wall time, added parameter count, storage and inference cost per token, not
   only the number of added input columns.

Direction is unchanged: one block, one attention channel; attention optimisation is not reopened unless a
transformation result gives a specific reason.

## Exclusions (AGENTS.md)

No:
- neural FFN or MLP;
- random-feature ReLU layer;
- learned affine-plus-activation hidden layer;
- free multiplicative gate on the read;
- end-to-end backpropagation;
- hand-coded grammar;
- distillation;
- second attention block or channel.

Every mechanism's mathematics and learning procedure are documented in its script's docstring and in the stage
protocol.
