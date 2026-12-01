# QLM-NAME-RECALL-003: does a readout tied to the word vectors decode the name the read carries?

**Status:** DRAFT 2026-12-01, revised after the research session's review (items a–f), not frozen. It is frozen after the research session's review and before
any tied or untied 100k model is evaluated on name-recall cases. It needs the penalised readout's
qualification first (below).

**Background:**
- NAME-RECALL-002 (`docs/results/name-recall-002.md`) on BC-100k found that perfect routing gives
  little identity-specific recall. Reading the name's own word vector (A2 = A3a) gives S +0.437
  [+0.004, +0.905]. An oracle read aligned with the readout's read block (A3b) gives +4.692. The
  read channel has headroom. 002 could not tell whether identity is missing from the static value
  or present but poorly decoded.
- The overnight exploration (`docs/results/overnight-2026-12-01.md`, EXPLORATORY) found that soft
  tying helps on retrieval-eligible tokens. Soft tying pulls the readout's read block W_R towards
  βEᵀ, so a read word is decoded as that word. At 1k it gains −0.054 (U) and −0.073 (BC) bits
  against an untied fit with the same penalty, and −0.055 and −0.075 against a shuffled prior. At
  10k it gains −0.013 (BC). Overall it is neutral.
- That is evidence about tokens in general, not about names. This experiment asks the name
  question directly.

**Question:** with the static values held fixed, does tying the readout to the word vectors turn a
correctly routed read of an earlier name into identity-specific recall of that name?

- If it does, identity is present in the static value and the untied readout decodes it poorly.
- If it doesn't, the static value (or this read channel) is the limit, and the next mechanism is a
  learned value.

## Prerequisites (the research session's)

1. **The penalised readout is qualified at 100k** under a separate registered 100k qualification
   protocol, which states its own λ_w and λ_b rule.
   - That protocol does not exist yet.
   - Today's 100k run (2026-12-01) is exploratory: it chose λ_w = 1e-6 from {1e-5, 1e-6, 3e-7}, with
     λ_b fixed at 1e-5, and does not satisfy this prerequisite.
   - 003 is not evaluated on any name-recall case until that qualification is complete.
2. **Three 100k models, identical except for the readout:**
   - **untied:** the qualified penalised untied BC-100k, with β fixed at 0 and the same λ_t on the
     read block as the tied model (the overnight "untied, same penalty" control). When λ_t = λ_w it
     is the plain penalised readout;
     - The tie term **replaces** the read block's L2 penalty; it is not added to it. The penalty is
       Σ_r λ_r/2 ‖W_r − β P_r‖² over the rows, with P zero on the current-word block, so the read
       block's λ is λ_t, not λ_w + λ_t.
     - That is why the untied model at β = 0 equals the plain penalised readout when λ_t = λ_w.
   - **tied:** the same attention, with the soft-tie prior β Eᵀ on the read block and β free;
   - **shuffled:** the same attention, with the prior's columns permuted among the seen words, β free.
     - "Seen" means the word occurs as a target at least once in the readout's fitting rows.
     - The permutation is `np.random.default_rng(4).permutation(seen)`, as in the overnight control.
     - Unseen columns are left unchanged.
     - The seen set is written to the output table before any case is evaluated.

   Attention (M, qb) is the qualified penalised untied BC-100k's, shared by all three readouts and
   never re-learned for a readout, because re-learning would confound H1 and H3. The embeddings and
   the values are held fixed and shared as well, so every difference between the models is in the
   readout.
   - A tied model with attention re-learned for it (the "tied cooperative" fit) may be reported as a
     descriptive arm. It is not part of any registered contrast.
3. **The tie strength λ_t (and β) is chosen on dev bits by the qualified rule.**
   - The grid includes at least {1, 3} × λ_w.
   - λ_t is never chosen on name-recall cases.
   - The untied and shuffled models use the chosen λ_t.
4. **The readout's fitting rows are stated, and each name's count in them is reported.**
   - The readouts are fitted either on the full 100k sentences or on the 15k fitting subset.
   - Whichever is used, the number of times each development and confirmation name occurs as a
     target in those rows is written to the output table before any case is evaluated.
5. **Each checkpoint loads in `qlm block probe`,** and `inspect` records its id. Each one reproduces
   its recorded select bits through the engine.

## Arms (per model; inference only, through `qlm block probe` as in 002)

| arm | change | depends on |
|---|---|---|
| A0 | none: the model as fitted | the whole frame, the model |
| A2 | forced routing: weight 1 on the earlier name's position (equal to A3a) | the query word, the name, the model |
| A3b | oracle read along W_R[:, N], scaled to ‖e_N‖ | the query word, the name, the model |

**Checks (all must pass):**
- the CLI's logit parts equal an independent numpy recomputation from each checkpoint's arrays, to
  within the CLI's printed precision (5e-7);
- A2 equals A3a exactly;
- the untied model's A0 is recomputed independently.

## Measures (as NAME-RECALL-001/002)

- **Specific boost** S = read(N) − mean read(other names), averaged over (frame, name), with a 95%
  bootstrap over names (frames averaged within a name; 10,000 resamples, seed 0).
  - S is a difference of logits within one model, so it is a log-odds ratio and can be compared
    across models.
- Top-name rate and mean p(N) with the read.
- Each model's overall select bits and retrieval-eligible bits, from the qualification.
  - These keep a recall gain from being read as a general gain.

**Readout-seen names.** A name that never occurs as a target in the readout's fitting rows makes
H1 mechanical and H3 zero:
- the untied model gives it the collapsed column shared by every unseen word;
- the tied model gives it a column near β e_N;
- the shuffle permutes only seen words, so it leaves that column alone.

So:
- **the registered contrasts use only names seen in the readout's fitting rows** (at least one target
  occurrence);
- unseen names are reported separately and descriptively;
- the number of readout-seen names with fewer than 5 target occurrences is reported, with the H1 and
  H3 contrasts restricted to them as a descriptive line. Rare names are where tying should matter
  most;
- if fewer than 20 confirmation names are seen, the confirmation is reported as underpowered and no
  contrast on it counts.

**Counting rule:** unchanged from 001 and 002. A contrast counts if its interval excludes 0 and its
mean is at least 0.25 logits.

## Registered contrasts (paired over names)

- **H1 (primary):** S_tied(A2) − S_untied(A2). Does tying decode the routed name?
- **H2:** S_tied(A0) − S_untied(A0). Does it reach natural routing?
- **H3 (control):** S_tied(A2) − S_shuffled(A2). Is it the aligned identity that helps, or the
  prior's scale?
- **Descriptive only:** A3b − A2 for each model. How much of the read channel's headroom remains.
  - Under tying, W_R ≈ β Eᵀ, so the oracle direction W_R[:, N] and the name's own vector e_N
    nearly coincide, and A3b − A2 shrinks mechanically.
  - A smaller A3b − A2 in the tied model is therefore not evidence of better decoding by itself.

## Interpretation, registered in advance

| H1 | H3 | H2 | reading |
|---|---|---|---|
| counts | counts | counts | identity is present in the static value, and tying lets the readout decode it, under real routing too |
| counts | counts | fails | tying decodes the name when routing is perfect, but natural routing (5–12% of the weight in 001) limits it. Addressing and routing become the next bottleneck |
| counts | fails | any | the gain is not specific to aligned identity (the prior's scale or the penalty). No conclusion about decoding |
| fails | any | any | under this readout family, the static value does not deliver identity. The next mechanism is a learned value |

**Not claimed under any outcome:**
- that more than one block or layer is necessary or unnecessary;
- any general improvement in bits.

## Cases

**Development:** NAME-RECALL-001's 270 cases (the 54 lexicon names × frames F1–F5, all ending in the
query word "named"). They were seen on a different model (BC-100k, early-stopped readout) and are
used for development: harness checks and reading the arms.

**Confirmation (sealed).** NAME-RECALL-002's confirmation was a design error. With the route forced, a
one-block model's prediction depends only on (query word, name, model), so fresh frames with the same
names and query word reproduced the development numbers exactly. This confirmation changes all three
inputs that A2 and A3b depend on:

- **Fresh names (54):**
  - lola ann jenny kate jim abigail joey george sandy mandy peter cindy annie ella rachel frank jimmy
    lila buzzy beth julie clara mike tina jerry maria tommy tony lulu danny james jacky gary emmy leo
    mimi hannah lilly bobo dave ellie betty katie abby millie betsy tilly toby julia froggy spidey
    kayla kelly milly
  - **Rule:** alphabetic tokens following "named" or "called" at least 3 times in train.txt[:100000];
    in the vocabulary; not in the 57-entry lexicon (`data-ts/story001/lexicons.json`).
  - **Excluded before any run:**
    - function words: out her a for his to it him them mrs an;
    - names that are also common words: tweet red buzz sunny rose bun bubbles whiskers snowy brownie
      chirpy buddy mark bill.
  - They are rarer than the development names: 14 to a few hundred occurrences, against at least 44.
    That is a known difference, reported, not corrected.
- **Fresh frames with new query words:**

| frame | query word | text |
|---|---|---|
| C1 | called | there was a bunny called X who lived in a hole , and one day the bunny called |
| C2 | called | a little bird called X sang every morning , so the bird called |
| C3 | then | X found a shiny shell on the beach , and then |
| C4 | then | X and her mom baked a cake , and then |
| C5 | named | the old dog named X slept by the fire , while the old dog named |

- C5 keeps "named" with fresh names, so its A2 differs from development through the name alone.
- After "then", the name is one of many plausible next words. S still measures the read's push on N
  against the other names.

**The confirmation runs once,** after H1–H3 are read on development, unchanged. It is reported:
- per query word;
- for all five frames together;
- for C3 and C4 (query "then") separately.

## Outputs

- `v6/namerecall003.py` (CONFIRM=1 for the sealed run);
- `docs/tables/namerecall003{,-confirm}.{json,log}`;
- `docs/results/name-recall-003.md`.

## Limits (known in advance)

- One attention (BC-100k's), held fixed.
- Single-sentence frames.
- Static values only.
- The tie strength comes from the qualification and is not tuned for names.
- If the readouts are fitted on the 15k subset, rarer fresh names may be unseen in the readout
  and fall out of the registered contrasts.
