# Computation over contextual state (ARCH-039 to ARCH-046), 2026-12-07 15:28 to 17:28

**Starting point:** reference candidate ov-st-mix4em (contextual state, EM-fitted read, QA in pre-training, open
vocabulary).

**Goal:** the language-to-computation interface. Quantities read from text become state; the model learns when to
operate, which operation and which operands; a supplied primitive executes; the result is expressed through the
ordinary language interface.

## 1. Mechanisms

**Quantity state (v6/numop.py).** Every quantity mention becomes a record with:
- its value: digits, with decimals and thousands separators, or a numeral word read through a small *supplied*
  lexicon (one…ninety, hundred, dozen, twice, half, double; "x percent" = x/100);
- its sentence (the event that states or changes it);
- its unit (the next content word).

The operands come from the current question frame, the text after the last "question :" label. Quantities from
few-shot examples and earlier documents are therefore not operands.

**Operations (the supplied ALU primitive) and successive computation.** The candidate derivations are:
- depth 0: a record itself;
- depth 1: + − × ÷ over an ordered pair of records;
- depth 2: a depth-1 result, from a beam of the 20 best, combined with one more record.

Execution is exact arithmetic, a *supplied* primitive.

**Learned selection.** P(derivation) is a softmax over θ·φ, where φ are explicit feature conjunctions:
- the operation with the words of the question and of each operand's sentence, and with their k-means corpus-embedding
  classes (for unseen words);
- operand roles: in the question; unit matching the question's "how many X"; entity binding (the operand sentence's
  subject equals the question's entity); same entity across operands; order;
- word-free plausibility: integer result, sign (with or without a story context), and how many stated quantities stay
  unused.

θ is fitted by **maximising the marginal likelihood of the final answer only**. The derivation is latent, and no
operation labels are supplied. The fit is local gradient ascent of a log-linear model with latent variables: about 1 minute on 8,000 short
documents.

**Independent quantitative corpus (v6/numcorpus.py).** It has 11 event families (gain, loss, transfer, total, groups,
share, times, compare, difference, price, rate), two-step problems and bare arithmetic. It also contains irrelevant
quantities (45% of documents), because real text states quantities a question doesn't use. Names and things are
QLM's own, there is no benchmark text, and dev uses disjoint phrasings, names and things.

**The operation read (v6/numread.py).** It is wired into the language model as an exact mixture of two sequence
models:

  P(next) = (1 − λ(ctx)) P_model(next) + λ(ctx) P_value(next)

- The value's digits are a base word or spelled through the open-vocabulary channel. Inside a spelled number the
  numeric component keeps its posterior weight. A negative value is two words, "-" and its magnitude, with the
  posterior carried across the words.
- λ is **learned by counting**. The key is (the last two words, the first two words of the latest question). A hit
  means the next word is a number **derivable from the current quantity state**, i.e. computing would have helped,
  just as the state read's hits are re-mentions.
- The counts come from the whole pre-training text in proportion (346k story lines), the QA corpus and the numeric
  corpus.
- Counting any following number as a hit (the first version) made the gate fire on "lily had …" in stories and cost
  +0.0022 bits. With derivable hits it changes no position in 400 held-out story lines.

**The Boolean read (v6/boolread.py).** Membership and equality over the contextual state of v6/state.py.
- **Comparison (supplied).** For the entity a question mentions, its slot values of the same kind as a question word
  are compared: corpus-embedding cosine ≥ 0.4, and the most recent value decides. The outcome is match, mismatch or
  unknown.
- **Learned.** P(answer word | outcome) is counted by running the model's own state over an independent yes/no corpus
  built from TinyStories facts, with bAbI's names, rooms and frame held out. The result is match → yes 75 / no 2,
  mismatch → yes 13 / no 60, unknown about 50/50. The gate is counted as for the operation read.
- No operands (no entity with state): the read offers nothing.

**Post-answer end.** After a read's answer, the answer line ends. The weight is counted from the 8,716 corpus answer
lines that end right after the answer.

## 2. Oracle decomposition (dev; benchmark TRAIN splits only, never test items)

Coverage, i.e. whether the gold answer is reachable by derivations over the question's quantities (depth 0 / 1 / 2 /
3 / unreachable):
- GSM8K train: 5.5 / 10.9 / 20.5 / 8.5 / 54.6%;
- SVAMP train: 4.9 / 77.7 / 15.0 / – / 2.4%.

| failure type (SVAMP train, depth-1 failures of the first selector) | finding |
|---|---|
| operation wrong | 431 of 483 failures (op_ok 52) |
| supplying the gold operation | recovers 167 |
| supplying the gold operands | recovers 38 |
| cause | object nouns ("dollars") predicted the operation in the narrow corpus |
| fix | exclude the shared counted things from operation cues; diversify verbs and objects |

Accuracy by oracle depth (selector arch043):
- GSM8K train: depth 1 11/109, depth 2 3/205, depth 3 0/85;
- SVAMP train: depth 1 132/544, depth 2 3/105.

So **two-step selection is the GSM8K bottleneck.**

## 3. Development path (selector top-1; dev = held-out-phrasing corpus dev; transfer = TRAIN splits)

| step | corpus dev | SVAMP-train | GSM8K-train |
|---|---|---|---|
| first selector | 65.7 | 9.1 | 1.7 |
| + irrelevant quantities | 55.7 | 11.1 | 2.2 |
| + units excluded from operation cues, diverse verbs | 61.5 | 13.1 | 2.5 |
| + dense bilinear embedding features (negative) | 62.5 | 12.9 | 1.5 |
| compositional multi-step corpus (ARCH-041; negative for transfer) | 13.5–21.7 (its own dev) | 10.7–11.9 | 1.0–2.0 |
| depth-3 search (negative) | | 9.6 | 1.0 |
| + entity binding features | 65.2 | 10.7–12.0 | 1.3–1.7 |
| **+ word-free plausibility (frozen in nr3-em)** | 61.5 | **20.4** | **2.3** |
| same code, four corpus samples (variance) | | 12.7–18.4 | 1.4–2.3 |
| union of the four samples | 57.0 | 13.6 | 1.7 |

**Transfer varies with the corpus sample** (about ±3 points on SVAMP-train). nr3-em's selector was a favourable draw.

## 4. Frozen candidates and before/after (each scored once, test splits)

| benchmark | ov-st-mix4em | nr3-em (operation read) | nr6-em (+ Boolean read, signed values) | **nr7-em** (nr6 + frame fix) |
|---|---|---|---|---|
| GSM8K (1,319, flexible extract) | 0 | **1.36%** (18) | 1.14% (15) | 1.29% (17) |
| SVAMP (300) | 0 | **18.7%** | 16.0% | 17.3% |
| Exact arithmetic (mean of 10) | 0 | 70.4% | 70.4% | **90.2%** |
| standard bAbI (500) | 18.0 | 18.0 | **34.0** | inherited from nr6 (the frame fix touches only numeric reads) |
| LAMBADA full | 4.5 | 4.5 | 4.5 | as nr6 (identical language model positions) |
| bAbI-where 1/2/3 full | 79.7 / 69.9 / 39.7 | identical | identical | as nr6 |
| ARC-Easy full | 26.8 | 26.7 | 26.7 | as nr6 |
| TinyStories smoke ppl | 19.6 | 19.6 | 19.7 | as nr6 |
| CLUTRR / PrOntoQA smoke | 5.6 / 54 | same | same | as nr6 |
| throughput (tokens/s) | 729 | 681 | 684 | as nr6 |

**Isolation.** nr7-em's fix (the question frame ends at "?", as in training) was found while diagnosing nr6-em's
subtraction TEST result. nr7-em is therefore not blind to it. This is disclosed in qlm-bench ISOLATION.md. The fix
was checked on dev only.

**The candidates are not tied on GSM8K and SVAMP.** The differences between them are within sampling error:
- GSM8K 15–18 items of 1,319, se about 0.3 points;
- SVAMP se about 2.2 points.

**Recommended:** nr7-em.
- Arithmetic 90.2: every addition, subtraction and multiplication subtask 100%. 1dc (parenthesised three
  operations, symbols instead of words) is 2%.
- bAbI 34.0, GSM8K 1.3, SVAMP 17.3, with language modelling, retrieval and binding preserved.

Arithmetic for nr3-em by subtask:
- addition 2–5 digits: 100%;
- two-digit multiplication: 100%;
- subtraction: about 50%, because negative results were not expressible in nr3-em (fixed in nr6-em);
- 1dc (parenthesised three operations): 1.5%.

**GSM8K decomposition (nr3-em, per item; nr7-em: number generated 90.1%, first number grounded 64.1%, correct 1.29%):**

| measure | rate |
|---|---|
| gold integer | 100% |
| expressible (open vocabulary) | 100% |
| derivable within depth 2 from the question's quantities | 41.0% |
| gold literally in the question | 6.4% |
| a number generated | 88.4% |
| first generated number is grounded (derivable from the question's quantities) | 61.0% |
| correct | 1.36% |

The bottleneck is operation and operand selection (41% reachable, 1.4% chosen), not expression or execution.

**Generation:** with nr6-em, free story generation on 31 fresh prompts (devprompts-v2 rows 256–287) is
token-identical to ov-st-mix4em. The reads are silent in narrative. Generation quality is therefore that of
ov-st-mix4em in the same (scoring) coefficients.

**Language modelling:** over 400 held-out story lines, nr3-em changes no position; nr6-em changes 0.52 nats in all
(two dialogue positions where a question about a known entity precedes a quote).

## 5. Training cost, memory, inference
- **Training:** the selector takes about 1 minute (8,000 documents, 6 epochs, pure Python). The operation gate counts
  take 50 s and the Boolean counts 37 s, both over the whole pre-training text.
- **Data:** the corpora are 8,000 numeric documents and 716 yes/no documents.
- **Memory (corrected at the consolidation checkpoint; the earlier "about 8 MB" was wrong):** the selector is small (a 14 KB npz), but the gate tables hold 1.04 M (operation read) and 0.72 M (Boolean read) count keys: 34.6 MB and 20.6 MB as pickles, **351 MB and 202 MB as Python dicts**. Measured peak RSS per benchmark process: nr7-em 1.64–1.75 GB against ov-st-mix4em 1.02–1.09 GB, i.e. about **+0.65 GB**. The native engine port (PR #61) holds the same tables in 37.5 MB with identical λ on every key.
- **Inference:** the read is computed only where the gate opens (question answer positions). Throughput is 681
  against 729 tokens/s on the smoke suite.

## 6. Negative results (preserved)
- Dense bilinear operation features over corpus embeddings: no gain.
- The compositional simulated multi-step corpus (ARCH-041) is learnable in-domain (21.7% on its held-out phrasings),
  but adds no transfer.
- Depth-3 search over the same scorer is worse (more distractors).
- Union training over corpus samples is no better than single samples.
- A gate whose hits are any following number fires in stories (+0.0022 bits).
- A Boolean comparison by exact k-means class misses "kitchen" against "bedroom" (different classes, cosine 0.63).
- Counting (bAbI 7) is not addressed: objects held need an event transition (take/drop), not a stated quantity.

## 7. Deficiencies and next direction
- **Selecting two-step derivations** is the GSM8K limit: 41% reachable, 1.4% chosen. Transfer from the independent
  corpus is limited by phrasing breadth and varies with the sample.
  - Next: learn per-sentence state transitions (which entity, which operation) with the derivation as a sequence of
    transitions, fitted by EM over latent transition labels. Mine operation cues from natural quantitative text
    instead of templates.
- **Counting and event transitions** (bAbI 7, 8): the state needs take/drop transitions on collections.
- **The scoring/generation coefficient split** is not resolved. These candidates use one configuration
  (ov-st-mix4em's scoring coefficients) for every benchmark and for generation. Its free-generation horizon is
  −0.87 ± 0.24 sentences against the best generation configuration, which needs the engine's generation
  coefficients.
- **Supplied pieces, to be learned later:** the numeral lexicon, the cosine threshold of the comparison, and
  exact-arithmetic execution (the engine's qlm-alu is the natural home).

## 8. Last dev experiments (16:50–16:56; dev only, not in any frozen candidate)

| experiment | GSM8K-train (by depth 0/1/2) | SVAMP-train (depth 1 / 2) |
|---|---|---|
| corpus with 28% two-step (seed C) | 2/10/1 of 55/109/205 | 122/544, 2/105 |
| corpus with 60% two-step | 3/3/5 | 106/544, 11/105 |
| + depth × question-word features (ARCH-047), 28% | 0/11/4 | 85/544, 2/105 (negative) |
| + depth × question-word features, 60% | 2/5/3 | 109/544, 7/105 |

- **The depth prior is corpus-driven.** More two-step data trades one-step for two-step accuracy. Reading the
  required depth from question words does not help.
- **In-context adaptation (ARCH-048).** Two local marginal-likelihood passes on k demonstrations (question, final
  answer) in the prompt, starting from the pre-trained θ:
  - SVAMP-train: 20.0 → **23.3%** (k = 5, n = 300);
  - GSM8K-train: 2.5 → 1.0 / 2.0% (k = 5 / 8; negative). Most demonstrations are beyond depth 2, and those reachable
    by accident mislead.
  - **Next:** GSM8K's demonstrations show their intermediate computations ("16 * 3 = 48"). Reading them as supervision
    of the derivation itself, not just the final answer, is the natural next mechanism. It is in-context information,
    not benchmark training.

## 10. Consolidation checkpoint (evening): confirmations and the corrected GSM8K decomposition

**Fresh arithmetic confirmation** (qlm-bench `data/fresh/arithmetic-s20261207.jsonl`: 2,000 new items from the public
distribution, public items excluded, scored once per candidate, logged in ISOLATION.md):

| candidate | public test | fresh |
|---|---|---|
| nr6-em (frozen revision 75b5411) | 70.4% | 70.9% (subtraction 48.5–52%) |
| nr7-em | 90.2% | **90.5%** (all nine single-operation subtasks 100%, 1dc 5.0%) |

The frame fix's effect replicates on data it was not informed by. nr7-em's standard bAbI (500), measured directly
rather than inherited: 34.0%.

**GSM8K decomposition, corrected** (`tools/gsm_decompose.py`, nr7-em test outputs; `docs/results/gsm-decomp-nr7-em.json`).
Corrections: lm-eval writes one sample record per answer filter, so the earlier counts saw every item twice (rates were
unaffected); quantities are now the read's own records (digits and numeral words) with a repeated value counted once;
grounding is split by depth; correct answers are classified by the most probable derivation of the frozen selector that
gives the gold value, against the gold solution's annotated steps.

| measure (1,319 items) | rate |
|---|---|
| gold reachable within depth 2, distinct quantities | 53.8% (709) |
| same, every mention a separate operand (the earlier way) | 56.7% (748) |
| (earlier figure, digits only) | (41.0%) |
| gold is a stated quantity | 7.6% |
| a number generated | 90.1% |
| first number: a copied quantity / depth 1 / depth 2 / not derivable | 11.8% / 55.1% / 14.9% / 8.2% |
| correct (flexible extract) | 1.29% (17) |

The 17 correct answers: 2 copy a stated quantity; 3 are the gold computation; 1 is the gold computation re-associated
(3·5·3); about 9 are a different derivation that happens to give the gold value (for example the gold 3·7·4/12 = 7
reached as 3 + 4); 2 have gold steps that are not plain binary operations. **Genuinely correct computations: about 4 of
1,319 (≈0.3%).** The 1.29% overstates computational ability; reports should quote both.

**SVAMP, same classification** (gold equations): 52 correct; 49 are the gold computation, 3 another route, none
copies. SVAMP's 17.3% is genuine computation (16.3% as gold). By gold depth: one operation 48/217 (22.1%), two
operations 4/83 (4.8%). The two-step limit is the same as on GSM8K; GSM8K's one-step items are too few to carry it.

## 11. Sequential-state window (20:46–22:46): ARCH-050 sequential transitions, ARCH-051 collection state

All development on dev splits (GSM8K/SVAMP TRAIN, the numeric corpus dev set, bAbI VALIDATION). Oracle fits on disjoint
parts of the TRAIN splits are diagnostics only: no candidate uses them.

**Is sequential reading enough?** Reachability of the gold answer from the stated quantities:

| | free expression search (depth ≤3) | left-to-right accumulator chain (≤4 steps) |
|---|---|---|
| SVAMP-train (700) | 97.6% | 95.7% |
| GSM8K-train (600) | 59.7% | 51.3% |

Reading in order costs little coverage. GSM8K's remaining ~40% needs quantities that are not stated (unit conversions such
as 60 minutes, repeated application, inverse relations), not deeper search.

**Where one-step selection fails** (SVAMP-train, 545 one-operation items, the frozen nr7 selector): correct 22%; right
operands with the wrong operation 36% (gold − chosen as + 64 times, gold ÷ as × 38); wrong operands 14%; both 15%; a
spurious two-step answer 11%. The operation, not the composition, is the main SVAMP error.

**ARCH-050: sequential state transitions** (`v6/seqstate.py`). The problem is read in order; every quantity is an event
with a latent transition (open a register, or + − × ÷ on an existing register, both operand orders); the question reads a
register or combines two. Log-linear over local features (the event sentence's words and classes, the words next to the
number, register entity/unit match, and register-history word overlap with the event or question: "binding" features),
fitted by marginal likelihood of the answer (exact enumeration / beam); the chosen sequence is the trace, e.g.
`R0=36(noah,buttons); R0=36-8=28; R1=3(kate,pencils); answer R0=28`.

| trained on the authored corpus (legitimate) | numeric corpus dev | SVAMP-train | GSM8K-train |
|---|---|---|---|
| nr7 selector (expression ranking) | 57.3% | 18.0% | 3.2% |
| sequential transitions | **73.0%** | 13.7% | 1.7% |
| product of the two (best weight per set) | 75.2% | 18.0% (any weight > 0 lowers it) | 3.2% |

Better in-distribution, worse in transfer. **Oracle (diagnostic): fitted on in-domain natural problems**, answer only:

| | SVAMP: fit 500 train, score 200 held-out train | GSM8K: fit 3,000 train, score 500 disjoint train |
|---|---|---|
| nr7 selector mechanism | **55.0%** | 4.2% |
| sequential transitions | 40.0% → 43.0% with binding features | 3.4% |
| + intermediate supervision (paths must pass through the worked solution's values) | · | 3.0% |
| + constrained gold search during training | · | 3.0% (training-set fit 13%) |

Two different bottlenecks:
1. **SVAMP: the training language.** Both mechanisms reach 40–55% when the operation cues come from natural problems; the
   authored corpus's language does not transfer (18%). The selector class is adequate; the data is not.
2. **GSM8K: the mechanism's knowledge and structure.** Even in-domain, with step supervision and no search error, the
   models do not fit their own training problems (13%). Traces show why: unstated constants (minutes per hour), one
   quantity applied repeatedly ("20 more each week" for four weeks), inverse relations ("twice as many girls as boys;
   250 students" needs total ÷ 3) and wrong subjects ("if", "how"). Ranking or sequencing operations over stated
   quantities cannot express these.

**ARCH-051: collection state** (`v6/collread.py`, candidate **cr1-em**). Per-entity item sets (the supplied mechanism);
each sentence is an event whose type (add / remove / give / none) is latent, with P(type | verb) learned by EM from an
authored corpus with count answers only (names, items, places not bAbI's). EM recovers: took / picked up / got / grabbed
→ add 0.97–0.99; dropped / put down / discarded / left → remove 0.91–0.93; gave / handed / passed → give 0.94–0.96;
verbs never seen with an item are excluded (a first version let "went back" make "back" an item). A counted gate (key:
last two words + the question's first three words, backing off to its first two) and a counted post-answer end.
bAbI VALIDATION, 50 per task: task 7 (counting) 0 → **36/50**; tasks 1, 2, 6, 8 identical to nr7-em. Numeric dev:
GSM8K/SVAMP-train and own arithmetic identical; own corpus dev 64 → 62.

**cr1-em benchmark (scored once, frozen 21:57):** bAbI 25/task test 37.4% (nr7-em 34.0; only task 7 changed, 0 → 17/25);
GSM8K 1.29% flexible (=); SVAMP 17.0% (17.3, one item); arithmetic pinned 90.2 / fresh 90.5 (=); free generation
token-identical to nr7-em on 25 of 26 probes (the one difference is a counting question, now answered "none").
The task choice was informed by nr7-em's per-task test aggregates (disclosed in ISOLATION.md).
