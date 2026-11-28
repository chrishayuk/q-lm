# QLM-LINGUISTIC-001 plan: measuring linguistic competence directly

Written before any result. It follows QLM-BLOCK-001's dissection.

**Why.** At 100,000 sentences, an attention-only 1-layer transformer predicts real text worse
than Q-LM S0 (4.184 against 4.024 bits per token on the select split), yet generates clearly
more typical sentences (5.04 against 5.69 on the judge). Per-token loss does not measure
sentence construction, and the judge is itself a transformer. We need measures of competence
that need neither.

## Measures

| measure | what | status |
|---|---|---|
| **Minimal-pair accuracy** | each model's own sentence probability: does it prefer the grammatical member? Accuracy and mean margin (bits) | built here |
| **Dependency-distance accuracy** | agreement with an opposite-number distractor at increasing distance | built here (inside the minimal pairs) |
| **Valid sentence rate** | the fraction of generated sequences that are grammatical, complete, intelligible, consistent and not degenerate | needs human reference labels first |
| **Coherence survival** | how far generation stays well-formed, from fixed real prefixes, with correct early endings kept apart from failures | needs labels; then automated proxies are checked against them |
| bits per token, judge loss, diversity, termination | supporting | existing |

The measures are not combined into one score. Each architectural change is read by which
capabilities it moves.

## Minimal pairs (`tools/minimal_pairs.py`, fixed before scoring)

**Built from TinyStories vocabulary only,** so the test is of grammar, not coverage. Every word
is in `data-ts/vocab.txt`. They are generated deterministically from templates; correct and
incorrect differ by one word.

| phenomenon | correct / incorrect | dependency |
|---|---|---|
| agreement, adjacent | the dog is happy . / the dog are happy . (and plural subjects, was/were) | 1 |
| agreement, across a prepositional phrase, opposite-number distractor | the dog near the trees is happy . / ... are ... | 4 |
| agreement, across a relative clause, opposite-number distractor | the dog that played with the cats in the garden is happy . / ... are ... | 9 |
| has / have | the dog has a ball . / the dog have a ball . (and plural) | 1 |
| verb form after "wanted to" | she wanted to play . / she wanted to played . | 1 |
| pronoun case after "gave" | he gave her a ball . / he gave she a ball . | 1 |

**Scoring:**
- each sentence's total log2 probability, END included (both members have the same length);
- Q-LM's probabilities come from `composite.py --dump`, with the pairs placed in the scored
  rows of a dedicated data directory (`data-ts-mp`) whose fit rows are real development
  sentences;
- the transformers score the same sentences directly;
- **reported:** accuracy and mean margin per phenomenon, and agreement accuracy by
  dependency distance.

**Models, at 100,000 sentences:** Q-LM S0, S1-static and S1; the Llama embeddings-only,
FFN-only, attention-only and full 1-layer models; and the 4-layer model.

**Questions:**
1. Does Q-LM's local window fail as the agreement dependency grows, where attention does not?
2. Do the HMM's roles (number, measured in BLOCK-001) carry agreement across distractors?
3. Which capability does each later block stage (S2, S3) move?

## Valid sentence rate and coherence survival (planned)

- **A blind set:** generated sequences from Q-LM S0, S1, the attention-only and the full
  1-layer transformer, plus real sentences, shuffled. Each is labelled valid or not by the five
  criteria, by a person who does not see the source. The key is kept apart.
- **Coherence survival:** from fixed real prefixes (the first three words of held-out
  sentences), the length at which a continuation stops being well-formed. Ending correctly is
  kept apart from failing.
- Automated proxies (the judge, parsers) are adopted only where they agree with the labels.

## Where the code lives

- The datasets and runners live in `q-lm`.
- Generic pair scoring and aggregation can move into `qlm-metrics` once their shape is
  settled.
