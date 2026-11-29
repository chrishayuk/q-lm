# QLM-ATTENTION-GAP-001: results at 10k (main arms and addendum B; C and D pending)

**Protocol:** `docs/qlm-attention-gap-001-protocol.md`, including revision 1 (the warm start) and
the interpretation constraints.

**Model:** F1-10k, with Q-LM's own embedding, values and addressing scores. Every arm gets the same
FBLOCK readout refit.

**Data:**
- reported on select (dev 1000-2999, 25,865 tokens), a development result;
- every choice and the early stopping on dev 0-999;
- confirm5 sealed.

**The transformer reference:** the one-head attention-only transformer
`llama-L1-nomlp-H1-sel-10000-s1`, re-run with eager attention and qualified to 1.1e-5 bits per
token against its own dump.

**Tables:** `docs/tables/attngap-10k.{json,log}`.

## Result

| arm | addressing | weighting | select | − K0 [95% story bootstrap] | counts |
|---|---|---|---|---|---|
| K0 | Q-LM | damped s/(Σs + 1), positive top-4 | 5.4790 | — | — |
| **N-unit** | Q-LM | s/Σs, same nodes | 5.3959 | −0.0831 [−0.0944, −0.0721] | yes |
| **N-soft** | Q-LM | softmax over every candidate, τ = 0.0189 (fixed rule) | **5.3595** | −0.1195 [−0.1325, −0.1068] | yes |
| U-tf | transformer head | the head's raw weights over candidates | 5.3418 | −0.1372 [−0.1576, −0.1174] | yes |
| U-tf-unit | transformer head | the same, renormalised to unit mass | 5.3223 | −0.1566 [−0.1755, −0.1384] | yes |
| U-tf-top4 | transformer head | the head's top 4, raw weights | 5.3506 | −0.1284 [−0.1462, −0.1104] | yes |

- U-tf-top4 − U-tf = +0.0088 [+0.0005, +0.0166]; it does not count.
- **References:** TF-ATT-1 scores 5.410 (3-seed mean; seed 1 is 5.468); TF-ATT-4 scores 5.202.

**Refit outcomes:** every arm ended by early stopping on dev 0-999, at iterations 50-80. None
exhausted the iteration budget or failed numerically. Warm-start read-block factors were
0.054-0.140.

## By position (arm − K0)

| arm | 0-1 | 2-4 | 5-9 | 10+ |
|---|---|---|---|---|
| N-unit | −0.053 | −0.206 | −0.086 | +0.002 |
| N-soft | −0.044 | −0.280 | −0.108 | −0.045 |
| U-tf | −0.048 | −0.310 | −0.099 | −0.090 |
| U-tf-unit | −0.047 | −0.294 | −0.151 | −0.113 |
| U-tf-top4 | −0.043 | −0.314 | −0.104 | −0.054 |

## The diagnostics (select, from section A)

| band | head's mass: START / self / earlier words | head's entropy over earlier words | Q-LM reads, mass | top-1 agreement: Q-LM / recency / random | head's earlier-word mass on the chosen nodes: Q-LM / recency / random |
|---|---|---|---|---|---|
| 2-4 | 0.13 / 0.54 / 0.33 | 0.63 | 1.26, 0.024 | 0.53 / 0.74 / 0.62 | 0.67 / 1.00 / 1.00 |
| 5-9 | 0.10 / 0.42 / 0.48 | 1.97 | 3.11, 0.056 | 0.20 / 0.36 / 0.18 | 0.57 / 0.78 / 0.73 |
| 10+ | 0.06 / 0.35 / 0.59 | 2.96 | 3.88, 0.078 | 0.12 / 0.28 / 0.08 | 0.36 / 0.46 / 0.33 |

Q-LM's candidate scores are compressed: the pooled within-position sd is 0.0189.

## Readings (per the protocol and its constraints)

1. **Normalisation and selection limit Q-LM.** Both N-unit and N-soft count.
   - With Q-LM's *own* scores, values and readout, the dense softmax scores 5.3595, 0.120 better
     than the matched baseline. That is below TF-ATT-1's 3-seed mean (5.410) by 0.050, as a
     development result.
   - The damping term (the "+1") and the positive top-4 selection were discarding useful
     information.
2. **The head's addressing finds more useful nodes for Q-LM's own values** (U-tf counts), but at
   positions 2-9 most of the benefit is reached by better weighting of Q-LM's own scores.
   - U-tf − N-soft is −0.018 overall. That contrast was not pre-registered, so it is descriptive.
3. **Where addressing still matters: positions 10+.** There N-soft gains −0.045, against −0.090
   to −0.113 for the head's routes. This matches the low agreement at 10+ (12%, below recency's
   28%). Q-LM's learned relevance is weakest for distant context.
4. **Four of the head's reads are almost enough** (U-tf-top4 − U-tf does not count). The head's
   benefit is mostly in *which* nodes it picks, not in reading many.
5. **Q-LM's values and readout support strong prediction.** Through the head's routes, they beat
   the transformer that produced those routes (5.342 against seed 1's 5.468). This is a cross-model
   diagnostic from one seed, not an independent model.

## Addendum B: node selection at Q-LM's own slot counts and damped weights

Read count, total weight and the candidate set are held fixed; only which nodes fill the slots
changes. Tables: `docs/tables/attngap-10k-b.{json,log}`.

| arm | select | − K0 [95%] | counts | 10+ |
|---|---|---|---|---|
| K0 (Q-LM's learned addressing) | 5.4790 | — | — | — |
| M-recency | 5.4905 | +0.0115 [+0.0045, +0.0186] | no | −0.018 |
| M-tf (the head's top picks) | 5.5009 | +0.0219 [+0.0136, +0.0305] | no | +0.020 |
| M-random | 5.5297 | +0.0508 [+0.0424, +0.0599] | **yes (worse)** | +0.057 |

M-tf − M-recency = +0.0104; it does not count.

**Readings:**
- **Q-LM's learned addressing selects useful nodes.** Random selection is worse by 0.051, and
  that counts. Neither recency nor the transformer head's choice of nodes improves on it at fixed
  weights.
- **This corrects reading 3 above.** The transformer-route arms (U-tf) change nodes and weights
  together. B shows that the head's *node choice alone* does not help at Q-LM's weights. U-tf's
  gain came mainly from the head's weights: dense, at unit scale. The position-10+ difference
  between U-tf and N-soft is therefore not evidence that Q-LM picks the wrong distant nodes. What
  remains open is the interaction between addressing and weighting (whether the head's nodes help
  under dense weighting), which no arm isolates.
- **Descriptive:** at positions 10+, recency is 0.018 better than Q-LM's selection, the only band
  where it is.

**Overall, so far:** combining (weighting, normalisation) is the dominant limitation. Relevance
(addressing) works, but the damped positive rule wasted it.

## Caveats

- **Positions 0-1 have no reads**, yet every arm improves there by about 0.045 against K0. That
  is a refit effect: the readout couples differently when the read block is informative. It
  accounts for about 0.007 of each overall gain (15% of tokens) and changes no reading.
- **Development results.** The comparison with the transformer is against its own 3-seed fit.
  Q-LM is deterministic. Confirmation, more transformer seeds for the route arms, and 100k are
  outstanding.
- **τ was set by a fixed rule.** It was not tuned; tuning could change N-soft either way.

## Next (registered)

- Addendum B (matched selection: recency, random, head) is running.
- Addendum C separates weighting, positivity and density, and tests self and START. It waits for
  B.
