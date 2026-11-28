# QLM-BLOCK-001 S3.0: conjunction rules (plan revision 3)

**Base.** S2-multi's fitted signed decoder (word and class heads), frozen.

**Selection.** One weight per rule, fitted on development 3000-3999 (10,858 positions); the gain
is held-out bits on 4000-4999 (13,135 positions; base 4.0831). Counts come from all 100,000
training sentences: 24.4 million (key, next token) entries over 8 rules.

**Checks.**
- Each rule's feature matches an independent dense formula to 3.6e-15.
- The sparse-normaliser utility matches the full softmax to 6.4e-07 (float32 offsets).
- The full native decoder with all 8 rules matches the dense path: distribution 1.1e-13,
  fitted weights 5.8e-13.

## Selection: no rule passes

Held-out gain in bits per token (positive is better).

| rule | S2's smoothing (β = 1) | Witten-Bell |
|---|---:|---:|
| (role(a), a) | -0.0000 | +0.0006 |
| (role(a), b) | -0.0007 | -0.0001 |
| (class(a), b) | -0.0009 | -0.0013 |
| (a, class(b)) | +0.0007 | -0.0006 |
| (a, role(b)) | -0.0002 | -0.0017 |
| (role(a), role(b)) | -0.0013 | -0.0005 |
| (a, b, distance band) | -0.0012 | -0.0010 |
| (class(b1), class(b2)) | +0.0000 | -0.0000 |

- **The threshold is 0.003 bits; nothing comes close.**
- **The best joint pair** (β = 1) is (role(a), b) + (a, class(b)) at +0.0013, with synergy
  +0.0014 over their separate gains. It is real interaction, but far below the threshold.
- **The estimator is not the cause.** Under Witten-Bell the fitted weights roughly double
  (0.03-0.06 to 0.12-0.14), but the gains stay null.

**Reading.** Counted conjunctions of words, classes, roles and reads carry no prediction
information that the 24-feature signed decoder (18 composite context keys, 4 class models, the
5-gram, and S2's (a, b) reads) does not already have. The context keys already condition on
class and word histories, and S2's read feature is already a word-pair conjunction.

**Not tested by this.** Whether the rules help *generation*. Today's decoder results show that
prediction and generation reliability can disagree: positive-only decoding predicts worse and
breaks less. An exploratory generation arm with all 8 rules is run, labelled as not passing
selection.

## Exploratory generation arm: all 8 rules (did not pass selection)

A full native refit on dev 0-999, with per-bucket weights, scored on the select split and with
1,000 generated sentences.

| arm | bits per token | positions 5+ | novel-context breaks [95%] | novelty | quality proxy |
|---|---:|---:|---:|---:|---:|
| S2-multi | 3.9558 | 3.7084 | 20.5% [18.9, 22.1] | 20% | 5.064 |
| S2-multi + all 8 rules | 3.9500 | 3.6945 | 20.4% [18.7, 22.0] | 20% | 5.059 |

- **Generation is unchanged.**
- **Prediction gains a little: 0.006 bits overall and 0.014 at positions 5+,** held out. The
  selection, which fitted one global weight per rule on 10,858 positions, did not detect it.
  The selection procedure was underpowered for gains of this size (per-bucket and joint
  weights find them), and that is recorded as a limitation.
- **Conclusion for S3.0.** Counted conjunctions over identities, classes and roles carry a
  little prediction information and none that helps generation. The next step moves to the
  representation itself (`docs/qlm-embed-001-plan.md`).
