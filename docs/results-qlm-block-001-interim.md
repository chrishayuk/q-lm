# QLM-BLOCK-001 interim results

Plan: `docs/qlm-block-001-plan.md`, revisions 1 and 2. Sentence-level (no story components),
10,000 training sentences, select split.

## S1: contextual roles

**The roles.**
- An HMM with 256 states, initialised from v2's first class model, plus an end state.
- Trained by Baum-Welch: 10 iterations in Python (`v5/hmm.py`), then 40 with the native
  engine (`v5/hmm_continue.py`, parity to 1e-12).
- Dev 0–999 fell from 6.266 to 5.940 bits per token, flattening after about 30 iterations
  (`docs/tables/block-001-s1-hmm-10k*.txt`).
- It is added to the model as a component (`composite.py --hmm`).

| arm | all | 0–1 | 2–4 | 5+ |
|---|---:|---:|---:|---:|
| S0: v2 sentence-level (mixture) | 4.9595 | 5.5915 | 4.9559 | 4.8019 |
| S1-static: S0 + a fifth static class model (256 classes) | 4.9558 | 5.5927 | 4.9520 | 4.7971 |
| **S1: S0 + the HMM** | **4.9417** | **5.5633** | **4.9410** | **4.7857** |
| S1 − S1-static | −0.0141 | −0.0294 | −0.0110 | −0.0114 |

- **The contextual-grouping control passes.** The HMM adds 0.0141 more than a static class
  model of the same size, added the same way.
- **The gain reaches every position band, including 5 and beyond.** Every story-memory
  component before it helped only at sentence starts.
- **Limit:** the arms differ in more than whether the roles are contextual. The HMM is a
  sequence model trained by EM; a class model is a trigram over hard classes. This shows
  that the HMM's soft, contextual roles help; it does not isolate which of its properties
  does.
- Tables: `docs/tables/block-001-s1-10k.txt`, `block-001-s1static-10k.txt`.

## S4a: signed decoding

**S0+S4a.** The fitted weights are signed in every position bucket: 20 of 23 components
negative at position 0, 1 at positions 1 and 2, 12 to 15 at positions 3 to 5, and 6 in 5+.
- Negative weights alone are not useful suppression; correlated components can produce
  them.

**Held-out result** (`docs/tables/block-001-s0-s4a-10k.txt`):

| arm | all | 0–1 | 2–4 | 5+ |
|---|---:|---:|---:|---:|
| S0, mixture | 4.9595 | 5.5915 | 4.9559 | 4.8019 |
| S0+S4a, signed log-linear | 4.9630 | 5.6031 | 4.9644 | 4.8014 |

- **Signed component-level decoding alone does not help:** +0.0034 overall, worse at
  sentence starts, and neutral at positions 5 and beyond (−0.0005).
- The weights fit the fit split better and do not carry over, which suggests mild
  overfitting: 161 unregularised weights on 1,000 sentences.
- **The weakness is not mainly how the existing components are combined.** The gap needs
  new representations (as S1 adds), not a better combiner.
- **S4b (feature-level maximum entropy) is not tested by this.** There, individual features
  argue for or against specific tokens.
- The native signed decoder (engine DESIGN) is deferred unless S1+S4a or S4b shows a gain.
- S1+S4a is **pending**.

## Still to run

S2 (local addressing), S3 (transformation), the contextual-representation criterion (the
same word's role distributions across contexts), the grammar probes, and 100,000 sentences.
