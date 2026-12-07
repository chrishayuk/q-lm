# Port plan: exact-context count memory and entity consistency (ARCH-014/015/018)

**Status:** research prototype in q-lm (`v6/ngram.py`, `v6/ngram5.py`, `v6/entcons.py`), qualified as the 2026-12-07
candidate `kn5ll-ent`. These are parity references for a port to the qlm engine. Nothing is ported yet.

## What the mechanism is (AGENTS.md: corpus statistics, graph operations, log-linear prediction)
1. **Count memory.**
   - **Data:** interpolated Kneser-Ney (one discount D = 0.75) over the model's own training text, on the engine's
     token ids, with END between sentences.
   - **Orders:** 1–5. Order 5 uses raw counts; lower orders use continuation counts, the number of distinct left
     extensions.
   - **Distribution:** p_count(·|c) = Σ over matched orders of max(n − D, 0)/N + (D·types/N)·p_lower. This is an
     exact-context graph lookup, with no learned representation.
2. **Mixture with the block's story-corrected log-probs.** log p = (1 − w)·log p_QLM + w·log p_count − log Z, with
   w = 0.3.
   - w is chosen on dev: the bAbI validation split must stay within 3 pp of base on each task; within that, the best
     held-out TinyStories.
   - Geometric, not linear: a linear mixture lets the counts' context-free preferences override QLM whenever QLM's mass
     on the options is small.
3. **Entity consistency.** log-linear terms g_new·[name(x) ∧ x not in the document] + g_old·[name(x) ∧ x in the
   document], active once the document has a completed sentence.
   - name(x): at least 2% of x's train-text occurrences follow "named", and x occurs at least 20 times. This is data,
     not a list.
   - g_new = −1.77 and g_old = +0.12, fitted by maximum likelihood on TinyStories dev.

## Where it goes in the engine
- **`qlm-block`, a new module `exact/` (not a crate):**
  - `ExactMemory` holds per-order sorted rows (context key u64, next token u32, count u32) and the dense continuation
    unigram.
  - `dist(context: &[u32]) -> Vec<f64>` does the KN interpolation.
  - Context keys: up to 4 tokens packed exactly at 14 bits; longer contexts with the polynomial hash of
    `v6/ngramh.py`.
- **`StorySession::next_log_probs`:** after the story correction, mix with `ExactMemory::dist(last 4 tokens)` and add the
  entity terms. The coefficients (w, g_new, g_old) are recorded with their provenance, as the story coefficients are.
- **Format (`qlm-format`):** the tables travel as checkpoint arrays, with the sha256 of the source text and token ids in
  the manifest.

## Costs
- **Memory:** about 7.5M rows. At 16 bytes per row that is about 120 MB at order 5, and about 60 MB at order 4 (−0.04
  bits).
- **Time per token:** four binary searches plus sparse updates of one dense V-vector (V = 8,527). This is negligible
  next to the readout. The Python prototype already runs at the baseline's speed (819 against 798 tok/s on BENCH).
- **Build:** under a minute from train.txt in numpy.

## Parity tests to write
- `dist` against `v6/ngram5.py:NGram5.dist` on 1,000 random contexts (max abs diff < 1e-12; sums to 1).
- Mixture and entity terms against `v6/entcons.py:EntBackend` over 500 TinyStories dev positions.
- Hash keys against `v6/ngramh.py:ctxkey`.
