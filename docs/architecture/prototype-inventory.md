# Prototype inventory: q-lm Python against the qlm engine (2026-12-02)

Every Python file in `v5/`, `v6/` and `tools/`: what it is, which mechanism it implements or exercises, and which
module of the engine (`qlm`, `~/chris-source/qlm`, checked against main a7755e3) implements that mechanism now.
AGENTS.md ("Architecture and code placement") asks each prototype's docstring to name that module; each file
now ends its module docstring with a `Prototype status:` line carrying the same information, and
`tools/check_arch.py` fails if one is missing. Nothing was moved; recorded commands still run as recorded.

How the engine column was established: the Python bindings (`crates/qlm-python/src/*.rs`) map each `qlm.*` name to
its crate (`BlockModel` to `qlm-block::model`, `ReadGraph` to `qlm-block::fit::values`, `AttentionStep` and `attn_queries`
to `qlm-block::fit::attention`, `linear_*` to `qlm-block::readout::linear`, `Hmm` to `qlm-block::hmm`, `Decoder` to
`qlm-wgraph::decoder`, `LiftTable`/`Program`/`Graph` to `qlm-wgraph`); the CLI's `qlm block generate|explain|probe`
is `qlm-cli::block`; and each crate's module documentation names its Python reference. For harnesses the column
lists the engine modules the file calls, directly or through `v6/native.py`, `v6/pread.py` or `v6/qexp.py`.

## Summary

132 files: 29 mechanism prototype, 56 experiment harness, 22 analysis or report, 13 comparator or judge (neural, evaluation only), 7 shared utility, 5 data preparation.

**Ported, with the Python file that is the parity reference:**

| mechanism | engine module | reference | parity check |
|---|---|---|---|
| weighted attention read and local attention credit through a frozen readout | `qlm-block::fit::attention` (`qlm.AttentionStep`) | `v6/lcurve.py` | `v6/native.py` install check; `tools/engine_parity.py`; `v6/check_native_path.py` |
| FBLOCK inference: band addressing, routing, weighted read, key-value memory, linear readout | `qlm-block` (`model`, `address`, `attention`, `route`, `read`, `memory`, `readout`) | `v6/fblock.py`, `v6/t2r1.py` (matched slots) | engine `python/tests/test_block_parity.py` |
| penalised, grouped and soft-tied readout objective and gradient | `qlm-block::readout::linear` | `v6/pread.py` (full-vocabulary tied values from `v6/explore_tie.py`) | `v6/check_native_grouped.py`, `v6/check_tied_grouped.py`, `v6/check_precond.py` |
| HMM forward pass and Baum-Welch | `qlm-block::hmm` (`qlm.Hmm`) | `v5/hmm.py` | engine `python/tests/test_hmm_parity.py`; `tools/engine_parity.py` |
| role block (occurrence role H1, static role K2) | `qlm-block::role` (a second HMM forward filter: review P4) | `v6/ctx10k.py` | `v6/derive_ctx.py`, `v6/derive_ctx100k.py` |
| signed log-linear decoder | `qlm-wgraph::decoder` (`qlm.Decoder`) | `v5/loglinear.py` | `v5/test_decode_parity.py` |
| checkpoints | `qlm-format` | `v6/ckpt.py` (same format, Python writer) | engine `python/tests/test_block_parity.py` loads `ckpt.py` checkpoints; `Checkpoint::open` verifies hashes |
| generation and explanation | `qlm-cli::block` (`generate`, `explain`, `probe`) over `qlm-block::session`/`explain` | none (engine first) | `v6/derive_*.py` check engine scores against recorded ones |
| value tables by graph walk | `qlm-block::fit::values` (`qlm.ReadGraph`) | none (engine first; `v6/rep001.py` is its experiment) | none in q-lm |
| attention configuration (selection, weighting, candidates) | `qlm-block::attention` | none (engine first; `v6/attngap*.py` are its experiments) | `v6/derive_attention.py` |

Corrections to the brief's list: representation learning in the engine (`qlm-block::fit::values`) is the graph walk over
value tables, not PPMI-SVD; the PPMI-SVD embeddings (`v6/embed.py`) are **not ported** (the engine only loads an
embedding matrix). For the readout, only the objective and gradient are native: SciPy's L-BFGS, the grouping of
unseen classes and the lambda search stay in Python (`v6/pread.py`), by the engine's design.

**Porting priority (2026-12-03; superseded 2026-12-05, see "Consolidation update" below).** Native PPMI-SVD
construction (`v6/embed.py`) was named the priority port. The 2026-12-05 consolidation reorders this: the FR story
memory (story counts, PMI triggers, signed class-preserving correction, in-sentence repetition) is ported first as two
general probability operators and a story state, then native statistical representation construction (co-occurrence
counts, PPMI, SVD, k-means) is the next workstream. Unqualified mechanisms still stay in Python.

**Prototyped but not ported** (file in brackets; "excluded" and "archived" follow the AGENTS.md ruling):

- PPMI word embeddings: truncated SVD, NMF, sparse codes (`v6/embed.py`)
- FBLOCK's fitting procedures: ridge baseline map, least-squares relevance, k-means memory keys, Gaussian-discriminant readout (`v6/fblock.py`)
- S2 counted relevance with the back-off read decoder (`v5/s2.py`); its addressing runs as a `qlm-wgraph` operation in `v5/s2joint.py`
- S3 conjunction rewrite rules (`v5/s3.py`)
- E2c v0 block: decayed history state, k-means codebooks (`v6/e2c.py`; superseded by `v6/fblock.py`)
- least-squares fit of bilinear relevance to measured gains (`v6/embaddr.py`; the bilinear form itself is `qlm-block::address`)
- route learning from measured read utility, T2 and T2r1 (`v6/t2.py`, `v6/t2r1.py`; the engine supplies `slot_sweep` and `replay`)
- T3-lite embedding moves from measured interventions (`v6/t3lite.py`)
- read-role values H2/K4 and interaction blocks T1/T1q/T2 (`v6/ctx10k.py`); random-feature arms T3/T3s are excluded and were never run
- contextual addressing, the role-role term rho_q B rho_k (`v6/ctx_addr10k.py`)
- read integration variants and learned tanh gates G1/G2 (`v6/explore_integrate.py`; archived negative result)
- shared ReLU corrections e + A relu(P e) (`v6/explore_shared.py`; excluded)
- per-word addressing, input and value offsets learned with attention (`v6/explore_repr.py`)
- class-shared value corrections over the graph walk (`v6/rep001d.py`)
- story cache (`v6/cache_night.py`), trigger model (`v6/trigger_night.py`), binding variants: max-PMI and recency triggers, pointer read, copy pointer (`v6/bind_night.py`)
- HMM state carried across sentence boundaries (`v6/storyctx_hmm.py`)
- cross-sentence candidate sets ST-noEND, ST-far, ST-prev (`v6/storyctx_pred.py`, numpy only)
- probability-space mixtures of per-token predictions (`v6/structure001.py`)
- attention-step L2 regularisation and the early-stopped readout rule live in Python around the native kernels (`v6/explore_attreg.py`, `v6/qexp.py`)

**Roles that were a judgement call:**

- `v6/story001.py`: listed as a comparator (it runs the transformer ST matching), but it also builds STORY-CONTEXT-001's data split and lexicons (data preparation).
- `v6/role001.py`: the first prototype of occurrence roles as readout inputs, but the engine names `v6/ctx10k.py` as the role block's reference, so `role001.py` is not a parity reference.
- `v6/attnscale.py`: an experiment (ATTENTION-SCALE-001) and the numpy reference of two native checks; the engine's attention reference is `v6/lcurve.py`.
- `v5/s2joint.py`: a harness configuring a `qlm-wgraph` operation rather than a prototype; `qlm-wgraph`'s own reference is `v4/wgraph.py` (outside this inventory).
- `v5/descriptors.py`, `v6/ckpt.py`: shared utilities that define formats the engine consumes (the signed decoder's feature descriptors; the checkpoint format).
- `v6/explore_tie.py` (prototype) and `v6/explore_tie_ctrl.py` (harness): the same tied fit; the first is listed as the prototype.
- `v6/bridge.py`, `v6/bridge_probe.py`, `v6/structure001.py`, `v6/storyctx_pred.py`: harness or analysis; their probes and mixtures are evaluation, not model mechanisms.
- Parity and qualification scripts (`v6/check_*.py`, `tools/engine_parity.py`, `v5/test_decode_parity.py`, `v6/memcompare.py`) are listed as harnesses.

## Mechanism prototype (29)

| file | mechanism(s) | qlm module now | parity reference? | parity check |
|---|---|---|---|---|
| `v5/hmm.py` | HMM contextual roles: Baum-Welch EM by counting, forward posteriors | qlm-block::hmm (qlm.Hmm); the forward filter also in qlm-block::role | yes | engine python/tests/test_hmm_parity.py and tools/engine_parity.py |
| `v5/loglinear.py` | signed component-level log-linear decoder, damped Newton per bucket | qlm-wgraph::decoder (qlm.Decoder) | yes | v5/test_decode_parity.py |
| `v5/s2.py` | S2 content attention: cross-fitted counted relevance R(a, k), damped reads, back-off read decoder | not ported (v5/s2joint.py runs its addressing as a qlm-wgraph lift operation) | no | none |
| `v5/s3.py` | S3 rewrite rules: counted conjunction features on the current node, backed off | not ported | no | none (its own dense reference against its descriptor form) |
| `v6/attnlearn.py` | local attention credit through a frozen readout (dense softmax relevance M, bb), alternating with readout refits | qlm-block::fit::attention (ported from the successor v6/lcurve.py) | no | none (v6/lcurve.py is the reference) |
| `v6/attnlearn2.py` | ATTENTION-LEARN-001's local attention credit with a parameter mask | qlm-block::fit::attention (ported from the successor v6/lcurve.py) | no | none (v6/lcurve.py is the reference) |
| `v6/attnlearn3.py` | local attention credit with query-dependent bands q . qb[band] | qlm-block::fit::attention and qlm-block::address (qb) (ported from the successor v6/lcurve.py) | no | none (v6/lcurve.py is the reference) |
| `v6/attnscale.py` | learned attention at 100k: numpy attend/loss_grad (local attention credit) | qlm-block::fit::attention (reference: v6/lcurve.py); native vocabulary path qlm-block::readout::linear | partial | its loss_grad is the reference of v6/attngrad_bench.py and v6/native_round_check.py |
| `v6/bind_night.py` | binding: max-PMI and recency-weighted triggers, identity pointer-read mixture, learned copy pointer | not ported | no | none |
| `v6/cache_night.py` | story cache: explicit associative memory of earlier story words added to the logits | not ported | no | none |
| `v6/ctx10k.py` | contextual inputs: roles H1 (occurrence), K2 (static), H2/K4 (read roles); T1/T1q/T2 interactions; T3/T3s random features (excluded, never run) | H1, K2: qlm-block::role; the others are not ported | yes (role block) | v6/derive_ctx.py, v6/derive_ctx100k.py |
| `v6/ctx_addr10k.py` | contextual addressing: role-role term rho_q B rho_k in the attention score | not ported | no | none |
| `v6/e2c.py` | E2c v0 block: decayed history state, read embeddings, k-means codebooks decoded by the signed decoder | not ported (superseded by v6/fblock.py) | no | none |
| `v6/embaddr.py` | bilinear feature-addressed relevance [e_a, 1]^T M [e_k, 1], fitted by weighted least squares | bilinear addressing now in qlm-block::address (FBLOCK form); this fit is not ported | no | none |
| `v6/embed.py` | static word embeddings: PPMI with context smoothing, truncated SVD, NMF, sparse codes | not ported (qlm-block::embed only holds a given embedding matrix) | no | none |
| `v6/explore_integrate.py` | read integration: normalised read, read norm, learned tanh gates G1/G2 (archived negative result) | not ported | no | none |
| `v6/explore_repr.py` | per-word addressing, input and value offsets learned by local credit with attention | not ported (qlm-block::fit::values is a different procedure: value tables by graph walk, routes frozen) | no | none |
| `v6/explore_shared.py` | shared ReLU corrections e + A relu(P e) (excluded by AGENTS.md: a shallow neural network) | not ported | no | none |
| `v6/explore_tie.py` | soft read-channel tying: W_R penalised towards beta E^T, full vocabulary | qlm-block::readout::linear (linear_grouped_tied_nll_grad) | partial | its full-vocabulary fits are the reference values of v6/check_tied_grouped.py |
| `v6/fblock.py` | FBLOCK block: band addressing, damped routing, weighted read, k-means memory, linear readout | qlm-block (model and its stage modules); its fitting is not ported | yes | engine python/tests/test_block_parity.py |
| `v6/lcurve.py` | attention step: bilinear band softmax attention, weighted read, local credit via a frozen readout | qlm-block::fit::attention; readout objective qlm-block::readout::linear | yes | v6/native.py, tools/engine_parity.py, v6/check_native_path.py |
| `v6/pread.py` | penalised readout: L2, grouped unseen classes (sqrt(m)), per-row block penalties, soft tying to beta E^T | qlm-block::readout::linear (objective and gradient); L-BFGS, grouping and lambda search stay in Python | yes | v6/check_native_grouped.py, v6/check_tied_grouped.py, v6/check_precond.py |
| `v6/rep001d.py` | class-shared value corrections e_j + u_c(j) by the graph walk | the walk is qlm-block::fit::values (qlm.ReadGraph); the class-shared parameterisation is not ported | no | none |
| `v6/role001.py` | causal HMM occurrence roles as extra readout inputs (early-stopped readout) | qlm-block::role (engine reference: v6/ctx10k.py) | no | none (v6/ctx10k.py is the reference) |
| `v6/storyctx_hmm.py` | HMM forward-state carry-over across sentence boundaries | not ported (qlm-block::role restarts the filter at each sentence) | no | none |
| `v6/t2.py` | T2 route learning from measured read utility (least-squares relevance refit) | not ported (the engine provides slot_sweep/replay in qlm-block::trace) | no | none |
| `v6/t2r1.py` | matched-slot routing and same-slot utility measurement | qlm-block::route (Policy::Matched), qlm-block::trace (slot_sweep, replay); the T2r1 relevance refit is not ported | yes | engine python/tests/test_block_parity.py |
| `v6/t3lite.py` | T3-lite embedding moves from measured interventions through the frozen readout | not ported | no | none |
| `v6/trigger_night.py` | story trigger model: PMI cross-sentence word associations on top of the cache | not ported | no | none |

## Experiment harness (56)

| file | mechanism(s) | qlm module now | parity reference? | parity check |
|---|---|---|---|---|
| `v5/hmm_continue.py` | Baum-Welch training runs on the engine HMM | qlm-block::hmm | no | none |
| `v5/s2joint.py` | S2-joint: S2's relevance run as a working-graph content operation (lift 1 + R) | qlm-wgraph | no | none |
| `v5/s3_select.py` | cross-fitted selection of S3 rules on the signed decoder | qlm-wgraph::decoder | no | none |
| `v5/test_decode_parity.py` | parity check of qlm.Decoder against v5/loglinear.py's dense method | qlm-wgraph::decoder | no | none |
| `v6/attngap.py` | ATTENTION-GAP-001: attention normalisation and utility arms (qlm-block::attention) | qlm-block::model | no | none |
| `v6/attngap_b.py` | ATTENTION-GAP-001 B: matched selection (qlm-block::route) | qlm-block::model | no | none |
| `v6/attngap_c.py` | ATTENTION-GAP-001 C: weighting and candidate sets (qlm-block::attention) | qlm-block::model | no | none |
| `v6/attngap_d.py` | ATTENTION-GAP-001 D: softmax score scale (qlm-block::attention) | qlm-block::model | no | none |
| `v6/attngap_e.py` | ATTENTION-GAP-001 E: E-zero and E-uniform weighting (qlm-block::attention) | qlm-block::model | no | none |
| `v6/attngrad_bench.py` | parity and speed check: native attention-step loss and gradient against v6/attnscale.py's loss_grad | qlm-block::readout::linear | no | none |
| `v6/bridge.py` | SEMANTIC-BRIDGE-001: frozen-base features; logistic probes are evaluation only | qlm-block::model | no | none |
| `v6/check_native_grouped.py` | parity check: native grouped objective against pread.py's Python fit | qlm-block::readout::linear | no | none |
| `v6/check_native_path.py` | check: the native learning path reproduces existing 1k and 10k results | qlm-block::fit::attention, qlm-block::readout::linear | no | none |
| `v6/check_precond.py` | check: row-preconditioned native fit reaches the same optimum | qlm-block::fit::attention, qlm-block::readout::linear | no | none |
| `v6/check_tied_grouped.py` | check: exact grouped tied readout against full-vocabulary tied fits | qlm-block::readout::linear | no | none |
| `v6/context001.py` | CONTEXT-001 stage 1: read budget and prefix window (qlm-block::route, attention) | qlm-block::model | no | none |
| `v6/context002x2.py` | CONTEXT-001 stage 2 x REPRESENTATION-001 | qlm-block::model, qlm-block::fit::values | no | none |
| `v6/day100k.py` | penalised learning rule at 100k | qlm-block::fit::attention, qlm-block::readout::linear | no | none |
| `v6/day100k_ro.py` | 100k readout fitted on more sentences | qlm-block::fit::attention, qlm-block::readout::linear | no | none |
| `v6/day_temp.py` | dev-fitted readout temperature W / T | qlm-block::fit::attention, qlm-block::model, qlm-block::readout::linear | no | none |
| `v6/derive_attention.py` | checkpoint derivation and engine verification | qlm-block::model | no | none |
| `v6/derive_bch40.py` | checkpoint derivation and engine verification | qlm-block::fit::attention, qlm-block::model, qlm-block::readout::linear | no | none |
| `v6/derive_ctx.py` | role-block checkpoints and parity of qlm-block::role with v6/ctx10k.py | qlm-block::fit::attention, qlm-block::model, qlm-cli::block (CLI `qlm block`), qlm-block::readout::linear | no | none |
| `v6/derive_ctx100k.py` | 100k role-block checkpoints and parity of qlm-block::role with v6/ctx10k.py | qlm-block::fit::attention, qlm-block::model, qlm-cli::block (CLI `qlm block`), qlm-block::readout::linear | no | none |
| `v6/derive_ctx_T.py` | dev-fitted temperatures for role-block checkpoints | qlm-block::model | no | none |
| `v6/derive_day.py` | checkpoint derivation and engine verification | qlm-block::model | no | none |
| `v6/derive_learned.py` | checkpoint derivation and engine verification | qlm-block::model | no | none |
| `v6/derive_overnight.py` | checkpoint derivation and engine verification | qlm-block::model | no | none |
| `v6/explore_attreg.py` | regularised attention steps (L2 on M, qb) with the penalised readout | qlm-block::readout::linear | no | none |
| `v6/explore_b10k.py` | distance-only attention under the penalised rule | qlm-block::readout::linear | no | none |
| `v6/explore_blockpen.py` | per-block readout penalties (lam_rows in qlm-block::readout::linear) | qlm-block::readout::linear | no | none |
| `v6/explore_blockpen10k.py` | per-block readout penalties at 10k | qlm-block::readout::linear | no | none |
| `v6/explore_combo.py` | cooperative attention with the block-penalised, soft-tied readout | qlm-block::readout::linear | no | none |
| `v6/explore_coop.py` | cooperative attention learning against a block-penalised readout | qlm-block::readout::linear | no | none |
| `v6/explore_coop_b.py` | cooperative attention learning against a block-penalised readout (rerun) | qlm-block::readout::linear | no | none |
| `v6/explore_es_refit.py` | repeated-refit control for the early-stopped rule | qlm-block::readout::linear | no | none |
| `v6/explore_pen.py` | penalised readout exploration at 1k | qlm-block::readout::linear | no | none |
| `v6/explore_precond.py` | preconditioned collapsed readout fits | qlm-block::readout::linear | no | none |
| `v6/explore_starts.py` | start independence of the penalised readout | qlm-block::readout::linear | no | none |
| `v6/explore_tie10k.py` | soft read-channel tying at 10k | qlm-block::readout::linear | no | none |
| `v6/explore_tie_ctrl.py` | soft-tying controls | qlm-block::readout::linear | no | none |
| `v6/fblock_ckpt.py` | fits v6/fblock.py once and checkpoints it; --qualify-engine | qlm-block::model | no | none |
| `v6/memcompare.py` | qualification: memory semantics v1 against v2 (qlm-block::memory) | qlm-block::model | no | none |
| `v6/namerecall001.py` | NAME-RECALL-001 through `qlm block explain` (qlm-block::explain) | qlm-cli::block (CLI `qlm block`) | no | none |
| `v6/namerecall002.py` | NAME-RECALL-002 through `qlm block probe`, recomputed in numpy | qlm-cli::block (CLI `qlm block`) | no | none |
| `v6/namerecall10k.py` | soft-tied readout identity recall diagnostic | qlm-cli::block (CLI `qlm block`) | no | none |
| `v6/native_round_check.py` | check: one BC-100k round on the native vocabulary path against the recorded run | qlm-block::model, qlm-block::readout::linear | no | none |
| `v6/rep001.py` | REPRESENTATION-001A: value tables by graph walk (qlm-block::fit::values) | qlm-block::model, qlm-block::fit::values | no | none |
| `v6/ro_qual.py` | penalised readout qualification at 10k | qlm-cli::block (CLI `qlm block`), qlm-block::readout::linear | no | none |
| `v6/ro_qual2.py` | penalised readout qualification at 10k on the native path | qlm-block::fit::attention, qlm-cli::block (CLI `qlm block`), qlm-block::readout::linear | no | none |
| `v6/role10k.py` | occurrence roles with the penalised readout on learned attention | qlm-block::fit::attention, qlm-block::model, qlm-block::readout::linear | no | none |
| `v6/storyctx_pred.py` | sentence-trained blocks reading earlier sentences; numpy candidate-set variants (ST-noEND, ST-far, ST-prev) not ported | qlm-block::fit::attention, qlm-block::readout::linear | no | none |
| `v6/tied10k.py` | 10k soft-tied readouts, checkpointed | qlm-block::fit::attention, qlm-block::model, qlm-block::readout::linear | no | none |
| `v6/u100k_refit3.py` | refit-matched uniform-attention control | qlm-block::model, qlm-block::readout::linear | no | none |
| `tools/check_conj_parity.py` | parity check: v2/composite.py's conjunction component against v4/conj.py | none | no | none |
| `tools/engine_parity.py` | engine-build parity: native attention (against v6/lcurve.py), readout bits, qlm.Hmm against v5/hmm.py | qlm-block::fit::attention, qlm-block::readout::linear, qlm-block::hmm | no | none |

## Analysis or report (22)

| file | mechanism(s) | qlm module now | parity reference? | parity check |
|---|---|---|---|---|
| `v5/hmm_probe.py` | diagnostics of the HMM's contextual roles | qlm-block::hmm | no | none |
| `v5/s2_coverage.py` | what S2-joint's attention found, joined with judge break marks | none | no | none |
| `v6/attnlearn_stats.py` | attention statistics per arm | qlm-block::model | no | none |
| `v6/bridge_probe.py` | logistic probes over frozen features (evaluation only) | none | no | none |
| `v6/bridge_summary.py` | summary of v6/bridge.py runs | none | no | none |
| `v6/ctx100k_contrasts.py` | paired contrasts of the 100k role arms | none | no | none |
| `v6/ctx_contrasts.py` | paired contrasts of the 10k contextual arms | none | no | none |
| `v6/ctx_examples.py` | mechanistic examples of the occurrence role | qlm-block::model | no | none |
| `v6/ctx_swap.py` | no-fit role interventions on the H1 readout | qlm-block::model | no | none |
| `v6/day_sharpness.py` | readout sharpness and dispersion | qlm-block::fit::attention, qlm-block::readout::linear | no | none |
| `v6/explore_devsel.py` | does dev predict select | none | no | none |
| `v6/lcurve_unseen.py` | unseen classes and their cost | qlm-block::model | no | none |
| `v6/parity_analysis.py` | BLOCK-PARITY-001 frozen comparisons (reads transformer .pt sizes only) | none | no | none |
| `v6/probe100k.py` | timing probe of the readout objective at 100k | qlm-block::readout::linear | no | none |
| `v6/structure001.py` | cross-fitted probability-space mixtures of per-token predictions (not ported) | none | no | none |
| `v6/t2bound.py` | T2 diagnostic D5c: information against estimation | qlm-block::model | no | none |
| `v6/t2diag.py` | T2 diagnostics D1-D4 on the engine | qlm-block::model | no | none |
| `v6/t2pred.py` | T2 diagnostic D5: what predicts useful routing | qlm-block::model | no | none |
| `v6/tf_seed_compare.py` | Q-LM arms against every transformer seed | none | no | none |
| `tools/check_arch.py` | audit: neural dependencies on the model path; prototype-status tags | none | no | none |
| `tools/check_story_leak.py` | leakage checks of v2/composite.py's story-local components | none | no | none |
| `tools/story_metrics.py` | automatic story measures of generated text | none | no | none |

## Comparator or judge (neural, evaluation only) (13)

| file | mechanism(s) | qlm module now | parity reference? | parity check |
|---|---|---|---|---|
| `v6/gen001.py` | GENERATION-001: Q-LM generation and transformer references, fixed judges | qlm-cli::block (CLI `qlm block`) | no | none |
| `v6/gen_night.py` | matched generation with calibrated temperatures; transformers and judges | qlm-cli::block (CLI `qlm block`) | no | none |
| `v6/gen_temp.py` | matched sampling control; judges J1 and J2 | qlm-cli::block (CLI `qlm block`) | no | none |
| `v6/story001.py` | STORY-CONTEXT-001 data split and transformer readings | none | no | none |
| `v6/story_gen_night.py` | multi-sentence story generation; transformer references | qlm-block::model, qlm-cli::block (CLI `qlm block`) | no | none |
| `v6/tf_cache_night.py` | story cache applied to the transformer references | none | no | none |
| `v6/tf_temp.py` | transformer references' own temperature calibration | none | no | none |
| `v6/tf_trigger_night.py` | story cache and triggers applied to the transformer references | qlm-block::model | no | none |
| `tools/gen_breaks.py` | Llama judge: break marks in generated sentences | none | no | none |
| `tools/gram_proxy.py` | Llama judge: generated-sentence quality proxy | none | no | none |
| `tools/mp_score.py` | minimal-pair scoring; Llama models are comparators | none | no | none |
| `tools/sentence_diag.py` | per-token Q-LM against a sentence-level Llama baseline | none | no | none |
| `tools/tf_ablate.py` | inference-time ablations of a trained Llama baseline | none | no | none |

## Shared utility (7)

| file | mechanism(s) | qlm module now | parity reference? | parity check |
|---|---|---|---|---|
| `v5/descriptors.py` | structured evidence features (5-gram, class models, HMM) for the native signed decoder | qlm-wgraph::decoder | no | none |
| `v6/ckpt.py` | Python writer and reader of the qlm-format checkpoint format (Rust: qlm_format::write, Checkpoint::open) | qlm-format | no | engine python/tests/test_block_parity.py loads its checkpoints |
| `v6/native.py` | installs the native learning path into v6/lcurve.py's definitions, after a parity check | qlm-block::fit::attention, qlm-block::readout::linear | no | its install check against v6/lcurve.py's numpy reference |
| `v6/qexp.py` | engine loader, scoring and the early-stopped readout fit | qlm-block::readout::linear | no | none |
| `v6/splits.py` | sealed evaluation splits (confirm5) | none | no | none |
| `v6/tokdump.py` | per-token select dumps of a checkpoint | qlm-block::model | no | none |
| `v6/xdiag.py` | token populations and story-bootstrap intervals | none | no | none |

## Data preparation (5)

| file | mechanism(s) | qlm module now | parity reference? | parity check |
|---|---|---|---|---|
| `tools/c5_seal.py` | builds and seals confirm5 | none | no | none |
| `tools/minimal_pairs.py` | minimal-pair templates and data-ts-mp layout | none | no | none |
| `tools/sel_prep.py` | builds the selection stories (data-ts-sel) | none | no | none |
| `tools/story_ids.py` | recovers story boundaries for data-ts | none | no | none |
| `tools/ts_prep.py` | data-ts preprocessing for TinyStories stories | none | no | none |

## Consolidation update (2026-12-05)

Reconciled against q-lm `1eddea9` and qlm main `12c9add` (engine inventory: qlm `docs/INVENTORY.md`). 22 Python files
written since 2026-12-02 were missing above; they are listed here with their own `Prototype status:` lines.

**What "FR" is.** Two things carry the name. The 100k FR is COOP-ATTN-001's cooperative attention step plus a readout
refit on the converged 30k-readout H1@3+K4@3 (`v6/coop_attn.py`, COOPCELL=100k; checkpoint
`ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR`, built by `DERIVE_RO=30000 DERIVE_COOP=FR v6/derive_ctx100k_k4.py`; select
4.4106, `docs/results/day-2026-12-03.md` §6-7). The 10k FR (`runs/explore/coop10k-FR-{p,W}.npy`) has no checkpoint;
it is TRANSFORM-001's frozen base. The FR checkpoint holds no story memory: its five fitted parameters
(bc, bs, bt, b2, b_in) are recorded only in `docs/tables/explore/refit-h1k4-ro30k-coopFR-dev256.json` (story-level
select 4.0712, exploratory), and its PMI tables and 64 classes are rebuilt on every run. FR generation
(`v6/gen_model.py`) rebuilds FR's features in numpy.

**Story memory: duplicated implementations (to be replaced by the native port, qlm PRs 3-5).**

| mechanism | copies | in FR? | port |
|---|---|---|---|
| story cache, saturating log(1+n) | `cache_night.py:118`, `trigger_night.py:208`, `bind_night.py:390`, `gen_bind.py:96`, `refit_h1k4.py:88`, `:135` | yes (story arm) | additive logit evidence over a story state |
| PMI triggers | `trigger_night.py:112`, `bind_night.py:245` | yes | additive logit evidence; tables stored sparse in a derived checkpoint |
| signed class-preserving correction (recency, not binding: `night-2026-12-03.md` §6) | `bind_night.py`, `gen_bind.py`, `refit_h1k4.py` (2), `bind_mix.py`, `gen_mix.py` | yes | class-preserving redistribution |
| in-sentence repetition (b_in) | `refit_h1k4.py` only | yes | additive logit evidence |
| 64-class k-means of the embeddings | `bind_night.py:339`, `gen_bind.py:59` | yes (classes of the signed correction) | class map stored in the derived checkpoint |

`v6/refit_h1k4.py` is the parity reference for the port (it states the full formula). The numpy copies stay as
references; the research path moves to the engine once parity holds.

**Deferred (2026-12-05 decision):** M0 dense residual tables (976 MB dense at 10k: investigate sparse or compressed
forms first), M1/M2 (qualification outstanding; Part B select not read), M3 (not implemented), copy pointer (subsumed by
the cache), entity slots (generation regression), statistical mechanism selection (no generation benefit). These are
research prototypes, not architectural components.

**Engine state rebuilt in Python** (counts by regex over v6; categories overlap). The native interfaces exist in Rust
for most of these but were not exposed to Python; qlm PR 2 exposes them:

| state | sites | native |
|---|---|---|
| HMM forward filtering (`v5/hmm.py` `H.forward`) | 22 | `qlm.Hmm.forward`; `qlm-block::role` |
| role projection P from log(A E) by SVD | 16 | none (the engine consumes `*_p`) |
| role normalisation mu, scl | 11 | the engine stores and applies them; not exposed |
| readout logits / softmax | ~15 | objective and gradient native; logits for a given X, W not exposed |
| attended-role attention weights | ~10 | `AttentionStep(values=T).read`; per-pair weights not exposed |
| TRANSFORM key computation | 4 | none (deferred) |

**Inference benchmark.** `tools/bench_inference.py` (2026-12-03) is committed as written. Its run did not complete:
`runs/bench-inference/len-*.txt` hold only its generated input sentences, and `docs/tables/bench-inference.json`
was never written. No inference baseline has been measured; none is reported here.

**Files added since 2026-12-02.**

| file | prototype status |
|---|---|
| `v6/bind_mix.py` | mechanism prototype; joint memory/copy fit and an EM-estimated copy-versus-generate mixture -> not ported; parity: none. |
| `v6/bind_suite.py` | experiment harness; binding diagnostics for the story memory, copy pointer and signed trigger (prototypes in v6/bind_night.py and v6/gen_bind.py, not ported). |
| `v6/coop_attn.py` | mechanism prototype; cooperative attention credit through the augmented (embedding + attended role) value; numpy reference; at 100k the step runs on qlm-block::fit::attention's value table (parity asserted in check). |
| `v6/derive_ctx100k_k4.py` | experiment harness; native checkpoint and parity of qlm-block::role (occurrence + attended blocks) with v6/ctx10k.py arm K4 and v6/gen_model.py; uses qlm-block::fit::attention, qlm-block::model, qlm-block::role. |
| `v6/entity_slots.py` | mechanism prototype; entity slots with attention-attached evidence and PMI pronoun routing -> not ported; parity: none. |
| `v6/gen_bind.py` | experiment harness; generation with the story cache, the learned copy pointer and the signed previous-sentence trigger (prototypes in v6/bind_night.py, not ported); uses qlm-block::fit::attention, qlm-block::readout::linear, qlm-block::hmm through v6/bind_night.py's models. |
| `v6/gen_bind_score.py` | comparator or judge (neural, evaluation only); scores v6/gen_bind.py's generations with J1 and a story-trained transformer judge. |
| `v6/gen_bind_tf.py` | comparator or judge (neural, evaluation only); transformer story-generation controls. |
| `v6/gen_mix.py` | experiment harness; generation with the jointly fitted memory and the learned mechanism selection (prototypes in v6/bind_mix.py, not ported). |
| `v6/gen_model.py` | experiment harness; generation with the H1+K4 readout (prototype features of v6/ctx10k.py: H1 -> qlm-block::role; K4 not ported). |
| `v6/gen_slots.py` | experiment harness; generation with entity slots (prototype in v6/entity_slots.py, not ported). |
| `v6/refit_h1k4.py` | mechanism prototype, kept as the numpy reference; story memory -> qlm-block::story (qlm #29, #30); parity: v6/story_fr_parity.py. |
| `v6/slot_lm.py` | mechanism prototype; entity slots on natural text -> not ported; parity: none. |
| `v6/story_vs_tf.py` | experiment harness; comparison of Q-LM story memory with story-trained transformers (reads their saved per-token costs; no neural code). |
| `v6/tf_memory_h1k4.py` | comparator or judge (neural, evaluation only); Q-LM's story memory applied to the transformer references; no neural code on the Q-LM path. |
| `v6/transform_diag.py` | diagnostic; numpy; no fitted parameters beyond the two-number (beta, w) cross-fitted grid choice. |
| `v6/transform_gen.py` | experiment harness (numpy); M0 is a mechanism prototype, not ported. |
| `v6/transform_m0.py` | mechanism prototype (numpy); not ported. A table-lookup correction to the readout's distribution. |
| `v6/transform_m4probe.py` | diagnostic; numpy/scipy; the fitted corrections are discarded. |
| `v6/transform_partb.py` | mechanism prototype (numpy features; native readout fit through pread.fit_grouped_native). |
| `tools/attn_values_parity.py` | experiment harness; engine parity: qlm-block::fit::attention's value table against v6/coop_attn.py's numpy both-pathway read and gradient (coop_attn.py's `reads`, `loss_grad`, `VAL`). |
| `tools/bench_inference.py` | comparator or judge (neural, evaluation only); inference timing of the Q-LM engine CLI and the transformer comparators; uses qlm-cli::block (bench, score), qlm-block::session. |

### Story memory ported (2026-12-05, consolidation steps 3 to 5)

The FR story memory runs natively: qlm-block `correct` (additive logit evidence; class-preserving redistribution;
explicit ordering) and `story` (StoryState, StoryMemory, StorySession, score_story; checkpoint section `story/1`),
qlm PRs #29 and #30. `v6/derive_story_fr.py` derived `ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story` (id `0d3e1592`,
exploratory; FR `5082d7da` unchanged and still the frozen model). `v6/story_fr_parity.py`
(`docs/tables/explore/story-fr-parity.json`): engine select 4.071199252045678 against the recorded 4.0711992520456795
(per token at most 4.7e-13 bits); full distributions to 2.5e-13; state transitions equal; all 968 recorded seeded
generation samples (`signed-inpen@ro30k-H1@3+K4@3-coopFR.jsonl`) reproduced exactly; malformed sections refused.
Research scripts may now score and generate stories through the engine (`BlockModel.score_stories`,
`story_session`; CLI `qlm story`), with an engine build from the consolidation branch until #27 to #30 merge
(QLM_REPR). The numpy copies listed above stay as references; none was deleted. confirm5 was not read.
