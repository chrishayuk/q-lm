# 11b (#126, engine/step-order 2103509, tree fa378628): interoperability review

**Criteria, frozen 13 Dec ~21:55 before reading the diff** (same spirit as the numeric read's V1–V5):
- **S1, one declared order.** The steps of a composition run in a single ordered list that the checkpoint data states. No hidden placement (`after`, END position) and no second entry path (`with_steps`, `run_entry`) remains. The order is data a port can read and reproduce.
- **S2, same behaviour.** A composition with an in-place steps section runs as before: same order, same distributions. A test or gate shows this.
- **S3, closed failure.** An out-of-place or unknown steps section is refused by name, with nothing loaded. It is never reordered silently. Old checkpoints either load to the same order or are refused by name.
- **S4, a pure move.** The numeric settlement and trace code moved into its own file changes nothing semantically.
- **S5, VINDEX3 unaffected.** Nothing in larql, the VINDEX3 format or codec, or VINDEX's qualified ports changes.

## Result (source reading of origin/main..2103509; Rust gates qualified, suite and self-contained gate pending ~22:10)

- **S1, one declared order: PASS.**
  - `PlacedStep::after`, the END place, `with_steps` and `run_entry` are gone. A composition's order is one list (`compose::Entry`: stages, steps, and the open vocabulary's place), applied as one list of `PlacedStep`.
  - The checkpoint section still names each step's place (base, a stage, end), and its listing order is the applied order. Both directions are translated, so a port reads the order from data.
  - Note: the session still cuts the order at the open vocabulary and caches the distribution below it. That place is an explicit `Entry::OpenVocabulary`, not hidden, and status.md lists it as remaining.
- **S2, same behaviour: PASS, provided the pending gates pass.**
  - The existing composition tests (compose, compose_atomic, compose_copy, compose_numeric, compose_sections) keep their assertions, adapted to the list (`at == after`).
  - Distribution parity across the real models is the suite and the self-contained gate, landing ~22:10. This review relies on them for S2.
- **S3, closed failure: PASS.**
  - A step listed after one that stands above it is refused by name ("step … is out of place: the steps section lists it after step …"), tested (compose_sections).
  - A step that follows a stage not composed is refused by name.
  - New: a step reading the distribution at `end` is refused by name ("it is not kept"). That is a closed refusal, not a silent change. If any existing checkpoint used that form, the self-contained gate will show it.
- **S4, a pure move: PASS.** The move of `numeric_step.rs` into `numeric_step/settle.rs` differs only in module lines (`mod settle;`, `use super::*;`, the impl header and doc lines) and `trace` becoming `pub(super)`.
- **S5, VINDEX3 unaffected: PASS.** Only qlm-block, qlm-python (one line) and docs/architecture/status.md change.

**Result: PASS on S1–S5**, with S2 relying on the suite and self-contained gate due ~22:10. If either fails on distributions, this pass does not stand.
