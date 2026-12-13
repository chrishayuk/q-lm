# 11b (#126, engine/step-order 2103509, tree fa378628): interoperability review

**Criteria, frozen 13 Dec ~21:55 before reading the diff** (same spirit as the numeric read's V1–V5):
- **S1, one declared order.** The steps of a composition run in a single ordered list that the checkpoint data states. No hidden placement (`after`, END position) and no second entry path (`with_steps`, `run_entry`) remains. The order is data a port can read and reproduce.
- **S2, same behaviour.** A composition with an in-place steps section runs as before: same order, same distributions. A test or gate shows this.
- **S3, closed failure.** An out-of-place or unknown steps section is refused by name, with nothing loaded. It is never reordered silently. Old checkpoints either load to the same order or are refused by name.
- **S4, a pure move.** The numeric settlement and trace code moved into its own file changes nothing semantically.
- **S5, VINDEX3 unaffected.** Nothing in larql, the VINDEX3 format or codec, or VINDEX's qualified ports changes.
