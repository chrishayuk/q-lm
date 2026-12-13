# QLM-VINDEX-003, stage G-b: the slot stage on inputs that exercise the condition and the labels

**Frozen 2026-12-13 09:21, before any G-b run.**

**Why it exists.** Stage G's control (d), "the condition ignored", matched native to 4.3e-14. That is G3 not met.
`exact_inputs.json` holds no "?" (23) and no ":" (21) in its 401 positions, so the condition path and the label rules never ran.
Stage G's result stands as recorded. G-b is a new check on new inputs; it does not change G.

**Inputs:** `interop/slot_inputs.json`, built by `tools/slot_inputs.py`. These are 8 authored probe streams, 191 positions, with 5 ":", 9 "?", 8 pronouns and 31 END. They are qualification probes only, never training text.
They cover:
- a question span ending in a label;
- a question with a label;
- labels before topics;
- a pronoun before any subject;
- pronouns after a subject;
- repeated keys.

**Unchanged from G:** the program (`compose_exact.py ... slots` at q-lm-vindex 95487e6), the harness (dp3 at larql 19cd553ed), the native reference (composed_reference ... array slots at e955b97) and the tolerance.

| gate | passes if |
|---|---|
| Gb1 | every position: the same choice, every log-probability within 1e-12 of native |
| Gb3 | each control fails Gb1: refuse; no reverse links; no second hop; the condition ignored |
| Gb-x | reported, no gate: how far native's slot stage moves these inputs from native stage F |

**Bounds:** as G, and it stops at 10:00.
