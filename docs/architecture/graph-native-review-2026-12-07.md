# Is the engine graph-native? Review of 2026-12-07

Scope: the whole qlm engine at origin/main plus `engine/integ-call` (12 crates, about 42k lines of Rust), the compose
branches (#64/#66), the Python research stack behind cand-cr1-em, and our earlier graph research. Every code claim below
was taken from the source with file:line citations; the load-bearing ones were re-checked by hand.

The standard is the cycle the theory asks for: **address → read → transform → write → re-address**, over one shared
graph whose nodes can be tokens, entities, facts, events, quantities, intermediate results and executable capabilities.

## Verdict

**We have drifted, substantially.** The engine now holds two graph systems that never meet, and the language model we
actually use runs on neither:

1. **The working graph (`qlm-wgraph`) is graph-native, but nothing we ship uses it.** It is the one place where the full
   cycle exists: lift-table addressing over token nodes, bounded writes that are indexed, later passes that address the
   written features (`graph.rs:157-292`, `ops.rs`). Only `qlm-cli` and `qlm-python` depend on it.
2. **The model we use (`qlm-block`: FBLOCK, the story layer, every mechanism ported this week) does not depend on
   `qlm-wgraph` at all** (its `Cargo.toml` lists format, alu, num-traits, rayon, matrixmultiply, serde_json). Its
   "nodes" are positions in a `Vec`, its keys and values are static per-token tables, and nothing it computes is written
   anywhere a later step can address it.
3. **The computation track has a real graph:** program graphs (control flow) and a content-addressed capability
   library (a dependency DAG keyed by SHA-256 ids). But it shares no node identity with the language side.
   `qlm_alu::NodeId`, `Value::Ref` and `qlm_store::Address::Node` are documented as "the same identity as
   `qlm_wgraph::basics::NodeId`", but no code converts between them; they appear only in tests. The only connection is
   tonight's Python bridge.

## Inventory: what is on the graph and what is not

| area | state it keeps | addresses with | writes back? | verdict |
|---|---|---|---|---|
| wgraph graph / lift / node | token nodes, typed sparse features, inverted index | lift tables | yes, indexed (`p{i}`, `p{i}b`) | **graph-native** (but written features can be addressed, never read as values: `ValueKind` = Word, Successor, Class only) |
| wgraph decoder | none (caller-supplied features) | – | no | drift (no graph→decoder adapter) |
| block address / attention / route / read | static per-token keys and values | bilinear key (`eq1`) | no | partly |
| block heads | first-pass state per position | bilinear | values only, never keys; discarded at END | partly (closest to the cycle) |
| block memory, roles/HMM, embed, readout | fixed tables, private HMM filter | nearest key / none | no | drift |
| block model pipeline | – | – | – | drift: read→heads→transform→state→story→interaction is hard-coded (`model/execute.rs:28-63`) |
| story layer | counts and word lists in side arrays | PMI triggers (in effect lift tables, used as logit evidence) | no; corrections applied after the softmax | drift |
| exact memory, mix, counted gate | packed count tables | key bisection | no | drift |
| slots | private `BTreeMap<key, slot, Fact>` + reverse links | focus keys, recency, second hop | into its own map | drift, but graph-shaped (a private edge store) |
| span copy, spell, compare | private spans / occurrences / cosine over embeddings | overlap / dot product / cosine | no | drift |
| quantity (records, derivations, express, read) | `Vec<Record>`, `Vec<Derivation>` rebuilt from re-parsed text at every read | exhaustive enumeration | no; ALU results live in a one-entry cache | drift (but `Operand::Derived` is a local write→re-address) |
| compose (#64/#66) | – | – | – | drift: a fixed stage list chained `lp = s.apply(lp)`, one stage per kind, spell outermost, side channels between stages |
| program graphs, capability library | CFG nodes, content-addressed DAG | – | results to registers | graph-native internally, disconnected from language |
| synth `address::select` | – | behaviour on worked examples (needs the expected output) | – | not a learned key; cannot run on language evidence as is |
| Python stack of cr1-em | seven wrapper layers (KN5, entity mask, slots, spell, numread, boolread, collread) | each its own | each its own | drift: a mixture of private states over the block |

**Counts.** Per-document private stores: 9 in the ported modules alone (at least 6 keep their own copy of the token
stream). Addressing mechanisms: 12 with no shared interface (lift, bilinear attention and its training copy, story
read, memory nearest-key, story triggers, slot lookup, span overlap, spell dot product, comparison cosine, derivation
enumeration, question-frame finding), plus `address::select` on the computation side. Gate/λ mechanisms: 7.

**Duplicates of one idea.** Mask term twice (`mix::MaskTerm`, `compose::MaskEvidence`); count-ratio estimators twice
(`ReadTables.lam`, `CountedGate`); packed-key bisected tables twice; question-frame finder twice; repeated ρ-weighted
reads twice; recency decay three ways. Six executors on the computation side (exact `exec`, rule form, synth's `i64`
fast path, `modes::Executor`, synth call cache, the new `call_operation`), and four library formats.

**Where DESIGN.md no longer describes the code.** "No layer sequence is hard-coded" is true only of wgraph; "the tokens
are the whole cache" is false once heads or story read run; heads are described as "not built" but are implemented;
the "two graphs" (model, working graph) are wgraph's only.

## What our earlier graph research says (and why we should not simply rebuild everything as lift tables)

| thread | result | implication |
|---|---|---|
| WG-001 to WG-003 (statistical working graph) | written features re-addressed by a later pass: 0.0000 to +0.0003 bits; composition through the graph "fails"; a written conjunction helped only as a read-out (+0.0129); lift tables grew to 17.7M pairs with no gain | in the statistical regime, WRITE → RE-ADDRESS has never paid. The failure was representation, not addressing |
| STATE-001 (walks) | candidate walks with a grounded length constraint: 0.378 → 0.733; true length supplied: big gains; a wrongly grounded constraint collapses to 0.000; EM relabelling fixed "five" (0.98–1.00) | traversal works; grounding what the query asks for is the bottleneck, as in INTEG-003 tonight (address 30%, execution 94%) |
| v3.3/v3.4 learned loop (the "LOOP" result; no doc is named LOOP-1) | one pass: 0; k passes solve k hops; with learned STOP, 8 passes solve 2–7 hops including unseen 7; static 4-hop reuses 3-hop | successive address/read passes work on clean typed state, with a learned stop |
| MID-ADDRESS-002 to 004 | state-dependent selection 28/33 seen, 11/18 fresh, 38/48 sealed (oracle 39); static/pair scoring 2–17 | capabilities were addressed by **executing them against the current state**, not by learned keys |
| SEM-001/002, MERGE-001 | merged effects 0.912 / 0.856; merged libraries solve tasks neither does alone; order of a large library kills search (0/4 at ≥ 8) | composition of exact effects works; library growth needs selection |
| STRUCT-004 to 006 | an acquired traversal (`rank_of`) reused on another structure (`has_key`, 15.5M expansions) | capabilities can address memory structures through windows |
| LARQL | entity transport 0.73 (Llama); relation swap 0.70; external graph: relation 0.93, entity 0.40–0.76 | entity identity is the hard part of binding |

**The lesson:** the graph pays when its nodes are **exact, typed things** (entities, facts, quantities, results,
capabilities) and its transformations execute; it has not paid as a store of re-addressable statistical features.
So "graph-native" should mean one shared typed state and one addressing interface, not "replace every table with a lift
table". And capability addressing will likely need two scorers in that interface: a learned key from language state
(to propose) and execution against state (to confirm), the MID-ADDRESS result.

## Recommendation: converge in five steps, each qualified by parity with today's outputs

1. **Shared node identity (small, engine).** Wire `qlm_wgraph::NodeId` ↔ `qlm_alu::NodeId` / `Value::Ref` /
   `Address::Node` (they were designed for this). Add `Graph::add_node(kind)` for nodes that are not tokens (entity,
   quantity, result, capability) and typed values beyond `i64` via interning. Make `qlm-block` depend on `qlm-wgraph`.
2. **One addressing interface.** A single `Address` trait (query state, candidate nodes → scores) with implementations:
   lift, bilinear, counted gate (a smoothed hit rate is a lift), and **execution** (MID-ADDRESS's run-and-check, given
   a policy instead of expected outputs: the reviewers' `Rule::Policy`). Retire the duplicates listed above.
3. **Move the graph-shaped side stores onto the graph first:** slots (facts as typed edges; needs an overwrite write
   mode), quantity records and derivations (record nodes at push time; every ALU or capability result written as a
   result node, addressable later), and cr1-em's collection state (holds-edges). Parity against current outputs.
4. **Capabilities as graph nodes.** Intern each capability `Id` as a node; propose by a learned key from language state,
   confirm by execution; bind by edges from quantity nodes to the capability's inputs; execute through `qlm_program::
   exec`; write the result node; re-address. `quantity::Derivation.op: Option<AluOp>` → `{Alu(op), Capability(Id)}`
   reuses the existing enumeration, policy scoring and `Derived` re-addressing. `call_operation` should take
   (library, `Id`) via `Library::get` and a memory view, so read-only and window capabilities stop failing.
5. **Scheduling by the graph, last.** Keep compose's fixed stage list until 1–4 hold parity; then let addressing decide
   which transformation runs next (with a learned stop, as the loop result suggests).

**Hold while this is done:** no new private stores or new gate families in `qlm-block`; no further Python wrapper
layers on cr1-em. #64/#66 preserve the reference model and can still merge, with `compose/` marked transitional.

**The experiment that decides whether the graph earns its place** (the one proposed this evening): INTEG-003's
lexical address classifier against addressing from graph state, with controls (graph writes disabled, shuffled
representations, static addressing), on fresh paraphrases and counterfactual problems, never on the exposed MidCorpus
held-out wording. If graph state does not add semantic generalisation over the classifier, that is the WG result
again and we should know it before the refactor goes further than steps 1–2.
