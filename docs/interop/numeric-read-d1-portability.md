# Numeric-read contract, D1 (a): portability check (source reading, 13 Dec ~20:30)

**Target:** `qlm-archive/experiments/engine-readiness-2026-12-12/NUMERIC-READ-CONTRACT-2026-12-13.md`, draft 1, design only. Delivery chose D1 (a).

**Assessed against:** the declared form (larql research/vindex-003 a8afc29de) and the typed-graph model that VINDEX's N2 finding calls for (nodes with kinds and attributes, typed edges).

## Does (a) keep the document graph portable?

**Yes, and more easily than (b).**

- Under (a), the node set only grows. Offered Results are committed as nodes and never removed. Expiry changes a status (candidate → `rejected`) and removes `offered` edges, in one traced settlement.
  - Growth-only nodes with overwritable status map directly onto what is already qualified: append rows (stable node identity = row index) plus `write_at` last-wins for the status. This is the same pattern as slots, and the same step atomicity qualified today on the shared slot cases.
- Removing an `offered` edge is the one deletion.
  - In a dense port it becomes an overwrite of a live flag or weight. The state an observer sees is the same only if dumps and readers treat a removed edge as absent.
  - **Request:** let the contract's fixtures state that an expired offer has no `offered` edge in the dump, not a zero-weight one. A typed-graph port then removes the edge, and a dense port masks it, against one observable state.
- (b) would need a held region whose lifetime spans Tokens, plus a proof that no other step writes while it is open. That is a lifetime and control discipline the declared form would have to reproduce as a second mechanism. (a) avoids it.
- Bounded growth (about 100 nodes per read), refused by name against a checkpoint-declared budget, is portable in effect: an append region has a row limit and its refusal is atomic. The **named cause** is the known N1 budgets gap, not new.
- The sign-word → Goal edge (weight = continuation posterior), the `answered` row on the last Token, and the posterior row on the spelling Goal are all ordinary rows and edges for the typed-graph model. In today's dense form they are append regions.

## The one thing that does not port: laziness (observation-dependent state)

Section 1 keeps "a push-only prompt of ordinary words makes no read and writes no Goal". The graph after a document therefore depends on **whether the caller asked for the distribution**, not only on the tokens pushed.
- In the declared form, every `feed` runs its entry and computes the distribution. There is no "push without read", so a port would write Goals and Results for every word start.
- The graphs would differ on push-only documents. Answers and distributions would not.
- Faithful options:
  - the contract states that the graph state is defined for read-at-every-position, and treats push-only as an optimisation that is not part of the observable state; or
  - the declared form gains an explicit observation input (push vs read) as part of the step's input. That is a typed-input item on N2, like R30's origin.
- I'd ask for the first. Otherwise push-only and read-then-push must be qualified as two different graph semantics. The contract's own gate already runs both (section 6), so it can show which way it goes.

## Does anything break VINDEX3?

**No.**
- This is an engine-internal graph contract. Production VINDEX3 containers, codecs and execution paths are untouched.
- VINDEX's experimental QLM ports (DEL1N, DEL3-A4 and A5 through 3a–3c) contain no numeric read, so nothing qualified changes.
- Old QLM checkpoints load by translation inside QLM (section 5).
- The numeric read was the open "numeric read" port item. This contract makes it graph-native first, which is the order the owner set.

## Summary for Delivery

(a) is the portable choice. Request: expired offers are absent edges in the fixtures' dumps. Raise: observation-dependent laziness; preferably state the graph for read-at-every-position. VINDEX3 is not affected.

## Interoperability review: a merge gate (owner, about 20:45, via Delivery). Criteria frozen before seeing the amended contract or the PR.

Pass requires all of the following, checked against the amended contract and the PR diff by source reading:

- **V1, no active leftover offers.** After expiry, no `offered` edge from the Goal to an expired Result remains, at any weight. The fixtures' graph dumps show it absent, and a test asserts it.
- **V2, one authoritative graph.** Lazy (push-only) and eager (read-then-push) execution give equivalent authoritative graph state. Either they are identical, or the contract lists the exact non-authoritative differences and they are excluded from the authoritative dump by rule, not case by case. A test compares the graph dumps of both modes on the same documents, including SPELL and sign-word documents.
- **V3, expiry distinct from rejection.** An offer that expires is marked differently from a Result the selector rejected: a distinct status, relation or attribute. A test or fixture tells them apart, and no reader conflates them.
- **V4, graph-native and portable.** Growing nodes with status overwrite, and expiry as one atomic settlement (a refused settlement leaves no state, tested). Nothing is kept in a private store outside the graph for what the contract moves onto it (section 3). No new mechanism that the declared typed-graph model could not express: nodes with kinds and attributes, typed edges, append plus overwrite.
- **V5, VINDEX3 unaffected.** No change to the larql repository, the VINDEX3 format or codec, or VINDEX's qualified ports.

Anything outside these (arithmetic parity, SVAMP and bAbI) belongs to the engine's gates and Delivery's verification, not this review.

## Review result: engine/stage-numeric ca5c4e7 and amendment 1 (13 Dec ~21:05), against frozen V1–V5

Method: source reading of the diff from 3f8d0ac, the amendment and the tests. Nothing was run; the engine's full gate is running separately.

- **V1, no active leftover offers: PASS.** In `expire`, every candidate is marked expired, the Goal's `candidate` edges are removed and only the asked Result's is re-added, and the holder's `numeric.offer` edge is removed. No new `offered` relation exists: an active offer is a `candidate` edge on a Goal held by `numeric.offer`. Tests: `an_offer_lives_through_a_signed_spelled_value_and_then_expires` (no edge reaches an expired Result, numeric_offer.rs:266) and compose_numeric.rs:618.
- **V2, one authoritative graph: PASS.**
  - `lazy_and_eager_reads_leave_the_same_graph`: nine documents (plain, spelled, signed, signed-spelled, not offered, two questions), three modes (push-only, read every position, read three times). It compares graph dumps, policy-call counts, traces, words and the next distribution, and checks there are no open regions.
  - The one exclusion is stated as a rule: the pending position's read exists only if asked for.
  - **Note (not a fail):** the test's `dump` covers named attributes and one-value rows. It omits multi-value rows (`spell.key`, `spell.word.<n>`, the copy rows) and unnamed attributes. Every numeric fact is covered. Suggested hardening: enumerate every type in `g.types`.
- **V3, expiry distinct from rejection: PASS.** `status/expired` is a separate Boolean attribute (quantity/graph.rs:226–238), and the read never writes `rejected`. Tests assert committed ≠ expired (compose_numeric.rs:605) and that neither expired nor rejected marks appear where they must not (numeric_offer.rs:224, 256).
- **V4, graph-native and atomic: FAIL (one sub-point).**
  - Met: nodes only grow, status is overwritten, a refused read leaves nothing (it runs in a region), the budget refusal is named and tested, there is no private store for the section 3 facts (the session keeps the policy, a trace report and a diagnostic count), and everything is kinds, attributes, rows and edges.
  - **Not met: "expiry as one atomic settlement (a refused settlement leaves no state, tested)".**
    - `settle` calls `g.room_for(0, &edges)` first. That checks new nodes and edges only (qlm-wgraph state.rs:202), not dense values or attributes.
    - It then writes `set_dense`, `write_said`, `remove_edges`, `add_edge` and the expiry's `set_attr` in turn. A dense-budget refusal part-way can leave a partial settlement on the document graph.
    - No test forces a refusal mid-settlement. The amendment records this as open.
  - **Minimal remedy, without the graph-write list's new kinds** (which are not needed for this gate):
    - extend the pre-check to cover the dense values (and any nodes `write_said` adds) that the settlement will write;
    - add one test whose budget refuses part-way, asserting the graph dump is unchanged and the session is intact.
- **V5, VINDEX3 unaffected: PASS.** The diff touches only crates/qlm-block; nothing in larql, the VINDEX3 format or codec, or VINDEX's qualified ports.

**Result: FAIL on V4 alone.** It turns to PASS once the settlement's pre-check covers dense values and nodes and a mid-settlement refusal test shows no state change. The other debts the amendment lists (trace records without raw policy scores, the graph-write list kinds) are outside V1–V5.
