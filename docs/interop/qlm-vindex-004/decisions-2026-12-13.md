# Owner decisions, 13 Dec about 11:25 (QLM-VINDEX-004 and 003 follow-ups)

Pasted by the user. Version 5 stays experimental: no production merge, no specification change. Existing VINDEX3 must not break.

## invoke (the six questions of proposal.md section 6)
1. **`invoke` approved** as an experimental version 5 operation, with the `Capabilities` host interface. Build it against recorded-receipt test doubles now.
   - Do not claim native capability execution until the real QLM executor is integrated and qualified.
   - A recorded-receipt fixture qualifies the plumbing only, not mixed execution.
2. **Refusal:** an explicit outcome and no value. A declared abort policy is allowed. No fabricated defaults.
3. **A result outside i64:** an adapter-level `unrepresentable` outcome, not a native failure. Do not constrain capabilities to i64 permanently: document the future arbitrary-precision boundary.
4. **Budget:** a shared invocation budget per computational step, **plus a separate session ceiling**. Nested and memoised calls keep the native logical-cost contract.
5. **MIX-0:** synthetic neural weights first.
6. **Receipts:** the native executor records native facts; the adapter adds only integration and representation facts.

## write_at contract (with the engine agent's four corrections)
- Indices processed in the order given. Last wins, or explicit duplicate refusal. No first or reducing variants yet.
- Logical cost = rows × row size, independent of the physical implementation. Physical copy and allocation reported separately.
- All indices, shapes and types validated. Atomic over the whole step. Structured refusal with a specific cause.
- Provenance: region, write count, policy, cost, outcome. **Distinguish distinct rows addressed from rows whose values actually changed.**
- Add the two-region rollback test and budget-exhaustion cases.
- The engine agent owns correcting `SlotMemory::commit`'s partial writes. Agree shared fixtures; no competing fix.

## Parameters as data
- Mixture weights and other learned parameters must be explicit operands. Show that DEL1N and DEL3-A4 keep parity, and that a refit changes operand and artifact identity without changing the definition identity.

## Qualification
- Slots stays **partial**: neither input set passed all its frozen negative controls alone, and native slot-state contents and failure behaviour are unqualified.
- Keep G3 and Gb3 exactly as reported. A new frozen qualification on combined or coverage-designed inputs. Every negative control is mapped to inputs that exercise its mechanism.
- Extend native state inspection with the engine agent.

## Next
- DEL3-A5 through 3a-3c, coordinated with Delivery; then DEL3-A5M when Delivery calls it a frozen target. Then spelling and numeric read.
- Gemma M0/M1: still subject to the owner's direct scheduling with LARQL. Do not disrupt LARQL's current objectives.
