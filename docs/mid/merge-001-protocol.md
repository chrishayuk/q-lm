# MID-MERGE-001: merging independently acquired capabilities (protocol, 2026-12-03)

**Status: M3 part A frozen 2026-12-03 (last section) before any control arm was run. A pilot, not a sealed
confirmation.**

## Question

Two learners acquire capabilities separately, with no shared training. Can their acquired programs be
put together, unchanged, so that a task neither can solve alone becomes acquirable, under the same
examples and search budget?

## Levels and priority (decided 2026-12-03)

Next major objective after COMPUTE-010 and the engine qualification, before TinyStories integration.

| level | claim | test | status |
|---|---|---|---|
| M1 | libraries merge without losing capabilities | each operation gives identical results and work before and after merging, in either order, with no call rebound | fix drafted, not qualified |
| M2 | duplicated structure is recognised and consolidated | canonical identity; behaviour unchanged after consolidation | designed, not implemented |
| M3 | a new capability is acquired using operations from several learners | the arms below | open |

- **M1 is engineering, not evidence of learning:** merging adds to a library and changes no program, so
  retention should hold by construction. What can fail is rebinding, limits and identity.
- **Only M3 bears on cumulative learning.** It rests on both operations being needed (reuse success per
  operation) and on single-learner arms that fail under the same budget. "Cannot acquire" always
  means within the stated budget, unless the search space was exhausted.
- **The cost of scale:** a library multiplies the candidates for every node. With ten learners this, not
  storage, is the likely limit; so the scaling measure below is part of M3.

**Identity (agreed direction, not implemented; in `qlm-program`).** A program's identity is derived from its
canonical graph, interface, constants, step allowance and the identities of the operations it calls.
Same identity means the same program. Computing the same function is a separate claim that needs
proof.

## Arms

| arm | acquired knowledge available |
|---|---|
| A | arithmetic only (multiplication, from ADD and SUB) |
| B | traversal only (pointer chasing, from ADD, SUB and memory reads) |
| A+B | both, as acquired, pooled by a generic procedure |
| irrelevant | as many operations, of matching size and arity, acquired for other tasks |
| primitives | none |
| joint | both, acquired in one session by one learner |

**What joint tests.** If acquisition is independent per task, as now, joint differs from A+B only in
order and provenance and should give the same library: a check on the pooling, not a rival result.

## New tasks (candidates)

Each has to use both, and must not be solvable within the node budget from primitives, A or B (checked
on development tasks, with "ruled out" kept apart from "out of budget"):

- c times the value reached after k hops;
- the product of the values at two chain positions;
- base to the power of a value reached by hops.

## Measures

- Task success and reuse success **per operation**: replacing each operation's calls by a no-op, alone,
  must change the answer on some held-out input.
- Marginal cost of the new task (expansions, steps inside calls included, time) and total cost
  including the libraries' own acquisition.
- **Retention:** every source operation, after merging, gives identical results on its own qualification
  tests.
- **Scaling:** marginal cost against the number of irrelevant operations in the library (2, 4, 8, 16).
- **Duplicates:** A and B may both hold a multiplication acquired separately. Reported; not removed by any
  test of what it computes unless that equivalence is proved.

## What the engine lacks

1. **Operations cannot read memory.** Approved 2026-12-03: read-only access to the caller's memory, for
   operations that declare it, as a separate PR after the engine fixes. Requirements:
   - the access contract (none or read-only) is an explicit part of the interface, of the serialised
     form and of the identity; the memory's current contents are not part of the identity;
   - read-only through nested calls: a callee declaring access gets it only if its caller has it;
   - no copy of the caller's memory per call where avoidable;
   - frame isolation, dependency identity and aggregate work unchanged; bounds checked, failures explicit;
   - fast and exact executors agree; results survive serialisation and reload;
   - a cached result is keyed by the memory as well as the arguments;
   - operations without memory behave exactly as before; nothing traversal-specific.
2. **Costs of calls** are not yet measured (repeat rate of argument tuples).
3. **Content-addressed identity** is not implemented. Before this protocol is frozen.
4. **No capability selection.** Not to be built until the scaling measure shows the bottleneck.

Order: COMPUTE-010; engine fixes; cheaper calls; memory interface; identity; M1; M2; M3; addressing and
scaling; TinyStories integration.

Inputs, budgets, seeds and pass marks follow the sealed-confirmation requirements in `compute-010.md` and
are frozen before any run.

## M3 part A: frozen protocol (2026-12-03)

Script `mid/merge001.py` (sha256 16fa86dc2117089c…); engine `qlm` branch `feat/capability-identity` cf28354, binary
sha256 69f2c3b22378….

**Seen before freezing:** one development run of arm A+B only, seed 100: `scale` and `far` acquired (3.3M and
1.1M expansions in all), `pair` not within four minutes. No other arm. Seeds 0 to 4 not run.

- **Learners,** each with its own examples (own random label), ADD and SUB only, plus reads for
  memory tasks: A multiplication; B k hops along a chain in memory; irrelevant: a + b + 1 and
  M[a] + b (same arities and access as A's and B's); joint: one learner, both. Each capability is qualified
  on 60 separate, larger inputs before it enters its library; unqualified ones are left out and reported.
- **Merging:** the engine's `merge`, by content-addressed identity.
- **Tasks:** `scale`: c times the node k hops from s. `far`: the node a·b hops from s. Frame: 4 data registers,
  constants 0 and 1. 40 draws, duplicates removed; the 4 smallest of distinct size start the search.
- **Budgets,** the same in every arm: 64 caller steps per training example, whatever its answer; 4 nodes;
  30M choices and 10 billion steps (calls' work included) per query; a call 6 + 4(|x| + |y|) steps, at
  most 2^14; 900 s guard, reported if reached. 2^18 calls remembered (changes no outcome). Example size:
  the magnitude of the inputs.
- **Judging:** 60 fresh, larger inputs (chains of 20 to 40 nodes), 4,096 caller steps, by the script's executor,
  independent of the engine. Reuse: each operation's calls replaced by no-ops, one at a time.
- **Pass, per task:** A+B task success in at least 4 of 5 seeds with BOTH operations needed on some held-out
  input; A, B, irrelevant and none at task success in at most 1 of 5 each. Joint is reported as a check on merging.
- **Statements about failures** name the status: `exhausted` (ruled out at that number of nodes), `out_of_budget`
  (not found within it), or found and wrong.
- **What the tasks favour:** they were chosen so that two calls suffice. A positive result shows that merged
  capabilities can be used together where this learner lacks them singly, not that such tasks are typical.

## M3 part B: scaling and generations (written 2026-12-03, before any result of part A was read)

Same script, engine, budgets and judging as part A.

- **Scaling** (seeds 0 and 1; `scale`, `far`): A+B among irrelevant capabilities, to library sizes 2, 4, 8, 16, 32. The
  irrelevant ones are linear functions of two numbers, each acquired by its own learner, qualified and distinct
  by identity. Relevant ones listed first, last, or mixed (sizes above 2). Measured: choices, steps, seconds, peak
  memory, success. Descriptive; no pass mark. They are all alike (two arguments, no memory): how less uniform
  libraries behave is not measured.
- **Generations** (seeds 0 to 4; `farfar`: a·b hops then c·b more; `farscale`: c times the node a·b hops from s; 5 data
  registers). Generation 2 is `far`, acquired from A's and B's capabilities and promoted after qualification on separate
  inputs. Arms: far with mul and hop; mul and hop without far; far and mul; far alone; none.
  Success: task success with far needed (calls replaced by no-ops), in at least 4 of 5 seeds, and fewer choices than mul and
  hop without far. Exploratory.
