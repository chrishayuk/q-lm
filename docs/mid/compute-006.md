# MID-COMPUTE-006: reuse of a library of acquired programs (2026-12-02, pilot, INCONCLUSIVE)

**Status: PILOT, INCONCLUSIVE.** Code: `mid/compute006.py` and the library support in
`mid/compute004.py`. No neural network, no gradient.

## Question

Does a library of programs the learner itself acquired from input/output examples make acquiring a
harder program cheaper? The library is called through opaque identifiers L0–L2 with a two-argument
interface, and its code and meaning are never shown to the search.

## Design

- **Target.** Power b^e with MUL removed (primitives ADD and SUB only). A direct solution needs a
  loop inside a loop; with a multiplication-like library entry it needs one loop.
- **Libraries** (all entries acquired from input/output in MID-COMPUTE-004, entry order shuffled):

  | library | entries |
  |---|---|
  | relevant | the acquired multiplication, 3a + b + 1, a + b + 1 |
  | irrelevant | 3a + b + 1, a + b + 1, 2a − b (same size and interface, without multiplication) |
  | none | primitives only |

- **How library calls are searched.** Library entries are uninterpreted functions to the solver,
  constrained only by values of the real acquired programs:
  - the learner first probes its own library on arguments 0–32;
  - further values are added lazily at points a candidate actually uses;
  - out-of-range or failed values become a sentinel that no program may use.

## What happened

1. **Pure lazy refinement diverged.** With nothing probed, the solver kept assuming convenient
   values at fresh argument points, and every query hit the refinement limit. Probing its own
   library first fixed that; out-of-range values needed the sentinel.
2. **Results** (power with small values: b ≤ 3, training exponents ≤ 3; seed 0):

   | arm | outcome |
   |---|---|
   | none | not acquired: k = 3 and 4 time out (293.9 s). An earlier configuration with b ≤ 4: not acquired, 738.4 s |
   | relevant | a 3-node candidate consistent with 9 examples after 1,841 s and 49 library refinements; it failed validation, and the next query was cut off by the night's time limit |
   | irrelevant | hit the 100-refinement limit at 2 nodes after 2,925 s; cut off |

3. **No reuse benefit is established.**
   - Library calls make each solver query 10–100× slower than primitive search here, which cancels
     the shorter programs they allow.
   - The arms did not finish, so relevant against irrelevant cannot be compared.

## What it suggests

Treating acquired programs as black-box functions inside an SMT search is the wrong way to reuse
them at this scale. MID-COMPUTE-007's route worked better within the same night: mine the
structure of acquired programs and use it to shape the search. Next steps:

- reuse by **composition at the graph level**: splice an acquired program's nodes into the
  candidate graph as a subgraph, so the solver sees its structure;
- or reuse by **enumerative search over library calls**, executed exactly, instead of
  uninterpreted functions.

## Reproduce

```sh
C006_SEEDS=0 C006_TASKS=pow_noMUL C006_ARMS=relevant,none python3 mid/compute006.py C004_RESULTS.json [...] OUT.json
C006_SEEDS=0 C006_TASKS=pow_noMUL C006_ARMS=irrelevant python3 mid/compute006.py C004_RESULTS.json [...] OUT.json
```
