# MID-CONFIRM-009: sealed confirmation of program acquisition (protocol, 2026-12-03, frozen before the run)

**Claim under test.** The native engine acquires the ten MID-COMPUTE-004 tasks from input/output examples as exact
programs, on fresh examples and unseen tests.

- **Engine:** `qlm` branch feat/capability-identity cf28354, binary sha256 69f2c3b22378…; prior `reuse_first` (chosen on
  the development tests, now frozen). Script `mid/confirm009.py`.
- **Examples:** fresh (seeds 10 to 14), generators and training sizes of MID-COMPUTE-004. Step budgets are linear in the
  input (4·size + 6), as before; no budget or ordering uses an answer.
- **Tests:** 40 per task and extrapolation size, drawn from the system's randomness into `data/mid/confirm009/tests.json`
  (not in git), sha256 `00b8e22db0c1c87e69ca5f9ef7c6dc3e9b806a002a844e5ad4ab7919ed3f01af`. Read once, after every acquisition has ended.
- **Limits:** 4 nodes, 2 billion choices and 10^11 steps per query, 900 s per acquisition.
- **Pass, per task:** exact on every test in at least 4 of 5 seeds. The claim passes for the tasks that pass; all are reported.
- **Expected weak spots, stated in advance:** list maximum (seed 1 over-fitted in development), GCD (one development seed
  missed a test by its step budget).
- **Not independent of development:** the same tasks and test sizes; only the draws are new.

## Result (scored once, 2026-12-03, after all 50 acquisitions ended)

Tests hash checked. Data `tables/confirm009/acquired.json`. **8 of 10 tasks pass; list maximum and GCD fail.**

| task | seeds exact (of 5) | verdict |
|---|---|---|
| expr, inc_sum, double_diff, mul_by_add, fact, pow, sum, hop | 5 each | pass |
| max | 2 (others 21/40, the same program) | **fail** |
| gcd | 0 (77/80, 0/80, 77/80, 77/80, not found) | **fail** |

Why (read after scoring; it changes no verdict):

- **max:** the three failing programs stop without an answer on 19 of 40 tests: they reach a comparison case no training
  example showed. The case is the loaded value equal to the current maximum. On all 90 of their training and validation
  examples they are right. Development's weak spot, confirmed.
- **gcd seeds 10, 12, 13:** no wrong answers; on 3 of 80 tests they need more steps than the frozen test cap. Right on all 80
  with 10^6 steps.
- **gcd seed 11: the engine and the Python judge disagree.** The program takes `MOD` of negative numbers. The engine defines
  `MOD` as Euclidean, in its fast and exact executors; the Python reference (`mid/compute004.py`) refuses a negative dividend,
  so it rejects the program even on most of its own training examples (12 of 60 right). Scored 0/80, as frozen. With the
  engine's definition it would score 77/80 within the cap and 80/80 with 10^6 steps: still not exact. This is a mismatch of
  contracts between the two, previously unseen because earlier acquired programs agreed on the tested inputs. It is **not fixed**
  here. Of these ten tasks only gcd uses `MOD` and none uses `QUOT`; M3 and COMPUTE-010 use neither.
- **gcd seed 14:** 22 queries, each of which found a program, with a round limit of 20: not found for lack of rounds, not of
  search budget.

**Reading.** The development result holds on fresh examples for eight tasks. It does not hold for GCD at the frozen step cap,
nor reliably for list maximum. Both are failures of the training examples or the caps to say enough about unseen cases,
not a search that could not find a program. The tests are now used; they may not be reused as sealed.

**Afterwards:** `mid/judge.py` executes programs under the engine's contract, for new experiments. On 50,000 random programs it agrees with
`compute004.execute` wherever that answers (18,191), and differs only where that refuses a division. `compute004.execute` and this
result are unchanged.
