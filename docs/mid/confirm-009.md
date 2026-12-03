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
