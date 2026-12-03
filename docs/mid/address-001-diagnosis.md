# MID-ADDRESS-001: the four relevant-only failures (diagnosis, 2026-12-03; post hoc)

Script `mid/address001_diagnose.py`, data `tables/address001/diagnose.json`. No acquisition is re-run and no recorded result changes. The
caller's program is executed with each capability replaced by its exact function; its held-out error counts (4, 1, 2, 2) match the recorded ones.

| task, seed | wrong of 60 | still wrong at 100× caller steps | disagrees on fresh training-size draws | chance 40 such draws miss it |
|---|---|---|---|---|
| mul3, 0 | 4 | all | 6.9% | 0.06 |
| mul3, 1 | 1 | all | 2.2% | 0.41 |
| mul3, 2 | 2 | all | 7.2% | 0.05 |
| trimul, 2 | 2 | all | 9.5% | 0.02 |

- **Not execution limits:** every wrong answer is a wrong value, unchanged by a larger allowance.
- **Insufficient observations, yes:** each program fits all of its training draws, and a training-size input that exposes it exists and is
  not rare. The last column treats draws as independent and one program as fixed in advance; the search tries many wrong programs, so
  it is not a probability that the search would be misled.
- **Program-selection bias, yes:** in all four, the plain two-call chain has the same two nodes, fits every training draw, and is exact on all 60
  held-out inputs. The search returned a branching or looping program instead: the order (reuse_first) tries an existing
  successor before a new node, so a loop or data-dependent exit is met before the plain chain.
- **Both are needed for the failure:** one further exposing example would reject each returned program, and a preference for
  programs without data-dependent control would have returned the right one. Whether either fixes fresh tasks is not tested here.
- Four failures, two task families: this says nothing about other failures (for example CONFIRM-009's ties and GCD).
