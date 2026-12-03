# Compute engine contracts, and what the defects did to earlier results (2026-12-03)

Engine: `qlm` branch `fix/compute-contracts`, 1d65c93 (rebased on fb1a60a). Reviewed range c31a26c..02b0d17.

## Defects

| # | defect (02b0d17) | found by | reproduced first |
|---|---|---|---|
| 1 | a library entry naming a register past its frame panics | review | yes |
| 2 | an example input past the frame panics; on a constant it overwrites it | review | yes |
| 3 | an operation writing its own constant: accepted by the search, refused by acceptance | review | yes |
| 4 | an acquired program with calls cannot be reloaded (dependencies and argument counts lost) | review | yes |
| 5 | `exec::call` checks neither interface nor argument count; missing arguments become 0 | review | yes |
| 6 | a bad time limit panics the timer thread, so there is no limit | review | yes |
| 7 | acceptance gave all registers of a memory-free task 64 bits in total: correct programs refused, or a panic | checking numeric domains | yes |
| 8 | ALU limits below the search's 64-bit arithmetic accepted | checking numeric domains | yes |
| 9 | unknown request fields ignored; zero limits, `budget + 1` overflow, huge frames accepted | reading | yes |
| 10 | a call failing its allowance: the two executors count different work | randomised agreement test | yes (by that test, during the fix) |
| 11 | work inside nested calls had no aggregate limit; nesting depth unbounded | user's review | no: tests written with the fix |
| 12 | a search ending as its step limit ran out could report "exhausted" | reading | no: found by reading, fixed, not shown to have happened |

15 tests failed on the old engine. After the fix: workspace 209 passed, 0 failed, 4 ignored; fmt and clippy clean.

## Effect on earlier results

Earlier tables are unchanged. Re-runs are stored beside them (`*-engine-1d65c93.json`).

- **COMPUTE-009:** all 100 acquisitions (10 tasks, 5 seeds, both search orders) re-run. Programs, test scores, statuses and
  choice counts are identical. Step totals are higher, by less than 0.5 % in the final queries compared: an instruction that is refused is now counted as
  work. **Unaffected; results stand.**
- **COMPUTE-010, five seeds:** all 40 runs re-run. Every outcome, program, held-out score and example count is identical,
  the "not found" results included. Step totals differ in 3 runs; in one (power, seed 4, promoted) a query that ended out of budget
  both times ended one choice earlier, of 41 million. **Unaffected; results stand.**
- **COMPUTE-010, first part (2026-12-02; spliced reuse, no library) and the development run:** NOT re-run. Same engine,
  kinds of request and value ranges as the re-run searches, so no effect is expected; not established.
- **Earlier work (COMPUTE-001 to 008):** ran on other implementations (Python, Z3); not covered here.

Why the defects did not bite: every request came from harnesses that name valid registers and limits (2, 5, 6, 8, 9); acquired
programs write only data registers (1, 3); nothing was reloaded (4); training values were small (7).
