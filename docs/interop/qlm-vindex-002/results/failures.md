# Every failure, and what kind it was

| when | what failed | kind | what was done |
|---|---|---|---|
| 19:53 | `larql-program` did not compile (a borrow) | build | fixed before any test ran |
| 20:15 | the test for an unused definition met another refusal first | test defect | the test now removes the other cause |
| 20:17 | my container check would have refused FR: 8,526 ids, 8,525 words | **format defect**, found by reading, before a run | ids without text are declared |
| 21:30 | FR counterfactuals: a route of another length was refused | **execution defect** in `larql-program` | an override may change an extent only the run decides; a test was added; FR run again in full |
| 21:36 | a container test expected another parse message | test defect | it now requires a refusal, not a wording |
| 21:43 | exact memory: the harness asked for a result called `logp`, and the program returns `p` | harness defect | the harness takes the program's last result. **No value was computed, so X3 has no result from that run** |
| 21:42 | the continuation check used the shortest sequence | weak test | now the longest |
| by reading | 001's sorted lookup did not check for negative keys | **condition defect** in 001 | both checked; no result of 001 is affected |
| 23:03 to 23:29 | my tests were reported as running, and were only queued: they asked for 6 threads and never got them | **reporting defect**, mine | asked for 2 threads; the status of a job is now read, not assumed |
| 23:29 | two launches failed before anything started: the shell took a command and its path as one name | launcher defect | a wrapper script, proved on a small job first. **Nothing had been compiled or tested** |
| 00:40 | the corruption check stopped part way on the exact memory: it looked for an f64 table and that model has only integers. **The script ignored it and ended in success** | harness defect, twice | the script now fails if the check does not pass; FR's and F3's had run to the end |
| 00:46 | my replacement case was refused for another reason than the one intended: counts are converted to f64 anyway, so calling them f64 breaks nothing | test defect | two cases: counts (refused by the stored type) and keys (refused by the program) |
| 03:41 | B3: `larql-cli`'s test of the generated command list failed. The branch added `vindex3 program` and did not regenerate `docs/generated/current-facts.{json,md}` | **branch defect**, mine. Found by LARQL's own suite, as B3 is for | regenerated with LARQL's `scripts/current_facts.py --write` (0559fabdf, two generated files, one name added). `larql-cli` runs again on that commit. B3 counts only the rerun, and the first run is kept here |
| 04:46 | stage D (003): the entry was named `step` (it takes an input), then the form required a `step` entry beside `begin`. Both runs refused every pair at admission | **test defect**, mine | `begin` for the computation, a `step` entry taking only 0. Counted only the third run, the first in which any arithmetic ran |
| 04:52 | stage E (003): `compare.py` failed G2 because the program's trace has stages the native trace lacks (it records only the composed scores) | tool limit | `tools/only.py` keeps only the stages the reference records; the scores were then compared as before |
| 04:53 | stage E control "prefix dropped" kept its prefix operand, which nothing read: refused at admission, so it showed nothing | **control defect**, mine | the operand is not written in that control; rerun |
| 09:05 | requalification job 1: the 002 container check stopped after its header | **script defect**, mine: the `pipefail` I added overnight made a build without warnings fail (grep found nothing) | the build output goes to a log and only cargo's exit code counts; rerun at 09:06, all three containers and outputs identical |
| 09:07 | stage G: refused at admission (a runtime-length `concat`), then a repeated call without a label, then a definition never called | program defects, mine | fixed before any gate ran; see stage G |
| 09:20 | stage G control (d) matched native | **input coverage**: no "?" or ":" in the inputs | stage G-b frozen with probe inputs; G3 not called passed |
| 09:31 | stage G-b control (a) matched native | **input coverage**: no span with two values of one class | recorded; Gb3 not called passed |
