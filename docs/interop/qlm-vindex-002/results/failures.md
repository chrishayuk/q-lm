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
