# Result tables kept outside git (consolidation of 2026-12-06)

The branch `mid/phase2-2026-12-06` was rewritten once, before it was first pushed, so that 35 raw result tables (26.3 MB of per-story and per-task
rows) never enter the repository's history. Nothing was discarded:

- the raw files are in the artifact store (`MID_ARTIFACTS`, by default `data/mid/artifacts/phase2-2026-12-06` of the main q-lm checkout, git-ignored),
  each under its repository path;
- [ARTIFACTS.json](ARTIFACTS.json) records every file's path, size and sha256;
- beside where each file was, `NAME.summary.json` keeps its settings, code hashes and aggregates, with long row lists replaced by counts;
- `python3 mid/artifacts.py verify` checks the store against the manifest; `python3 mid/artifacts.py restore` puts the raw files back where the
  scripts that read them (`mid/*_tables.py`, `mid/*_score.py`) expect them. Restored files are ignored by git.

The store is on one machine. A copy elsewhere is a decision for the project's owner; the manifest's hashes identify the files wherever they are kept.
Tables under 100 KB, protocols, scripts, briefs and reports are in git as before.

## Commit ids before and after the rewrite

Documents written before the rewrite cite the old ids (protocol freezes, evaluation commits); the corpus repository's release log cites 685cab0.
The rewrite changed no file other than removing the 35 tables, and kept every commit's author date, commit date and message. The old commits are
kept on the local branch `archive/mid-phase2-2026-12-06-full`.

| old | new | commit date (UTC) | subject |
|---|---|---|---|
| 9ace7d7 | f7fb428 | 12-06 00:35 | MID: SEM-001 semantic operations acquired, composed and merged (set S scored once: merged 0.912 answers, 0.... |
| 0ea2726 | 9827182 | 12-06 00:52 | MID: SEM-002 on set S2 (merged 0.856 answers, 0.838 traces; D used and costless), representation controls b... |
| bd181d8 | d16a3a7 | 12-06 01:06 | MID: Rust qualification of 2026-12-06 and EXEC-LIMITS-001 (round 1 ran native arithmetic; acquired-only exe... |
| 8031ba1 | 6963382 | 12-06 01:20 | MID: GROUND-001 round 2 on fresh set F (marks met: two-op 0.583 answers, 0.508 expressions; G4 kept sealed)... |
| 7d98a11 | c5115d0 | 12-06 01:24 | MID: SEM-005 entity recogniser for binding (development only, negative: a gate is brittle, a penalty adds n... |
| 22a9bfe | f63c624 | 12-06 02:36 | MID: ADDRESS-002 dynamic state-dependent addressing (dyn 28/33 on seen formulas against oracle 30; 11/18 on... |
| 76755ca | 7f2838d | 12-06 02:37 | MID: overnight report 2026-12-06 and programme status |
| 8cb2272 | 5df7a06 | 12-06 02:40 | MID: SEM-006 frozen before set S3 is delivered (induced inventory, beam; marks in the script) |
| 2ae3364 | 72d1118 | 12-06 02:50 | MID: SEM-006 confirmation on set S3 (0.988; all marks pass; set too easy to separate readers or representat... |
| 41d4097 | 478f3b4 | 12-06 02:50 | MID: brief for a harder semantic set S4 (SEM-006 system unchanged, frozen at 8cb2272) |
| 7dc35ca | dcfbe72 | 12-06 03:12 | MID: SEM-006 on harder set S4: 0.381 (recognition of unfamiliar wording fails; merging and state mechanisms... |
| 7317618 | 1738696 | 12-06 03:22 | MID: SEM-007 frozen before set S5 is delivered (breadth by merging second-generation learners; development ... |
| 026979e | e1f0c95 | 12-06 03:36 | MID: SEM-007 on fresh hard set S5 (negative: merged breadth 0.425 against 0.394; two marks fail); report up... |
| 7484a42 | 2a310a4 | 12-06 09:20 | MID: ADDRESS-003 protocol, frozen before any addressing arm runs on the corpus selection benchmark (benchma... |
| 2f906e1 | 719fc28 | 12-06 09:24 | MID: GROUND-001 set F audit (200 of 200 answers agree, marks stand) and freeze before G4 is opened (learner... |
| 170d5e7 | 6372b3d | 12-06 09:26 | MID: QUOT and MOD Euclidean in every reference (Z3 learner, Lean semantics, machine, native remainder); Lea... |
| aa8d165 | d4dc678 | 12-06 09:31 | MID: GROUND-001 G4 opened once with the frozen round-2 learner: one operation 0.517 / 0.467, two operations... |
| 91cecb6 | 3c8afb9 | 12-06 09:38 | MID: fixture exporter for the engine's parity test of behaviour rows and sub-goal refutation (ADDRESS-002 d... |
| 05ab857 | 92c2d7d | 12-06 09:39 | MID: SEM-008 (evidence merging) and SEM-009 (recognition from stories with answers; unsaid roles) frozen be... |
| 3ffbdb6 | 26c64c2 | 12-06 10:00 | MID: SEM-008 and SEM-009 on fresh sets S6 and S7 (story answers as supervision: 0.613 to 0.762; local conso... |
| 14e2bae | dbf0a24 | 12-06 10:02 | MID: SEM-008 post hoc on S6: newer checkpoints share the embedding table (identical scores); ctx10k embeddi... |
| 8162c49 | 62646ed | 12-06 10:34 | MID: ADDRESS-003 results (benchmark verified and rerun; with the term stage the 87 need no selector; deeper... |
| 685cab0 | c80d6d0 | 12-06 10:34 | MID: ADDRESS-004 protocol, frozen before the corpus session's sealed deeper selection set is released (same... |
| 28e4f38 | 8287b15 | 12-06 10:35 | MID: report for the day of 2026-12-06 (G4 opened, SEM-008/009, ADDRESS-003, engine PRs, MOD/QUOT) |
