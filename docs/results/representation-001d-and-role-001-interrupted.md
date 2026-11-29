# REP-001D and ROLE-001: interrupted at 20:13-20:15Z on 2026-11-29 (incomplete; criteria unchanged)

Both runs were stopped on review, to move the programme to single-head attention parity. They are
recorded as **incomplete**. Their artefacts are kept, and their pre-registered criteria are not
changed after the fact.

## REP-001D (class-shared corrections, 1k)

**Stopped** during R6 at λ = 1, before R6 at λ = 10, R6-perm, or any select scoring.

| arm | sweeps | dev 0-999 | K0 dev 0-999 |
|---|---|---|---|
| R6, λ = 1 | 5 | 6.4392 (converging) | 6.2331 |

For comparison, independent rows (REP-001A) at λ = 1 reached 6.4288. With 259 shared rows instead
of about 1,075 independent ones, the walk overfits about as much. **No reading:** the
protocol's readings need the R6 choice and R6-perm, which were not run. Log:
`docs/tables/rep001d-1k.log`.

## ROLE-001 (causal HMM occurrence roles, 10k)

**Stopped** after H1, with K0, K1, K2 and H1 complete. Not run: H1-shuf, K4, H2, K3 and H3. The
select contrasts for the completed arms were computed from their saved per-token files, with the
protocol's own groups and bootstrap. Files: `docs/tables/role001-10k-partial.{json,txt}`,
`docs/tables/role001-10k.log`, `runs/role001/10k/*.tok.npy`.

| arm | inputs | dev 0-999 | select |
|---|---|---|---|
| K0 (matched refit) | 64 | 5.4758 | 5.4790 |
| K1 (static class) | 96 | 5.4776 | 5.4800 |
| K2 (token-average role) | 96 | 5.4550 | 5.4597 |
| **H1 (causal occurrence role)** | 96 | **5.4247** | **5.4255** |

| contrast | diff [95%] | counts | by position (0-1 / 2-4 / 5-9 / 10+) |
|---|---|---|---|
| **H1 − K2** (the frozen reading) | −0.0342 [−0.0434, −0.0255] | no (under 0.05) | −0.024 / −0.120 / −0.012 / +0.004 |
| H1 − K0 | −0.0534 [−0.0656, −0.0417] | **yes** | −0.068 / −0.141 / −0.022 / −0.012 |
| K2 − K0 | −0.0192 [−0.0268, −0.0119] | no | |
| K1 − K0 | +0.0010 [−0.0082, +0.0101] | no | |

**Reading (frozen rule).** Contextual roles beyond static token information are not established:
H1 − K2 is −0.034, with its interval excluding 0, but under the 0.05 threshold. The other readings
(context assignment, roles of read nodes) were not run.

**Observations (not readings):**
- The causal role gives the largest gain of the evening against a matched refit: H1 − K0 counts.
  The gain over static roles is concentrated at **positions 2-4 (−0.12)** and is about 0 at 10+.
- The HMM roles add *local structural context* near the start of the sentence. They do not add the
  long-range contextual information that the transformer supplies (STRUCTURE-001: the S2 + TF gain
  is −0.24 at positions 5-9).
- Static class inputs (K1) add nothing.
- The test is limited: roles enter only the decoder. Using them to address, bind or compose is
  untested.
