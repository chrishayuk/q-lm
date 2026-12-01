# QLM-NAME-RECALL-002: distance is not the bottleneck; the value read barely carries the name

**Protocol:** `docs/qlm-name-recall-002-protocol.md`, frozen before any run.

**Runs:**
- development cases (F1–F5): 2026-11-30T23:45–23:49Z;
- the sealed confirmation cases (C1–C5), run once: 23:50–23:54Z.

Each run is 54 names × 5 frames × 5 arms = 1,350 `qlm block probe` runs (qlm main 5f12ee9), one
thread. Tables: `docs/tables/namerecall002{,-confirm}.{json,log}`.

**Checks (both runs):**
- every class's logit parts from the CLI equal an independent numpy recomputation from the
  checkpoint's arrays, to 5.0e-7 (the CLI prints 9 decimals);
- A2 equals A3a exactly (the contract);
- A0 reproduces NAME-RECALL-001 (max |S| gap 5.6e-4 at 001's 3-decimal precision).

## Development cases (F1–F5, 270 per arm)

| arm | change | mean S [95%] | counts | N top name | mean p(N) | weight on X |
|---|---|---|---|---|---|---|
| A0 | as fitted | +0.028 [−0.078, +0.137] | no | 2.2% | 1.06% | 7.0% |
| A1 | distance removed (content only) | +0.053 [−0.050, +0.162] | no | 1.9% | 1.02% | 13.5% |
| A2 = A3a | all attention on X (the value read is e_N) | **+0.437 [+0.004, +0.905]** | **yes** | 5.6% | 1.18% | 100% |
| A3b | an oracle read along W_R[:, N] at ‖e_N‖ | +4.692 [+3.639, +5.810] | yes | 35.2% | 27.4% | 100% |

| difference (paired over names) | mean [95%] |
|---|---|
| A1 − A0 | +0.026 [−0.009, +0.060] |
| A2 − A0 | +0.409 [+0.007, +0.844] |
| A3b − A3a | **+4.255 [+3.336, +5.221]** |

## The registered interpretation, and what it does not capture

**Registered:** "A1 fails, A2 counts: perfect routing suffices, so addressing and routing are the
bottleneck, not distance alone." That is the outcome by the registered rule. But its word
"suffices" is stronger than the data:
- A2 clears the threshold with an interval whose lower end is +0.004;
- under perfect routing the earlier name is the top name only 5.6% of the time, with a mean
  probability of 1.2%;
- the oracle read (A3b) gets 35% and 27%.

**Descriptively:**
1. **Distance is not the bottleneck.** Removing it doubles the attention on the earlier name, but
   the specific boost does not change (A1 − A0 +0.026, n.s.).
2. **Perfect routing gives a weak, marginal identity push** (+0.44 logits).
3. **Most of what the read channel could carry is not delivered by the actual value.** Reading the
   name's own word vector gives +0.44. A read aligned with what the prediction table needs gives
   +4.69. The gap is +4.26.
   - This does **not** establish whether identity is missing from the static word vectors, or
     present but poorly decoded by the current readout. A3b shows headroom in the read channel
     under this readout. It says nothing about which side loses the identity.
   - Stage 2 (a readout refit) and learned value representations separate the two.

## The confirmation run, and why it can't confirm A2

On the sealed frames C1–C5:
- A0 +0.021 [−0.092, +0.132], no;
- A1 +0.049 [−0.061, +0.158], no;
- A1 − A0 +0.028 [−0.007, +0.063];
- **A2 = A3a and A3b are identical to the development values to the last digit** (+0.4369 and
  +4.6920);
- A2 − A0 is +0.416 [−0.004, +0.869]. Its interval now includes 0, because A0 changed.

That is by construction, not by replication. With the route forced, the state is
[e(current word); read]. The current word is "named" in every frame, and the read is e_N or the
oracle. **Nothing else in the sentence enters this one-block model's prediction.** It has no
contextual representation: the earlier words can affect the prediction only through the attention
weights, and forcing the route removes even that.
- So C1–C5 cannot independently confirm A2. They show that, for this architecture, A2 and A3 are
  properties of the pair (current word, name) alone.
- The protocol's confirmation design assumed frame-dependent arms. That assumption was wrong for
  A2 and A3, and is recorded here as a design error, not a confirmation.
- **For future confirmations:** use fresh names and, where the query word is fixed by design,
  different query words (not only "named"), as well as fresh frames. Check in advance which inputs
  each arm actually depends on.

## What it means for the next mechanism

Under the existing values and readout, **perfect routing gives little identity-specific recall**.
- Where it looks is not the main limit.
- Whether the limit is in the values, the readout, or how they fit together is open.
- Nothing here shows that more than one operation or layer is necessary. A single operation with
  learned values, or a refitted readout, is not ruled out.

This points at value representations (a learned value projection, or values that are not the
word's own static vector), and at contextual representations, as the next mechanisms to test.
Stage 2 (a readout refit, the research session's) remains as registered. A different readout
could also learn to decode identity from the existing values.

## Limits

- One checkpoint (BC-100k) and its early-stopped readout.
- Single-sentence frames.
- 54 names.
- A3b is an upper bound for the read channel. No blend of the existing value vectors produces it.
