# QLM-ATTENTION-LEARN-003: query-dependent band attention (10k)

**Protocol:** `docs/qlm-attention-learn-003-protocol.md`, with its non-inferiority rule.

**Setup:**
- the mechanism and checks of ATTENTION-LEARN-001 and 002;
- every arm learned from exactly uniform;
- every step of B and BC ended by early stopping, so both pass strict admissibility;
- choices on dev 0-999; report on select (development); confirm5 sealed.

**Tables:** `docs/tables/attnlearn3-10k.{json,log}`.

**Engine:** query-dependent band offsets qb (engine 8b48d03).

## Result

| arm | learned | parameters | per-token attention cost | dev 0-999 (by round) | select |
|---|---|---|---|---|---|
| U | none | 0 | O(1) | 5.3334 | 5.3371 |
| P | bb | 4 | O(1) | 5.2744 | 5.2766 |
| **B** | qb: s = q · qb[band] | **68** | **O(1)** | 5.2727 / 5.2616 / 5.2560 | **5.2655** |
| CP | M + bb | 293 | O(n) | 5.2555 | 5.2659 |
| **BC** | qb + M | 357 | O(n) | 5.2627 / 5.2493 / 5.2461 | **5.2574** |

| contrast | diff [95%] | counts | 5-9 | 10+ | retrieval-eligible | rarer words |
|---|---|---|---|---|---|---|
| B − U | −0.0715 [−0.0826, −0.0606] | **yes** | −0.080 | −0.105 | −0.047 | −0.013 |
| B − P | −0.0110 [−0.0157, −0.0064] | no | −0.020 | −0.015 | −0.020 | −0.007 |
| **CP − B** | **+0.0004 [−0.0051, +0.0060]** | no | −0.000 | +0.001 | −0.019 | +0.028 |
| BC − B | −0.0081 [−0.0135, −0.0028] | no | −0.013 | −0.010 | **−0.040** | +0.034 |
| BC − CP | −0.0085 [−0.0108, −0.0063] | no | −0.012 | −0.011 | −0.021 | +0.006 |

**The non-inferiority rule: B is non-inferior to CP within 0.05.** CP − B's interval,
[−0.005, +0.006], lies entirely above −0.05. In fact the two are indistinguishable at ±0.006.

## Readings

1. **Constant-cost query-dependent bands match per-word content-and-position attention.**
   - B scores 5.2655, against CP's 5.2659.
   - B uses 68 parameters and can run from four band aggregates at constant cost per token. CP
     uses 293 and scores every earlier word.
2. **The band preference really depends on the query.** B's learned qb has query parts with norms
   of 1.1-1.7 per band, as large as its constant (plain-bias) parts. B is not just P (B − P =
   −0.011, interval excluding 0).
3. **BC is the best model:** 5.2574. Per-word content adds a real but small 0.008 on top of
   query-dependent bands.
   - Its gain is concentrated on **retrieval-eligible tokens** (−0.040), targets already seen in
     the sentence, where bands cannot single out the word.
   - It slightly hurts on rarer words (+0.034).
   - This is the predicted division of labour: **bands for context, content for recall.**
4. **Against the targets, at 10k on select:**
   - BC: 5.2574, 0.055 from TF-ATT-4 (5.202);
   - B: 5.2655, 0.064 from it, at constant cost;
   - from the original Q-LM's 5.4790: −0.222 (BC) and −0.214 (B).

## Choice for ATTENTION-SCALE-001 (the protocol's fixed rule)

The strongest arm by dev 0-999 is **BC (5.2461)**, so the 100k run takes BC first, then B.

## Caveats

- **Development results at 10k.**
- **Unbuilt and unmeasured:** B's constant-cost execution is mathematically exact, but the engine's
  band-aggregate path (and its parity and drift tests on long sequences) is not built, so the
  saving is unmeasured.
- **Short sentences:** retrieval-eligible tokens are 6% of select. Longer contexts may make
  per-word recall matter more.
