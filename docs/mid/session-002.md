# Mid-training session 002: factored events, and decoding checked against state (2026-12-01)

Autonomous session, 21:45Z to 22:30Z. **Status: EXPLORATORY.**
- Everything is scored on the leave-families-out design of [session 001 §2.7](session-001.md):
  16 partitions of all phrasing families, 1,000 training stories per partition (the first n used),
  400 test stories in held-out families.
- Partitions share families, so the partition-bootstrap intervals are optimistic.
- All phrasing families were written by the analyst. Independently authored test stories are still
  outstanding.
- Base v1 is unchanged, and only its input embeddings are used.

## 0. Summary

1. **Factoring events does not help.** Representing a sentence as factors (event type, direction of
   change, source role) compiled to a frame is *worse* than the indivisible frame classifier.
   - fac-emb − emb: −0.05 [−0.08, −0.02] at n = 1000.
   - Direction improves only at n = 100 (+0.025), and source not at all.
   - **Direction of change is not the main error once families are mixed.** Given the right event
     type, direction is already 93–97% right. MID-SEMANTIC-001's premise does not hold here.
2. **The largest error class was interpretations that cannot execute.** Of emb's held-out errors at
   n = 1000:
   - 18% read "… as she had before" as a comparison with a second entity. **Corrected (23:15Z,
     §3.1):** the entity detector marks "she" as an entity, so the slot is bound; the frame reads an
     entity whose count was never defined;
   - 27% read a first mention ("there were Q shells in E1 's box", "at first , E1 had Q rocks") as
     a *change* to a count that does not yet exist.
3. **Decoding against the computational state fixes much of this.** The fix takes the classifier's
   most probable frame that type-checks: every slot it names is bound in the sentence, and every
   variable it reads is already defined.
   - emb: 0.57 → **0.77** (+0.20 [+0.14, +0.26], 15/16 partitions).
   - Word features (lr): 0.33 → 0.59 (+0.26, 16/16).
   - Nothing is learned and nothing new is supplied: the rule is the executor's own definedness
     check, used at decode time.
   - It is the first result where computational state improves language interpretation.
   - It does not hurt trained phrasings (1.000 at n = 1000).
   - It adds to the pre-training gain rather than replacing it: with the check, 0.54 / 0.63 / 0.77
     for 1k / 10k / 100k embeddings, 100k − 10k +0.14 [+0.10, +0.19], 16/16.

## 1. Factored events (MID-SEMANTIC-001, MID-BIND-001)

`learn.factorise` maps each of the 18 frame types to factors:

| factor | values |
|---|---|
| type | set, groups, change, compare, transfer, half, ask_have / total / diff / share, none |
| dir | +, −, × (change and compare only) |
| src | E1 or E2 (transfer and half only) |

`compile_factors` inverts this exactly: the round trip has 0 failures on 43,939 gold sentences.
- The amount slot is a supplied rule: Q1 if the sentence has a number, else the constant 2.
- **FacArm** trains one classifier per factor, over the same features as the arm it mirrors.
  - `fac-emb` uses emb's features: slot pattern + mean base input embedding.
  - `fac-lr` uses lr's features: word unigrams and bigrams, with entity detection matched to lr
    (fixed before the reported fac-lr run).
- Direction is trained jointly over change and compare sentences, so "more" in "found 3 more" and
  "had 3 more than" share evidence.
- Source makes "took … from" (src = E2) compilable even when no training transfer phrasing has
  that order.

| held-out families | n = 100 | n = 1000 |
|---|---|---|
| emb (frame) | 0.498 | 0.571 |
| fac-emb | 0.457 | 0.518 |
| lr (frame) | 0.477 | 0.329 |
| fac-lr | 0.250 | 0.244 |

Per-factor accuracy on held-out sentences (`tables/session001/factored-summary.txt`):

| | type | dir | dir given right type | src given right type |
|---|---|---|---|---|
| emb, n = 1000 | 0.914 | 0.906 | 0.946 | 0.857 |
| fac-emb, n = 1000 | 0.899 | 0.907 | 0.926 | 0.854 |

- The frame classifier's joint decision is slightly better than independent factor heads.
- Factoring gives the heads *less* context (each head is trained on a subset), and the combinations
  it makes possible are rare in these stories.
- The case it was built for, "took … from", is still wrong as often as before. A source head
  trained on phrasings where the giver comes first has no evidence for the reverse.

## 2. Where the errors are

Type confusions of emb at n = 1000, pooled over 16 partitions: 3,694 wrong sentences
(`tables/session001/confusion-emb-1000.txt`).

| share | gold → predicted | example |
|---|---|---|
| 18% | change × → compare × | "soon , E1 had Q times as many toys as she had before ." |
| 15% | set → change − | "there were Q shells in E1 's box ." |
| 12% | set → change × | "at first , E1 had Q rocks ." |
| 10% | none → set | "E1 was Q years old ." |
| 7% | change − → change + | "E1 gave Q cookies to a bird ." |
| 6% | change − → set | "a dog ate Q of E1 's shells ." |
| 4% | compare − → compare + | "E1 had Q less balls than E2 ." |
| 4% | transfer E2 → transfer E1 | "E1 took Q toys from E2 ." |

- Direction errors (7% + 4%) are a minority.
- The two largest classes choose frames that cannot run: they read a count that was never defined
  (a spurious entity such as "she", or a change before any count exists).

## 3. Decoding checked against state

`CheckedArm` (`emb+chk`, `lr+chk`) uses the unchanged classifier. It ranks training frames by
probability, then takes the first that passes `frame_valid`:
- every E and Q slot the frame names is bound in this sentence;
- every entity the frame reads is already defined in the story state;
- `_h` is read only after it is written.

The state is updated with the chosen frame's destinations, and decoding moves on to the next
sentence. If no frame passes, it falls back to the top frame.

| held-out families | n = 100 | n = 1000 | trace, n = 1000 |
|---|---|---|---|
| emb | 0.498 [0.35, 0.77] | 0.571 [0.43, 0.78] | 0.538 |
| **emb+chk** | **0.708** [0.60, 0.84] | **0.772** [0.58, 0.86] | 0.632 |
| lr | 0.477 | 0.329 | 0.305 |
| lr+chk | 0.624 | 0.588 | 0.542 |

| paired | n = 100 | n = 1000 |
|---|---|---|
| emb+chk − emb | +0.210 [+0.160, +0.258], 15/16 | +0.201 [+0.143, +0.257], 15/16 |
| lr+chk − lr | +0.147 [+0.088, +0.215], 16/16 | +0.259 [+0.167, +0.354], 16/16 |
| emb+chk − lr+chk | +0.084 [+0.037, +0.131] | +0.184 [+0.114, +0.260] |

**Caveats:**
- **Trace rises less than answer accuracy** (emb: +0.09 against +0.20). The check sometimes picks
  a valid frame that is still wrong but gives the right answer, for example *set* in place of
  *change* on a count that happens to equal the result. Trace is the honest number: 0.63.
- **The check relies on a property of these stories:** a count is introduced before it changes.
  Stories where a change is the first mention ("Lily lost 3 of her apples" with no prior count)
  would be rejected. They do not occur in this generator.
- **Trained phrasings are not harmed** (fresh stories in the training families, 16 partitions,
  `tables/session001/checked-trainfam.txt`):

  | | n = 100 | n = 1000 |
  |---|---|---|
  | emb | 0.960 | 1.000 |
  | emb+chk | 0.967 | 1.000 |
  | lr | 0.987 | 1.000 |
  | lr+chk | 0.991 | 1.000 |

**Base quality under the check (21:58Z).** Same partitions, input embeddings from the F1 checkpoints
pre-trained on 1k, 10k and 100k sentences (`tables/session001/checked-basequality.txt`):

| exact answer (trace) | 1k | 10k | 100k (base v1) |
|---|---|---|---|
| emb, n = 1000 | 0.318 (0.291) | 0.463 (0.427) | 0.571 (0.538) |
| **emb+chk**, n = 1000 | 0.535 (0.395) | 0.629 (0.492) | **0.772** (0.632) |

For emb+chk at n = 1000:
- 100k − 10k: +0.143 [+0.101, +0.189], 16/16;
- 10k − 1k: +0.094 [+0.031, +0.161];
- 100k − 1k: +0.237 [+0.176, +0.298], 16/16.

The two gains are roughly additive. The state check adds about +0.2 at every base, and pre-training
adds about +0.24 with or without the check. Neither has levelled off.

### 3.1 Ablation: sentence binding or story state? (23:15Z, after the session)

`frame_valid` has two parts. `+chkslot` keeps only the sentence-binding test; `+chkdef` keeps only
the story-state definedness test. The partitions and n = 1000 are as in §3
(`tables/session001/checked-ablation.json`).

| | exact | trace | right answer, wrong trace |
|---|---|---|---|
| emb | 0.571 | 0.538 | 0.033 |
| emb+chkslot | 0.571 | 0.538 | 0.033 |
| emb+chkdef | 0.772 | 0.632 | 0.140 |
| emb+chk | 0.772 | 0.632 | 0.140 |
| slots (no semantics) | 0.057 | 0.000 | 0.057 |
| slots+chk | 0.081 | 0.000 | 0.081 |
| lr+chkslot | 0.357 | 0.329 | 0.028 |
| lr+chkdef | 0.536 | 0.499 | 0.037 |

- **The whole emb gain comes from story-state definedness.** The slot test never changes an emb
  decision: 0/16 partitions differ, and emb+chk − emb+chkdef is exactly 0.
  - So the §2 account of the 18% class was wrong. The sentence does contain a second "entity": the
    detector marks "she", "he" or "dad" as one (209 of 6,571 held-out sentences in partitions 0–3).
    The state check rejects it because that entity never had a count.
  - For lr the slot test does contribute: lr+chk 0.588, lr+chkdef 0.536.
- **What the veto fixes** (emb, partitions 0–3): 420 sentence decisions changed, 398 to the gold
  frame, 0 from right to wrong.
  - 177 of the fixes (44%) reject a frame that reads a spurious entity. The state check is doing
    coreference work: a never-introduced "she" cannot be a source.
  - 221 (56%) are set-versus-change.
- **The state alone does not interpret.** slots+chk is 0.081; emb+chk − slots+chk is +0.69, 16/16.
  The state filters semantic candidates; it does not replace them.
- **The check raises lucky answers.** Right answer with a wrong trace rises from 3.3% to 14.0%.
  Trace (0.632) remains the honest number.

## 4. What this means for the programme

**Mid-training as executable semantics.**
- The state is not only where answers are computed. It also constrains which interpretation of a
  sentence is possible.
- The largest single gain in either session came from letting the executor veto readings it cannot
  run, not from better word representations.
- This is cheap and exact, and it generalises to any typed primitive: a graph traversal that finds
  no edge, or a unit mismatch, can veto in the same way.

**Next:**
1. **Make the check *soft*.** Use the state as evidence in a beam over interpretations, not a hard
   filter. That handles stories that break the introduce-before-change assumption. It was measured
   on trained phrasings (no harm) and on base quality (additive) in §3.
2. **Coreference (MID-BIND).** "as she had before" is now handled by the slot check. A pronoun
   bound to an entity would let the frame name it, and would be needed once two entities share a
   gender.
3. **The story-state graph (MID-GRAPH-001).** Per-entity counts as typed nodes with ownership edges
   (transfer moves an edge weight), queried by ask frames. The validity check generalises directly
   to graph queries with no match.
4. **Independently authored evaluation stories.** Still the main limit on every generalisation
   claim here.
5. **Transformer arm.** Still not run.

## 5. Reproduce

```sh
python3 mid/factored.py OUT.json --partitions 16 --sizes 100,1000 --test-n 400                       # §1 (emb, fac-emb, lr, fac-lr)
python3 mid/factored.py OUT.json --partitions 16 --sizes 100,1000 --test-n 400 --arms lr,fac-lr      # §1, fac-lr matched
python3 mid/fac_summary.py OUT.json
python3 mid/fac_confusion.py emb 1000 16                                                             # §2
python3 mid/factored.py OUT.json --partitions 16 --sizes 100,1000 --test-n 400 --arms emb,emb+chk,lr,lr+chk   # §3
python3 mid/factored.py OUT.json --trainfam --partitions 16 --sizes 100,1000 --test-n 400 --arms emb,emb+chk,lr,lr+chk   # §3 trained families
python3 mid/factored.py OUT.json --base ckpt/fblock-F1-1k --partitions 16 --sizes 100,1000 --test-n 400 --arms emb,emb+chk   # §3 base quality (also F1-10k)
```

The run outputs are in `docs/mid/tables/session001/`: `factored.json`, `factored-faclr.json`,
`checked.json`, `checked-trainfam.json`, `checked-base-*.json`, and their summaries.
`factored-summary.txt` predates the fac-lr entity-detection fix; use `factored-faclr-summary.txt`
for fac-lr. Compute was about 6 CPU-minutes, single-threaded at nice 10.
