# Brief: write short word problems

You are the independent author of an evaluation set. Files: `vocab.txt` (allowed words, one per line) and this brief.

## Language
- Lower-case tokens separated by single spaces. Punctuation is its own token (`.` `,` `?`). EVERY token must be a line of vocab.txt.
- Quantities are written ONLY as: zero two three four five six seven eight nine ten eleven twelve fifteen sixteen twenty. Never use
  digits, and never use `one`, `both`, `half`, `pair` or `dozen` as a quantity (ordinary non-quantity use of `one` is allowed).
- Each problem is a short children's story of 1 to 6 sentences whose LAST sentence is the question, ending in `?`.

## Quantity rules
Each quantity is one token. A problem has 2 to 5 quantities. Give every quantity its 0-based token index. The answer must follow from the
story by everyday reasoning, with one correct answer.

## Operations (meaning, on numbers a and b)
- add: a plus b. mul: a times b. absdiff: the larger minus the smaller. max2: the larger. rem: the remainder when a is divided by b (b > 0).
- Single problems need exactly one operation on two of the quantities. Double problems need two: the second applied to the first's result
  and a third quantity (or to two quantities' results, if you also annotate it). Choose natural combinations.

## What to write: 200 problems
- 120 single: 24 for each operation. 80 double, spread over at least 8 different pairs of operations, all five operations used.
- Vary situations, people, objects, sentence order, phrasing and the order quantities appear. No fill-in-the-blank templates: at most two
  problems may share a sentence frame.
- About 40% should contain quantities that are not needed, some belonging to other people or other things.
- In some problems the wording should not give the operation away: understand the story to know it. Be natural, not tricky for its own sake.

## Output: `items.jsonl`, one JSON object per line
id, text (token string), kind ("single"/"double"), quantities (list of {index, word, value, owner, thing}), expression (nested list of
operation and arguments; an argument is a token index or a nested expression, operands in the operation's order), answer (integer),
answer_entity (what or whose quantity is asked for), needed (token indices used).
Also `validate.py`, checking every rule above that can be checked: vocabulary, indices, values, expression evaluates to answer, counts,
duplicates, and that `rem` has b > 0.
After validation passes, re-read every item as a reader would; fix or replace any whose answer is arguable. Then write SHA256SUMS.
