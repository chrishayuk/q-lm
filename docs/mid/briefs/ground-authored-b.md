# Brief B: short story problems

You are an independent author. Read only this file and `../vocab.txt` (allowed words, one per line). Nothing else in the repository.

## Language
- Lower-case tokens separated by single spaces; punctuation is its own token (`.` `,` `?` `"`). Every token that is not a quantity must be a line of vocab.txt.
- Quantities are digits (`3`, `45`, `137`): whole numbers from 2 to 400, at least a third of them above 20. Never write a quantity as a word; never use
  `half`, `both`, `pair`, `dozen`, `twice`, or ordinals as a quantity. (`one` as a pronoun is fine.)
- 1 to 5 sentences. The LAST sentence asks the question and ends in `?`. The answer must follow by everyday reasoning and be unique.

## Operations
add a+b; mul a*b; absdiff larger minus smaller; max2 the larger; rem remainder of a divided by b (b>0). All answers whole numbers below 5000.
- 250 problems: 110 single (22 per operation), 140 double over all the natural pairs of operations, none over 14.
- A two-step problem is op2(op1(x, y), z) or op2(z, op1(x, y)), three different quantity tokens. Choose combinations that make natural stories.

## Variety
Set the stories in the world: animals, weather, farms, boats, trips, building, cooking, plants, machines. Prefer descriptions of situations over gifts between children. Vary sentence structure strongly: conditions, subordinate clauses, passives, facts given after the question-relevant number, quantities as measurements (miles, hours, steps) as well as counts.
Write each story yourself in your own words, no templates and no script-generated text (a script may tokenise, index and check). No two stories share a sentence once
numbers and names are masked. Include unneeded quantities in about half, of several kinds: same thing owned by someone else, another thing, a time or an age.
In some stories the words most people associate with an operation point to a different one; the story must still be natural and clear.

## Output, in this directory: items.jsonl, one object per line
id, text, kind ("single"/"double"), quantities [{index, value, owner, thing}] (0-based token index), expression (nested list [op, arg, arg], an argument is a token index or a nested
list, operands in the operation's order), answer, needed (token indices), steps: one per operation, in the order they are applied, each {"op", "sentence": 0-based index of the sentence that
most expresses the relation, "subject": whose or what quantity results}.
Also validate.py checking everything checkable, run until it passes; re-read every item as a reader and replace any whose answer is arguable; then SHA256SUMS.
Report: counts by kind and pair, shares, validator status, sha256 of items.jsonl, what you read, weaknesses.
