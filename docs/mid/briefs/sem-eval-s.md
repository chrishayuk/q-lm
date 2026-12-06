# Brief SEM-S: short stories that keep count

You are an independent author. Read only this file, `teacher.py` (a validator) and `../vocab.txt` (allowed words, one per line) in this directory tree. Nothing else in the repository, and none of the sibling directories.

## Language
- Lower-case tokens separated by single spaces; punctuation is its own token (`.` `,` `?` `"`). Every token that is not a quantity must be a line of vocab.txt (check; many everyday words are missing).
- Quantities are digits from 1 to 60 (`3`, `27`), never words. Do not use `half`, `both`, `pair`, `dozen`, `twice`, `double`, or ordinals as quantities, and do not write `a`/`an`/`another`/`one` to mean the quantity 1.
- People are single-token first names. Each sentence or story is about ONE kind of countable thing (apples, marbles, shells, ...): never mention a count of a second kind of thing, an age, a time or a price.

## Operations (the meaning is exact; `a`, `b` are people, `n` the number in the sentence)
| op | meaning | example |
|---|---|---|
| own | a has n | `lucy has 3 apples .` |
| some | a has an unstated number | `tom has some apples .` |
| gain | a gets n more, from nobody in the story | `lucy finds 2 more shells .` |
| lose | a has n fewer, to nobody in the story | `ben eats 4 of his grapes .` |
| transfer | a gives n to b (a has n fewer, b has n more) | `lucy gives tom 2 apples .` / `tom takes 2 apples from lucy .` (a = lucy, b = tom in both) |
| more | b has n more than a (this tells us how many b has) | `tom has 2 more apples than lucy .` (a = lucy, b = tom) |
| fewer | b has n fewer than a | `mia has 3 fewer stickers than sam .` (a = sam, b = mia) |
| total | a and b have n altogether; a is the one whose count the reader already knows, b the one it tells us | `sam and mia have 10 marbles together .` |
| q_count | how many does a have (now)? | `how many apples does lucy have left ?` |
| q_total | how many do a and b have altogether? | `how many do tom and lucy have in all ?` |
| q_diff | how many more does a have than b? | `how many more shells does tom have than lucy ?` (a = tom, b = lucy) |
| none | a sentence that changes no count | `it was a sunny day .` |

## What to write
160 stories. Each is 2 to 6 statement sentences followed by ONE question (the last sentence). Every sentence expresses exactly one operation from the table.
- The counts must make sense in order: an operation may only use a count the reader already knows (`gain`, `lose`, `transfer`, `more`, `fewer` need the count of `a`, and `transfer` of `b` too; `total` needs the count of a and tells b; the question needs every count it asks about). No count goes below 0. The answer is unique.
- Use every operation often and in many combinations: at least 25 stories each containing `transfer`, `more`, `fewer`, `total`, `some` (a `some` person later gets a count from `total`, `more` or `fewer`, or is never counted), and all three kinds of question at least 40 times each. About 30 stories contain one `none` sentence.
- **Pronouns:** in about 70 stories, one or more roles in a sentence after the first are filled by a singular pronoun (`she he her him his hers`) instead of the name. Rule: the person of matching gender; if two such people have been mentioned, the most recently mentioned one. Use each name with its usual gender.
- **Names:** stories with ids S-001 to S-080 use only: lucy tom mia ben sam anna max lily tim sue jack emma leo amy bob kim dan zoe joe mary. Stories S-081 to S-160 use only: john sara nick ella fred paul jane lisa ann pete kate jim meg ted jill sally billy molly jenny sarah peter alice david.
- Write as several different storytellers would (plain, chatty, old-fashioned, terse, playful). This is an evaluation set: honest variety, neither tricky nor formulaic. Write every story yourself; no templates or script-generated text (a script may tokenise, index and check). No two stories share a sentence once numbers and names are masked.

## Output, in this directory: items.jsonl, one object per line
`{"id": "S-001", "text": "lucy has 5 apples . she gives tom 2 . ...  ?", "sentences": [{"op": "own", "a": "lucy", "b": null, "n": 5}, {"op": "transfer", "a": "lucy", "b": "tom", "n": 2}, ...], "answer": 3}`
- `sentences`: one entry per sentence, in order: the operation, the NAMES of the people filling its roles (resolve pronouns to names), and the number (null when the operation has none).
- Note `transfer` needs the receiver to have a known count before it happens.
- Run `python3 teacher.py stories items.jsonl ../vocab.txt` until it prints ok (it replays every story and checks the answer), re-read every story as a reader and replace any that is unclear, then write SHA256SUMS.
Report: counts per op and question kind, stories with pronouns, validator status, sha256 of items.jsonl, what you read, weaknesses.
