# Brief SEM-C: unknown amounts, totals, and who a pronoun means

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

## What to write
1. 60 sentences for each of: **some, total, q_total** (180 items, ids `C-<op>-NN`), names only, as in the format below. In `total` sentences vary which of the two people (the known one, a, or the one being told, b) comes first.
2. 150 **ref** items (ids `C-ref-NNN`): one sentence in which one or two singular pronouns (`she he her him his hers`) stand for people mentioned earlier. Format:
   `{"id": "C-ref-001", "op": "ref", "text": "she gave him 3 more .", "prior": ["tom", "lucy"], "ref": {"0": "lucy", "2": "tom"}}`
   - `prior`: the 2 or 3 people already mentioned in the story so far, ordered from least to most recently mentioned.
   - `ref`: token index (as a string) of each pronoun that stands for a person, and that person. Rule a reader would use: the person of matching gender; if two people of that gender are in `prior`, the most recently mentioned one. About a quarter of the items should need the recency rule. Use each name with its usual gender.
   - The sentences may be about anything that happens to counted things (having, finding, losing, giving, comparing, asking how many) and may also contain names. Vary where the pronoun sits (subject, object, possessive).

## Output, in this directory: items.jsonl, one object per line
`{"id": "A-own-01", "op": "own", "text": "...", "a": <token index of the name filling role a, 0-based, or null>, "b": <token index or null>, "n": <token index of the digit token, or null>}`
- One sentence per item, ending in `.` (statements) or `?` (questions). Statements with a number contain exactly one digit token; `some` and the questions contain none.
- In the some, total and q_total items roles are filled by NAMES (no pronouns), each name once per sentence.
- Use only these names: lucy tom mia ben sam anna max lily tim sue jack emma leo amy bob kim dan zoe joe mary.
- Write every sentence yourself; no templates or script-generated text (a script may tokenise, index and check). No two sentences the same once numbers and names are masked. Vary the verbs, the word order (which person comes first), the tense, the things, and the tone, as several different storytellers would; keep each sentence natural and unambiguous to a child.
- Then run `python3 teacher.py pack items.jsonl ../vocab.txt` until it prints ok, re-read every item as a reader, and write SHA256SUMS.
Report: counts per op, validator status, sha256 of items.jsonl, what you read, weaknesses.
