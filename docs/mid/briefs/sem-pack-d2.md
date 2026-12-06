# Brief SEM-D: multiples, leftovers, the larger, the gap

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
| times | b has n times as many as a (this tells us how many b has) | `tom has 3 times as many shells as lucy .` (a = lucy, b = tom) |
| leftover | a puts all of a's things into equal groups of n and keeps only the ones left over (a now has the remainder) | `ben packs his eggs into boxes of 6 and keeps only the ones that do not fit .` |
| q_max | of a and b, how many does the one with more have? | `how many stickers does the one with more have , mia or sam ?` |
| q_gap | how far apart are the counts of a and b (the larger minus the smaller; the question does not say who has more)? | `what is the difference between the shells of tom and the shells of lucy ?` |

## What to write
60 sentences for each of: **times, leftover, q_max, q_gap** (240 items, ids `D-<op>-NN`). Only these four operations. The number in a `times` sentence is from 2 to 9 and in a `leftover` sentence from 2 to 12. In about half of the `times` sentences the person compared to (a) comes first. `q_gap` must not say or imply which person has more (never "how many more does ... have than ...").

## Output, in this directory: items.jsonl, one object per line
`{"id": "D-times-01", "op": "times", "text": "...", "a": <token index of the name filling role a, 0-based, or null>, "b": <token index or null>, "n": <token index of the digit token, or null>}`
- One sentence per item, ending in `.` (statements) or `?` (questions). Statements with a number contain exactly one digit token; `some` and the questions contain none.
- Roles are filled by NAMES in these items (no pronouns for a role), each name once per sentence.
- Use only these names: lucy tom mia ben sam anna max lily tim sue jack emma leo amy bob kim dan zoe joe mary.
- Write every sentence yourself; no templates or script-generated text (a script may tokenise, index and check). No two sentences the same once numbers and names are masked. Vary the verbs, the word order (which person comes first), the tense, the things, and the tone, as several different storytellers would; keep each sentence natural and unambiguous to a child.
- Then run `python3 teacher.py pack items.jsonl ../vocab.txt` until it prints ok, re-read every item as a reader, and write SHA256SUMS.
Report: counts per op, validator status, sha256 of items.jsonl, what you read, weaknesses.

## Additional requirements for this pack (second generation; they take precedence where they are stricter)
The sentences of this pack must cover a WIDE range of ways of saying each operation, as found in stories by many different writers, while each stays natural and unambiguous.
- Mix past and present tense about evenly. Use at least twenty different main verbs or constructions per statement operation (for example, for having fewer afterwards: ate, sold, broke, dropped, lost, wilted,
  popped, gave away to nobody named, threw away, used up, spilled, ...; for having more afterwards: found, bought, baked, picked, won, was given by nobody named, made, caught, ...), possessives
  ("3 of the kites of tom ...", "tom ... 3 of his kites"), fronted phrases ("at the fair , ...", "the next day , ..."), and passive or impersonal turns ("3 of the balloons of sam popped").
- No sentence frame (the sentence with names, numbers and the thing masked) may be used more than three times.
- Questions: at least ten clearly different wordings per question operation.
- Every role must still be filled by a NAME that is a token of the sentence, as the format requires.
