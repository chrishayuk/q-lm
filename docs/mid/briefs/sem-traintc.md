# Brief SEM-TC: longer stories that keep count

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
| none | a sentence that changes no count | `it was a sunny day .` |

## What to write
160 stories. Each is 3 to 7 statement sentences followed by ONE question (the last sentence); at least 60 stories have 5 or more statements. Every sentence expresses exactly one operation from the table.
- The counts must make sense in order: an operation may only use a count the reader already knows (`gain`, `lose`, `transfer`, `more`, `fewer`, `times`, `leftover` need the count of `a`, and `transfer` of `b` too; `total` needs the count of a and tells b; the question needs every count it asks about). No count goes below 0; every count stays below 600. The answer is unique.
- The number in a `times` sentence is from 2 to 9 and in a `leftover` sentence from 2 to 12; `q_max` is only asked when the two counts differ; `q_gap` must not say who has more.
- At least 110 stories contain one or more of `times`, `leftover`, `q_max`, `q_gap`, always together with other operations (`transfer`, `more`, `fewer`, `total`, `some`, `gain`, `lose`), in many combinations; each of those four at least 35 times. The other 50 stories use none of the four. All five kinds of question at least 25 times each. About 30 stories contain one `none` sentence, anywhere in the story.
- Make the question depend on the whole story where you can: the count asked about should usually have been changed or told by several sentences.
- **Pronouns:** in about 80 stories, one or more roles in a sentence after the first are filled by a singular pronoun (`she he her him his hers`) instead of the name. Rule: the person of matching gender; if two such people have been mentioned, the most recently mentioned one. In at least 25 of these stories two people of the same gender have been mentioned, so the recency rule decides. Use each name with its usual gender.
- **Names:** stories with ids TC-001 to TC-080 use only: lucy tom mia ben sam anna max lily tim sue jack emma leo amy bob kim dan zoe joe mary. Stories TC-081 to TC-160 use only: john sara nick ella fred paul jane lisa ann pete kate jim meg ted jill sally billy molly jenny sarah peter alice david.
- Write as several different storytellers would (plain, chatty, old-fashioned, terse, playful), and vary how stories open. This is a set of practice stories with answers: honest variety, neither tricky nor formulaic. Write every story yourself; no templates or script-generated text (a script may tokenise, index and check). No two stories share a sentence once numbers and names are masked.

## Output, in this directory: items.jsonl, one object per line
`{"id": "TC-001", "text": "lucy has 5 apples . she gives tom 2 . ...  ?", "sentences": [{"op": "own", "a": "lucy", "b": null, "n": 5}, {"op": "transfer", "a": "lucy", "b": "tom", "n": 2}, ...], "answer": 3}`
- `sentences`: one entry per sentence, in order: the operation, the NAMES of the people filling its roles (resolve pronouns to names), and the number (null when the operation has none).
- Note `transfer` needs the receiver to have a known count before it happens.
- Run `python3 teacher.py stories items.jsonl ../vocab.txt` until it prints ok (it replays every story and checks the answer), re-read every story as a reader and replace any that is unclear, then write SHA256SUMS.
Report: counts per op and question kind, stories with pronouns, validator status, sha256 of items.jsonl, what you read, weaknesses.

## Additional requirements for this set (they take precedence where they are stricter)

This set must be HARDER to read than a plain one, while staying natural and unambiguous to a careful human reader under the rules above.
- At least 110 stories have six or seven statements before the question.
- Mix tenses freely (past and present, also within the set's storytellers), and use many different verbs and constructions for every operation: for losing things (ate, sold, broke, dropped, wilted, popped,
  gave away to nobody in particular, ...), for getting things (found, bought, baked, picked, won, was given, ...), possessives ("3 of her roses wilted", "the kites of tom"), fronted phrases
  ("at the fair , ...", "the next day , ..."), passive or impersonal turns where the vocabulary allows. No sentence frame should serve more than about six stories.
- At least 60 of the pronoun stories have two people of the pronoun's gender already mentioned when the pronoun appears (the rule above then decides).
- At least 40 stories contain a `none` sentence, and some `none` sentences should mention a number-free detail about a named person already in the story (never a count).
- Questions: use at least four different wordings for each question kind.
- **Unsaid roles.** In about 40 stories (not more than 50, not fewer than 30), one or more operation sentences leave a person's role UNSAID, because the story so far makes it plain who is meant: "ted collected 5 times as many ." (as the person just counted), "then 3 more turned up ." (for the person the story is following), "2 of them broke .", "she gave away 4 ." (to the other person of the story, when a transfer is plainly meant and there are only two people), "how many more does jill have ?" (than the other person). Use whatever natural ways of leaving a role unsaid occur to you, not only these. Only do this where a careful reader has no doubt who fills the role; in the `sentences` labels give the NAME of every role as that reader understands it, said or unsaid. The other stories say every role in its sentence. Do not leave the number unsaid. Write `unsaid.json`: the list of ids of the stories with an unsaid role.
- **Voices.** Your storytellers: a fairy-tale narrator, a market trader, a letter home, a teacher setting a puzzle. Favour unusual verbs, possessive and passive constructions, and questions worded in many ways.
