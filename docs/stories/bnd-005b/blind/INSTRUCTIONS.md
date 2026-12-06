# Blind reading of short generated stories

You are reading children's stories written by several different systems. You do not know which system wrote which
story, and you must not try to find out: read only `stories.txt` in this directory and write only `judgements.tsv` here.
Do not read any other file anywhere, and do not run any program other than what you need to read and write those two files.

The text is lower-case and tokenised (punctuation separated by spaces); ignore that. Each story has a PROMPT (its first
sentence, given to the system) and numbered generated sentences. Judge each story on its own, as a careful reader of
a simple children's story would. For every story give:

1. `first_break`: the number of the FIRST generated sentence at which the story stops being coherent. A break is any of:
   - `nonsense`: the sentence is ungrammatical, incomplete or meaningless on its own;
   - `character`: a character appears who was never introduced, a name changes, or a pronoun has the wrong gender;
   - `loop`: the sentence repeats or merely restates an earlier sentence instead of moving on;
   - `contradiction`: it contradicts what the story has established;
   - `drift`: it is a fine sentence that has nothing to do with the story so far.
   If no sentence breaks, give the number of sentences plus one, and type `none`.
   Be strict but fair: a slightly odd but understandable sentence is not a break; dull is not a break.
2. `type`: the type of that first break (one word from the list above, or `none`).
3. `well_formed_of_first5`: of generated sentences 1 to 5 (or fewer if the story is shorter), how many are, each on its
   own, grammatically complete and meaningful (ignore whether they fit the story).
4. `same_character`: `y` if, through generated sentence 5, the story stays with the character(s) of the prompt and
   introduces nobody without explanation; otherwise `n`.
5. `progress`: through generated sentence 8, how many sentences add a NEW event or fact that follows from the story
   (not a repeat, not a restatement, not nonsense): a number from 0 to 8.
6. `note`: a few words on the first break.

Write one line per story to `judgements.tsv`, tab-separated, in this exact column order, no header:

    id<TAB>first_break<TAB>type<TAB>well_formed_of_first5<TAB>same_character<TAB>progress<TAB>note

Judge every story (282 of them). Work through the file in the order given. Your final message should be one line saying
how many stories you judged.
