"""Automatic story measures (WORKING-GRAPH-001 revision 1) for generate.py output files.

- restarts: sentences after the first that start like a story opening ("once upon a time",
  "one day", "there was", "there once was");
- early end: "the end" before the last sentence;
- persistence: the fraction of sentences after the first that reuse a name from an earlier
  sentence of the story;
- names per story: distinct names used.
A name is a word that follows "named" at least 3 times in the training data (defined from data,
not a list). Sentences are split on . ! ?

    python3 -I tools/story_metrics.py DATA_DIR FILE [FILE ...]
Prototype status: analysis or report; automatic story measures of generated text; no qlm engine use.
"""
import collections, re, sys

d = sys.argv[1]
after = collections.Counter()
for line in open(f"{d}/train.txt"):
    w = line.split()
    for i in range(len(w) - 1):
        if w[i] == "named":
            after[w[i + 1]] += 1
NAMES = {w for w, c in after.items() if c >= 3}
OPEN = ("once upon a time", "one day", "there was", "there once was")
print(f"{len(NAMES)} names (words following 'named' at least 3 times in training)")
print("file | stories | sentences/story | restarts/story | early 'the end' | name persistence | names/story")
for f in sys.argv[2:]:
    stories = re.split(r"\n## story \d+\n", open(f).read())[1:]
    n_sent = restarts = early = per_num = per_den = names_tot = 0
    for st in stories:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", st.strip()) if s.strip()]
        n_sent += len(sents)
        restarts += sum(any(s.startswith(o) for o in OPEN) for s in sents[1:])
        early += any("the end" in s for s in sents[:-1])
        seen = set()
        for i, s in enumerate(sents):
            ns = {w for w in s.split() if w in NAMES}
            if i > 0:
                per_den += 1
                per_num += bool(ns & seen)
            seen |= ns
        names_tot += len(seen)
    k = max(len(stories), 1)
    print(f"{f.split('/')[-1]} | {len(stories)} | {n_sent / k:.1f} | {restarts / k:.2f} | {early}/{len(stories)} | "
          f"{per_num / max(per_den, 1):.3f} | {names_tot / k:.2f}")
