"""ARCH-033: a small, independently constructed question-and-answer component of pre-training.

Source: QLM's own training stories (data/ts/train.txt, grouped by data/ts/train.txt.story); no benchmark text. For a
story prefix, a question is asked about a fact stated in it and answered from the latest such statement (a later move
or feeling overrides an earlier one, so answering needs the current state, not the first mention):
- where:  "<name> <motion verb> to/into the <x>"         -> "where is <name> ?" / "where did <name> go ?"  -> x
- what:   "<name> found/saw/got/had/wanted a/the <x> ."  -> "what did <name> find ?" ...                  -> x
- feel:   "<name> was/felt (very/so) <x> ."              -> "how did <name> feel ?"                       -> x
- who:    the where/what facts asked the other way        -> "who went to the <x> ?"                       -> name
Formats (each document uses one): "question : ... ?" + "answer : x"; "q : ... ?" + "a : x"; and a question answered by
a full sentence ("tom went to the park ."). Each document is the story sentence before the question (plain, no
"passage :" frame) and the question and answer: the exact-context memory sees at most four tokens, so the story itself
(already in train.txt) is not repeated; the state read supplies the facts at inference.
Held out from training, for transfer measurement: the "passage" frame, bAbI's names (mary, john, sandra, daniel) and
its rooms (bathroom, bedroom, garden, hallway, kitchen, office): a document mentioning any of them is skipped.
    python3 v6/qacorpus.py OUT.txt N_DOCS [SEED] [--full]"""
import collections
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELD = {"mary", "john", "sandra", "daniel", "bathroom", "bedroom", "garden", "hallway", "kitchen", "office", "passage"}
MOVE = {"went", "ran", "walked", "moved", "hurried", "rushed", "flew", "swam", "hopped", "drove", "travelled",
        "traveled", "came", "raced", "climbed", "jumped", "skipped", "marched"}
PREP = {"to", "into"}
DETS = {"the", "a", "an", "his", "her", "their", "my"}
WHAT = {"found": "find", "saw": "see", "got": "get", "had": "have", "wanted": "want", "made": "make",
        "bought": "buy", "picked": "pick", "took": "take", "lost": "lose"}
STOP = {".", ",", "!", "and", "with", "in", "on", "to", "for", "of", "at", "from", "that", "but", "so", "because"}


def names():
    c, cap = collections.Counter(), collections.Counter()
    for i, line in enumerate(open(os.path.join(ROOT, "data/ts/train.txt"))):
        w = line.split()
        c.update(w)
        cap.update(w[j] for j in range(1, len(w)) if w[j - 1] in ("named", "called"))
        if i > 200000:
            break
    pron = {"it", "him", "her", "them", "he", "she", "they", "me", "us", "you", "that", "this", "lot", "one"}
    func = pron | DETS | STOP | {"to", "the", "a", "an", "is", "was", "out", "up", "down", "back", "over", "by", "as",
                                 "not", "very", "so", "too", "all", "his", "her", "my", "your", "our", "their"}
    return {w for w, n in cap.items() if n >= 5 and w.isalpha() and w not in func and c[w] >= 50}


def facts(sent, nm, last=None):
    """(kind, subject, answer, verb) facts of one tokenised sentence; a sentence-initial he/she stands for `last`."""
    w, out = sent, []
    if not w:
        return out
    if w[0] in nm:
        s = w[0]
    elif w[0] in ("he", "she") and last:
        s = last
    else:
        return out
    if len(w) > 4 and w[1] in MOVE and w[2] in PREP and w[3] in DETS and w[4].isalpha() and w[4] not in STOP:
        x = w[4]
        if len(w) > 5 and w[5].isalpha() and w[5] not in STOP:  # "the big park": take the head noun
            x = w[5]
        out.append(("where", s, x, w[1]))
    if len(w) > 3 and w[1] in WHAT and w[2] in DETS:
        x = next((t for t in reversed(w[3:6]) if t.isalpha() and t not in STOP), None)
        k = 3
        while k < len(w) and w[k].isalpha() and w[k] not in STOP:
            k += 1
        x = w[k - 1] if k > 3 else None
        if x and k - 3 <= 3:
            out.append(("what", s, x, w[1]))
    if len(w) in (4, 5) and w[1] in ("was", "felt") and w[-1] == "." and w[-2].isalpha():
        out.append(("feel", s, w[-2], w[1]))
    return out


def question(kind, s, x, verb, rng):
    if kind == "where":
        return rng.choice([f"where is {s} ?", f"where did {s} go ?"]), x, f"{s} {verb} to the {x} ."
    if kind == "what":
        return f"what did {s} {WHAT[verb]} ?", x, None
    if kind == "feel":
        return f"how did {s} feel ?", x, f"{s} felt {x} ."
    return None


FULL = False  # --full: whole story prefixes (for the state-read statistics, which need the facts)


def main(out_path, n_docs, seed=0):
    rng = random.Random(seed)
    nm = names() - HELD
    src = os.environ.get("QA_SRC", os.path.join(ROOT, "data/ts/train.txt"))  # confirmation: held-out stories
    lines = open(src).read().splitlines()
    sid = [int(x) for x in open(src + ".story")]
    st = collections.OrderedDict()
    for s, line in zip(sid, lines):
        st.setdefault(s, []).append(line.split())
    docs, kinds = [], collections.Counter()
    for sents in st.values():
        if len(docs) >= n_docs:
            break
        if any(t in HELD for sn in sents for t in sn):
            continue
        state, hist, last, asked = {}, [], None, 0
        for i, sn in enumerate(sents):
            for f in facts(sn, nm, last):
                state[(f[0], f[1])] = f
                hist.append(f)
            nn = [t for t in sn if t in nm]
            last = nn[-1] if nn else last
            if not state or rng.random() > 0.35 or asked >= 3 or len(docs) >= n_docs:
                continue
            kind, s, x, verb = rng.choice(list(state.values()))
            if rng.random() < 0.2 and kind in ("where", "what"):  # who: ask the other way (unique answer only)
                cand = {f[1] for f in state.values() if f[0] == kind and f[2] == x}
                if len(cand) != 1:
                    continue
                q = f"who went to the {x} ?" if kind == "where" else f"who {verb} the {x} ?"
                a, full = s, None
            else:
                q, a, full = question(kind, s, x, verb, rng)
            fmt = rng.random()
            prefix = [" ".join(t) for t in sents[: i + 1]] if FULL else [" ".join(sents[i])]
            if fmt < 0.45:
                qa = [f"question : {q}", f"answer : {a}"]
            elif fmt < 0.8:
                qa = [f"q : {q}", f"a : {a}"]
            elif full:
                qa = [q, full]
            else:
                continue
            docs.append(prefix + qa); kinds[kind] += 1; asked += 1
    with open(out_path, "w") as f:
        for d in docs:
            f.write("\n".join(d) + "\n")
    print(len(docs), "documents", sum(len(d) for d in docs), "lines", dict(kinds))


if __name__ == "__main__":
    FULL = "--full" in sys.argv
    a = [x for x in sys.argv[1:] if x != "--full"]
    main(a[0], int(a[1]), int(a[2]) if len(a) > 2 else 0)
