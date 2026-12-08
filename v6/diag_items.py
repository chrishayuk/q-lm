"""Diagnostic items (2026-12-08 night; EXP-IDENTITY and EXP-SYNTAX). Constructed, causal, in the corpus format
(lower case, space-separated punctuation). Every word is checked against the QLM vocabulary (data/ts vocab) so all arms
score the same words. Each item: {"exp", "family", "variant", "ctx": [sentences], "prefix": words of the current
sentence before the slot, "cands": [candidate continuations], "correct": index}. Scored by v6/diag_score.py (QLM arms)
and v6/diag_score_tf.py (matched transformer, evaluation only).

EXP-IDENTITY (who has what): A put the X in the box . B put the Y in the bag . [fillers] Q took the __  (X vs Y)
  Every item has a TWIN with the other entity queried (correct answer swaps), so a model that ignores the query (recency,
  frequency, first-mention) scores 0.5 over a pair; reported: accuracy, pair accuracy (both twins right), and query
  sensitivity = mean over twins of the margin on a fixed (X, Y) orientation.
  variants: base | dist1 | dist3 (irrelevant sentences between the facts and the query) | ents3 | ents4 (competing
  entities) | para (facts with "had", the query with a different relation: "Q played with the") | samesent (both facts in
  one sentence joined by "and": the block's own attention can read them).
EXP-SYNTAX (minimal pairs; the same words where possible), scored as whole sentences without context, END included:
  agree (the N V-s vs the N V), agree-pl, reflexive (himself/herself by the subject's gender), neg (did not V vs did not
  V-ed), order (A V the N . vs the N V A .: argument order with the same words), complete (END after a complete clause
  vs after an incomplete prefix: completion = log P(END | complete) - log P(END | incomplete)).
    python3 v6/diag_items.py OUT.jsonl [SEED]"""
import json, os, random, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOC = set(open(os.path.join(ROOT, "data/ts/vocab.txt")).read().split()) if os.path.exists(os.path.join(ROOT, "data/ts/vocab.txt")) else None

GIRLS = ["lucy", "lily", "sue", "mia", "anna", "sara", "emma", "amy"]
BOYS = ["tom", "ben", "max", "tim", "sam", "jack", "joe", "bob"]
OBJS = ["apple", "ball", "kite", "doll", "cake", "book", "hat", "cookie", "toy", "flower", "stick", "shell"]
CONT = ["box", "bag", "basket", "cup", "bowl", "pocket"]
FILL = ["the sun was warm .", "a bird sang in the tree .", "the sky was blue .", "the wind blew softly .",
        "it was a sunny day .", "the grass was green ."]
VERBS = [("run", "runs"), ("jump", "jumps"), ("play", "plays"), ("sing", "sings"), ("swim", "swims"), ("smile", "smiles")]
NOUNS = [("dog", "dogs"), ("cat", "cats"), ("bird", "birds"), ("girl", "girls"), ("boy", "boys"), ("frog", "frogs")]
PAST = [("want", "wanted"), ("like", "liked"), ("need", "needed"), ("play", "played"), ("jump", "jumped"), ("look", "looked")]
EAT = [("ate", "cake"), ("saw", "dog"), ("found", "ball"), ("hugged", "cat"), ("liked", "kite"), ("kicked", "ball")]


def ok(words):
    return VOC is None or all(w in VOC for w in words)


def identity(rng, n):
    out = []
    for variant in ("base", "dist1", "dist3", "ents3", "ents4", "para", "samesent"):
        k = 0
        while k < n:
            ne = {"ents3": 3, "ents4": 4}.get(variant, 2)
            names = rng.sample(GIRLS + BOYS, ne); objs = rng.sample(OBJS, ne); conts = rng.sample(CONT, ne)
            if variant == "para":
                facts = [f"{a} had a {o} ." for a, o in zip(names, objs)]
                prefix = "{q} played with the"
            else:
                facts = [f"{a} put the {o} in the {c} ." for a, o, c in zip(names, objs, conts)]
                prefix = "{q} took the"
            if variant == "samesent":
                facts = [" and ".join(f[:-2] for f in facts) + " ."]
            fill = rng.sample(FILL, {"dist1": 1, "dist3": 3}.get(variant, 0))
            ctx = facts + fill
            qi = [0, ne - 1]  # the first and the last entity: twins
            pair = []
            for q in qi:
                other = qi[1] if q == qi[0] else qi[0]
                it = {"exp": "identity", "family": "who-has", "variant": variant, "ctx": ctx,
                      "prefix": prefix.format(q=names[q]), "cands": [objs[q], objs[other]], "correct": 0,
                      "pair": f"{variant}-{k}", "query": "first" if q == qi[0] else "last",
                      "orient": [objs[qi[0]], objs[qi[1]]]}
                pair.append(it)
            words = " ".join(ctx + [p["prefix"] + " " + " ".join(p["cands"]) for p in pair]).split()
            if ok(words):
                out += pair; k += 1
    return out


def syntax(rng, n):
    out = []

    def add(fam, good, bad, extra=None):
        if ok((good + " " + bad).split()):
            out.append({"exp": "syntax", "family": fam, "variant": fam, "ctx": [], "prefix": "", "cands": [good, bad],
                        "correct": 0, **(extra or {})})
    for _ in range(n):
        (v1, v3), (n1, n2), name = rng.choice(VERBS), rng.choice(NOUNS), rng.choice(GIRLS + BOYS)
        add("agree", f"the {n1} {v3} fast .", f"the {n1} {v1} fast .")
        add("agree-pl", f"the {n2} {v1} fast .", f"the {n2} {v3} fast .")
        g = name in GIRLS
        add("reflexive", f"{name} saw {'herself' if g else 'himself'} in the water .", f"{name} saw {'himself' if g else 'herself'} in the water .")
        (p0, p1) = rng.choice(PAST)
        add("neg", f"{name} did not {p0} to go .", f"{name} did not {p1} to go .")
        (vb, obj) = rng.choice(EAT)
        add("order", f"{name} {vb} the {obj} .", f"the {obj} {vb} {name} .")
        add("complete", f"{name} {vb} the {obj} .", f"{name} {vb} the .", {"note": "END after complete vs incomplete"})
    return out


if __name__ == "__main__":
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    items = identity(rng, 40) + syntax(rng, 40)
    with open(sys.argv[1], "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    import collections
    print(len(items), collections.Counter((i["exp"], i["variant"]) for i in items))
