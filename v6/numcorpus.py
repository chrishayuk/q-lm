"""ARCH-039: a small, independently authored quantitative pre-training corpus (no benchmark text).

Short problems in plain children's-story English about QLM's own characters and objects: quantities owned by entities
change through events (getting, giving, losing, buying, sharing, grouping, comparing), and a question asks for a
resulting quantity. Each document is "question : <problem> ?" newline "answer : <number>" (also "q :/a :"), plus a
bare-arithmetic form ("what is 7 plus 5 ?"). Only the text and the final answer are used for learning: the derivation is
latent (v6/numparse.py), so no operation labels are supplied.

Phrasing families are split: the TRAIN families and a disjoint set of HELD-OUT families (different verbs, connectives and
question forms) generate the generalisation dev set, so dev measures transfer to unseen phrasings, entities and numbers.
    python3 v6/numcorpus.py OUT_PREFIX N_TRAIN N_DEV [SEED]   -> OUT_PREFIX-train.jsonl, OUT_PREFIX-dev.jsonl"""
import json
import random
import sys

NAMES_TR = ["lily", "tom", "ben", "sue", "max", "anna", "tim", "mia", "sam", "lucy", "jack", "emma", "leo", "zoe"]
NAMES_DEV = ["kate", "finn", "rosa", "omar", "ivy", "noah", "ella", "hugo"]
OBJS_TR = ["apples", "toys", "stickers", "marbles", "cookies", "books", "flowers", "shells", "balls", "cards", "dollars",
           "coins", "eggs", "pages"]
OBJS_DEV = ["pencils", "stones", "candies", "buttons", "crayons", "feathers"]
PLACES = ["park", "shop", "school", "garden", "farm"]


def n(rng, lo=2, hi=20):
    return rng.randint(lo, hi)


def fmt(x):
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


# Each family returns (sentences, question, answer) or None. TRAIN and DEV use disjoint phrasings.
def gain(rng, A, o, dev):
    a, b = n(rng), n(rng)
    v = rng.choice(["picked up", "gathered", "earned"] if dev else ["got", "was given", "bought", "found", "collected",
                                                                 "received", "made", "won"])
    q = rng.choice(["how many {o} does {A} have now ?", "what is the number of {o} {A} has now ?"] if dev
                   else ["how many {o} does {A} have now ?", "how many {o} does {A} have in all ?"])
    return [f"{A} had {a} {o} .", f"then {A} {v} {b} more {o} ."], q.format(o=o, A=A), a + b


def loss(rng, A, o, dev):
    a = n(rng, 8, 30); b = n(rng, 1, a - 1)
    v = rng.choice(["dropped", "misplaced", "spent"] if dev else ["lost", "ate", "gave away", "used", "sold", "broke"])
    q = rng.choice(["how many {o} are still with {A} ?"] if dev else ["how many {o} does {A} have left ?",
                                                                       "how many {o} does {A} have now ?"])
    return [f"{A} had {a} {o} .", f"{A} {v} {b} of them ."], q.format(o=o, A=A), a - b


def transfer(rng, A, B, o, dev):
    a, b = n(rng, 3, 15), n(rng, 2, 15)
    c = n(rng, 1, a)
    s = [f"{A} has {a} {o} and {B} has {b} {o} .",
         (f"{A} hands {c} {o} over to {B} ." if dev else f"{A} gives {c} {o} to {B} .")]
    if rng.random() < 0.5:
        return s, f"how many {o} does {B} have now ?", b + c
    return s, f"how many {o} does {A} have now ?", a - c


def total(rng, A, B, o, dev):
    a, b = n(rng), n(rng)
    q = (f"how many {o} do {A} and {B} have together ?" if dev
         else rng.choice([f"how many {o} do they have in all ?", f"how many {o} do they have altogether ?"]))
    return [f"{A} has {a} {o} .", f"{B} has {b} {o} ."], q, a + b


def groups(rng, A, o, dev):
    g, k = n(rng, 2, 9), n(rng, 2, 12)
    c = rng.choice(["bags", "boxes", "rows"] if not dev else ["jars", "baskets"])
    s = ([f"{A} filled {g} {c} with {k} {o} in every one ."] if dev
         else [f"{A} has {g} {c} .", f"each of the {c} has {k} {o} ."])
    return s, f"how many {o} does {A} have ?", g * k


def share(rng, A, o, dev):
    k, m = n(rng, 2, 8), n(rng, 2, 9)
    t = k * m
    s = ([f"{A} split {t} {o} evenly among {k} friends ."] if dev
         else [f"{A} has {t} {o} .", f"{A} shares them equally between {k} friends ."])
    return s, f"how many {o} does each friend get ?", m


def times(rng, A, B, o, dev):
    a, k = n(rng, 2, 12), rng.choice([2, 3, 4, 5])
    w = {2: "twice", 3: "three times", 4: "four times", 5: "five times"}[k]
    s = [f"{A} has {a} {o} .", (f"{B} owns {w} that number of {o} ." if dev else f"{B} has {w} as many {o} as {A} .")]
    return s, f"how many {o} does {B} have ?", a * k


def compare(rng, A, B, o, dev):
    a = n(rng, 5, 30); d = n(rng, 1, 10)
    if rng.random() < 0.5:
        s = [f"{A} has {a} {o} .", (f"{B} owns {d} {o} beyond what {A} has ." if dev else f"{B} has {d} more {o} than {A} .")]
        return s, f"how many {o} does {B} have ?", a + d
    a = max(a, d + 1)
    s = [f"{A} has {a} {o} .", (f"{B} is {d} {o} short of {A} ." if dev else f"{B} has {d} fewer {o} than {A} .")]
    return s, f"how many {o} does {B} have ?", a - d


def diff(rng, A, B, o, dev):
    a, b = n(rng, 10, 40), n(rng, 2, 9)
    q = (f"by how many {o} does {A} lead {B} ?" if dev else f"how many more {o} does {A} have than {B} ?")
    return [f"{A} has {a} {o} .", f"{B} has {b} {o} ."], q, a - b


def price(rng, A, o, dev):
    k, p = n(rng, 2, 9), n(rng, 2, 9)
    s = ([f"{A} paid for {k} {o} at {p} dollars apiece ."] if dev
         else [f"{A} buys {k} {o} .", f"each one costs {p} dollars ."])
    return s, (f"what did {A} spend in dollars ?" if dev else f"how many dollars does {A} spend ?"), k * p


def rate(rng, A, o, dev):
    r, h = n(rng, 2, 9), n(rng, 2, 8)
    s = ([f"{A} makes {r} {o} every hour for {h} hours ."] if dev
         else [f"{A} makes {r} {o} each hour .", f"{A} works for {h} hours ."])
    return s, f"how many {o} does {A} make ?", r * h


FAM1 = [gain, loss, transfer, total, groups, share, times, compare, diff, price, rate]


def two_step(rng, A, B, o, dev):
    """Two events, then a question about the result (successive computation)."""
    a, b = n(rng, 5, 20), n(rng, 2, 10)
    c = n(rng, 1, a + b - 1)
    k = rng.choice([2, 3])
    choice = rng.randint(0, 3)
    if choice == 0:
        s = [f"{A} had {a} {o} .", f"{A} got {b} more .", f"then {A} lost {c} ."]
        return s, f"how many {o} does {A} have now ?", a + b - c
    if choice == 1:
        g, m = n(rng, 2, 6), n(rng, 2, 6)
        s = [f"{A} has {g} boxes with {m} {o} in each box .", f"{A} gets {b} more {o} ."]
        return s, f"how many {o} does {A} have in all ?", g * m + b
    if choice == 2:
        s = [f"{A} has {a} {o} .", f"{B} has {k} times as many {o} as {A} ."]
        return s, f"how many {o} do they have together ?", a + k * a
    p, q_ = n(rng, 2, 6), n(rng, 2, 6)
    m = n(rng, p * q_ + 1, p * q_ + 30)
    s = [f"{A} has {m} dollars .", f"{A} buys {p} {o} that cost {q_} dollars each ."]
    return s, f"how many dollars does {A} have left ?", m - p * q_


def arith(rng, dev):
    a, b = n(rng, 1, 99), n(rng, 1, 99)
    op = rng.choice(["plus", "minus", "times"])
    if op == "minus" and b > a and rng.random() < 0.5:  # bare arithmetic may be negative; word problems are not
        a, b = b, a
    v = {"plus": a + b, "minus": a - b, "times": a * b}[op]
    w = rng.choice(["what is {a} {op} {b} ?", "what do you get from {a} {op} {b} ?"] if not dev else ["compute {a} {op} {b} ?"])
    return [], w.format(a=a, op=op, b=b), v


TWO_STEP = float(__import__('os').environ.get('TWO_STEP', 0.28))


def make(rng, dev):
    names, objs = (NAMES_DEV, OBJS_DEV) if dev else (NAMES_TR, OBJS_TR)
    A, B = rng.sample(names, 2); o = rng.choice(objs)
    r = rng.random()
    if r < 0.12:
        s, q, a = arith(rng, dev)
    elif r < 0.12 + TWO_STEP:
        s, q, a = two_step(rng, A, B, o, dev)
    else:
        f = rng.choice(FAM1)
        args = (rng, A, B, o, dev) if f.__code__.co_argcount == 5 else (rng, A, o, dev)
        s, q, a = f(*args)
    if s and rng.random() < 0.45:  # an irrelevant quantity: real text states quantities a question does not use
        C = rng.choice([x for x in names if x not in (A, B)]); o2 = rng.choice([x for x in objs if x != o])
        d = rng.choice([f"{C} has {n(rng)} {o2} .", f"{A} is {n(rng, 4, 12)} years old .",
                        f"there are {n(rng)} {o2} in the {rng.choice(PLACES)} .", f"{B} also saw {n(rng)} {o2} ."]
                       if not dev else [f"{C} keeps {n(rng)} {o2} at home .", f"the {rng.choice(PLACES)} has {n(rng)} {o2} ."])
        s = list(s); s.insert(rng.randint(0, len(s)), d)
    lab = ("question", "answer") if rng.random() < 0.7 else ("q", "a")
    return {"text": " ".join(s + [q]), "q_label": lab[0], "a_label": lab[1], "answer": a}


def main(prefix, n_tr, n_dev, seed=0):
    rng = random.Random(seed)
    for name, k, dev in (("train", n_tr, False), ("dev", n_dev, True)):
        with open(f"{prefix}-{name}.jsonl", "w") as f:
            for _ in range(k):
                f.write(json.dumps(make(rng, dev)) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
