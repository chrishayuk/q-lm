"""ARCH-041: a compositional quantitative corpus: multi-step state transitions simulated, then described.

Independently authored (no benchmark text). A small world holds quantities per (entity, thing) and money per entity. A
document is 2 to 5 events drawn from general transitions (getting, losing, giving to another, buying at a price,
filling groups, sharing equally, working at a rate for a time, doubling or halving, a percentage taken away, a
comparison that defines another entity's quantity), with irrelevant quantities mixed in, then a question about one
resulting quantity (or a total, or money left or spent). The answer is the simulated state, so derivations are
genuinely successive; only the text and the answer are kept (the derivation is latent for the learner).
Each event has several phrasings; TRAIN and DEV use disjoint phrasings, names and things, so dev measures transfer.
    python3 v6/numcorpus2.py OUT_PREFIX N_TRAIN N_DEV [SEED]"""
import json
import random
import sys

NAMES = {False: "lily tom ben sue max anna tim mia sam lucy jack emma leo zoe".split(),
         True: "kate finn rosa omar ivy noah ella hugo".split()}
THINGS = {False: "apples toys stickers marbles cookies books flowers shells balls cards eggs pages cupcakes pens".split(),
          True: "pencils stones candies buttons crayons feathers".split()}
WORDN = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 10: "ten", 12: "twelve"}

# phrasings: (train list, dev list); fields {A} {B} {o} {x} {y} {z}
P = {
    "has": (["{A} has {x} {o} .", "{A} had {x} {o} .", "there are {x} {o} with {A} .", "{A} starts with {x} {o} ."],
            ["{A} owns {x} {o} .", "{A} keeps {x} {o} ."]),
    "money": (["{A} has {x} dollars .", "{A} had ${x} .", "{A} saved {x} dollars ."], ["{A} carries {x} dollars ."]),
    "gain": (["{A} gets {x} more {o} .", "{A} found {x} more {o} .", "then {A} bought {x} more {o} .",
              "{A} was given {x} {o} .", "{A} collected another {x} {o} ."],
             ["{A} picked up {x} extra {o} .", "{A} earned {x} more {o} ."]),
    "lose": (["{A} lost {x} {o} .", "{A} ate {x} of the {o} .", "{A} used {x} {o} .", "then {A} sold {x} {o} .",
              "{A} broke {x} of the {o} ."], ["{A} dropped {x} {o} .", "{A} misplaced {x} of the {o} ."]),
    "give": (["{A} gave {x} {o} to {B} .", "{A} gives {B} {x} {o} .", "{B} got {x} {o} from {A} ."],
             ["{A} handed {x} {o} over to {B} .", "{A} passed {x} {o} to {B} ."]),
    "buy": (["{A} buys {x} {o} for {y} dollars each .", "{A} bought {x} {o} . each one cost ${y} .",
             "{A} paid {y} dollars for each of {x} {o} ."], ["{A} purchased {x} {o} at {y} dollars apiece ."]),
    "groups": (["{A} has {x} boxes with {y} {o} in each box .", "{A} made {x} bags of {o} with {y} in every bag .",
                "{A} has {x} rows of {o} . each row has {y} {o} ."], ["{A} filled {x} jars with {y} {o} per jar ."]),
    "share": (["{A} shares the {o} equally among {x} friends .", "{A} splits the {o} into {x} equal piles ."],
              ["{A} divides the {o} evenly between {x} kids ."]),
    "rate": (["{A} makes {x} {o} each hour for {y} hours .", "{A} picks {x} {o} every day for {y} days .",
              "each day {A} gets {x} {o} . {A} does this for {y} days ."],
             ["{A} produces {x} {o} per hour over {y} hours ."]),
    "double": (["then the number of {o} {A} has doubles .", "{A} doubles the {o} ."], ["{A} ends up with twice the {o} ."]),
    "half": (["{A} gave half of the {o} away .", "{A} lost half of the {o} ."], ["half of the {o} of {A} got lost ."]),
    "pct": (["{A} gave away {x} percent of the {o} .", "{A} sold {x} % of the {o} ."], ["{A} used up {x} % of the {o} ."]),
    "more": (["{B} has {x} more {o} than {A} .", "{B} has {x} {o} more than {A} ."], ["{B} owns {x} {o} beyond what {A} has ."]),
    "fewer": (["{B} has {x} fewer {o} than {A} .", "{B} has {x} less {o} than {A} ."], ["{B} is {x} {o} short of {A} ."]),
    "times": (["{B} has {x} times as many {o} as {A} .", "{B} has twice as many {o} as {A} ."],
              ["{B} owns {x} times the {o} of {A} ."]),
    "noise": (["{A} is {x} years old .", "the park is {x} miles away .", "{A} has {x} friends at school .",
               "it was {x} degrees outside ."], ["{A} lives {x} miles from the lake ."]),
}
Q = {
    "count": (["how many {o} does {A} have now ?", "how many {o} does {A} have left ?", "how many {o} does {A} have ?"],
              ["what is the number of {o} {A} has now ?", "how many {o} are with {A} now ?"]),
    "total": (["how many {o} do {A} and {B} have together ?", "how many {o} do they have in all ?"],
              ["what is the total number of {o} that {A} and {B} have ?"]),
    "money": (["how much money does {A} have left ?", "how many dollars does {A} have now ?"],
              ["how much money remains with {A} ?"]),
    "spent": (["how much did {A} spend ?", "how many dollars did {A} spend ?"], ["what did {A} pay in total ?"]),
    "each": (["how many {o} does each friend get ?", "how many {o} are in each pile ?"], ["how many {o} does each kid get ?"]),
}


def say(rng, kind, dev, **f):
    t = rng.choice(P[kind][dev])
    return t.format(**f)


def doc(rng, dev):
    A, B, C = rng.sample(NAMES[dev], 3)
    o = rng.choice(THINGS[dev])
    n = rng.randint
    S = []
    mode = rng.random()
    if mode < 0.2:  # money world
        m = n(20, 100); S.append(say(rng, "money", dev, A=A, x=m)); spent = 0
        for _ in range(rng.randint(1, 2)):
            k, p = n(2, 6), n(2, 9)
            if k * p > m:
                break
            S.append(say(rng, "buy", dev, A=A, x=k, y=p, o=o)); m -= k * p; spent += k * p
        if rng.random() < 0.5:
            qk, ans = "money", m
        else:
            qk, ans = "spent", spent
        q = rng.choice(Q[qk][dev]).format(A=A)
    else:
        st = {A: 0, B: 0}
        r = rng.random()
        if r < 0.25:
            g, k = n(2, 8), n(2, 12); S.append(say(rng, "groups", dev, A=A, x=g, y=k, o=o)); st[A] = g * k
        elif r < 0.4:
            x, h = n(2, 9), n(2, 8); S.append(say(rng, "rate", dev, A=A, x=x, y=h, o=o)); st[A] = x * h
        else:
            st[A] = n(5, 40); S.append(say(rng, "has", dev, A=A, x=st[A], o=o))
        other = False
        for _ in range(rng.randint(1, 3)):
            e = rng.choice(["gain", "lose", "give", "double", "half", "pct", "more", "fewer", "times", "share"])
            if e == "gain":
                x = n(2, 20); S.append(say(rng, e, dev, A=A, x=x, o=o)); st[A] += x
            elif e == "lose" and st[A] > 2:
                x = n(1, st[A] - 1); S.append(say(rng, e, dev, A=A, x=x, o=o)); st[A] -= x
            elif e == "give" and st[A] > 2:
                if not other:
                    st[B] = n(2, 20); S.append(say(rng, "has", dev, A=B, x=st[B], o=o)); other = True
                x = n(1, st[A] - 1); S.append(say(rng, e, dev, A=A, B=B, x=x, o=o)); st[A] -= x; st[B] += x
            elif e == "double" and st[A] < 200:
                S.append(say(rng, e, dev, A=A, o=o)); st[A] *= 2
            elif e == "half" and st[A] % 2 == 0:
                S.append(say(rng, e, dev, A=A, o=o)); st[A] //= 2
            elif e == "pct" and st[A] % 10 == 0:
                x = rng.choice([10, 20, 25, 50]) if st[A] % 20 == 0 else rng.choice([10, 50])
                if st[A] * x % 100 == 0:
                    S.append(say(rng, e, dev, A=A, x=x, o=o)); st[A] -= st[A] * x // 100
            elif e in ("more", "fewer", "times") and not other:
                x = n(2, 10) if e != "times" else rng.choice([2, 3, 4])
                if e == "fewer" and x >= st[A]:
                    continue
                s = say(rng, e, dev, A=A, B=B, x=x, o=o)
                if "twice" in s:
                    x = 2
                S.append(s); other = True
                st[B] = st[A] + x if e == "more" else st[A] - x if e == "fewer" else st[A] * x
            elif e == "share" and st[A] > 3:
                ks = [k for k in range(2, 9) if st[A] % k == 0]
                if ks:
                    k = rng.choice(ks); S.append(say(rng, e, dev, A=A, x=k, o=o))
                    q = rng.choice(Q["each"][dev]).format(o=o); ans = st[A] // k
                    break
        else:
            if other and rng.random() < 0.4:
                q = rng.choice(Q["total"][dev]).format(A=A, B=B, o=o); ans = st[A] + st[B]
            else:
                who = B if other and rng.random() < 0.5 else A
                q = rng.choice(Q["count"][dev]).format(A=who, o=o); ans = st[who]
    for _ in range(rng.choice([0, 0, 1, 1, 2])):
        S.insert(rng.randint(0, len(S)), say(rng, "noise", dev, A=rng.choice([A, B, C]), x=n(2, 60)))
    if rng.random() < 0.15:  # numerals as words sometimes
        S = [" ".join(WORDN.get(int(w), w) if w.isdigit() and rng.random() < 0.5 else w for w in s.split()) for s in S]
    lab = ("question", "answer") if rng.random() < 0.7 else ("q", "a")
    return {"text": " ".join(S + [q]), "q_label": lab[0], "a_label": lab[1], "answer": ans}


def main(prefix, n_tr, n_dev, seed=0):
    rng = random.Random(seed)
    for name, k, dev in (("train", n_tr, False), ("dev", n_dev, True)):
        with open(f"{prefix}-{name}.jsonl", "w") as f:
            for _ in range(k):
                f.write(json.dumps(doc(rng, dev)) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
