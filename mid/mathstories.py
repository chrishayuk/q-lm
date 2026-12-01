"""TinyStories-style arithmetic word problems with exact programs (QLM-MID-MATH-001).

Each problem is a short story in data-ts token format (lowercase, space-separated, one sentence per
line), a question, a *program* and an exact answer.

    quantities  every number mention in the text: (sentence, token index, surface, value)
    program     steps (dst, op, args); an arg is ("q", i) for quantity mention i, ("v", name) for a
                variable, or ("k", value) for a constant carried by a word ("twice", "half")
    answer      fractions.Fraction

Two independent paths compute every answer, and they must agree, or the problem is rejected:
    1. `simulate`: the events applied to a dict of per-entity counts, directly from the event list;
    2. `run_program`: the program, evaluated from the quantity values parsed back out of the text.
So a rendering error (a number written wrong, a mention mis-indexed) fails generation.

Splits differ along one axis each from `train` (see SPLITS). Usage:
    python3 mid/mathstories.py OUTDIR [--seed 0]
"""
import argparse, hashlib, json, os, random, sys
from fractions import Fraction

# ---------------------------------------------------------------- lexicon (all words in base v1 vocab)
NAMES_TRAIN = ["lily", "tom", "sam", "ben", "mia", "max", "sue", "tim", "lucy", "anna", "jack", "sara"]
NAMES_HELD = ["emma", "zoe", "jake", "amy", "bob", "kate"]
PRON = {"lily": "she", "mia": "she", "sue": "she", "lucy": "she", "anna": "she", "sara": "she",
        "emma": "she", "zoe": "she", "amy": "she", "kate": "she"}
OBJS_TRAIN = ["apples", "cookies", "balls", "flowers", "stickers", "toys", "cars", "rocks", "shells"]
OBJS_HELD = ["candies", "crayons", "blocks", "pencils", "leaves"]
SMALL_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
FACTORS = {2: "twice", 3: "three times", 4: "four times", 5: "five times"}  # 3-5: "{n} times", a mention


def pron(n):
    return PRON.get(n, "he")


def poss(n):
    return "her" if pron(n) == "she" else "his"


# ---------------------------------------------------------------- templates
# Each event kind has train templates and held-out templates (split "templates"). A template is a
# format string; {a} {b} names, {o} object, {n} a quantity slot, {p} pronoun, {ps} possessive.
T = {
    "init": (["{a} had {n} {o} .", "{a} has {n} {o} .", "there were {n} {o} in {a} 's box ."],
             ["{a} owned {n} {o} .", "{a} kept {n} {o} in a bag ."]),
    "init_groups": (["{a} had {n} bags with {m} {o} in each bag ."],
                    ["{a} had {n} boxes , and each box had {m} {o} ."]),
    "add": (["{a} found {n} more {o} .", "{a} 's mom gave {ps} {n} more {o} .", "{a} picked {n} more {o} ."],
            ["{a} got {n} more {o} .", "a friend gave {a} {n} more {o} ."]),
    "sub": (["{a} ate {n} of the {o} .", "{a} lost {n} {o} .", "{a} gave {n} {o} to a bird ."],
            ["{a} dropped {n} of {ps} {o} .", "{a} broke {n} of the {o} ."]),
    "transfer": (["{a} gave {n} {o} to {b} .", "{a} gave {b} {n} {o} ."],
                 ["{b} took {n} {o} from {a} ."]),
    "scale": (["then {a} had {f} as many {o} as before ."],
              ["the next day , {a} had {f} as many {o} ."]),
    "half_transfer": (["{a} gave half of {ps} {o} to {b} ."],
                      ["{a} shared half of {ps} {o} with {b} ."]),
    "cmp_more": (["{b} had {n} more {o} than {a} ."], ["{b} had {n} {o} more than {a} ."]),
    "cmp_fewer": (["{b} had {n} fewer {o} than {a} ."], ["{b} had {n} less {o} than {a} ."]),
    "cmp_times": (["{b} had {f} as many {o} as {a} ."], ["{b} had {f} the {o} that {a} had ."]),
    "distractor": (["{a} was {n} years old .", "{a} saw {n} birds in the sky ."],
                   ["{a} had {n} friends at the park ."]),
}
Q = {
    "have": (["how many {o} does {a} have now ?"], ["how many {o} does {a} have at the end ?"]),
    "total": (["how many {o} do {a} and {b} have altogether ?"], ["how many {o} do {a} and {b} have in all ?"]),
    "diff": (["how many more {o} does {a} have than {b} ?"], ["how many {o} more does {a} have than {b} ?"]),
    "share": (["{a} shared all {ps} {o} equally among {n} friends . how many {o} did each friend get ?"],
              ["{a} put all {ps} {o} into {n} boxes with the same number in each . how many {o} were in each box ?"]),
}


# Second held-out phrasing set, written and sealed BEFORE any per-template diagnosis of "templates"
# (session 001, 20:58Z). Used only to score mechanisms designed after that diagnosis.
T2 = {
    "init": ["{a} started with {n} {o} .", "{a} had a bag of {n} {o} ."],
    "init_groups": ["{a} had {n} jars , with {m} {o} in every jar ."],
    "add": ["{a} won {n} more {o} .", "{a} bought {n} more {o} at the store ."],
    "sub": ["{a} sold {n} of {ps} {o} .", "{a} threw away {n} {o} ."],
    "transfer": ["{a} handed {n} {o} to {b} .", "{b} got {n} {o} from {a} ."],
    "scale": ["after the party , {a} had {f} as many {o} as before ."],
    "half_transfer": ["{a} let {b} have half of {ps} {o} ."],
    "cmp_more": ["{b} had {n} {o} more than {a} did ."],
    "cmp_fewer": ["{b} had {n} fewer {o} than {a} did ."],
    "cmp_times": ["{b} had {f} as many {o} as {a} did ."],
    "distractor": ["{a} counted {n} clouds ."],
}
Q2 = {
    "have": ["how many {o} does {a} have left ?"],
    "total": ["how many {o} do {a} and {b} have together ?"],
    "diff": ["how many more {o} does {a} have compared to {b} ?"],
    "share": ["{a} gave all {ps} {o} to {n} friends , the same number to each . how many {o} did each friend get ?"],
}


# Third held-out phrasing set, written 21:18Z AFTER the templates/templates2 diagnoses (so possibly
# biased by them), with each kind varied in both construction and verb; sealed before scoring.
T3 = {
    "init": ["at first , {a} had {n} {o} .", "in {a} 's room there were {n} {o} ."],
    "init_groups": ["{a} made {n} piles of {o} , and there were {m} {o} in each pile ."],
    "add": ["{a} found {n} more {o} in the garden .", "then {a} 's dad brought {ps} {n} more {o} ."],
    "sub": ["{a} lost {n} of {ps} {o} in the park .", "a dog ate {n} of {a} 's {o} ."],
    "transfer": ["{a} gave {n} of {ps} {o} to {b} .", "{b} was given {n} {o} by {a} ."],
    "scale": ["soon , {a} had {f} as many {o} as {p} had before ."],
    "half_transfer": ["{a} gave {b} half of all {ps} {o} ."],
    "cmp_more": ["{b} had {n} more {o} than {a} had ."],
    "cmp_fewer": ["{b} had {n} fewer {o} than {a} had ."],
    "cmp_times": ["{b} had {f} as many {o} as {a} had ."],
    "distractor": ["{a} had {n} hats in {ps} room ."],
}
Q3 = {
    "have": ["how many {o} does {a} have ?"],
    "total": ["how many {o} do {a} and {b} have now ?"],
    "diff": ["how many more {o} does {a} have now than {b} ?"],
    "share": ["{a} gave {ps} {o} to {n} friends so that each friend got the same number . how many {o} did each friend get ?"],
}

# ---------------------------------------------------------------- splits
# train: train templates, train names/objects, operands 1..12, 1-2 events after setup, integer
# results, distractors at 10%. Every other split changes one axis.
SPLITS = {
    "train":      dict(),
    "iid":        dict(),
    "train1":     dict(events=(1, 1)),                           # one event per story: no composition
    "numbers":    dict(lo=1000, hi=10**9),                       # unseen magnitudes, same structure
    "num1e3":     dict(lo=13, hi=10**3),                         # magnitude ladder
    "num1e6":     dict(lo=10**3, hi=10**6),
    "num1e12":    dict(lo=10**6, hi=10**12),
    "num1e30":    dict(lo=10**12, hi=10**30),
    "templates":  dict(held_templates=True),                     # unseen phrasings of the same ops
    "templates2": dict(held_templates=2),                        # a second, later-sealed phrasing set
    "templates3": dict(held_templates=3),                        # a third (written after diagnosis)
    "lexical":    dict(held_lexicon=True),                       # unseen names and objects
    "depth":      dict(events=(3, 6)),                           # longer chains than any in train
    "distract":   dict(p_distract=1.0, n_distract=(2, 3)),       # irrelevant quantities
    "rational":   dict(allow_rational=True),                     # exact fractional answers
}
BASE = dict(lo=1, hi=12, held_templates=False, held_lexicon=False, events=(1, 2),
            p_distract=0.10, n_distract=(1, 1), allow_rational=False)


# ---------------------------------------------------------------- semantics
def simulate(events):
    """Path 1: apply events to per-entity counts. Returns (state, answer)."""
    s = {}
    ans = None
    for e in events:
        k, a, b, n = e["kind"], e.get("a"), e.get("b"), e.get("n")
        if k == "init":
            s[a] = Fraction(n)
        elif k == "init_groups":
            s[a] = Fraction(n) * e["m"]
        elif k == "add":
            s[a] += n
        elif k in ("sub",):
            s[a] -= n
        elif k == "transfer":
            s[a] -= n; s[b] += n
        elif k == "scale":
            s[a] *= e["f"]
        elif k == "half_transfer":
            h = s[a] / 2; s[a] -= h; s[b] += h
        elif k == "cmp_more":
            s[b] = s[a] + n
        elif k == "cmp_fewer":
            s[b] = s[a] - n
        elif k == "cmp_times":
            s[b] = s[a] * e["f"]
        elif k == "distractor":
            pass
        elif k == "q_have":
            ans = s[a]
        elif k == "q_total":
            ans = s[a] + s[b]
        elif k == "q_diff":
            ans = s[a] - s[b]
        elif k == "q_share":
            ans = s[a] / n
        else:
            raise ValueError(k)
        if any(v < 0 for v in s.values()):
            return s, None
    return s, ans


def run_program(program, qvals):
    """Path 2: evaluate the program from quantity values read back out of the rendered text."""
    env = {}

    def val(x):
        t, v = x
        return Fraction(qvals[v]) if t == "q" else env[v] if t == "v" else Fraction(v)

    for dst, op, args in program:
        xs = [val(x) for x in args]
        env[dst] = {"copy": lambda: xs[0], "add": lambda: xs[0] + xs[1], "sub": lambda: xs[0] - xs[1],
                    "mul": lambda: xs[0] * xs[1], "div": lambda: xs[0] / xs[1]}[op]()
    return env["ANS"]


OPS = ("copy", "add", "sub", "mul", "div")


# ---------------------------------------------------------------- rendering
def render_num(v, rng):
    if 0 <= v <= 10 and rng.random() < 0.7:
        return SMALL_WORDS[v]
    return str(v)


def parse_num(tok):
    if tok in SMALL_WORDS:
        return SMALL_WORDS.index(tok)
    return int(tok) if tok.isdigit() else None


class Prog(list):
    """A program that records, for each step, the emitted unit (template) that produced it."""
    def __init__(self, b):
        super().__init__(); self.b, self.unit = b, []

    def append(self, step):
        super().append(step); self.unit.append(len(self.b.sents) - 1)


class Builder:
    def __init__(self, rng, cfg):
        self.rng, self.cfg = rng, cfg
        self.sents, self.events = [], []
        self.program = Prog(self)
        self.qn = 0  # quantity mentions so far

    def tmpl(self, table, kind):
        if self.cfg["held_templates"] == 2:
            return self.rng.choice((T2 if table is T else Q2)[kind])
        if self.cfg["held_templates"] == 3:
            return self.rng.choice((T3 if table is T else Q3)[kind])
        tr, held = table[kind]
        return self.rng.choice(held if self.cfg["held_templates"] else tr)

    def num(self):
        return self.rng.randint(self.cfg["lo"], self.cfg["hi"])

    def emit(self, fmt, a=None, b=None, o=None, ns=(), f=None):
        """Render one sentence; ns are quantity values filled into {n} then {m}; returns mention ids."""
        rng = self.rng
        ids, fill = [], {}
        for key, v in zip(("n", "m"), ns):
            fill[key] = render_num(v, rng)
        # a multiplier of 3 or more is written "{number} times": a quantity mention, bound like any other
        if f is not None and f != 2:
            fill["f"] = SMALL_WORDS[f] + " times"
        elif f == 2:
            fill["f"] = "twice"
        # mention order = textual order of the numeric slots
        slots = [k for k in ("n", "m") if k in fill] + (["f"] if f not in (None, 2) else [])
        order = sorted(slots, key=lambda k: fmt.index("{" + k + "}"))
        idmap = {}
        for k in order:
            idmap[k] = self.qn; self.qn += 1
        text = fmt.format(a=a or "", b=b or "", o=o or "", p=pron(a) if a else "", ps=poss(a) if a else "",
                          **fill)
        self.sents.append(" ".join(text.split()))
        return [idmap[k] for k in ("n", "m", "f") if k in idmap]


def make_problem(rng, cfg):
    names = NAMES_HELD if cfg["held_lexicon"] else NAMES_TRAIN
    objs = OBJS_HELD if cfg["held_lexicon"] else OBJS_TRAIN
    a, b = rng.sample(names, 2)
    o = rng.choice(objs)
    B = Builder(rng, cfg)
    ev, P = B.events, B.program
    var = {}

    def setv(name, op, args):
        P.append((name, op, args))
        var[name] = True

    # setup: a has a count; b may be introduced by a comparison or its own count
    if rng.random() < 0.2:
        n, m = B.num(), rng.randint(2, 6) if cfg["hi"] <= 12 else B.num()
        i, j = B.emit(B.tmpl(T, "init_groups"), a=a, o=o, ns=(n, m))
        ev.append(dict(kind="init_groups", a=a, n=n, m=m)); setv(a, "mul", [("q", i), ("q", j)])
    else:
        n = B.num(); (i,) = B.emit(B.tmpl(T, "init"), a=a, o=o, ns=(n,))
        ev.append(dict(kind="init", a=a, n=n)); setv(a, "copy", [("q", i)])
    two = rng.random() < 0.6
    if two:
        kind = rng.choice(["init", "cmp_more", "cmp_fewer", "cmp_times"])
        if kind == "init":
            n = B.num(); (i,) = B.emit(B.tmpl(T, "init"), a=b, o=o, ns=(n,))
            ev.append(dict(kind="init", a=b, n=n)); setv(b, "copy", [("q", i)])
        elif kind == "cmp_times":
            f = rng.choice(list(FACTORS)); ids = B.emit(B.tmpl(T, kind), a=a, b=b, o=o, f=f)
            ev.append(dict(kind=kind, a=a, b=b, f=f))
            setv(b, "mul", [("v", a), ("q", ids[0]) if ids else ("k", 2)])
        else:
            n = B.num(); (i,) = B.emit(B.tmpl(T, kind), a=a, b=b, o=o, ns=(n,))
            ev.append(dict(kind=kind, a=a, b=b, n=n))
            setv(b, "add" if kind == "cmp_more" else "sub", [("v", a), ("q", i)])

    def distract():
        nm = rng.choice([a, b] if two else [a])
        n = rng.randint(2, 12); B.emit(B.tmpl(T, "distractor"), a=nm, ns=(n,))
        ev.append(dict(kind="distractor", a=nm, n=n))

    n_ev = rng.randint(*cfg["events"])
    if rng.random() < cfg["p_distract"]:
        slots = set(rng.sample(range(n_ev + 1), min(n_ev + 1, rng.randint(*cfg["n_distract"]))))
    else:
        slots = set()
    for t in range(n_ev):
        if t in slots:
            distract()
        who = rng.choice([a, b]) if two else a
        other = b if who == a else a
        kinds = ["add", "sub", "scale"] + (["transfer", "half_transfer"] if two else [])
        kind = rng.choice(kinds)
        if kind in ("add", "sub", "transfer"):
            n = B.num(); fmt = B.tmpl(T, kind)
            (i,) = B.emit(fmt, a=who, b=other, o=o, ns=(n,))
            ev.append(dict(kind=kind, a=who, b=other, n=n))
            if kind == "add":
                setv(who, "add", [("v", who), ("q", i)])
            elif kind == "sub":
                setv(who, "sub", [("v", who), ("q", i)])
            else:
                setv(who, "sub", [("v", who), ("q", i)]); setv(other, "add", [("v", other), ("q", i)])
        elif kind == "scale":
            f = rng.choice(list(FACTORS)); ids = B.emit(B.tmpl(T, kind), a=who, o=o, f=f)
            ev.append(dict(kind=kind, a=who, f=f))
            setv(who, "mul", [("v", who), ("q", ids[0]) if ids else ("k", 2)])
        else:
            B.emit(B.tmpl(T, kind), a=who, b=other, o=o)
            ev.append(dict(kind=kind, a=who, b=other))
            P.append(("_h", "div", [("v", who), ("k", 2)]))
            setv(who, "sub", [("v", who), ("v", "_h")]); setv(other, "add", [("v", other), ("v", "_h")])
    if n_ev in slots:
        distract()

    # question
    qk = rng.choice(["have", "have", "share"] + (["total", "diff"] if two else []))
    who = rng.choice([a, b]) if two else a
    other = b if who == a else a
    if qk == "have":
        B.emit(B.tmpl(Q, qk), a=who, o=o); ev.append(dict(kind="q_have", a=who))
        P.append(("ANS", "copy", [("v", who)]))
    elif qk == "total":
        B.emit(B.tmpl(Q, qk), a=who, b=other, o=o); ev.append(dict(kind="q_total", a=who, b=other))
        P.append(("ANS", "add", [("v", who), ("v", other)]))
    elif qk == "diff":
        B.emit(B.tmpl(Q, qk), a=who, b=other, o=o); ev.append(dict(kind="q_diff", a=who, b=other))
        P.append(("ANS", "sub", [("v", who), ("v", other)]))
    else:
        n = rng.randint(2, 6) if cfg["hi"] <= 12 else B.num()
        ids = B.emit(B.tmpl(Q, qk), a=who, o=o, ns=(n,))
        ev.append(dict(kind="q_share", a=who, n=n))
        P.append(("ANS", "div", [("v", who), ("q", ids[0])]))
    # the question sentence of "share" holds two sentences; split on " . " keeps data-ts form
    units = list(B.sents)
    lines = []
    for s in B.sents:
        parts = s.split(" . ")
        lines += [p + " ." for p in parts[:-1]] + [parts[-1]]
    return lines, units, ev, P


def quantities(lines):
    out = []
    for si, s in enumerate(lines):
        for ti, tok in enumerate(s.split()):
            v = parse_num(tok)
            if v is not None:
                out.append(dict(sent=si, tok=ti, surface=tok, value=v))
    return out


def generate(split, n, seed, exclude=frozenset()):
    cfg = dict(BASE, **SPLITS[split])
    rng = random.Random(f"{seed}:{split}")
    out, seen, tries = [], set(), 0
    while len(out) < n:
        tries += 1
        if tries > 200 * n:
            raise RuntimeError(f"{split}: only {len(out)} of {n} after {tries} tries")
        lines, units, ev, P = make_problem(rng, cfg)
        text = "\n".join(lines)
        h = hashlib.sha256(text.encode()).hexdigest()
        if h in seen or h in exclude:
            continue
        _, ans = simulate(ev)
        if ans is None or ans < 0:
            continue  # a count went negative
        if ans.denominator != 1 and not cfg["allow_rational"]:
            continue
        if cfg["allow_rational"] and ans.denominator == 1:
            continue  # the rational split holds only non-integer answers
        if any(e["kind"] == "half_transfer" for e in ev) and not cfg["allow_rational"]:
            # every intermediate state must stay integral outside the rational split
            pass
        qs = quantities(lines)
        assert run_program(P, [q["value"] for q in qs]) == ans, (text, P, ans)
        _, inter = simulate_states(ev)
        if not cfg["allow_rational"] and any(v.denominator != 1 for st in inter for v in st.values()):
            continue
        seen.add(h)
        out.append(dict(id=f"{split}-{len(out):06d}", split=split, sha256=h, lines=lines, quantities=qs,
                        units=units, step_unit=list(P.unit),
                        program=[[d, op, [list(x) for x in args]] for d, op, args in P],
                        answer=str(ans), depth=sum(1 for d, *_ in P if d != "ANS")))
    return out


def simulate_states(events):
    """States after every event (for intermediate-state checks)."""
    states, s = [], {}
    for i in range(len(events)):
        s, _ = simulate(events[: i + 1])
        states.append(dict(s))
    return s, states


SIZES = {"train": 5000, "train1": 5000, "iid": 1000, "num1e3": 500, "num1e6": 500, "num1e12": 500, "num1e30": 500, "numbers": 1000, "templates": 1000, "lexical": 1000, "depth": 1000,
         "distract": 1000, "rational": 1000, "templates2": 1000, "templates3": 1000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train = generate("train", SIZES["train"], args.seed)
    train1 = generate("train1", SIZES["train1"], args.seed)
    excl = frozenset(p["sha256"] for p in train + train1)
    manifest = dict(generator="mid/mathstories.py", seed=args.seed, splits={})
    if args.only:
        old = json.load(open(os.path.join(args.outdir, "manifest.json")))
        manifest["splits"] = old["splits"]
    for split in SIZES:
        if args.only and split != args.only:
            continue
        data = train if split == "train" else train1 if split == "train1" else generate(split, SIZES[split], args.seed, excl)
        path = os.path.join(args.outdir, f"{split}.jsonl")
        with open(path, "w") as f:
            for p in data:
                f.write(json.dumps(p, sort_keys=True) + "\n")
        manifest["splits"][split] = dict(n=len(data), sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(),
                                         config=dict(BASE, **SPLITS[split]))
    with open(os.path.join(args.outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print(json.dumps({k: v["n"] for k, v in manifest["splits"].items()}))


if __name__ == "__main__":
    main()
