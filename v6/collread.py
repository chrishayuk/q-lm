"""ARCH-051: collection state (counting and membership) updated by learned event transitions.

State: per entity, a set of items. Each sentence is an event: subject (the first entity word), a verb key (the word
after the subject, or the two words when the second is a particle such as "up"/"down"), the item (the last content word
before "to"/"there"/"."), and a recipient (an entity after "to"). The event's TYPE is latent:
    add (the subject now holds the item) | remove (it no longer does) | give (the item moves to the recipient) | none
P(type | verb key) is LEARNED by EM from an independently authored corpus whose only labels are the answers to "how many"
questions (v6/collread.py corpus; its names, items and places are not bAbI's). The answer word of each count
(P(word | count)) and the read's gate lam(ctx) (key: last two words and question type; hits: the next word is the read's
answer) are counted. The read mixes P(count -> word) into the base distribution like the operation read:
    P(next) = (1 - lam) P_base(next) + lam P_coll(next).
The set mechanism (add, remove, move, size) is the supplied primitive; which verbs do what, and when to read, are learned.
    python3 v6/collread.py corpus OUT.jsonl N [SEED]
    python3 v6/collread.py fit CORPUS.jsonl OUT.pkl
Spec: {"collread": true, "base_spec": <nr7-em spec>, "model": OUT.pkl, "lam_a", "lam_b", "min_lam"}"""
import collections
import itertools
import json
import os
import pickle
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

TYPES = ("add", "remove", "give", "none")
PARTICLES = ("up", "down", "away")
NUMW = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}

# the authored corpus (no bAbI names, items or places)
NAMES = "tom lily ben sue max anna tim mia sam lucy jack emma leo zoe kate finn rosa omar ivy noah".split()
ITEMS = "ball book cup hat kite toy shell coin key box pen card doll drum spoon".split()
PLACES = "park school garden shop beach yard library market".split()
VERBS = {"add": ["took", "picked up", "got", "grabbed", "found", "collected", "caught"],
         "remove": ["dropped", "put down", "left", "lost", "threw away", "discarded", "hid"],
         "give": ["gave", "handed", "passed", "sent"],
         "none": ["looked at", "saw", "liked", "washed", "painted", "wanted"]}
MOVES = ["went to", "walked to", "ran to", "moved to", "travelled to"]


def corpus(out, n, seed=0):
    rng = random.Random(seed)
    with open(out, "w") as f:
        for _ in range(n):
            names = rng.sample(NAMES, 3)
            hold = {x: set() for x in names}
            sents = []
            for _ in range(rng.randint(2, 8)):
                a = rng.choice(names)
                r = rng.random()
                if r < 0.3:
                    sents.append(f"{a} {rng.choice(MOVES)} the {rng.choice(PLACES)} .")
                    continue
                t = rng.choice(TYPES)
                if t == "add":
                    free = [i for i in ITEMS if not any(i in h for h in hold.values())]
                    it = rng.choice(free); hold[a].add(it)
                    sents.append(f"{a} {rng.choice(VERBS['add'])} the {it}" + (" there ." if rng.random() < 0.3 else " ."))
                elif t in ("remove", "give") and hold[a]:
                    it = rng.choice(sorted(hold[a])); hold[a].discard(it)
                    if t == "give":
                        b = rng.choice([x for x in names if x != a]); hold[b].add(it)
                        sents.append(f"{a} {rng.choice(VERBS['give'])} the {it} to {b} .")
                    else:
                        sents.append(f"{a} {rng.choice(VERBS['remove'])} the {it} .")
                else:
                    sents.append(f"{a} {rng.choice(VERBS['none'])} the {rng.choice(ITEMS)} .")
            q = rng.choice(names)
            qs = rng.choice([f"how many things is {q} holding ?", f"how many objects does {q} have ?",
                             f"how many items is {q} carrying ?"])
            f.write(json.dumps({"sents": sents, "q": qs, "who": q, "answer": NUMW[len(hold[q])]}) + "\n")


def events(words, is_ent):
    """[(subject, verb key, item, recipient)] for each sentence of a word list ('.'/'?' ends a sentence)."""
    out, cur = [], []
    for w in words + ["."]:
        if w in (".", "?", "!", "\n"):
            if cur and "?" != w:
                ev = _event(cur, is_ent)
                if ev:
                    out.append(ev)
            cur = []
        else:
            cur.append(w)
    return out


def _event(s, is_ent):
    for i, w in enumerate(s):
        if is_ent(w):
            break
    else:
        return None
    if i + 1 >= len(s):
        return None
    vk = s[i + 1] + (" " + s[i + 2] if i + 2 < len(s) and s[i + 2] in PARTICLES else "")
    rest = s[i + 1 + len(vk.split()):]
    cut = next((k for k, w in enumerate(rest) if w in ("to", "there")), len(rest))
    item = next((w for w in reversed(rest[:cut]) if w.isalpha() and w not in ("the", "a", "an")), None)
    rec = next((w for w in rest[cut:] if is_ent(w)), None)
    return (s[i], vk, item, rec)


def count(evs, types, who):
    hold = collections.defaultdict(set)
    for (a, vk, it, rec), t in zip(evs, types):
        if it is None:
            continue
        if t == "add":
            for h in hold.values():
                h.discard(it)
            hold[a].add(it)
        elif t == "remove":
            hold[a].discard(it)
        elif t == "give" and rec is not None:
            hold[a].discard(it); hold[rec].add(it)
    return len(hold[who])


def fit(corpus_path, out, iters=20, alpha=0.5):
    docs = [json.loads(x) for x in open(corpus_path)]
    names = set(NAMES)
    data = []
    for d in docs:
        ws = " ".join(d["sents"]).split()
        evs = events(ws, lambda w: w in names)
        data.append((evs, d["who"], d["answer"]))
    verbs = sorted({e[1] for evs, _, _ in data for e in evs})
    P = {v: np.full(len(TYPES), 1.0 / len(TYPES)) for v in verbs}
    for it in range(iters):
        C = {v: np.full(len(TYPES), alpha) for v in verbs}
        ll = 0.0
        for evs, who, ans in data:
            vs = sorted({e[1] for e in evs})
            post = []
            for combo in itertools.product(range(len(TYPES)), repeat=len(vs)):
                tm = dict(zip(vs, combo))
                ts = [TYPES[tm[e[1]]] for e in evs]
                if NUMW.get(count(evs, ts, who)) != ans:
                    continue
                post.append((np.prod([P[v][c] for v, c in tm.items()]), tm))
            z = sum(p for p, _ in post)
            if z <= 0:
                continue
            ll += np.log(z)
            for p, tm in post:
                for v, c in tm.items():
                    C[v][c] += p / z
        P = {v: c / c.sum() for v, c in C.items()}
        if it % 5 == 4:
            print(f"iter {it}: log-lik {ll:.1f}", flush=True)
    words = collections.Counter((count_answer_value(d["answer"]), d["answer"]) for d in docs)
    tab = collections.defaultdict(collections.Counter)
    for (v, w), k in words.items():
        tab[v][w] += k
    with_item = sorted({e[1] for evs, _, _ in data for e in evs if e[2] is not None})
    post_n = len(docs)  # every corpus answer line ends right after the answer word
    pickle.dump({"P": {v: P[v].tolist() for v in with_item}, "answer": {k: dict(v) for k, v in tab.items()},
                 "post_n": post_n}, open(out, "wb"))
    for v in with_item:
        print(f"  {v:12s} " + " ".join(f"{t}:{p:.2f}" for t, p in zip(TYPES, P[v])))


def count_answer_value(w):
    return {v: k for k, v in NUMW.items()}[w]


if __name__ == "__main__":
    if sys.argv[1] == "corpus":
        corpus(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    elif sys.argv[1] == "fit":
        fit(sys.argv[2], sys.argv[3])


# ---- the read over a backend (spec "collread") -------------------------------------------------------------------

def qtype3(words):
    """The first three words of the latest question sentence, or None."""
    for i in range(len(words) - 1, -1, -1):
        if words[i] == "?":
            j = i - 1
            while j >= 0 and words[j] not in (".", "?", "!", ":", "\n"):
                j -= 1
            return tuple(words[j + 1: j + 4])
    return None


def qwho(words, is_ent):
    for i in range(len(words) - 1, -1, -1):
        if words[i] == "?":
            j = i - 1
            while j >= 0 and words[j] not in (".", "?", "!", ":", "\n"):
                j -= 1
            return next((w for w in words[j + 1: i] if is_ent(w)), None)
    return None


def read_dist(model, words, is_ent):
    """P(answer word) of the collection read over the words read so far, or {} when it has no operands (the question's
    entity has no event with a learned verb). Marginalises the event types under P(type | verb)."""
    P = model["P"]
    fr = words
    for i in range(len(words) - 2, -1, -1):  # the current frame: after the last "passage :" / "question :"-style label
        if words[i + 1] == ":" and words[i] in ("passage", "story", "context"):
            fr = words[i + 2:]
            break
    who = qwho(fr, is_ent)
    if who is None:
        return {}
    body = fr[: max((k for k, w in enumerate(fr) if w == "?"), default=len(fr))]
    qs = max((k for k, w in enumerate(body) if w in (".", "\n", ":")), default=-1)
    evs = [e for e in events(body[: qs + 1], is_ent) if e[1] in P and e[2] is not None]
    if not any(who in (e[0], e[3]) for e in evs):
        return {}
    vs = sorted({e[1] for e in evs})
    if len(vs) > 7:
        return {}
    pc = collections.Counter()
    for combo in itertools.product(range(len(TYPES)), repeat=len(vs)):
        tm = dict(zip(vs, combo))
        p = float(np.prod([P[v][c] for v, c in tm.items()]))
        if p < 1e-6:
            continue
        pc[count(evs, [TYPES[tm[e[1]]] for e in evs], who)] += p
    out = collections.Counter()
    for k, p in pc.items():
        ws = model["answer"].get(k, {NUMW.get(k, str(k)): 1})
        z = sum(ws.values())
        for w, c in ws.items():
            out[w] += p * c / z
    z = sum(out.values())
    return {w: p / z for w, p in out.items()} if z > 0 else {}


class CollReadBackend:
    def __init__(self, spec_path):
        import lamdev as LD
        self.spec = json.load(open(spec_path))
        cwd = os.getcwd(); os.chdir(ROOT)
        try:
            self.inner = LD.load(self.spec["base_spec"])
            self.model = pickle.load(open(self.spec["model"], "rb"))
            self.stats = pickle.load(open(self.spec["stats"], "rb"))
        finally:
            os.chdir(cwd)
        for k in ("END", "unk", "empty_context_prefix", "n_vocab", "SPELL", "EOW", "C0", "lossy_text"):
            if hasattr(self.inner, k):
                setattr(self, k, getattr(self.inner, k))
        ov = self.inner.inner
        st = ov.inner
        self.base_index = ov.base_index
        self.ent_ids = st.ent
        self.lam_a, self.lam_b = float(self.spec.get("lam_a", 0.1)), float(self.spec.get("lam_b", 20))
        self.min_lam = float(self.spec.get("min_lam", 0.1))
        nc, hc = collections.Counter(), collections.Counter()
        for k, v in self.stats["n"].items():
            nc[self.coarse(k)] += v; hc[self.coarse(k)] += self.stats["hit"].get(k, 0)
        self.nc, self.hc = nc, hc
        pn = float(self.model.get("post_n", 0))
        self.post_mu = (pn + self.lam_a) / (pn + self.lam_a + self.lam_b) if pn else 0.0
        self.checkpoint_id = f"collread({os.path.basename(self.spec['model'])})+{self.inner.checkpoint_id}"
        self.path = spec_path

    def is_ent(self, w):
        i = self.base_index.get(w)
        return i is not None and i < len(self.ent_ids) and bool(self.ent_ids[i])

    @staticmethod
    def coarse(k):
        return (k[0], k[1], k[2][:2] if k[2] else None)

    def lam(self, key):
        nc, hc = self.nc.get(self.coarse(key), 0), self.hc.get(self.coarse(key), 0)
        lc = (hc + self.lam_a) / (nc + self.lam_a + self.lam_b)
        n, h = self.stats["n"].get(key, 0), self.stats["hit"].get(key, 0)
        return (h + 2.0 * lc) / (n + 2.0)

    def words(self, text):
        return self.inner.words(text)

    def encode(self, text):
        return self.inner.encode(text)

    def decode(self, ids):
        return self.inner.decode(ids)

    def session(self, max_tokens):
        return _CS(self, self.inner.session(max_tokens))


class _CS:
    def __init__(self, be, inner):
        self.be, self.inner = be, inner
        self.support, self.answered = set(), False

    def next_log_probs(self):
        be, s = self.be, self.inner
        lp = np.asarray(s.next_log_probs(), dtype=np.float64)
        self.support = set()
        if s.spell is not None:
            return lp
        if self.answered and be.post_mu > 0:  # the answer line ends after the read's answer
            q = np.zeros(len(lp)); q[be.END] = 1.0
            with np.errstate(divide="ignore"):
                return np.log((1 - be.post_mu) * np.exp(lp) + be.post_mu * q)
        w = s.words
        key = (w[-2] if len(w) > 1 else None, w[-1] if w else None, qtype3(w))
        lam = be.lam(key)
        if lam < be.min_lam:
            return lp
        d = read_dist(be.model, w, be.is_ent)
        if not d:
            return lp
        q = np.zeros(len(lp))
        for a, p in d.items():
            i = be.base_index.get(a)
            if i is not None:
                q[i] += p; self.support.add(i)
        if q.sum() <= 0:
            return lp
        with np.errstate(divide="ignore"):
            return np.log((1 - lam) * np.exp(lp) + lam * q / q.sum())

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)]); self.push_unscored(tok); return lp

    def push_unscored(self, tok):
        self.answered = int(tok) in self.support
        self.support = set()
        self.inner.push_unscored(tok)


def build_stats(spec, out, coll, numc, qa, n_story):
    """Gate counts: key (w-2, w-1, question's first three words); hit = the next word is the read's own answer there
    (the read active and its top word). Streams: the collection corpus, the numeric corpus, the QA corpus, story lines."""
    import lamdev as LD
    be = LD.load(spec)  # the base (nr7-em) backend, for the word splitter and entity mask
    ov = be.inner; st = ov.inner
    is_ent = lambda w: (ov.base_index.get(w) is not None and ov.base_index[w] < len(st.ent) and bool(st.ent[ov.base_index[w]]))
    model = pickle.load(open(os.path.join(ROOT, "runs/explore/arch051-coll.pkl"), "rb"))
    n, hit = collections.Counter(), collections.Counter()

    def count_doc(lines):
        ws = []
        for line in lines:
            ws += [x if x is not None else "\n" for x in be.words(line)] + ["\n"]
        for i in range(len(ws) - 1):
            k = (ws[i - 1] if i > 0 else None, ws[i], qtype3(ws[: i + 1]))
            d = read_dist(model, ws[: i + 1], is_ent) if (k[2] and ws[i] == ":") else None
            if d is not None and not d:
                continue  # the read has no operands here: it cannot act, so the position says nothing about lam
            n[k] += 1
            if d:
                hit[k] += max(d, key=d.get) == ws[i + 1]
    for d in map(json.loads, open(coll)):
        lab = ("question", "answer") if random.random() < 0.6 else ("q", "a")
        count_doc(["passage : " + " ".join(d["sents"]), f"{lab[0]} : {d['q']}", f"{lab[1]} : {d['answer']}"])
    for d in map(json.loads, open(numc)):
        count_doc([f"{d['q_label']} : {d['text']}", f"{d['a_label']} : {d['answer']}"])
    doc = []
    for line in open(qa):
        doc.append(line.strip())
        if line.startswith(("answer :", "a :")):
            count_doc(doc); doc = []
    lines = open(os.path.join(ROOT, "data/ts/train.txt")).read().splitlines()[: n_story]
    for i in range(0, len(lines), 50):
        count_doc(lines[i: i + 50])
    pickle.dump({"n": dict(n), "hit": dict(hit)}, open(out, "wb"))
    for k in sorted((k for k in hit if hit[k]), key=lambda k: -hit[k])[:6]:
        print(k, n[k], hit[k])


if __name__ == "__main__" and sys.argv[1] == "stats":
    build_stats(*sys.argv[2:7], int(sys.argv[7]))
