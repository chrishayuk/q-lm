"""ARCH-044: a Boolean operation over contextual state (membership / equality), its use and its answer words learned.

Comparison (the SUPPLIED primitive): for the entity a question mentions (a word with state, v6/state.py) and each other
content word w of the question, compare w with the entity's current slot of w's class: match, mismatch, or unknown (no
such slot). The question's status is "match" if any word matches, else "mismatch" if any slot exists, else "unknown".
LEARNED from an independent yes/no corpus built from QLM's own training stories (v6/qacorpus.py facts; bAbI's names,
rooms and the "passage" frame held out): (1) P(answer word | status), counted by running the model's own state over each
document (no labels besides the answer text); (2) the gate lam(ctx), key (last two words, first word of the current
question), hits = the next word is one of the answer words the table has seen.
    python3 v6/boolread.py corpus OUT.txt N_DOCS [SEED]
    python3 v6/boolread.py stats SPEC(openvocab over state) CORPUS.txt OUT.pkl"""
import collections
import json
import os
import pickle
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def corpus(out_path, n_docs, seed=0):
    import qacorpus as QA
    rng = random.Random(seed)
    nm = QA.names() - QA.HELD
    lines = open(os.path.join(ROOT, "data/ts/train.txt")).read().splitlines()
    sid = [int(x) for x in open(os.path.join(ROOT, "data/ts/train.txt.story"))]
    st = collections.OrderedDict()
    for s, line in zip(sid[:150000], lines[:150000]):
        st.setdefault(s, []).append(line.split())
    places = collections.Counter(); feels = collections.Counter()
    docs = []
    for sents in st.values():
        if any(t in QA.HELD for sn in sents for t in sn):
            continue
        state, last = {}, None
        for i, sn in enumerate(sents):
            for f in QA.facts(sn, nm, last):
                state[(f[0], f[1])] = f
                (places if f[0] == "where" else feels if f[0] == "feel" else collections.Counter())[f[2]] += 1
            nn = [t for t in sn if t in nm]
            last = nn[-1] if nn else last
            cand = [f for f in state.values() if f[0] in ("where", "feel")]
            if not cand or rng.random() > 0.3 or len(docs) >= n_docs:
                continue
            kind, s, x, _ = rng.choice(cand)
            pool = places if kind == "where" else feels
            if rng.random() < 0.5 and len(pool) > 5:
                y = rng.choice([w for w, _ in pool.most_common(60) if w != x]); a = "no"
            else:
                y, a = x, "yes"
            q = f"is {s} in the {y} ?" if kind == "where" else f"is {s} {y} ?"
            lab = ("question", "answer") if rng.random() < 0.6 else ("q", "a")
            docs.append([" ".join(t) for t in sents[: i + 1]] + [f"{lab[0]} : {q}", f"{lab[1]} : {a}"])
            break
        if len(docs) >= n_docs:
            break
    with open(out_path, "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    print(len(docs), "documents")


_X = None


def _emb():
    global _X
    if _X is None:
        import numpy as np
        X = np.load(os.path.join(ROOT, "data/ts/embed-100000-svd-64.npz"))["matrix"].astype(float)
        _X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    return _X


def status(ss, qids, tau=0.4):
    """Comparison of a question's words with the state of the entity it mentions: among the entity's slot values of
    the same kind as a question word (corpus-embedding cosine >= tau), the most recent decides (match / mismatch);
    "unknown" if the entity has no value of that kind; None if the question mentions no entity with state."""
    be = ss.be
    X = _emb()
    ents = [w for w in qids if w in ss.state]
    if not ents:
        return None
    e = ents[0]
    vals = list(ss.state[e].values())  # (word, time)
    res = "unknown"
    for w in qids:
        if w == e or w >= len(be.content) or not be.content[w] or w >= len(X):
            continue
        kin = [(t, v) for v, t in vals if v < len(X) and float(X[v] @ X[w]) >= tau]
        if not kin:
            continue
        if max(kin)[1] == w:
            return "match"
        res = "mismatch"
    return res


def question_ids(words, index):
    """Ids of the words of the latest question sentence (from its start to the "?")."""
    for i in range(len(words) - 1, -1, -1):
        if words[i] == "?":
            j = i - 1
            while j >= 0 and words[j] not in (".", "?", "!", ":", "\n"):
                j -= 1
            return [index[w] for w in words[j + 1: i] if w in index]
    return []


def stats(spec, corpus_path, out):
    import lamdev as LD
    import numread as NR
    be = LD.load(spec)  # openvocab over state
    tab = collections.defaultdict(collections.Counter)
    docs = [json.loads(x) for x in open(corpus_path)]
    for d in docs:
        s = be.session(4096)
        words = []
        for line in d[:-1]:
            for t in be.encode(line) + [be.END]:
                s.push_unscored(t)
                words.append("\n" if t == be.END else be.inner.decode([t]) if t < be.V else "?")
        ans = d[-1].split(":", 1)[1].strip()
        lab = d[-1].split(":", 1)[0].strip()
        for t in be.encode(lab + " :"):
            s.push_unscored(t)
        st = status(s.inner, question_ids(words, be.base_index))
        tab[st][ans] += 1
    answers = {a for c in tab.values() for a in c}
    # the gate: counts over the yes/no corpus, the QA corpus and story text
    n, hit = collections.Counter(), collections.Counter()

    def count(lines):
        ws = []
        for line in lines:
            ws += [w if w is not None else "\n" for w in be.words(line)] + ["\n"]
        for i in range(len(ws) - 1):
            k = (ws[i - 1] if i > 0 else None, ws[i], NR.qtype(ws[: i + 1])[:1] if NR.qtype(ws[: i + 1]) else None)
            n[k] += 1; hit[k] += ws[i + 1] in answers
    for d in docs:
        count(d[-3:])
    doc = []
    for line in open(os.path.join(ROOT, "runs/explore/arch033-qa.txt")):
        doc.append(line.strip())
        if line.startswith(("answer :", "a :")) or (len(doc) > 1 and doc[-2].endswith("?")):
            count(doc); doc = []
    lines = open(os.path.join(ROOT, "data/ts/train.txt")).read().splitlines()
    for i in range(0, len(lines), 50):
        count(lines[i: i + 50])
    pickle.dump({"tab": {k: dict(v) for k, v in tab.items()}, "n": dict(n), "hit": dict(hit)}, open(out, "wb"))
    print({k: dict(v) for k, v in tab.items()})
    for k in [k for k in n if k[1] == ":" and k[0] in ("answer", "a")][:8]:
        print(k, n[k], hit[k])


if __name__ == "__main__":
    if sys.argv[1] == "corpus":
        corpus(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    else:
        stats(sys.argv[2], sys.argv[3], sys.argv[4])
