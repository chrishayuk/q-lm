"""MID-SEM-001/002 teacher: the exact meaning of each semantic operation, used ONLY to generate state transitions for training examples and
to validate authored items. No learner imports the EFFECT table: learners see sentences with states before and after (or answers).
State: entity name -> whole number, or None when the entity is known but its count is not. One kind of thing per story.
    python3 sem_teacher.py pack items.jsonl ../vocab.txt      # validate a pack of single sentences
    python3 sem_teacher.py stories items.jsonl ../vocab.txt   # validate composed stories
"""
import json, sys

# op: (entity roles, has a number, effect on the state or the answer)
EFFECT = {
    "own": ("a", True, lambda s, a, b, n: {a: n}),
    "some": ("a", False, lambda s, a, b, n: {a: None}),
    "gain": ("a", True, lambda s, a, b, n: {a: s[a] + n}),
    "lose": ("a", True, lambda s, a, b, n: {a: s[a] - n}),
    "transfer": ("ab", True, lambda s, a, b, n: {a: s[a] - n, b: s[b] + n}),
    "more": ("ab", True, lambda s, a, b, n: {b: s[a] + n}),
    "fewer": ("ab", True, lambda s, a, b, n: {b: s[a] - n}),
    "total": ("ab", True, lambda s, a, b, n: {b: n - s[a]}),
    "q_count": ("a", False, lambda s, a, b, n: s[a]),
    "q_total": ("ab", False, lambda s, a, b, n: s[a] + s[b]),
    "q_diff": ("ab", False, lambda s, a, b, n: s[a] - s[b]),
    # MID-SEM-002 (learner D): effects that need ACQUIRED computation (multiplication, remainder, maximum, absolute difference)
    "times": ("ab", True, lambda s, a, b, n: {b: s[a] * n}),
    "leftover": ("a", True, lambda s, a, b, n: {a: s[a] % n}),
    "q_max": ("ab", False, lambda s, a, b, n: max(s[a], s[b])),
    "q_gap": ("ab", False, lambda s, a, b, n: abs(s[a] - s[b])),
    "none": ("", False, lambda s, a, b, n: {}),
}
PRONOUNS = {"she", "he", "her", "him", "his", "hers"}


def apply(state, op, a=None, b=None, n=None):
    """New state (or the answer for a question). Raises KeyError/TypeError when a needed count is unknown, ValueError when a count would go below 0."""
    r = EFFECT[op][2](state, a, b, n)
    if not isinstance(r, dict):
        if r is None or r < 0:
            raise ValueError("answer")
        return r
    if any(v is not None and v < 0 for v in r.values()):
        raise ValueError("negative")
    return {**state, **r}


def sentences(toks):
    out, cur = [], []
    for i, t in enumerate(toks):
        cur.append(i)
        if t in (".", "?", "!"):
            out.append(cur)
            cur = []
    assert not cur, "text must end with . or ?"
    return out


def check_tokens(toks, vocab):
    for t in toks:
        assert t.isdigit() or t in vocab, f"not in vocab: {t}"
        assert not t.isdigit() or 1 <= int(t) <= 60, f"number out of range: {t}"


def check_pack(path, vocab):
    seen, n = set(), 0
    for x in map(json.loads, open(path)):
        t, op = x["text"].split(), x["op"]
        check_tokens(t, vocab)
        assert len(sentences(t)) == 1, (x["id"], "one sentence")
        digits = [i for i, w in enumerate(t) if w.isdigit()]
        if op == "ref":
            assert x["prior"] and x["ref"], x["id"]
            for i, name in x["ref"].items():
                assert t[int(i)] in PRONOUNS and name in x["prior"] and name in vocab, (x["id"], i)
        else:
            roles, num, _ = EFFECT[op]
            assert (len(digits) == 1 and x["n"] == digits[0]) if num else (not digits and x.get("n") is None), (x["id"], "number")
            for r in "ab":
                i = x.get(r)
                assert (i is not None) == (r in roles), (x["id"], r)
                assert i is None or (t[i] in vocab and not t[i].isdigit() and t[i] not in PRONOUNS), (x["id"], r, "a name token")
            assert x.get("a") is None or x.get("a") != x.get("b"), x["id"]
            assert (t[-1] == "?") == op.startswith("q_"), (x["id"], "end")
        k = " ".join("N" if w.isdigit() else w for w in t)
        assert k not in seen, (x["id"], "repeated sentence")
        seen.add(k)
        n += 1
    return n


def check_stories(path, vocab):
    n = 0
    for x in map(json.loads, open(path)):
        t = x["text"].split()
        check_tokens(t, vocab)
        ss = sentences(t)
        assert len(ss) == len(x["sentences"]), (x["id"], "one gold entry per sentence")
        state, ans = {}, None
        for k, (idx, g) in enumerate(zip(ss, x["sentences"])):
            roles, num, _ = EFFECT[g["op"]]
            digits = [int(t[i]) for i in idx if t[i].isdigit()]
            assert digits == ([g["n"]] if num else []), (x["id"], k, "number")
            for r in "ab":
                assert (g.get(r) is not None) == (r in roles), (x["id"], k, r)
                assert g.get(r) is None or g[r] in vocab, (x["id"], k, r)
            r = apply(state, g["op"], g.get("a"), g.get("b"), g.get("n"))
            if g["op"].startswith("q_"):
                assert k == len(ss) - 1, (x["id"], "question last")
                ans = r
            else:
                assert k < len(ss) - 1, (x["id"], "last sentence is the question")
                state = r
        assert ans == x["answer"], (x["id"], ans, x["answer"])
        n += 1
    return n


if __name__ == "__main__":
    vocab = set(open(sys.argv[3]).read().split())
    print("ok", (check_pack if sys.argv[1] == "pack" else check_stories)(sys.argv[2], vocab))
