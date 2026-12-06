"""MID-SEM-007: does BREADTH acquired by further learners repair unfamiliar wording, and can it be added by merging alone?

SEM-006 on set S4 (0.381): recognition of an operation in wording unlike the training pack's fails. Here three second-generation learners
(A2, B2, D2: the operations of A, B, D again, by other authors asked for a wide range of constructions; briefs sem-pack-{a,b,d}2.md) are
trained separately and their documents ADDED to the library: the same operation now has two documents by two learners, and nothing is refitted.
Reader: beam of 4, conditions on, emb+words, penalty 0.1, 50 examples per operation, supplied inventory (SEM-003/006: induced is identical).
Development: set S4 (spent). Test: set S5 (harder brief, every role said in its sentence), scored once. Marks, fixed before S5 is delivered:
(1) seven documents merged exceed the four by at least 0.10 on S5; (2) merged seven within 0.05 of `mixed` (four learners, each trained
on 25 + 25 sentences of the two generations: same size as one pack, both authors, jointly fitted); (3) retention: on set S3 the seven
score within 0.03 of the four. Reported beside them: second generation alone, words and shuffled arms of the seven, sets S, S2, S4.
    python3 mid/sem007.py OUT.json SET [SET ...]
"""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sem002 as Z
S = Z.S
for p in "ABD":
    S.PACKS[p + "2"] = S.PACKS[p]


def learner(packs, p, bg, base, arm=Z.ARM, name=None):
    refs = packs["C"].get("ref", [])[:120]
    return S.learn({op: packs[p][op] for op in S.PACKS[p[0]]}, refs if p == "C" else None, bg, S.ARMS[arm], Z.LAM, base, 0, Z.N, name or p)


def main():
    out, names = sys.argv[1], sys.argv[2:]
    base = S.Base()
    letters = ["A", "B", "C", "D", "A2", "B2", "D2"]
    packs, bg = {p: S.load_pack(p) for p in letters}, S.background(base)[:200]
    mix = {p: {op: [x for pair in zip(packs[p][op][:25], packs[p + "2"][op][:25]) for x in pair] for op in S.PACKS[p]} for p in "ABD"}
    mix["C"] = packs["C"]
    docs = {p: learner(packs, p, bg, base) for p in letters}
    libs = {"four documents (A B C D)": [docs[p] for p in "ABCD"], "seven documents merged": [docs[p] for p in letters], "seven, reverse order": [docs[p] for p in letters[::-1]],
            "second generation (A2 B2 C D2)": [docs[p] for p in ("A2", "B2", "C", "D2")], "mixed (four learners, 25 + 25)": [learner(mix, p, bg, base, name=p + "-mixed") for p in "ABCD"]}
    for arm in ("words", "shuf+words"):
        libs[f"seven documents, {arm}"] = [learner(packs, p, bg, base, arm) for p in letters]
    for drop in ("A", "A2"):
        libs[f"seven without {drop}"] = [docs[p] for p in letters if p != drop]
    libs["seven without A and A2"] = [docs[p] for p in letters if p[0] != "A"]
    res = dict(code={f: hashlib.sha256(open(f"{HERE}/{f}", "rb").read()).hexdigest()[:16] for f in ("sem001.py", "sem002.py", "sem007.py")},
               packs={p: hashlib.sha256(open(f"{S.SEM}/pack{p}/items.jsonl", "rb").read()).hexdigest() for p in letters}, documents={p: d["id"] for p, d in docs.items()}, sets={})
    Z.USE["pre"] = True
    for name in names:
        path = f"{S.SEM}/{name}/items.jsonl"
        stories = [json.loads(l) for l in open(path)]
        res["sets"][name] = dict(sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(), systems={})
        for k, lib in libs.items():
            for reader, cls in (("beam", Z.Beam), ("greedy", S.System)):
                if reader == "greedy" and k not in ("four documents (A B C D)", "seven documents merged"):
                    continue
                rr = S.score_stories(cls(lib, base), stories)
                res["sets"][name]["systems"][f"{k}, {reader}"] = rr
                print(f"{name:7s} {k + ', ' + reader:44s} answer {S.mean(rr, 'answer')} trace {S.mean(rr, 'trace')} operations {S.mean(rr, 'op')}", flush=True)
    res["execution"] = Z.executor().report()
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
