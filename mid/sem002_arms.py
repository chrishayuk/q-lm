"""MID-SEM-002 secondary: representation arms by training size and seed, on sets S and S2 (merged A+B+C+D, greedy, conditions on; beam also reported).
The shuffled-embedding control is the one that separates pre-trained knowledge from extra capacity.
    python3 mid/sem002_arms.py OUT.json ARM            # ARM: words, shuf+words, emb+words, emb
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sem002 as Z
S = Z.S


def main():
    out, arm = sys.argv[1], sys.argv[2]
    base = S.Base()
    packs, bg = {p: S.load_pack(p) for p in "ABCD"}, S.background(base)[:200]
    sets = {k: [json.loads(l) for l in open(f"{S.SEM}/{k}/items.jsonl")] for k in ("evalS", "evalS2")}
    res = []
    for n, seeds in ((5, 3), (10, 3), (20, 3), (50, 1)):
        for seed in range(seeds):
            docs = Z.build(packs, bg, base, "ABCD", arm=arm, n=n, seed=seed)
            Z.USE["pre"] = True
            row = dict(arm=arm, n=n, seed=seed)
            for k, st in sets.items():
                for name, sysm in (("greedy", S.System(docs, base)), ("beam", Z.Beam(docs, base))):
                    rr = S.score_stories(sysm, st)
                    row[f"{k} {name}"] = dict(answer=S.mean(rr, "answer"), trace=S.mean(rr, "trace"), pron=S.mean([x for x, s in zip(rr, st) if S.needs(s)[1]], "answer"),
                                              nopron=S.mean([x for x, s in zip(rr, st) if not S.needs(s)[1]], "answer"))
            res.append(row)
            print(json.dumps(row), flush=True)
            json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
