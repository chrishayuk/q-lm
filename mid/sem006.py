"""MID-SEM-006: confirmation on a third independent set (S3) of what S2 showed post hoc. FROZEN before S3 is delivered (this file's commit).

Primary system: the four learners with their inventories INDUCED from unlabelled transitions (SEM-003), read with the beam of 4 (SEM-002's
secondary reader, which S2 favoured over the frozen greedy one), acquired conditions on, emb+words, penalty 0.1, 50 examples per operation.
Marks fixed here: (1) primary answers at least 0.85 on S3; (2) beam at least greedy; (3) induced within 0.03 of supplied inventory;
(4) without D at most 0.2 on the stories containing a D operation, and the others unchanged within 0.03; (5) words-only reported beside
the primary: no claim about pre-training is made unless emb+words exceeds both words and the shuffled control by more than 0.05.
Induced operations carry the learner's own names, so "whole trace" is not defined against gold names: answers and "every state right" are reported.
The definedness ablation is on the greedy reader (the beam has no such switch).
    python3 mid/sem006.py OUT.json [SET]       # SET defaults to evalS3; scored once
"""
import hashlib, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sem002 as Z
import sem003 as I
S = Z.S


def induced(packs, bg, base, arm=Z.ARM):
    refs, docs = packs["C"].get("ref", [])[:120], []
    for p in "ABCD":
        pool = [x for op in S.PACKS[p] for x in packs[p][op][:50]]
        random.Random(f"sem003:{p}").shuffle(pool)
        groups, _ = I.induce(pool, random.Random(f"sem003:t:{p}"))
        docs.append(S.learn(groups, refs if p == "C" else None, bg, S.ARMS[arm], Z.LAM, base, 0, 200, p + "-induced"))
    return docs


def main():
    out, name = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "evalS3")
    path = f"{S.SEM}/{name}/items.jsonl"
    base = S.Base()
    packs, bg = {p: S.load_pack(p) for p in "ABCD"}, S.background(base)[:200]
    ind, sup = induced(packs, bg, base), Z.build(packs, bg, base, "ABCD")
    stories = [json.loads(l) for l in open(path)]
    systems = {"induced, beam (primary)": Z.Beam(ind, base), "induced, greedy": S.System(ind, base), "supplied inventory, beam": Z.Beam(sup, base), "supplied inventory, greedy": S.System(sup, base),
               "induced, beam, reverse order": Z.Beam(ind[::-1], base), "induced, greedy, no definedness": S.System(ind, base, veto=False), "induced, beam, no reference": Z.Beam(ind, base, use_ref=False),
               "joint, beam": Z.Beam(Z.build(packs, bg, base, "ABCD", joint=True), base)}
    for p in "ABCD":
        systems[f"induced, beam, without {p}"] = Z.Beam([d for d in ind if d["learner"] != p + "-induced"], base)
    for arm in ("words", "shuf+words"):
        systems[f"induced, beam, {arm}"] = Z.Beam(induced(packs, bg, base, arm), base)
    D = {"times", "leftover", "q_max", "q_gap"}
    res = dict(set=path, set_sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(), code={f: hashlib.sha256(open(f"{HERE}/{f}", "rb").read()).hexdigest()[:16] for f in ("sem001.py", "sem002.py", "sem003.py", "sem006.py")},
               documents={d["learner"]: d["id"] for d in ind}, systems={},
               stories=[dict(id=x["id"], pronoun=S.needs(x)[1], unseen=int(x["id"].split("-")[1]) > 80, needs_D=bool(D & {g["op"] for g in x["sentences"]}), ops=[g["op"] for g in x["sentences"]]) for x in stories])
    nd = [s["needs_D"] for s in res["stories"]]
    for k, sysm in systems.items():
        Z.USE["pre"] = True
        rr = S.score_stories(sysm, stories)
        res["systems"][k] = rr
        print(f"{k:34s} answer {S.mean(rr, 'answer')} every state {S.mean(rr, 'states')} | needs D {S.mean([x for x, f in zip(rr, nd) if f], 'answer')} others {S.mean([x for x, f in zip(rr, nd) if not f], 'answer')}", flush=True)
    Z.USE["pre"] = False
    rr = S.score_stories(systems["induced, beam (primary)"], stories)
    res["systems"]["induced, beam, no conditions"] = rr
    print(f"{'induced, beam, no conditions':34s} answer {S.mean(rr, 'answer')} every state {S.mean(rr, 'states')}", flush=True)
    res["execution"] = Z.executor().report()
    print(res["execution"])
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
