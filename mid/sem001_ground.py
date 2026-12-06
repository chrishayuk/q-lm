"""MID-SEM-001 comparator: the existing grounding learner (ground003, story -> expression of at most two operations) on the same material.
Writes GROUND-format directories: `train` = stories spliced by the teacher from the packs' TRAINING sentences (first 50 per operation), answers
only; `eval` = set S. A story's reference expression is the first one- or two-operation expression over its quantities that gives the answer
(`reachable`); stories with fewer than two quantities, more than the learner's limit, or no such expression are outside the direct learner's
hypothesis space and count as failures for it.
    python3 mid/sem001_ground.py OUTDIR N_TRAIN
"""
import itertools, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sem_teacher as T
OPS = {"add": lambda a, b: a + b, "absdiff": lambda a, b: abs(a - b), "max2": max, "mul": lambda a, b: a * b, "rem": lambda a, b: a % b if b else None}
L1 = "lucy tom mia ben sam anna max lily tim sue jack emma leo amy bob kim dan zoe joe mary".split()
PACKS = dict(A=["own", "gain", "lose", "q_count"], B=["transfer", "more", "fewer", "q_diff"], C=["some", "total", "q_total"])


def reference(vals, ans):
    idx = sorted(vals)
    for o, i, j in itertools.product(OPS, idx, idx):
        if i < j and OPS[o](vals[i], vals[j]) == ans:
            return [o, i, j]
    for o, i, j in itertools.product(OPS, idx, idx):
        if i == j:
            continue
        w = OPS[o](vals[i], vals[j])
        if w is None:
            continue
        for o2, k in itertools.product(OPS, idx):
            if k not in (i, j):
                if OPS[o2](w, vals[k]) == ans:
                    return [o2, [o, i, j], k]
                if OPS[o2](vals[k], w) == ans:
                    return [o2, k, [o, i, j]]
    return None


def convert(stories, path, tag):
    os.makedirs(path, exist_ok=True)
    kept, stats = [], dict(n=len(stories), few=0, unreachable=0, kept=0)
    for x in stories:
        t = x["text"].split()
        vals = {i: int(w) for i, w in enumerate(t) if w.isdigit()}
        e = reference(vals, x["answer"]) if len(vals) >= 2 else None
        if len(vals) < 2:
            stats["few"] += 1
        elif e is None:
            stats["unreachable"] += 1
        if e is None:
            continue
        flat = lambda z: [z] if isinstance(z, int) else flat(z[1]) + flat(z[2])
        double = any(isinstance(z, list) for z in e[1:])
        kept.append(dict(id=x["id"], text=x["text"], kind="double" if double else "single", quantities=[dict(index=i, value=v, owner="", thing="") for i, v in vals.items()], expression=e,
                         answer=x["answer"], needed=flat(e), steps=[]))
    stats["kept"] = len(kept)
    open(f"{path}/items.jsonl", "w").write("".join(json.dumps(k) + "\n" for k in kept))
    json.dump(stats, open(f"{path}/stats.json", "w"))
    print(tag, stats)


if __name__ == "__main__":
    out, n = sys.argv[1], int(sys.argv[2])
    import sem001 as S
    packs = {p: S.load_pack(p) for p in "ABC"}
    train = {op: packs[p][op][:50] for p in "ABC" for op in PACKS[p]}
    st = [dict(S.splice(random.Random(f"ground-train:{i}"), train, L1), id=f"t{i}") for i in range(n)]
    convert(st, out + "/train", "train")
    convert([json.loads(l) for l in open(f"{S.SEM}/evalS/items.jsonl")], out + "/eval", "eval")
