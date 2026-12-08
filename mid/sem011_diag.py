"""MID-SEM-011 diagnostics (measurement only; reads sentence labels of SPENT sets). Uses the cache written by sem011.py for the same SEM011_TRAIN.
  test    for a test set and A's systems: why the TEST reader (4 readings, capabilities above the background only) cannot follow the labelled
          reading of each story it gets wrong, by sem011_core.label_class. Says where the reader's errors are, said-role and unsaid-role apart.
  probes  how many of the inconsistent probes A's own searches verify (round-2 search: every role said; round-3 search: unsaid roles allowed).
    SEM011_CACHE=dir SEM011_TRAIN=... python3 mid/sem011_diag.py test|probes OUT.json [TESTSET]
"""
import collections, hashlib, json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sem011 as E
C, N9, S, Z = E.C, E.N9, E.S, E.Z
Recog = E.Recog                                           # the cache is written by sem011.py run as a script


def load():
    base = S.Base()
    Z.USE["pre"] = True
    tr = os.environ["SEM011_TRAIN"].split(",")
    train = [json.loads(l) for t in tr for l in open(f"{S.SEM}/{t}/items.jsonl")]
    path = f"{os.environ['SEM011_CACHE']}/a-{hashlib.sha256((','.join(tr) + '|' + N9.ARM + '|' + str(len(train))).encode()).hexdigest()[:12]}.pkl"
    docs, evidence, st, log = pickle.load(open(path, "rb"))
    for k in ("sc1", "sc2", "sc3"):
        st[k].base = base
    return base, train, docs, evidence, st


def test(out, name):
    base, train, docs, evidence, st = load()
    stories = [json.loads(l) for l in open(f"{S.SEM}/{name}/items.jsonl")]
    u = f"{S.SEM}/{name}/unsaid.json"
    unsaid = set(json.load(open(u))) if os.path.exists(u) else set()
    pen = C.penalties([r["ev"] for r in st["ev3"].values()])
    readers = {"A: stories-2": E.X(docs, base, st["sc2"]), "A: +binder": E.X(st["wb"], base, st["sc2"]), "A: +unsaid": E.X(st["wb"], base, st["sc3"], PEN=pen)}
    res = {}
    for k, rd in readers.items():
        rows, cnt, sent = [], collections.Counter(), collections.Counter()
        for x in stories:
            ans, _ = rd.story(x["text"].split())
            if ans == x["answer"]:
                continue
            cl = C.label_class(rd, x, docs)
            part = "unsaid" if x["id"] in unsaid else "said"
            cnt[(part, C.story_class(cl))] += 1
            for c in cl:
                if c != "ok":
                    sent[(part, c)] += 1
            rows.append(dict(id=x["id"], part=part, sentences=cl, by_labels=C.story_class(cl)))
        res[k] = dict(stories={f"{a}: {b}": v for (a, b), v in sorted(cnt.items())}, sentences={f"{a}: {b}": v for (a, b), v in sorted(sent.items())}, rows=rows)
        print(k, json.dumps(res[k]["stories"]), "\n   sentences", json.dumps(res[k]["sentences"]), flush=True)
    json.dump(res, open(out, "w"), indent=1)


def probes(out):
    base, train, docs, evidence, st = load()
    pr = E.corrupt(train, E.BAD)
    pool = [pr[i] for i in sorted(pr)]
    res = {}
    for k, rd in (("round-2 search (every role said)", E.X(docs, base, st["sc1"], **E.SEARCH)), ("round-3 search (unsaid roles allowed)", E.X(st["wb"], base, st["sc2"], PEN=N9.FLAT, **E.SEARCH)),
                  ("test reader, stories-2", E.X(docs, base, st["sc2"]))):
        got = E.harvest(rd, pool)
        real = E.harvest(rd, [train[i] for i in sorted(pr)])
        res[k] = dict(probes=len(pool), verified_with_the_wrong_answer=len(got), same_stories_verified_with_the_right_answer=len(real))
        print(k, res[k], flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    test(sys.argv[2], sys.argv[3]) if sys.argv[1] == "test" else probes(sys.argv[2])
