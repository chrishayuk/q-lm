"""MID-GROUND-001 v1 on the independently authored DEVELOPMENT stories (never G4): trained on templates, on authored stories (5 folds), or both.
    QLM_SYNTH=... G002_SEEDS=... python3 mid/ground002_authored.py OUT.json data/mid/dev-authored"""
import json, os, random, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import numpy as np
import ground002 as Z
V, WORD = Z.V, Z.WORD


def load(d):
    tags = {t["id"]: t for t in map(json.loads, open(d + "/tags.jsonl"))} if os.path.exists(d + "/tags.jsonl") else {}
    out = []
    for x in map(json.loads, open(d + "/items.jsonl")):
        t, e = x["text"].split(), x["expression"]
        pos = [i for i, w in enumerate(t) if w in WORD and w != "one"]
        assert pos == sorted(q["index"] for q in x["quantities"]), x["id"]
        if isinstance(e[1], int) and isinstance(e[2], int):
            ex = (e[0], e[1], e[2])
        else:
            k = 1 if isinstance(e[1], list) else 2
            inner, c = (e[1], e[2]) if k == 1 else (e[2], e[1])
            ex = (inner[0], inner[1], inner[2], e[0], c, k)
        tg = {k: v for k, v in tags.get(x["id"], {}).items() if k != "id"}
        out.append(dict(toks=t, pos=pos, kind=x["kind"], expr=ex, ans=x["answer"], distract="none" if set(x["needed"]) == set(pos) else "some", op1=ex[0],
                        op2=ex[3] if len(ex) > 3 else None, swapped=ex[1] > ex[2], text=x["id"], tags=tg))
    return out


def main():
    out, d = sys.argv[1], sys.argv[2]
    assert "g4" not in d, "G4 is sealed"
    items, run, memo, bases = load(d), V.executor(), {}, Z.load_bases()
    n, res = len(items), dict(argv=sys.argv, lam=Z.LAM, rows=[])
    val, ok, gold = Z.prepare(items, run, memo)
    ans = np.array([s["ans"] for s in items])
    right = (val == ans[:, None]) & ok
    print("items", n, "gold reachable", (gold & right).any(1).mean(), "random candidate right", round(float((right.sum(1) / ok.sum(1)).mean()), 4), flush=True)
    two = np.array([s["op2"] is not None for s in items])
    for seed in [int(x) for x in os.environ.get("G002_SEEDS", "100").split(",")]:
        tpl = Z.trainset(seed, 1000)
        tv, tok, tg = Z.prepare(tpl, run, memo)
        tr = (tv == np.array([s["ans"] for s in tpl])[:, None]) & tok
        order = list(range(n))
        random.Random(f"g002:authored:{seed}").shuffle(order)
        for arm in os.environ.get("G002_ARMS", "words,shuf,base,emb,emb+base,emb+words,emb-gold").split(","):
            names, kinds, usegold = Z.ARMS[arm]
            bs = [bases[b] for b in names]
            for mode in ("tpl", "auth60", "auth120", "auth240", "both"):
                parts = [(None, order)] if mode == "tpl" else [([i for j, i in enumerate(order) if j % 5 != f], [i for j, i in enumerate(order) if j % 5 == f]) for f in range(5)]
                hit, ex, st_, o1, o2 = (np.zeros(n) for _ in range(5))
                for a, b in parts:
                    a = a or []
                    if mode.startswith("auth"):
                        a = a[:int(mode[4:])]
                    use = (tpl if mode in ("tpl", "both") else []) + [items[i] for i in a]
                    S, Q, fit = Z.tensors(use, kinds, bs)
                    m = Z.Model(S.shape[1], Q.shape[2])
                    G, K = (tg, gold) if usegold else (tr, right)
                    good = np.vstack(([G] if mode in ("tpl", "both") else []) + ([K[a]] if a else []))
                    okk = np.vstack(([tok] if mode in ("tpl", "both") else []) + ([ok[a]] if a else []))
                    w = m.fit(S, Q, okk, good, Z.LAM)
                    te = [items[i] for i in b]
                    S2, Q2, _ = Z.tensors(te, kinds, bs, fit)
                    k = m.logits(w, S2, Q2, ok[b]).argmax(1)
                    for i, c in zip(b, k):
                        x = Z.CAND[c]
                        hit[i], ex[i], st_[i] = right[i, c], gold[i, c], (len(x) > 3) == two[i]
                        o1[i], o2[i] = Z.OPS[x[0]] == items[i]["op1"], (Z.OPS[x[3]] if len(x) > 3 else None) == items[i]["op2"]
                by = {}
                for name in sorted({t for s in items for t in s["tags"]}):
                    m_ = np.array([bool(s["tags"].get(name)) for s in items])
                    if m_.any() and not m_.all():
                        by[name] = [round(float(hit[m_].mean()), 3), int(m_.sum())]
                rec = dict(seed=seed, arm=arm, mode=mode, single=round(float(hit[~two].mean()), 3), double=round(float(hit[two].mean()), 3), expr_single=round(float(ex[~two].mean()), 3),
                           expr_double=round(float(ex[two].mean()), 3), struct=round(float(st_.mean()), 3), op1=round(float(o1.mean()), 3), op2_double=round(float(o2[two].mean()), 3), by=by)
                res["rows"].append(rec)
                print({k: v for k, v in rec.items() if k != "by"}, flush=True)
                json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
