"""MID-SEM-011: failure-driven semantic acquisition. Learning from training stories for which NO current reading reaches the answer.

SEM-009 refits recognition from stories with answers: a story contributes when one of sixteen kept readings executes to its answer. SEM-010: that
saturates, and the stories that never verify are the ones with wording the library lacks. Here those stories are worked on. Training evidence is
story text and answer only (sentence labels are read to MEASURE, and by the Oracle arms). Effects and conditions never change. Library: `seven`.

Arms (SEM011_ARMS; every arm starts from A's state after its round 2 and the binder, and its round 1 shares A's round-3 search):
  A        sem009's `seven` systems, unchanged: stories-2, +binder, +unsaid.
  A+       A's search repeated for the same number of rounds as the other arms, nothing else (the control for "one more round of refitting").
  B        wider search: unverified stories are searched again with WIDE (more readings kept, lower margin, more capabilities per sentence).
  C        localised repair: for an unverified story, ONE sentence is opened to every capability at any score, with its roles bound to any
           person or referring word of the sentence or left unsaid under any convention (sem011_core.CONVS); the rest of the story is read
           by the usual search. A repair that executes to the answer is a hypothesis; C takes the best-scoring one per story as evidence.
  D        C's hypotheses, QUALIFIED: (1) unique: every answer-reaching repair of the story names the same (sentence, capability); only such
           hypotheses are lent to other stories. (2) general: the training stories are cut into FOLDS; recognition, the binder and the
           unsaid-role costs are refitted provisionally on the verified readings plus the unique hypotheses of the OTHER folds; the story must then
           verify under the usual search, unforced. The reading so verified is the evidence. (3) consistent: after the round's refit a fixed
           sample of previously verified stories is read again; if more than LOSS of them no longer verify the round's new evidence is discarded.
           A story whose hypotheses fail is abstained on, and counted by reason.
  E        B's readings and, where B finds none, C's hypotheses, all through D's qualification; ROUNDS rounds.
  Oracle   the labels of the stories A does not verify, as evidence beside A's verified readings (Oracle(U2): unverified in round 2;
           Oracle(U3): in round 3). Beside them, to locate the ceiling: Oracle(all), the labels of every training story and no reading;
           Oracle(V3), the labels of the stories A DOES verify in round 3 in place of their readings, and nothing from the unverified.
  +bad     (A+bad, E+bad) the same arms with the answers of BAD training stories replaced by wrong ones from round 1 of the arm on.
Inconsistent-story control: BAD training stories (fixed sample) with a wrong answer are offered to every arm beside the real stories as PROBES;
what each arm would accept from them is counted, and never enters a fit (except in the +bad arms).
Systems per arm: `stories` (recognition only, every role said), `+binder`, `+unsaid` (conventions with learned costs).
    SEM011_TRAIN=evalS,... SEM011_ARMS=A,A+,B,C,D,E,Oracle python3 mid/sem011.py OUT.json TESTSET [TESTSET ...]     SEM009_ARM=words|shuf+words
    SEM011_CACHE=dir keeps A's fits between runs; SEM011_LIMIT=n reads only n training stories (smoke test).
"""
import hashlib, json, os, pickle, random, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sem011_core as C
N9, M, S, Z = C.N9, C.M, C.S, C.Z
SEARCH = dict(N9.SEARCH)
WIDE = dict(K=int(os.environ.get("SEM011_WK", 64)), MARGIN=float(os.environ.get("SEM011_WM", 6.0)), TOP=int(os.environ.get("SEM011_WT", 10)))
KT = 4                                                    # readings kept per repair while the rest of the story is read
FOLDS, ROUNDS = 4, int(os.environ.get("SEM011_ROUNDS", 2))
BAD, HELD, LOSS = 160, 400, 0.02
FEED = os.environ.get("SEM011_FEED", "unique")            # which hypotheses are lent to other folds: unique | best
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


class Recog:
    """sem009.refit, kept as an object (weights, columns) so that it can be stored: one softmax over every capability of `docs`."""
    FE = {}

    def __init__(self, docs, evidence, bg, base, extra=(), none=()):
        self.kinds, self.base = next(iter(docs.values()))["kinds"], base
        self.keys = keys = sorted({M.sig(d, op) for d in docs.values() for op in d["classes"] if d["ops"][op]["effect"]})
        rows, y = [], []
        for p, d in docs.items():
            for toks, op in evidence.get(p, []):
                if op in d["ops"] and d["ops"][op]["effect"]:
                    rows.append(self.feats(toks))
                    y.append(keys.index(M.sig(d, op)))
        for toks, k in extra:
            rows.append(self.feats(toks))
            y.append(keys.index(k))
        for t in list(bg) + list(none):
            rows.append(self.feats(t))
            y.append(len(keys))
        self.cols = {}
        X = S.matrix(rows, self.cols, True)
        self.W = S.fit_classes(X, np.array(y), len(keys) + 1, Z.LAM)

    def feats(self, toks):
        k = tuple(toks)
        if k not in Recog.FE:
            Recog.FE[k] = M.feats(toks, self.kinds, self.base)
        return Recog.FE[k]

    def __call__(self, toks):
        s = self.W @ S.matrix([self.feats(toks)], self.cols)[0]
        return {k: float(s[i] - s[-1]) for i, k in enumerate(self.keys)}

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "base"}


def X(docs, base, sc, **kw):
    return C.reader(C.XReader, docs, base, sc, **kw)


def harvest(rd, stories, idx=None):
    """{story index: record} for the stories whose best answer-reaching reading exists. Text and answer only."""
    out = {}
    for i in (range(len(stories)) if idx is None else idx):
        toks = stories[i]["text"].split()
        h = next((h for h in rd.run(toks) if h[3] == stories[i]["answer"]), None)
        if h is not None:
            out[i] = dict(ev=C.evidence_of(h, C.sentences(toks)), names=[t[5] for t in h[4]], how="verified")
    return out


def fit(docs, evidence, bg, base, recs):
    extra, none = N9.split([r["ev"] for r in recs])
    return Recog(docs, evidence, bg, base, extra, none)


def bound(docs, base, recs):
    return dict(docs, stories=N9.binder(C.said([r["ev"] for r in recs]), docs, base, Z.LAM))


# ---------------------------------------------------------------- measurement against the labels
def measure(recs, stories, docs, site=False):
    """Share of evidence sentences with the right operation, and with the right operation and the right people in its roles. site: only the repaired sentence."""
    n = op = role = whole = 0
    for i, r in recs.items():
        gs, oks = C.gold_steps(stories[i], docs), []
        for k, ((st, m), names, g) in enumerate(zip(r["ev"], r["names"], gs)):
            if site and k != r.get("site"):
                continue
            o = (m is None and g["op"] == "none") or (m is not None and m[0] in g["keys"])
            sym = bool(m) and json.loads(m[0]).get("symmetric")
            rl = o and (m is None or list(names) == g["names"] or (sym and set(names) == set(g["names"])))
            n, op, role = n + 1, op + o, role + rl
            oks.append(rl)
        whole += all(oks)
    return dict(stories=len(recs), sentences=n, operation_right=round(op / max(1, n), 3), operation_and_roles_right=round(role / max(1, n), 3), stories_all_right=whole)


def oracle(stories, docs, idx):
    """The labelled readings as evidence (Oracle arms only). A story with a step the library's effects do not reproduce is left out."""
    out, skipped = {}, 0
    for i in idx:
        gs = C.gold_steps(stories[i], docs)
        if not all(g["ok"] for g in gs):
            skipped += 1
            continue
        out[i] = dict(ev=[(g["st"], None if g["op"] == "none" else (g["key"], g["learner"], g["order"])) for g in gs], names=[g["names"] for g in gs], how="oracle")
    return out, skipped


def corrupt(train, n, seed=11):
    """A fixed sample of training stories, each with a wrong answer near the right one that is no count of the story (the labels are read to avoid those)."""
    r = random.Random(f"sem011:bad:{seed}")
    out = {}
    for i in sorted(r.sample(range(len(train)), min(n, len(train)))):
        x, avoid = train[i], {train[i]["answer"]}
        avoid |= {int(t) for t in x["text"].split() if t.isdigit()}
        for _, state, ans in S.gold_trace(x):
            avoid |= {v for v in state.values() if isinstance(v, int)}
        a = x["answer"]
        c = [v for v in range(max(0, a - 10), a + 11) if v not in avoid] or [v for v in range(a + 11, a + 40) if v not in avoid]
        out[i] = dict(x, answer=r.choice(c), id=x["id"] + "!bad", true_answer=a)
    return out


# ---------------------------------------------------------------- C: localised repair
def repairs(rd, x):
    """Every single-sentence repair of story x that executes to its answer: [dict(site, key, names, kind, score, v, ev, names_all)], best first."""
    toks = x["text"].split()
    sents, ans, out = C.sentences(toks), x["answer"], []
    beam = [(0.0, {}, [], None, [])]
    for i, st in enumerate(sents):
        pool, kinds = {}, {}
        for h in beam:
            for alt in rd.alternatives(st, h):
                g = rd.extend(h, st, [alt[:5]])[0]
                kinds[id(g[4][i])] = (alt[5], alt[0])
                pool.setdefault((alt[4][0], tuple(alt[3])), []).append(g)
        for tag, hs in pool.items():
            b = rd.prune(hs, KT)
            for st2 in sents[i + 1:]:
                b = rd.prune([g for h in b for g in rd.extend(h, st2)], KT)
            h = next((h for h in b if h[3] == ans), None)
            if h is not None:
                kind, v = kinds[id(h[4][i])]
                out.append(dict(site=i, key=tag[0], kind=kind, score=round(h[0], 3), v=round(v, 3), ev=C.evidence_of(h, sents), names=[t[5] for t in h[4]], how="repair: " + kind))
        beam = rd.prune([g for h in beam for g in rd.extend(h, st)])
    out.sort(key=lambda r: -r["score"])
    return out


def candidates(mode, std, wide, stories, idx):
    """For each unverified story: its hypotheses. B: the wider search's reading. C: single-sentence repairs. E: B's, or C's where B finds none."""
    out = {}
    for i in idx:
        c = dict(hyps=[], unique=False)
        if mode in ("B", "E"):
            w = harvest(wide, stories, [i])
            if w:
                w[i]["how"] = "wide"
                c.update(hyps=[w[i]], unique=True)
        if mode in ("C", "D") or (mode == "E" and not c["hyps"]):
            c["hyps"] = repairs(std, stories[i])
            c["unique"] = len({(h["site"], h["key"]) for h in c["hyps"]}) == 1
        out[i] = c
    return out


# ---------------------------------------------------------------- D: qualification
def qualify(cands, V, pool, docs, evidence, bg, base, lend):
    """Leave-fold-out: a story's hypothesis qualifies when, after a provisional refit on the verified readings and the hypotheses LENT by the other
    folds (unique ones; never a probe's), the story verifies under the usual search. Returns {index: record of the verified reading}."""
    order = sorted(cands)
    random.Random("sem011:folds").shuffle(order)
    fold = {i: k % FOLDS for k, i in enumerate(order)}
    acc = {}
    for f in range(FOLDS):
        feed = [cands[i]["hyps"][0] for i in order if fold[i] != f and i in lend and cands[i]["hyps"] and (cands[i]["unique"] or FEED == "best")]
        recs = list(V.values()) + feed
        wb = bound(docs, base, recs)
        rd = X(wb, base, fit(docs, evidence, bg, base, recs), PEN=C.penalties([r["ev"] for r in recs]), CONV=C.CONVS, **SEARCH)
        got = harvest(rd, pool, [i for i in order if fold[i] == f and cands[i]["hyps"]])
        for i, r in got.items():
            items = {(h.get("site"), h.get("key")): h for h in cands[i]["hyps"]}
            hit = next((items[(k, m[0])] for k, (_, m) in enumerate(r["ev"]) if m and (k, m[0]) in items), None)
            r.update(how="qualified: " + (hit["how"] if hit else cands[i]["hyps"][0]["how"] if cands[i]["hyps"][0]["how"] == "wide" else "other reading"), site=hit["site"] if hit else None)
            acc[i] = r
        say(f"    fold {f}: lent {len(feed)}, qualified {len(got)}")
    return acc


def reason(c, accepted):
    if accepted:
        return accepted["how"]
    if not c["hyps"]:
        return "abstain: no hypothesis"
    return "abstain: not general" if c["unique"] else "abstain: ambiguous"


# ---------------------------------------------------------------- the arms
def run_arm(mode, st0, docs, evidence, bg, base, train, probes, log, rounds=ROUNDS):
    """Rounds of: usual search over every story; candidates for the unverified; acceptance by the arm's rule; refit. Returns (recogniser, records)."""
    n = len(train)
    pool = list(train) + [probes[i] for i in sorted(probes)]            # probes: indices n.., never in a fit
    pidx = list(range(n, len(pool)))
    sc, wb, recs, diag = st0["sc2"], st0["wb"], None, {}
    for r in range(1, rounds + 1):
        std = X(wb, base, sc, PEN=N9.FLAT, **SEARCH)
        V = harvest(std, train) if (r > 1 or st0.get("ev3") is None) else dict(st0["ev3"])
        if st0.get("replaced"):                                             # +bad arms: the replaced stories are read again against their wrong answers
            for i in st0["replaced"]:
                V.pop(i, None)
            V.update(harvest(std, train, st0["replaced"]))
        U = [i for i in range(n) if i not in V]
        Vp = harvest(std, pool, pidx)
        Up = [i for i in pidx if i not in Vp]
        entry = dict(verified=len(V), unverified=len(U), probes_verified_by_the_usual_search=len(Vp))
        acc, accp = {}, {}
        if mode != "A+":
            wide = X(wb, base, sc, PEN=N9.FLAT, **WIDE)
            cands = candidates(mode, std, wide, pool, U + Up)
            entry["with_a_hypothesis"] = sum(1 for i in U if cands[i]["hyps"])
            entry["unique"] = sum(1 for i in U if cands[i]["hyps"] and cands[i]["unique"])
            entry["probes_with_a_hypothesis"] = sum(1 for i in Up if cands[i]["hyps"])
            entry["probes_unique"] = sum(1 for i in Up if cands[i]["hyps"] and cands[i]["unique"])
            if mode in ("B", "C"):
                got = {i: cands[i]["hyps"][0] for i in U + Up if cands[i]["hyps"]}
            else:
                got = qualify(cands, V, pool, docs, evidence, bg, base, set(U))
            acc, accp = {i: v for i, v in got.items() if i < n}, {i: v for i, v in got.items() if i >= n}
            for i in U:
                diag[train[i]["id"]] = f"round {r}: " + reason(cands[i], acc.get(i))
            entry["abstained"] = {}
            for i in U:
                if i not in acc:
                    k = reason(cands[i], None)
                    entry["abstained"][k] = entry["abstained"].get(k, 0) + 1
            if mode in ("D", "E") and acc:                                   # (3) consistency on a held-in sample of verified stories
                held = sorted(random.Random("sem011:held").sample(sorted(V), min(HELD, len(V))))
                trial = list(V.values()) + list(acc.values())
                again = harvest(X(bound(docs, base, trial), base, fit(docs, evidence, bg, base, trial), PEN=N9.FLAT, **SEARCH), train, held)
                entry["held_in"] = dict(stories=len(held), no_longer_verified=len(held) - len(again))
                if (len(held) - len(again)) > LOSS * len(held):
                    entry["discarded_for_inconsistency"] = len(acc)
                    acc = {}
        entry["accepted"], entry["probes_accepted"] = {}, {}
        for d, src in ((entry["accepted"], acc), (entry["probes_accepted"], accp)):
            for v in src.values():
                d[v["how"]] = d.get(v["how"], 0) + 1
        entry["evidence_verified"] = measure(V, train, docs)
        entry["evidence_accepted"] = measure(acc, train, docs)
        sited = {i: v for i, v in acc.items() if v.get("site") is not None}
        entry["evidence_accepted_repaired_sentence"] = measure(sited, train, docs, site=True)
        entry["probes_accepted_total"] = len(accp)
        if st0.get("replaced"):                                             # +bad arms: what the wrong answers put into the fit
            entry["replaced"] = dict(stories=len(st0["replaced"]), verified_by_the_usual_search=sum(1 for i in st0["replaced"] if i in V), accepted=sum(1 for i in st0["replaced"] if i in acc))
        entry["probes_total"] = len(pidx)
        recs = {**V, **acc}
        allrecs = list(recs.values())
        sc = fit(docs, evidence, bg, base, allrecs)
        wb = bound(docs, base, allrecs)
        log[f"round {r}"] = entry
        say(f"  {mode} round {r}", json.dumps({k: v for k, v in entry.items() if not k.startswith("evidence")}))
        say(f"     purity verified {entry['evidence_verified']} accepted {entry['evidence_accepted']} repaired sentence {entry['evidence_accepted_repaired_sentence']}")
    log["diagnosis"] = diag
    return sc, recs


def systems(name, docs, base, sc, recs, convs):
    evl = [r["ev"] for r in recs]
    wb = bound(docs, base, recs)
    return {f"{name}: stories": C.reader(C.AReader, docs, base, sc), f"{name}: +binder": C.reader(C.AReader, wb, base, sc),
            f"{name}: +unsaid": X(wb, base, sc, PEN=C.penalties(evl), CONV=convs)}


def stage_a(docs, evidence, bg, base, train, log):
    """sem009.systems, step for step, keeping what the other arms need."""
    sc = Recog(docs, evidence, bg, base)
    ev = {}
    for r in (1, 2):
        ev = harvest(X(docs, base, sc, **SEARCH), train)
        log[f"round {r}"] = measure(ev, train, docs)
        say(f"  A round {r}", log[f"round {r}"])
        sc_prev, sc = sc, fit(docs, evidence, bg, base, list(ev.values()))
    wb = bound(docs, base, list(ev.values()))
    ev3 = harvest(X(wb, base, sc, PEN=N9.FLAT, **SEARCH), train)
    log["round 3 (unsaid roles allowed)"] = dict(measure(ev3, train, docs), sentences_with_an_unsaid_role=sum(1 for r in ev3.values() for _, m in r["ev"] if m and None in m[2]))
    say("  A round 3", log["round 3 (unsaid roles allowed)"])
    sc3 = fit(docs, evidence, bg, base, list(ev3.values()))
    return dict(sc1=sc_prev, sc2=sc, ev2=ev, wb=wb, ev3=ev3, sc3=sc3)


def a_systems(st, docs, base):
    return {"A: stories-2": C.reader(C.AReader, docs, base, st["sc2"]), "A: +binder": C.reader(C.AReader, st["wb"], base, st["sc2"]),
            "A: +unsaid": C.reader(C.AReader, st["wb"], base, st["sc3"], PEN=N9.penalties([r["ev"] for r in st["ev3"].values()]))}


def unverified_table(st, docs, base, train, arms_log):
    """Every story A's round 2 does not verify: its class by the labels (measurement) and what each arm made of it."""
    rd = X(docs, base, st["sc1"], **SEARCH)
    rows = []
    for i, x in enumerate(train):
        if i in st["ev2"]:
            continue
        cl = C.label_class(rd, x, docs)
        row = dict(id=x["id"], sentences=cl, by_labels=C.story_class(cl))
        if i in st["ev3"]:
            row["A round 3"] = "usual search: unsaid role (most recent)" if any(m and None in m[2] for _, m in st["ev3"][i]["ev"]) else "usual search after refit"
        for arm, lg in arms_log.items():
            if x["id"] in lg.get("diagnosis", {}):
                row[arm] = lg["diagnosis"][x["id"]]
        rows.append(row)
    return rows


def main():
    out, names = sys.argv[1], sys.argv[2:]
    arms = os.environ.get("SEM011_ARMS", "A,A+,B,C,D,E,Oracle").split(",")
    base = S.Base()
    Z.USE["pre"] = True
    bg = S.background(base)[:200]
    tr = os.environ["SEM011_TRAIN"].split(",")
    train = [json.loads(l) for t in tr for l in open(f"{S.SEM}/{t}/items.jsonl")][:int(os.environ.get("SEM011_LIMIT", 10 ** 9))]
    res = dict(code={f: hashlib.sha256(open(f"{HERE}/{f}", "rb").read()).hexdigest()[:16] for f in ("sem001.py", "sem002.py", "sem007.py", "sem008.py", "sem009.py", "sem011_core.py", "sem011.py")},
               train=tr, stories=len(train), arm=N9.ARM, search=SEARCH, wide=WIDE, constants=dict(KT=KT, FOLDS=FOLDS, ROUNDS=ROUNDS, BAD=BAD, HELD=HELD, LOSS=LOSS, FEED=FEED, FLAT=N9.FLAT, UNSEEN=N9.UNSEEN),
               conventions=[str(c) for c in C.CONVS], arms={}, sets={})
    cache = os.environ.get("SEM011_CACHE")
    path = cache and f"{cache}/a-{hashlib.sha256((','.join(tr) + '|' + N9.ARM + '|' + str(len(train))).encode()).hexdigest()[:12]}.pkl"
    log = {}
    if path and os.path.exists(path):
        docs, evidence, st, log = pickle.load(open(path, "rb"))
        for k in ("sc1", "sc2", "sc3"):
            st[k].base = base
        say("A from cache", path)
    else:
        docs, evidence, _ = N9.seven(base, bg)
        say("library fitted")
        st = stage_a(docs, evidence, bg, base, train, log)
        if path:
            os.makedirs(cache, exist_ok=True)
            pickle.dump((docs, evidence, st, log), open(path, "wb"))
    res["arms"]["A"] = log
    res["conventions_measured_on_training_labels"] = C.conv_coverage(train, docs)
    probes = corrupt(train, BAD)
    res["probes"] = {probes[i]["id"]: dict(answer=probes[i]["answer"], true_answer=probes[i]["true_answer"]) for i in probes}
    libs = a_systems(st, docs, base) if "A" in arms else {}
    for arm in arms:
        if arm == "A":
            continue
        say("arm", arm)
        lg = res["arms"].setdefault(arm, {})
        if arm == "Oracle":
            n = len(train)
            for nm, V, idx in (("Oracle(U2)", st["ev2"], [i for i in range(n) if i not in st["ev2"]]), ("Oracle(U3)", st["ev3"], [i for i in range(n) if i not in st["ev3"]]), ("Oracle(all)", {}, range(n)),
                                ("Oracle(V3)", {}, sorted(st["ev3"]))):
                gold, skipped = oracle(train, docs, idx)
                recs = list(V.values()) + list(gold.values())
                lg[nm] = dict(labelled_stories=len(gold), left_out=skipped)
                libs.update(systems(nm, docs, base, fit(docs, evidence, bg, base, recs), recs, (None,)))
            continue
        mode, st_arm, tr_arm, pr = arm.replace("+bad", ""), st, train, probes
        if arm.endswith("+bad"):
            tr_arm = [probes.get(i, x) for i, x in enumerate(train)]
            st_arm, pr = dict(st, replaced=sorted(probes)), {}
        sc, recs = run_arm(mode, st_arm, docs, evidence, bg, base, tr_arm, pr, lg)
        libs.update(systems(arm, docs, base, sc, list(recs.values()), C.CONVS if mode in ("C", "D", "E") else (None,)))
        json.dump(res, open(out, "w"), indent=1)
    res["unverified"] = unverified_table(st, docs, base, train, {a: l for a, l in res["arms"].items() if a != "A"})
    for name in names:
        p = f"{S.SEM}/{name}/items.jsonl"
        stories = [json.loads(l) for l in open(p)]
        u = f"{S.SEM}/{name}/unsaid.json"
        unsaid = set(json.load(open(u))) if os.path.exists(u) else set()
        res["sets"][name] = dict(sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(), unsaid=len(unsaid), systems={}, summary={})
        for k, lib in libs.items():
            lib.memo = {}
            rr = S.score_stories(lib, stories)
            res["sets"][name]["systems"][k] = rr
            sd, un = [r for r in rr if r["id"] not in unsaid], [r for r in rr if r["id"] in unsaid]
            res["sets"][name]["summary"][k] = dict(all=S.mean(rr, "answer"), said=S.mean(sd, "answer"), unsaid=S.mean(un, "answer"), n_said=len(sd), n_unsaid=len(un), states=S.mean(rr, "states"), operations=S.mean(rr, "op"))
            say(f"{name:7s} {k:24s} answer {S.mean(rr, 'answer')} said {S.mean(sd, 'answer')} unsaid {S.mean(un, 'answer')} states {S.mean(rr, 'states')} operations {S.mean(rr, 'op')}")
        json.dump(res, open(out, "w"), indent=1)
    res["execution"] = Z.executor().report()
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
