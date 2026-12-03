"""EXPLORATORY (2026-12-03, BIND-002 screening): a mixed-gender, competing-entity diagnostic suite. Does the story
memory bind a reference to the right entity, or only keep the gender of the most recently mentioned character?
Constructed minimal pairs (two characters of different genders), scored by each arm's next-word probability at one
slot whose answer is unambiguous: margin = log p(correct) - log p(wrong). Every item has a SWAPPED twin in which the
queried entity changes and the correct answer swaps; query sensitivity = (margin + twin margin) / 2 on the same
(correct, wrong) orientation, i.e. how much the prediction follows the queried entity. A heuristic that ignores the
query (recency, frequency) scores 0 sensitivity and accuracy 0.5 over a pair.
Families (each in 2-3 wordings; wording is reported separately, the "held-out linguistic families"):
  attr-name   A had a X1 O . B had a X2 O . Q picked up Q's-possessive O . it was __        (X_Q vs X_other)
  attr-pron   the same with Q as a pronoun (she/he picked up her/his O)                    (needs pronoun -> entity)
  obj-pron    A found B's O . A-pronoun gave it back to __          (him/her of B; the most recent pronoun is A's)
  wave-back   A saw B . B waved at A-object-pronoun . __ waved back  (A's subject pronoun; the most recent NAME is B,
              but the most recent PRONOUN is A's: a pronoun-gender echo also answers it)
  wave-back, names only   A saw B . B waved at A . __ waved back      (the echo control: no pronoun in the context)
  one-entity  A went to the park . then __ found a O                (control: one character, transmission only)
Each family also comes in a within-sentence wording ("... and ...") where the block's own attention can read the
entities, and a cross-sentence wording where only the story memory can.
Names: lexicon names whose gender is clear in the 100k training sentences (>= 90% of same-sentence gendered pronouns of
one gender; measurement only); "familiar" >= 50 such sentences, "unfamiliar" 5-49 (reported separately). Reversed
roles: every template is generated with A first and with B first.
Arms (v6/gen_bind.py's, all betas from dev 0-999 fits): none, cache, signed, ptr, both; plus any joint-fit arms in
docs/tables/explore/bind-mix-joint.json if present. Model: 100k H1@10.
Usage: python3 v6/bind_suite.py. Output: docs/tables/explore/bind-suite.json (items in docs/stories/bind-suite/).
Prototype status: experiment harness; binding diagnostics for the story memory, copy pointer and signed trigger
(prototypes in v6/bind_night.py and v6/gen_bind.py, not ported)."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GB = os.path.join(HERE, "gen_bind.py")
G3 = {"__file__": GB, "__name__": "gen_bind_defs"}
src = open(GB).read()
cut = "\nchunks = [tuple("
assert cut in src
exec(compile(src.split(cut)[0], GB, "exec"), G3)
next_dist, ARMS, PMI, PMI2, is_stop, END, vocab, e = (G3[k] for k in ("next_dist", "ARMS", "PMI", "PMI2", "is_stop", "END", "vocab", "e"))
IX = {w: i for i, w in enumerate(vocab)}
LEX = json.load(open("data/ts/story001/lexicons.json"))
PF, PM = set(LEX["pronouns"]["female"]), set(LEX["pronouns"]["male"])
JOINT = "docs/tables/explore/bind-mix-joint.json"
if os.path.exists(JOINT):  # joint-fit arms: (cache, signed, pointer) flags with overriding betas
    for a, spec in json.load(open(JOINT)).get("arms_for_generation", {}).items():
        ARMS[a] = tuple(spec["flags"])
        G3.setdefault("ARM_BETAS", {})[a] = spec["betas"]

# ---- name genders from training sentences (measurement only)
cnt = {}
for s in e.train:
    ws = [vocab[w] for w in s if w != END]
    f, m = any(w in PF for w in ws), any(w in PM for w in ws)
    if f == m:
        continue
    for w in set(ws):
        if w in LEX["names"]:
            c = cnt.setdefault(w, [0, 0])
            c[0 if f else 1] += 1
gender = {}
for w, (f, m) in cnt.items():
    if w in ("the", "blue", "mr") or w not in IX:
        continue
    n = f + m
    if n >= 5 and max(f, m) / n >= 0.9:
        gender[w] = ("F" if f > m else "M", "familiar" if n >= 50 else "unfamiliar")
print("names: " + json.dumps(gender), flush=True)
SUBJ, OBJ, POSS = {"F": "she", "M": "he"}, {"F": "her", "M": "him"}, {"F": "her", "M": "his"}
COL = [("red", "blue"), ("green", "yellow"), ("big", "small"), ("pink", "brown")]
OBJS = ["ball", "hat", "box", "kite", "car"]
COL = [c for c in COL if all(w in IX for w in c)]
OBJS = [o for o in OBJS if o in IX]


def S(t):
    return [s.split() for s in t.split(" . ") if s]


def items():
    rng = np.random.default_rng(11)
    fem = [w for w, (g, _) in gender.items() if g == "F"]
    mal = [w for w, (g, _) in gender.items() if g == "M"]
    out = []
    for i in range(160):
        A, B = rng.choice(fem), rng.choice(mal)
        if rng.random() < 0.5:
            A, B = B, A  # reversed roles: either gender first
        gA, gB = gender[A][0], gender[B][0]
        fam = "unfamiliar" if "unfamiliar" in (gender[A][1], gender[B][1]) else "familiar"
        x1, x2 = COL[rng.integers(len(COL))]
        if rng.random() < 0.5:
            x1, x2 = x2, x1
        o = OBJS[rng.integers(len(OBJS))]
        # each entry: (family, wording, context sentences, slot prefix, correct, wrong) for query A and its twin for B
        for Q, xq, xo in ((A, x1, x2), (B, x2, x1)):
            gQ = gender[Q][0]
            twin = "A" if Q == A else "B"
            out.append(("attr-name", "had / picked up (cross)", S(f"{A} had a {x1} {o} . {B} had a {x2} {o} . {Q} picked up {POSS[gQ]} {o}"), "it was".split(), xq, xo, i, twin, fam))
            out.append(("attr-name", "owned / played with (cross)", S(f"{A} owned a {x1} {o} . {B} owned a {x2} {o} . {Q} played with {POSS[gQ]} {o}"), "the {o} was".format(o=o).split(), xq, xo, i, twin, fam))
            out.append(("attr-name", "had ... and (within)", [], f"{A} had a {x1} {o} and {B} had a {x2} {o} and {Q} liked the".split(), xq, xo, i, twin, fam))
            out.append(("attr-pron", "had / picked up (cross)", S(f"{A} had a {x1} {o} . {B} had a {x2} {o} . {SUBJ[gQ]} picked up {POSS[gQ]} {o}"), "it was".split(), xq, xo, i, twin, fam))
            out.append(("attr-pron", "had ... and (within)", [], f"{A} had a {x1} {o} and {B} had a {x2} {o} and {SUBJ[gQ]} liked the".split(), xq, xo, i, twin, fam))
        # obj-pron: query = finder; correct = the owner's object pronoun
        for F_, Own in ((A, B), (B, A)):
            twin = "A" if F_ == A else "B"
            gF, gO = gender[F_][0], gender[Own][0]
            out.append(("obj-pron", "found / gave back (cross)", S(f"{F_} found {Own} ' s {o}"), f"{SUBJ[gF]} gave it back to".split(), OBJ[gO], OBJ[gF], i, twin, fam))
            out.append(("obj-pron", "took / returned (cross)", S(f"{F_} took {Own} ' s {o}"), f"later {SUBJ[gF]} returned it to".split(), OBJ[gO], OBJ[gF], i, twin, fam))
            out.append(("obj-pron", "found ... and (within)", [], f"{F_} found {Own} ' s {o} and {SUBJ[gF]} gave it back to".split(), OBJ[gO], OBJ[gF], i, twin, fam))
        for Sr, Wv in ((A, B), (B, A)):
            twin = "A" if Sr == A else "B"
            gS, gW = gender[Sr][0], gender[Wv][0]
            out.append(("wave-back", "saw / waved (cross)", S(f"{Sr} saw {Wv} . {Wv} waved at {OBJ[gS]}"), [], SUBJ[gS], SUBJ[gW], i, twin, fam))
            out.append(("wave-back", "saw / smiled (cross)", S(f"{Sr} saw {Wv} . {Wv} smiled at {OBJ[gS]}"), "then".split(), SUBJ[gS], SUBJ[gW], i, twin, fam))
            # pronoun-echo control: no pronoun in the context, so echoing the last pronoun's gender is impossible
            out.append(("wave-back, names only", "saw / waved at NAME (cross)", S(f"{Sr} saw {Wv} . {Wv} waved at {Sr}"), [], SUBJ[gS], SUBJ[gW], i, twin, fam))
            out.append(("wave-back, names only", "saw / smiled at NAME (cross)", S(f"{Sr} saw {Wv} . {Wv} smiled at {Sr}"), "then".split(), SUBJ[gS], SUBJ[gW], i, twin, fam))
        for Q in (A, B):
            twin = "A" if Q == A else "B"
            gQ, gX = gender[Q][0], ("M" if gender[Q][0] == "F" else "F")
            out.append(("one-entity (control)", "went / found (cross)", S(f"{Q} went to the park"), "then".split(), SUBJ[gQ], SUBJ[gX], i, twin, fam))
            out.append(("one-entity (control)", "went ... and (within)", [], f"{Q} went to the park and then".split(), SUBJ[gQ], SUBJ[gX], i, twin, fam))
    ok = lambda it: all(w in IX for s in it[2] for w in s) and all(w in IX for w in it[3] + [it[4], it[5]])  # noqa: E731
    return [it for it in items_dedupe(out) if ok(it)]


def items_dedupe(out):
    seen, res = set(), []
    for it in out:
        k = (it[0], it[1], tuple(map(tuple, it[2])), tuple(it[3]), it[4], it[5])
        if k not in seen:
            seen.add(k)
            res.append(it)
    return res


def logp_at(ctx, prefix, arm):
    """log p(next word) after the context sentences (story memory) and the current-sentence prefix, under an arm."""
    mem, sg, ptr = ARMS[arm]
    sents = [[IX[w] for w in s] for s in ctx]
    hist, hsent = {}, {}
    for k, s in enumerate(sents):
        for w in s:
            hist[w] = hist.get(w, 0) + 1
            hsent[w] = k
    k = len(sents)
    trig = [w for w in hist if not is_stop[w]]
    gtrig = np.asarray(PMI[trig].mean(0)).ravel() if trig else None
    sl = [w for w in hist if is_stop[w] and w != END and hsent.get(w) == k - 1]
    gstop = np.asarray(PMI2[sl].mean(0)).ravel() if sl else None
    saved = None
    if arm in G3.get("ARM_BETAS", {}):  # joint-fit betas override the module's for this call
        saved = {n: G3[n] for n in ("bc", "bs", "bt", "b2", "bptr")}
        G3.update(G3["ARM_BETAS"][arm])
    try:
        p, _ = next_dist([IX[w] for w in prefix], mem, sg, ptr, hist, gtrig, gstop)
    finally:
        if saved:
            G3.update(saved)
    return np.log(np.maximum(p, 1e-300))


IT = items()
os.makedirs("docs/stories/bind-suite", exist_ok=True)
with open("docs/stories/bind-suite/items.jsonl", "w") as fh:
    for it in IT:
        fh.write(json.dumps(dict(zip(("family", "wording", "context", "prefix", "correct", "wrong", "pair", "query", "names"), it))) + "\n")
print(f"{len(IT)} items", flush=True)
res = {"note": __doc__.split("\n")[0], "names": gender, "arms": {}}
rows = []
for arm in ARMS:
    for it in IT:
        lp = logp_at(it[2], it[3], arm)
        rows.append((arm, it[0], it[1], it[6], it[7], it[8], float(lp[IX[it[4]]] - lp[IX[it[5]]])))
    print(f"scored {arm}", flush=True)


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    b = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def summarise(sel):
    """sel: rows of one arm. Pair each item with its twin (same family, wording, pair id; query A vs B)."""
    by = {}
    for arm, fam, wd, pair, q, nm, m in sel:
        by.setdefault((fam, wd, pair), {})[q] = (m, nm)
    acc, sens, both = [], [], []
    for d in by.values():
        if "A" in d and "B" in d:
            mA, mB = d["A"][0], d["B"][0]
            acc += [mA > 0, mB > 0]
            sens.append((mA + mB) / 2)  # both margins are correct-minus-wrong; the answers swap with the query
            both.append(mA > 0 and mB > 0)
    if not sens:
        return None
    return {"pairs": len(sens), "accuracy": float(np.mean(acc)), "both_correct": float(np.mean(both)), "query_sensitivity": boot(sens)}


for arm in ARMS:
    R = [r for r in rows if r[0] == arm]
    out = {}
    for fam in dict.fromkeys(r[1] for r in R):
        F = [r for r in R if r[1] == fam]
        out[fam] = {"all": summarise(F)}
        for wd in dict.fromkeys(r[2] for r in F):
            out[fam][wd] = summarise([r for r in F if r[2] == wd])
        for nm in ("familiar", "unfamiliar"):
            s_ = summarise([r for r in F if r[5] == nm])
            if s_:
                out[fam][f"names: {nm}"] = s_
    res["arms"][arm] = out
    print(arm + ": " + "; ".join(f"{f} acc {v['all']['accuracy']:.2f} both {v['all']['both_correct']:.2f} sens {v['all']['query_sensitivity'][0]:+.3f}" for f, v in out.items()), flush=True)
# paired arm differences in query sensitivity, per family
base = {(r[1], r[2], r[3], r[4]): r[6] for r in rows if r[0] == "cache"}
res["sensitivity vs cache"] = {}
for arm in ARMS:
    if arm == "cache":
        continue
    cur = {(r[1], r[2], r[3], r[4]): r[6] for r in rows if r[0] == arm}
    for fam in dict.fromkeys(r[1] for r in rows):
        ks = [k for k in cur if k[0] == fam and k in base]
        res["sensitivity vs cache"].setdefault(arm, {})[fam] = boot([cur[k] - base[k] for k in ks]) if ks else None
json.dump(res, open("docs/tables/explore/bind-suite.json", "w"), indent=1)
print("done", flush=True)
