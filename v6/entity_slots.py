"""EXPLORATORY (overnight 2026-12-03, ENTITY-SLOT-001 screening): the smallest persistent entity state. Can explicit
entity slots with slot-local evidence bind attributes and pronouns to the right character, where the order-free word
memories (cache, trigger, signed trigger) cannot (docs/tables/explore/bind-suite.json: accuracy 0.50, sensitivity 0)?
Mechanism (all statistics learned from the 100k training sentences or the frozen block; no lexicon, no gender list):
  slot creation   a context token opens (or re-uses) a slot when its learned story re-mention propensity (P(it recurs
                  in a later sentence of the same training story | it appears), >= 20 stories) is at least TAU = 0.8
                  and it occurs in at most 25% of training stories (entity-like: persistent within a story, specific
                  across stories). No lexicon: the lexicon's stopword list contains the commonest names. Routing
                  evidence words = the 300 most frequent non-slot words; attached words = all but the 50 most frequent. (A first run used the pointer's within-sentence copy rate, near 0 for
                  names, so almost no slots formed; that run is void.)
  attachment      every other content word u of a context sentence attaches to one slot of that sentence: the slot
                  token that the frozen attention reads most from position u + 1 (the block's read when u is the
                  current word); words before any slot attach to the sentence's first slot. Slot-local evidence =
                  counts of attached words.
  routing         at the query, the active-slot distribution a(slot): the most recent slot token routes to it
                  (identity) unless the evidence words after it route confidently (posterior > 0.9); otherwise, for each pronoun-like stopword x in the prefix, a(slot) ~
                  exp(PMI(slot word, x)), PMI from same-sentence co-occurrence in the training sentences (learned
                  'gender'); with neither, uniform over slots. Variant: only the 10 stopwords whose PMI varies most
                  across slot-capable words (learned discriminativeness; fixed before scoring).
  read            z_w += BETA * sum_slot a(slot) * (1[w in slot's evidence] - 1[w in another slot's evidence only]):
                  signed: the active slot's words up, the other slots' words down. BETA = 2 (no fit; a screening).
  ORACLE routing  a = 1 on the queried entity's slot (diagnostic: is the slot content right?).
Base distribution: v6/gen_bind.py's cache arm (the saturating cache + trigger, dev-fitted). Items: the BIND-002 suite
(docs/stories/bind-suite/items.jsonl). Families where the answer is a stored attribute (attr-name, attr-pron) test
slot content and routing; obj-pron and wave-back need relational reasoning a slot memory does not provide and are
reported as such.
Usage: python3 v6/entity_slots.py. Output: docs/tables/explore/entity-slots.json.
Prototype status: mechanism prototype; entity slots with attention-attached evidence and PMI pronoun routing -> not
ported; parity: none."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.join(HERE, "bind_suite.py")
G4 = {"__file__": BS, "__name__": "bind_suite_defs"}
src = open(BS).read()
cut = "\nIT = items()"
assert cut in src
exec(compile(src.split(cut)[0], BS, "exec"), G4)
logp_at, IX, vocab, e, END, is_stop, G3 = (G4[k] for k in ("logp_at", "IX", "vocab", "e", "END", "is_stop", "G3"))
G2 = G3["G2"]
rk, np_attend, np_split, np_pairs = G3["rk"], G2["np_attend"], G2["np_split"], G2["np_pairs"]
P_ATT = G2["MODELS"]["H1@10"]["p"]
V1 = G3["V1"]

content = ~is_stop[:V1]
# story re-mention propensity: P(a word recurs in a later sentence of the same training story | it appears in the story)
# (the first run used the pointer's within-sentence copy rate r(w), which is near 0 for names: 2 of 18 suite names
# could open a slot; recorded in runs/entity-slots-v1.log)
ch = [tuple(map(int, l.split("\t")[:3])) for l in open("data/ts/story001/train-100000-chunks.tsv").read().splitlines() if not l.startswith("#")]
app, rec = np.zeros(V1), np.zeros(V1)
for story, first, n in ch:
    if first + n > len(e.train):
        continue
    ks = {}
    for k in range(n):
        for w in set(e.train[first + k]):
            ks.setdefault(w, set()).add(k)
    for w, kk in ks.items():
        app[w] += 1
        rec[w] += len(kk) > 1
RM = (rec + 1) / (app + 2)
TAU = 0.8  # fixed before scoring: the most persistent words (95th percentile of content words is ~0.66)
NST = sum(1 for c in ch if c[1] + c[2] <= len(e.train))
SF = app / NST  # share of stories containing the word
# v3 (no lexicon): slot words persist within a story (re-mention >= TAU) but occur in few stories (<= 25%): entity-like;
# routing evidence = the 300 most frequent words that are not slot words
cand = np.flatnonzero((RM >= TAU) & (app >= 20) & (SF <= 0.25) & (np.arange(V1) != END))
sent_freq = np.zeros(V1)
for s_ in e.train:
    sent_freq[list(set(s_))] += 1
stopw = np.array([w for w in np.argsort(-sent_freq) if w not in set(cand.tolist()) and w != END][:300])
FUNC = set(stopw[:50].tolist())  # the 50 most frequent words are never attached as slot evidence
ci = {w: i for i, w in enumerate(cand)}
si = {w: i for i, w in enumerate(stopw)}
co = np.zeros((len(cand), len(stopw)))
nc, ns, N = np.zeros(len(cand)), np.zeros(len(stopw)), 0
for s in e.train:
    ws = set(s)
    a = [ci[w] for w in ws if w in ci]
    b = [si[w] for w in ws if w in si]
    N += 1
    nc[a] += 1
    ns[b] += 1
    if a and b:
        co[np.ix_(a, b)] += 1
PMI_R = np.log((co + 0.5) * N / np.maximum(np.outer(nc, ns) + 0.5, 1e-9))
print(f"TAU {TAU:.3f}; {len(cand)} slot-capable words, e.g. {[vocab[w] for w in cand[np.argsort(-RM[cand])][:40]]}", flush=True)
names_in_suite = {w for it in (json.loads(l) for l in open("docs/stories/bind-suite/items.jsonl")) for s in it["context"] for w in s if w in G4["gender"]}
print(f"suite names that can open a slot: {sum(IX[w] in ci for w in names_in_suite)} of {len(names_in_suite)}", flush=True)


def slots_of(ctx):
    """slot word -> evidence counts (word -> count), from the context sentences."""
    slots = {}
    for s in ctx:
        ids = [IX[w] for w in s]
        sl_pos = [t for t, w in enumerate(ids) if w in ci]
        for t in sl_pos:
            slots.setdefault(ids[t], {})
        if not sl_pos:
            continue
        seq = ids + [END]
        d_ = np_pairs([seq, [END, END, END]])
        al, _ = np_attend(d_, *np_split(P_ATT))
        for u, w in enumerate(ids):
            if u in sl_pos or w in FUNC:  # attach every word except slot tokens and the 50 most frequent words
                continue
            q = u + 1
            m = d_["pos"] == q
            reads = d_["k"][m]
            # reads are positions j < q - 1 = u: the pairs list keys in order j = 0..u-1
            cands = [j for j in range(u) if j in sl_pos]
            if cands:
                wts = al[m]
                j = max(cands, key=lambda j_: wts[j_])
                tgt = ids[j]
            else:
                tgt = ids[sl_pos[0]]
            ev = slots[tgt]
            ev[w] = ev.get(w, 0) + 1
    return slots


_w = nc / nc.sum()  # slot words weighted by their sentence frequency (an unweighted variance is dominated by rare slot words)
VARW = (_w[:, None] * (PMI_R - (_w[:, None] * PMI_R).sum(0)) ** 2).sum(0)  # learned discriminativeness of each evidence word
TOPX = set(stopw[np.argsort(-VARW)[:20]].tolist())  # the 20 most discriminative evidence words (fixed before scoring)
print("routing evidence words (top 20 by PMI variance):", [vocab[w] for w in stopw[np.argsort(-VARW)[:20]]], flush=True)


def route(slots, prefix_ids, only_disc=False):
    ks = list(slots)
    if not ks:
        return {}
    last = max([i for i, w in enumerate(prefix_ids) if w in slots], default=-1)
    after = prefix_ids[last + 1:]  # evidence after the most recent slot mention (a later pronoun overrides a name)
    pr = [w for w in after if w in si and (not only_disc or w in TOPX)]
    if last >= 0:  # override the most recent mention only when the later evidence is confident (posterior > 0.9)
        if not pr:
            return {prefix_ids[last]: 1.0}
        sc = np.array([sum(PMI_R[ci[k], si[x]] for x in pr) for k in ks])
        a = np.exp(sc - sc.max())
        a /= a.sum()
        return dict(zip(ks, a)) if a.max() > 0.9 else {prefix_ids[last]: 1.0}
    if pr:
        sc = np.array([sum(PMI_R[ci[k], si[x]] for x in pr) for k in ks])
        a = np.exp(sc - sc.max())
        a /= a.sum()
        return dict(zip(ks, a))
    return {k: 1.0 / len(ks) for k in ks}


def slot_bump(slots, a, beta=2.0):
    b = np.zeros(V1)
    for k, ak in a.items():
        mine = set(slots[k])
        others = set().union(*[set(v) for kk, v in slots.items() if kk != k]) - mine if len(slots) > 1 else set()
        for w in mine:
            b[w] += beta * ak
        for w in others:
            b[w] -= beta * ak
    return b


# diagnostic: learned name-pronoun association (PMI) for the suite's names (genders from bind_suite's measurement)
diag = {}
for w, (gq, fam_) in G4["gender"].items():
    if IX[w] in ci:
        diag[w] = {x: round(float(PMI_R[ci[IX[w]], si[IX[x]]]), 2) for x in ("she", "he", "her", "his") if IX.get(x) in si}
        diag[w]["gender"] = gq
print("name-pronoun PMI:", json.dumps(diag), flush=True)
items = [json.loads(l) for l in open("docs/stories/bind-suite/items.jsonl")]
rows = []
for it in items:
    lp = logp_at(it["context"], it["prefix"], "cache")
    ctx = it["context"] if it["context"] else [it["prefix"]]  # within-sentence items: the prefix is the context
    slots = slots_of(ctx)
    pre = [IX[w] for w in it["prefix"]] + [IX[w] for w in (it["context"][-1] if it["context"] else [])]
    cy, cw = IX[it["correct"]], IX[it["wrong"]]
    out = {"cache": lp[cy] - lp[cw]}
    ROUTES = (("slots, learned routing", route(slots, [IX[w] for w in it["prefix"]] or pre)), ("slots, learned routing (incl. last context sentence)", route(slots, pre)),
              ("slots, discriminative-stopword routing (incl. last context sentence)", route(slots, pre, True)))
    for nm, a in ROUTES:
        z = lp + slot_bump(slots, a)
        z -= np.logaddexp.reduce(z)
        out[nm] = z[cy] - z[cw]
    # oracle: the queried entity's slot (query A = the first-named entity of the pair's template, B = the other)
    named = [IX[w] for s in ctx for w in s if IX[w] in slots]
    ents = list(dict.fromkeys(named))
    qent = None
    if len(ents) >= 2 and it["family"].startswith("attr"):  # attr templates name A first in both twins
        # the entity the template asks about: query "A" -> the template's first entity in the A twin's own ordering
        qent = ents[0] if it["query"] == "A" else ents[1]
    if qent is not None:
        z = lp + slot_bump(slots, {qent: 1.0})
        z -= np.logaddexp.reduce(z)
        out["slots, ORACLE routing"] = z[cy] - z[cw]
    out["n_slots"] = len(slots)
    out["correct_in_query_slot"] = bool(qent is not None and cy in slots.get(qent, {}))
    rows.append((it["family"], it["wording"], it["pair"], it["query"], it["names"], out))


def summ(sel, key):
    by = {}
    for fam, wd, pair, q, nm, o in sel:
        if key in o:
            by.setdefault((fam, wd, pair), {})[q] = o[key]
    m = [(d["A"], d["B"]) for d in by.values() if "A" in d and "B" in d]
    if not m:
        return None
    a = np.array(m)
    sens = a.mean(1)
    bs = [sens[np.random.default_rng(k).integers(0, len(sens), len(sens))].mean() for k in range(2000)]
    return {"pairs": len(m), "accuracy": float((a > 0).mean()), "both_correct": float((a > 0).all(1).mean()),
            "query_sensitivity": [float(sens.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}


res = {"note": __doc__.split("\n")[0], "tau": TAU, "slot_capable_words": len(cand), "families": {}}
KEYS = ["cache", "slots, learned routing", "slots, learned routing (incl. last context sentence)",
        "slots, discriminative-stopword routing (incl. last context sentence)", "slots, ORACLE routing"]
for fam in dict.fromkeys(r[0] for r in rows):
    F = [r for r in rows if r[0] == fam]
    res["families"][fam] = {"all": {k: summ(F, k) for k in KEYS}, "slot content correct (oracle slot holds the answer)": float(np.mean([r[5]["correct_in_query_slot"] for r in F]))}
    for wd in dict.fromkeys(r[1] for r in F):
        res["families"][fam][wd] = {k: summ([r for r in F if r[1] == wd], k) for k in KEYS}
    for nm in ("familiar", "unfamiliar"):
        res["families"][fam][f"names: {nm}"] = {k: summ([r for r in F if r[4] == nm], k) for k in KEYS}
    print(fam + ": " + "; ".join(f"{k}: acc {v['accuracy']:.2f} both {v['both_correct']:.2f} sens {v['query_sensitivity'][0]:+.3f}"
                                 for k, v in res["families"][fam]["all"].items() if v) + f"; content ok {res['families'][fam]['slot content correct (oracle slot holds the answer)']:.2f}", flush=True)
json.dump(res, open("docs/tables/explore/entity-slots.json", "w"), indent=1)
print("done", flush=True)
