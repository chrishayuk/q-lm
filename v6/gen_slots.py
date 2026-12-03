"""EXPLORATORY (overnight 2026-12-03): entity slots in free generation, matched to v6/gen_bind.py (same model 100k H1@10,
prompts, 3 sentences, 8 samples, T = 1, common-random-number seeds).
Arm signed-slots: v6/gen_bind.py's signed arm (cache + trigger + signed previous-sentence reallocation), then the
entity-slot read of v6/slot_lm.py applied to that distribution: p ~ p_signed * exp(beta * slot_bump), beta = the dev fit
in docs/tables/explore/slot-lm.json (fitted on top of the cache WITHOUT the signed term: not refitted). Slots are rebuilt
from the story's earlier sentences (prompt and generated) at each new sentence; routing from the current prefix.
Output: docs/stories/gen-bind/signed-slots.jsonl.
Usage: python3 v6/gen_slots.py
Prototype status: experiment harness; generation with entity slots (prototype in v6/entity_slots.py, not ported)."""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ES = os.path.join(HERE, "entity_slots.py")
G5 = {"__file__": ES, "__name__": "entity_slot_defs"}
exec(compile(open(ES).read().split("\nitems = [json.loads(l)")[0], ES, "exec"), G5)
slots_of, route, vocab, G3 = G5["slots_of"], G5["route"], G5["vocab"], G5["G3"]
e, END, V1, is_stop, PMI, PMI2, next_dist = (G3[k] for k in ("e", "END", "V1", "is_stop", "PMI", "PMI2", "next_dist"))
NS, CAP, NSAMP = G3["NS"], G3["CAP"], G3["NSAMP"]
BETA = json.load(open("docs/tables/explore/slot-lm.json"))["beta_dev"]


def story(prompt, seeds):
    sents = [list(s) for s in prompt]
    hist, hsent = {}, {}
    for k, s in enumerate(sents):
        for w in s:
            hist[w] = hist.get(w, 0) + 1
            hsent[w] = k
    for j in range(NS):
        k = len(sents)
        trig = [w for w in hist if not is_stop[w]]
        gtrig = np.asarray(PMI[trig].mean(0)).ravel() if trig else None
        sl = [w for w in hist if is_stop[w] and w != END and hsent.get(w) == k - 1]
        gstop = np.asarray(PMI2[sl].mean(0)).ravel() if sl else None
        slots = slots_of([[vocab[w] for w in s] for s in sents])
        u = np.random.default_rng(seeds[j]).random(CAP + 1)
        ids = []
        while len(ids) < CAP:
            p, _ = next_dist(ids, 1, 1, 0, hist, gtrig, gstop)
            if slots:
                sb = np.zeros(V1)
                for kk, ak in route(slots, ids).items():
                    mine = set(slots[kk]) | {kk}
                    others = set().union(*[set(v) | {k2} for k2, v in slots.items() if k2 != kk]) - mine if len(slots) > 1 else set()
                    sb[list(mine)] += ak
                    if others:
                        sb[list(others)] -= ak
                p = p * np.exp(BETA * sb)
                p /= p.sum()
            nxt = int(min(np.searchsorted(np.cumsum(p), u[len(ids)] * p.sum()), len(p) - 1))
            if nxt == END:
                break
            ids.append(nxt)
        sents.append(ids)
        for w in ids:
            hist[w] = hist.get(w, 0) + 1
            hsent[w] = k
    return sents


chunks = [tuple(map(int, l.split("\t")[:4])) for l in open("data/ts/story001/select-chunks.tsv").read().splitlines()[1:]]
chunks = [c[:3] for c in chunks if c[3] == 0]
W_ = lambda s: [w for w in s if w != END]  # noqa: E731
items = [(sid, [W_(e.sel[first - 1000]), W_(e.sel[first - 999])]) for sid, first, n in chunks if n >= 2 and first - 999 < len(e.sel)]
T0 = time.time()
path = "docs/stories/gen-bind/signed-slots.jsonl"
with open(path + ".tmp", "w") as fh:
    for i, (sid, prompt) in enumerate(items):
        for smp in range(NSAMP):
            seeds = [700000 + sid * 100 + smp * 10 + j for j in range(NS)]
            sents = story(prompt, seeds)
            fh.write(json.dumps({"story": sid, "sample": smp, "seeds": seeds, "prompt": [[vocab[w] for w in s] for s in prompt],
                                 "gen": [[vocab[w] for w in s] for s in sents[2:]], "mean_gate": None}) + "\n")
        if i % 30 == 0:
            print(f"signed-slots {i}/{len(items)} {time.time() - T0:.0f}s", flush=True)
os.replace(path + ".tmp", path)
print("done", flush=True)
