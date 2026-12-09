"""DRIFT-LOCALISE (2026-12-08 night): which part of QLM's state carries the drift seen when it reads its own generated
sentences? A bounded diagnostic on existing representations and engine APIs: no fitting, no new mechanism.

Data: fresh dev stories (dev 13000-13958), >= 7 sentences; prompt = true sentences 1-2. Per story, S free continuations
g3..g6 (dv3c, T 0.7, top-k 20, the ORACLE-GEN rule) and S with a repetition guard (decoding control: a token that would
repeat a trigram already in the prompt or the continuation is masked). No model change.

Measure A, reference loss: bits/token (END included) of the TRUE sentence k (k = 3..7) under these contexts:
  TRUE           s1..s(k-1)
  FREE           s1, s2, g3..g(k-1)                    (the drift: FREE - TRUE)
  PROMPT         s1, s2                                (generated sentences dropped: frozen original document)
  FROZEN+GENLOC  s1, s2, g(k-1)                        (original document + the generated local sentence)
  TRUEDOC+GENLOC s1..s(k-2), g(k-1)                    (oracle control: true document, generated local sentence)
  GENDOC+TRUELOC s1, s2, g3..g(k-2), s(k-1)            (oracle control: generated document, true local sentence)
"Local" is the sentence just before the target; "document" is everything before it. QLM's block reads within a
sentence, so both reach sentence k only through the story-level state.

Measure B, components: TRUE and FREE under the model with one story component switched off (engine APIs only):
  no_read     the story read removed (readout and interaction block unchanged)
  no_cache    story memory cache_content = cache_stop = 0
  no_trigger  story memory trigger = signed = 0
  no_opening  the sentence-opening operator removed (opening = 0)
A component carries the drift if switching it off shrinks FREE - TRUE (each variant against its own TRUE).

Measure C, the generated sentences: per sentence k, repeated trigrams (within the sentence and against everything
before it), entity consistency (names reused from the prompt, names invented), content specificity (mean unigram
surprisal of content words, bits, from dev counts) and topicality (share of content words found in the true story).
    python3 drift.py OUT.jsonl N_STORIES S"""
import json, math, os, re, sys
from collections import Counter

import numpy as np

ARCH = os.path.expanduser("~/chris-source/esoteric/q-lm-arch")
OUT, N, S = os.path.abspath(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
LO, HI, CAP, NGEN = 13000, 13958, 40, 4
RULE = {"T": 0.7, "k": 20}
sys.path.insert(0, f"{ARCH}/v6")
os.chdir(ARCH)  # read only
import engine_candidate as EC  # noqa: E402

SPEC = "docs/tables/explore/candidates/dv3c-ro100k-engine.json"
B = EC.CandidateBackend(SPEC)
END, IX, WORD = B.END, B.model.index, B.model.word
NAMES = set(json.load(open("data/ts/story001/lexicons.json"))["names"])
STOP = set("""a an the and or but so to of in on at for with from by as is was were be been are am it its this that
these those he she they him her them his their i you we me my your our us . , ! ? " ' then there here very too not no
did do does had has have went said up down out over into""".split())
_dev = open("data/ts/dev.txt").read().split()
UNI = Counter(_dev); TOT = sum(UNI.values())


def variants():
    """Engine models with one story component off (existing APIs only)."""
    import qlm

    eng = B.engine
    out = {"full": eng,
           "no_cache": eng.with_story_params(cache_content=0.0, cache_stop=0.0),
           "no_trigger": eng.with_story_params(trigger=0.0, signed=0.0),
           "no_opening": eng.with_story_params(opening=0.0)}
    # the same composition as engine_candidate.build, without the story read
    spec = B.spec; p = lambda k: os.path.join(ARCH, spec[k])  # noqa: E731
    z = np.load(p("state")); st = {k: z[k] for k in z.files}; nrm = np.load(p("norm")); c = np.ascontiguousarray
    x = st["INT"]; DS, DO = EC.DS, EC.DO; m = len(x) // (2 * DS + DO)
    P, R, O = x[:DS * m].reshape(DS, m), x[DS * m:2 * DS * m].reshape(DS, m), x[2 * DS * m:].reshape(m, DO)
    blk = qlm.Interaction(c(P), c(R), c(O), c(nrm["mu"]), c(nrm["sd"]))
    try:
        out["no_read"] = B.model.engine.with_readout(c(st["W"])).with_interaction(blk)
    except Exception as e:  # noqa: BLE001
        print(f"no_read variant unavailable: {e}", flush=True)
    return out


def stories():
    lines = open("data/ts/dev.txt").read().split("\n")[LO:HI]
    sid = [int(x) for x in open("data/ts/dev.txt.story")][LO:HI]
    st, order = {}, []
    for l, s in zip(lines, sid):
        if s not in st:
            st[s] = []; order.append(s)
        st[s].append(l)
    ok = [st[s] for s in order if all(w in IX for l in st[s] for w in l.split())]
    return [s for s in ok if len(s) >= 7]


def ids(sent):
    return [IX[w] for w in sent.split()]


def bits(eng, ctx, sent):
    s = eng.story_session(4000, None)
    for c in ctx:
        for t in ids(c):
            s.push(t)
        s.push(END)
    lp = [s.push(t) for t in ids(sent) + [END]]
    return -float(np.sum(lp)) / math.log(2) / len(lp)


def pick(lp, u):
    z = lp / RULE["T"]
    kth = np.partition(z, -RULE["k"])[-RULE["k"]]
    z = np.where(z >= kth, z, -np.inf)
    p = np.exp(z - z.max()); p /= p.sum()
    return int(min(np.searchsorted(np.cumsum(p), u), len(p) - 1))


def generate(prompt, rng, guard):
    s = B.engine.story_session(4000, None)
    hist = []
    for c in prompt:
        for t in ids(c):
            s.push(t); hist.append(t)
        s.push(END); hist.append(END)
    tri = {tuple(hist[i:i + 3]) for i in range(len(hist) - 2)}
    out = []
    for _ in range(NGEN):
        words = []
        for i in range(CAP + 1):
            lp = np.asarray(s.next_log_probs(), dtype=float)
            if guard and len(hist) >= 2:
                for t in {b for (a, b2, b) in tri if (a, b2) == (hist[-2], hist[-1])}:
                    if t != END:
                        lp[t] = -np.inf
            t = END if i == CAP else pick(lp, rng.random())
            s.push(t); hist.append(t)
            if len(hist) >= 3:
                tri.add(tuple(hist[-3:]))
            if t == END:
                break
            words.append(WORD(t))
        out.append(" ".join(words))
    return out


def content(sent):
    return [w for w in sent.split() if w not in STOP and re.match(r"^[a-z]+$", w)]


def sent_stats(prompt, before, g, story):
    ws = g.split(); tri = [tuple(ws[i:i + 3]) for i in range(len(ws) - 2)]
    prev = " ".join(prompt + before).split(); ptri = {tuple(prev[i:i + 3]) for i in range(len(prev) - 2)}
    pn = {w for c in prompt for w in c.split() if w in NAMES}; gn = {w for w in ws if w in NAMES}
    cw = content(g); tc = {w for c in story[2:] for w in content(c)}
    return {"len": len(ws), "rep_within": (1 - len(set(tri)) / len(tri)) if tri else 0.0,
            "rep_prev": (sum(t in ptri for t in tri) / len(tri)) if tri else 0.0,
            "names_reused": len(gn & pn), "names_new": len(gn - pn), "has_prompt_name": bool(pn) and bool(gn & pn),
            "specificity": float(np.mean([-math.log2(UNI.get(w, 1) / TOT) for w in cw])) if cw else None,
            "topical": (sum(w in tc for w in cw) / len(cw)) if cw else None, "empty": not ws}


def main():
    V = variants(); full = V["full"]
    St = stories()[:N]
    print(f"{len(St)} stories; S={S}; variants {list(V)}", flush=True)
    with open(OUT, "w") as f:
        for si, st in enumerate(St):
            prompt = st[:2]
            rec = {"story": si, "true": st[:7], "TRUE": {}, "comp_TRUE": {}}
            for k in range(3, 8):
                rec["TRUE"][k] = bits(full, st[:k - 1], st[k - 1])
                for vn, ve in V.items():
                    if vn != "full":
                        rec["comp_TRUE"].setdefault(vn, {})[k] = bits(ve, st[:k - 1], st[k - 1])
            rec["PROMPT"] = {k: bits(full, prompt, st[k - 1]) for k in range(3, 8)}
            rec["samples"] = []
            for guard in (False, True):
                for j in range(S):
                    g = generate(prompt, np.random.default_rng([si, j, 11]), guard)
                    smp = {"guard": guard, "j": j, "gen": g, "FREE": {}, "FROZEN+GENLOC": {}, "TRUEDOC+GENLOC": {},
                           "GENDOC+TRUELOC": {}, "comp_FREE": {},
                           "stats": [sent_stats(prompt, g[:i], g[i], st) for i in range(NGEN)]}
                    for k in range(3, 8):
                        gen_ctx = prompt + g[:k - 3]
                        smp["FREE"][k] = bits(full, gen_ctx, st[k - 1])
                        if k >= 4:
                            smp["FROZEN+GENLOC"][k] = bits(full, prompt + [g[k - 4]], st[k - 1])
                            smp["TRUEDOC+GENLOC"][k] = bits(full, st[:k - 2] + [g[k - 4]], st[k - 1])
                            smp["GENDOC+TRUELOC"][k] = bits(full, prompt + g[:k - 4] + [st[k - 2]], st[k - 1])
                        if not guard:
                            for vn, ve in V.items():
                                if vn != "full":
                                    smp["comp_FREE"].setdefault(vn, {})[k] = bits(ve, gen_ctx, st[k - 1])
                    rec["samples"].append(smp)
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(f"story {si + 1}/{len(St)}", flush=True)


main()
