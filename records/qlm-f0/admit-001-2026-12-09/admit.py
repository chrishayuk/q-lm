"""ADMIT-001 (2026-12-09): memory-admission controls for generation drift. Which generated context should reach QLM's
story-level state? Existing engine APIs only: admission is done by building the story session from the admitted
sentences at each sentence boundary; components are switched off through with_story_params / the composition without
the story read. No fitting, no new mechanism. (The discounted-admission arm needs an engine admission weight: engine
requirement, not run.)

Data: fresh dev stories, dev lines 5000-6999 (agreed with the benchmark agent), >= 7 sentences; prompt = true
sentences 1-2; 4 sentences generated per (story, sample), dv3c, T 0.7 top-k 20, common seeds across arms.

Arms (policy = which earlier sentences the session holds when sentence j starts):
  full         prompt + every generated sentence (the current behaviour)
  prompt       prompt only (each sentence continues the prompt directly)
  recent1      prompt + the last generated sentence
  recent2      prompt + the last two generated sentences
  no_read      full history, story read removed
  no_cache     full history, content cache off (cache_content = cache_stop = 0)
  no_read_cache  full history, both off
Per arm:
  genuine  bits/token of true sentence k (k = 3..7) when the policy is applied to TRUE context (its price on real text)
  drift    bits/token of true sentence k given the policy applied to the arm's own generated context, minus the full
           model's genuine loss (k = 4..7)
  text     the generated sentences (judged by judge.py and q-lm's tools/gram_proxy.py), repetition, names, topicality
    python3 admit.py OUT.jsonl N S"""
import json, math, os, re, sys
from collections import Counter

import numpy as np

ARCH = os.path.expanduser("~/chris-source/esoteric/q-lm-arch")
OUT, N, S = os.path.abspath(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
LO, HI, CAP, NGEN = 5000, 7000, 40, 4
RULE = {"T": 0.7, "k": 20}
sys.path.insert(0, f"{ARCH}/v6")
os.chdir(ARCH)  # read only
import engine_candidate as EC  # noqa: E402
import qlm  # noqa: E402

B = EC.CandidateBackend("docs/tables/explore/candidates/dv3c-ro100k-engine.json")
END, IX, WORD = B.END, B.model.index, B.model.word
NAMES = set(json.load(open("data/ts/story001/lexicons.json"))["names"])
STOP = set("""a an the and or but so to of in on at for with from by as is was were be been are am it its this that
these those he she they him her them his their i you we me my your our us . , ! ? " ' then there here very too not no
did do does had has have went said up down out over into""".split())


def engines():
    eng = B.engine
    spec = B.spec; p = lambda k: os.path.join(ARCH, spec[k])  # noqa: E731
    z = np.load(p("state")); st = {k: z[k] for k in z.files}; nrm = np.load(p("norm")); c = np.ascontiguousarray
    x = st["INT"]; DS, DO = EC.DS, EC.DO; m = len(x) // (2 * DS + DO)
    P, R, O = x[:DS * m].reshape(DS, m), x[DS * m:2 * DS * m].reshape(DS, m), x[2 * DS * m:].reshape(m, DO)
    blk = qlm.Interaction(c(P), c(R), c(O), c(nrm["mu"]), c(nrm["sd"]))
    no_read = B.model.engine.with_readout(c(st["W"])).with_interaction(blk)
    off = dict(cache_content=0.0, cache_stop=0.0)
    return {"full": eng, "no_read": no_read, "no_cache": eng.with_story_params(**off),
            "no_read_cache": no_read.with_story_params(**off)}


ENG = engines()
ARMS = {"full": ("full", None), "prompt": ("full", 0), "recent1": ("full", 1), "recent2": ("full", 2),
        "no_read": ("no_read", None), "no_cache": ("no_cache", None), "no_read_cache": ("no_read_cache", None)}


def admitted(prompt, before, keep):
    return prompt + (before if keep is None else (before[-keep:] if keep else []))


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


def session(eng, ctx):
    s = eng.story_session(4000, None)
    for c in ctx:
        for t in ids(c):
            s.push(t)
        s.push(END)
    return s


def bits(eng, ctx, sent):
    s = session(eng, ctx)
    lp = [s.push(t) for t in ids(sent) + [END]]
    return -float(np.sum(lp)) / math.log(2) / len(lp)


def pick(lp, u):
    z = lp / RULE["T"]
    kth = np.partition(z, -RULE["k"])[-RULE["k"]]
    z = np.where(z >= kth, z, -np.inf)
    p = np.exp(z - z.max()); p /= p.sum()
    return int(min(np.searchsorted(np.cumsum(p), u), len(p) - 1))


def generate(arm, prompt, rng):
    eng, keep = ENG[ARMS[arm][0]], ARMS[arm][1]
    out = []
    for _ in range(NGEN):
        s = session(eng, admitted(prompt, out, keep))
        words = []
        for i in range(CAP + 1):
            lp = np.asarray(s.next_log_probs(), dtype=float)
            t = END if i == CAP else pick(lp, rng.random())
            s.push(t)
            if t == END:
                break
            words.append(WORD(t))
        out.append(" ".join(words))
    return out


def content(sent):
    return [w for w in sent.split() if w not in STOP and re.match(r"^[a-z]+$", w)]


def text_stats(prompt, gen, story):
    ws = " ".join(gen).split(); tri = [tuple(ws[i:i + 3]) for i in range(len(ws) - 2)]
    pn = {w for c in prompt for w in c.split() if w in NAMES}; gn = [w for w in ws if w in NAMES]
    cw = content(" ".join(gen)); tc = {w for c in story[2:] for w in content(c)}
    sents = [g for g in gen if g]
    return {"rep3": (1 - len(set(tri)) / len(tri)) if tri else 0.0,
            "repeated_sentence": len(sents) - len(set(sents)),
            "names_kept": (len(pn & set(gn)) / len(pn)) if pn else None, "names_new": len(set(gn) - pn),
            "topical": (sum(w in tc for w in cw) / len(cw)) if cw else None, "len": len(ws)}


def main():
    St = stories()[:N]
    print(f"{len(St)} stories (dev {LO}-{HI}); S={S}; arms {list(ARMS)}", flush=True)
    with open(OUT, "w") as f:
        for si, st in enumerate(St):
            if si % int(os.environ.get("SHARDS", "1")) != int(os.environ.get("SHARD", "0")):
                continue
            prompt = st[:2]
            rec = {"story": si, "true": st[:7], "genuine": {}, "arms": {}}
            for arm, (en, keep) in ARMS.items():
                rec["genuine"][arm] = {k: bits(ENG[en], admitted(prompt, st[2:k - 1], keep), st[k - 1]) for k in range(3, 8)}
                rec["arms"][arm] = []
                for j in range(S):
                    g = generate(arm, prompt, np.random.default_rng([si, j, 13]))
                    drift = {k: bits(ENG[en], admitted(prompt, g[:k - 3], keep), st[k - 1]) for k in range(4, 8)}
                    rec["arms"][arm].append({"gen": g, "loss": drift, **text_stats(prompt, g, st)})
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(f"story {si + 1}/{len(St)}", flush=True)


main()
