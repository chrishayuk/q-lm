"""ADMIT-002 (2026-12-09): per-component memory admission. The content memory (the story-memory corrections: content
cache, trigger, signed and in-sentence terms) and the story read admit DIFFERENT earlier sentences. Existing engine APIs
only: two story sessions of the same dv3c engine run side by side, R holding the sentences the story read admits and M
those the content memory admits; at every position the block's logits (which carry the story read) come from R, and M's
corrections are applied to them by StorySession.log_probs_from (the engine's own hook: next_log_probs() ==
log_probs_from(base_logits())). Both sessions receive the current sentence's tokens, so the in-sentence repetition term and
the sentence-start opening prior are unchanged. No fitting, no new mechanism.

Arms (cache policy, read policy); None = every earlier sentence, n = prompt + the last n generated sentences:
  base      (full,   full)      the current behaviour (checked bit-identical to one session)
  A         (prompt, full)
  B         (recent1, full)
  C         (full,   prompt)
  D         (prompt, recent1)
  cache_off (cache off, full)   ADMIT-001's no_cache, the repetition reference
Stories: dev lines 5000-6999, usable stories [LO_S, HI_S) (ADMIT-001 used 0-59; dev 60-119; confirmation 120+).
    python3 admit2.py OUT.jsonl LO_S HI_S S [arm,arm,...]"""
import json, math, os, re, sys
from collections import Counter

import numpy as np

ARCH = os.path.expanduser("~/chris-source/esoteric/q-lm-arch")
OUT, LO_S, HI_S, S = os.path.abspath(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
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
FULL, OFF = ENG["full"], ENG["no_cache"]
ARMS = {"base": (None, None), "A": (0, None), "B": (1, None), "C": (None, 0), "D": (0, 1), "cache_off": ("off", None)}


def admitted(prompt, before, keep):
    return prompt + (before if keep is None else (before[-keep:] if keep else []))


class Pair:
    """The read session R and the content-memory session M of one arm, run side by side."""

    def __init__(self, arm, prompt, before):
        ck, rk = ARMS[arm]
        self.R = session(FULL, admitted(prompt, before, rk))
        self.M = None if ck is None and rk is None else (
            session(OFF, admitted(prompt, before, None)) if ck == "off" else session(FULL, admitted(prompt, before, ck)))
        if ck == "off":
            self.R = session(OFF, admitted(prompt, before, rk))
            self.M = None

    def lp(self):
        if self.M is None:
            return np.asarray(self.R.next_log_probs(), dtype=float)
        return np.asarray(self.M.log_probs_from(np.asarray(self.R.base_logits(), dtype=float)), dtype=float)

    def push(self, t):
        self.R.push(t)
        if self.M is not None:
            self.M.push(t)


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


def bits(arm, prompt, before, sent):
    p = Pair(arm, prompt, before); tot = []
    for t in ids(sent) + [END]:
        tot.append(p.lp()[t]); p.push(t)
    return -float(np.sum(tot)) / math.log(2) / len(tot)


def pick(lp, u):
    z = lp / RULE["T"]
    kth = np.partition(z, -RULE["k"])[-RULE["k"]]
    z = np.where(z >= kth, z, -np.inf)
    p = np.exp(z - z.max()); p /= p.sum()
    return int(min(np.searchsorted(np.cumsum(p), u), len(p) - 1))


def generate(arm, prompt, rng):
    out = []
    for _ in range(NGEN):
        p = Pair(arm, prompt, out); words = []
        for i in range(CAP + 1):
            lp = p.lp()
            t = END if i == CAP else pick(lp, rng.random())
            p.push(t)
            if t == END:
                break
            words.append(WORD(t))
        out.append(" ".join(words))
    return out


def check():
    """base through two full sessions equals one session, bit for bit (log_probs_from(base_logits()))."""
    st = stories()[0]; s1 = session(FULL, st[:3]); s2 = session(FULL, st[:3])
    for t in ids(st[3]) + [END]:
        a = np.asarray(s1.next_log_probs()); b = np.asarray(s2.log_probs_from(np.asarray(s1.base_logits())))
        assert np.array_equal(a, b), float(np.abs(a - b).max())
        s1.push(t); s2.push(t)
    print("check: log_probs_from(base_logits()) == next_log_probs() bit for bit", flush=True)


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
    St = stories()[LO_S:HI_S]
    arms = sys.argv[5].split(",") if len(sys.argv) > 5 else list(ARMS)
    print(f"{len(St)} stories (usable {LO_S}-{HI_S} of dev {LO}-{HI}); S={S}; arms {arms}", flush=True)
    check()
    with open(OUT, "w") as f:
        for si, st in enumerate(St):
            if si % int(os.environ.get("SHARDS", "1")) != int(os.environ.get("SHARD", "0")):
                continue
            prompt = st[:2]
            rec = {"story": LO_S + si, "true": st[:7], "genuine": {}, "arms": {}}
            for arm in arms:
                rec["genuine"][arm] = {k: bits(arm, prompt, st[2:k - 1], st[k - 1]) for k in range(3, 8)}
                rec["arms"][arm] = []
                for j in range(S):
                    g = generate(arm, prompt, np.random.default_rng([LO_S + si, j, 13]))
                    drift = {k: bits(arm, prompt, g[:k - 3], st[k - 1]) for k in range(4, 8)}
                    rec["arms"][arm].append({"gen": g, "loss": drift, **text_stats(prompt, g, st)})
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(f"story {si + 1}/{len(St)}", flush=True)


main()
