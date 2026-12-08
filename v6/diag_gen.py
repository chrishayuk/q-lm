"""Generation diagnostics (2026-12-08 night): EXP-DRIFT, EXP-SAMPLE, EXP-ORACLE, on a QLM candidate through the engine's
story session (dv3c: engine_candidate). Fresh dev stories (dev lines 11000-12999, not used by earlier experiments).
Sentences are generated token by token from session.next_log_probs() with the decoding rule given; a sentence ends at
END or at 40 tokens. Seeds are fixed; every arm of a mode uses the same per-(story, sample) random streams.

drift   For stories with >= 7 sentences, prompt = true sentences 1-2. Per target sentence k = 3..7, the bits/token of the
        TRUE sentence k (END included) given:
          TRUE   the true sentences 1..k-1 (teacher forcing)
          FREE   true 1-2 and the model's own generated sentences 3..k-1 (one free generation, T = 1)
          ANCHOR the same free generation with sentence k-1 replaced by the true one (one re-anchored observation)
        FREE - TRUE as k grows: what accumulated generated context costs; ANCHOR shows whether one true sentence recovers
        it. Paired by story.
sample  Prompt = true sentences 1-2; 3 sentences generated per (story, sample) under each decoding rule. Measured:
        repeated-trigram rate within a continuation, repeated sentences, distinct-2 across samples, END within the cap,
        mean length, and entity retention (the prompt's names reused). Output text for the judge (v6/diag_judge.py).
oracle  Given the true sentences 1..k-1 (k = 3..5), generate sentence k (T = 1) with an EVALUATION-ONLY logit bonus
        (+BETA nats) on oracle words taken from the true sentence k:
          A none   B entities (names, pronouns)   C context words (content words also in the earlier sentences: what a
          read could retrieve)   D novel content words (content words not in the context: the plan)   E all
        Measured: recall of the true sentence's content words, entity match, length, END, and the judge's fluency.
    python3 v6/diag_gen.py MODE SPEC OUT.jsonl [N_STORIES]"""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
os.chdir(ROOT)
import engine_candidate as EC  # noqa: E402

MODE, SPEC, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 60
CAP, BETA = 40, 3.0
B = EC.CandidateBackend(SPEC); END = B.END; IX = B.model.index
LEX = json.load(open("data/ts/story001/lexicons.json"))
NAMES = set(LEX["names"]); PRON = {"he", "she", "they", "him", "her", "them", "his", "their", "it"}
STOP = set("""a an the and or but so to of in on at for with from by as is was were be been are am it its this that
these those he she they him her them his their i you we me my your our us . , ! ? " ' then there here very too not no
did do does had has have went said up down out over into""".split())


def stories():
    lines = open("data/ts/dev.txt").read().split("\n")[11000:13000]
    sid = [int(x) for x in open("data/ts/dev.txt.story")][11000:13000]
    out, cur, last = [], [], None
    for l, s in zip(lines, sid):
        if s != last and cur:
            out.append(cur); cur = []
        last = s
        ws = l.split()
        if ws and all(w in IX for w in ws):
            cur.append(l)
        else:
            cur = None if cur is None else cur  # a sentence outside the vocabulary: keep the story, skip the line
    if cur:
        out.append(cur)
    return [s for s in out if s and len(s) >= 5]


def ids(sent):
    return [IX[w] for w in sent.split()]


def session_with(ctx):
    s = B.session(4000)
    for c in ctx:
        for t in ids(c):
            s.push(t)
        s.push(END)
    return s


def sentence_bits(ctx, sent):
    s = session_with(ctx)
    lp = [s.push(t) for t in ids(sent) + [END]]
    return -float(np.sum(lp)) / np.log(2) / len(lp)


def decide(lp, rule, u):
    """Inverse-CDF sampling with a fixed uniform u (common random numbers) under a decoding rule."""
    if rule["kind"] == "greedy":
        return int(np.argmax(lp))
    z = lp / rule.get("T", 1.0)
    if rule.get("k"):
        kth = np.partition(z, -rule["k"])[-rule["k"]]; z = np.where(z >= kth, z, -np.inf)
    p = np.exp(z - z.max()); p /= p.sum()
    if rule.get("p"):
        o = np.argsort(-p); c = np.cumsum(p[o]); keep = o[:int(np.searchsorted(c, rule["p"])) + 1]
        q = np.zeros_like(p); q[keep] = p[keep]; p = q / q.sum()
    return int(min(np.searchsorted(np.cumsum(p), u), len(p) - 1))


def generate(s, rule, rng, bonus=None, plan=None):
    """plan: an ORDERED list of oracle word ids; the bonus goes to the next unexpressed one only (REALISE-ORACLE)."""
    out = []; ptr = 0
    for _ in range(CAP):
        lp = np.asarray(s.next_log_probs(), dtype=float)
        if bonus is not None:
            lp = lp + bonus; lp = lp - np.logaddexp.reduce(lp)
        if plan is not None and ptr < len(plan):
            lp = lp.copy(); lp[plan[ptr]] += BETA; lp = lp - np.logaddexp.reduce(lp)
        t = decide(lp, rule, rng.random())
        if plan is not None and ptr < len(plan) and t == plan[ptr]:
            ptr += 1
        s.push(t)
        if t == END:
            return " ".join(B.model.word(i) for i in out), True
        out.append(t)
    s.push(END)
    return " ".join(B.model.word(i) for i in out), False


def content(sent):
    return [w for w in sent.split() if w not in STOP and re.match(r"^[a-z]+$", w)]


def main():
    S = stories()[:N]
    f = open(OUT, "w")
    print(f"{len(S)} fresh stories", flush=True)
    if MODE == "drift":
        for si, st in enumerate(s for s in S if len(s) >= 7):
            rng = np.random.default_rng([si, 1]); s = session_with(st[:2]); gen = list(st[:2])
            for k in range(2, 6):  # generate sentences 3..6 freely
                g, _ = generate(s, {"kind": "T", "T": 1.0}, rng); gen.append(g)
            for k in range(2, 7):  # target sentence index k (sentence k+1)
                rec = {"story": si, "k": k + 1, "TRUE": sentence_bits(st[:k], st[k]), "FREE": sentence_bits(gen[:k], st[k])}
                if k >= 3:
                    rec["ANCHOR"] = sentence_bits(gen[:k - 1] + [st[k - 1]], st[k])
                f.write(json.dumps(rec) + "\n")
    elif MODE == "sample":
        rules = {"T0.3": {"kind": "T", "T": 0.3}, "T0.5": {"kind": "T", "T": 0.5}, "T0.7": {"kind": "T", "T": 0.7},
                 "T1.0": {"kind": "T", "T": 1.0}, "greedy": {"kind": "greedy"}, "k5T0.7": {"kind": "T", "T": 0.7, "k": 5},
                 "k20T0.7": {"kind": "T", "T": 0.7, "k": 20}, "p0.9T0.7": {"kind": "T", "T": 0.7, "p": 0.9}}
        for si, st in enumerate(S[:40]):
            for name, rule in rules.items():
                for smp in range(1 if name == "greedy" else 3):
                    rng = np.random.default_rng([si, smp, 2]); s = session_with(st[:2]); gens, ends = [], []
                    for _ in range(3):
                        g, e = generate(s, rule, rng); gens.append(g); ends.append(e)
                    f.write(json.dumps({"story": si, "rule": name, "sample": smp, "prompt": st[:2], "gen": gens, "ends": ends}) + "\n")
    elif MODE == "oracle":
        for si, st in enumerate(S):
            for k in range(2, min(5, len(st))):
                ctx, true = st[:k], st[k]; ctxw = set(" ".join(ctx).split()); tw = true.split()
                ent = {w for w in tw if w in NAMES or w in PRON}
                cw = {w for w in content(true) if w in ctxw and w not in ent}
                nw = {w for w in content(true) if w not in ctxw and w not in ent}
                for arm, words in (("A", set()), ("B", ent), ("C", cw), ("D", nw), ("E", ent | cw | nw)):
                    rng = np.random.default_rng([si, k, 3]); bonus = np.zeros(len(B.session(1).next_log_probs()))
                    for w in words:
                        bonus[IX[w]] = BETA
                    g, e = generate(session_with(ctx), {"kind": "T", "T": float(os.environ.get("ORACLE_T", "1.0"))}, rng,
                                    bonus if words else None)
                    tc = set(content(true)); gc = set(content(g))
                    f.write(json.dumps({"story": si, "k": k + 1, "arm": arm, "ctx": ctx, "true": true, "gen": g, "end": e,
                                        "n_oracle": len(words), "recall": len(tc & gc) / max(len(tc), 1),
                                        "ent_match": (len(ent & set(g.split())) / len(ent)) if ent else None}) + "\n")
    if MODE == "realise":  # REALISE-ORACLE: the same oracle words (entities + content of the true sentence) as an
        # unordered bag (every one +BETA throughout) vs an ordered plan (+BETA on the next unexpressed one only)
        T = float(os.environ.get("ORACLE_T", "0.7"))
        for si, st in enumerate(S):
            for k in range(2, min(5, len(st))):
                ctx, true = st[:k], st[k]; tw = true.split()
                seq = [w for w in tw if w in NAMES or w in PRON or w in set(content(true))]
                order = list(dict.fromkeys(seq))
                for arm in ("A", "BAG", "ORDER"):
                    rng = np.random.default_rng([si, k, 5]); bonus = None; plan = None
                    if arm == "BAG":
                        bonus = np.zeros(len(B.session(1).next_log_probs()))
                        for w in order:
                            bonus[IX[w]] = BETA
                    if arm == "ORDER":
                        plan = [IX[w] for w in order]
                    g, e = generate(session_with(ctx), {"kind": "T", "T": T}, rng, bonus, plan)
                    tc = set(content(true)); gc = set(content(g))
                    gs = [w for w in g.split() if w in set(order)]
                    lcs = 0  # longest common subsequence of oracle words: order agreement
                    import difflib
                    lcs = sum(b.size for b in difflib.SequenceMatcher(None, [w for w in order], [w for w in dict.fromkeys(gs)]).get_matching_blocks())
                    f.write(json.dumps({"story": si, "k": k + 1, "arm": arm, "ctx": ctx, "true": true, "gen": g, "end": e,
                                        "n_oracle": len(order), "recall": len(tc & gc) / max(len(tc), 1),
                                        "order_match": lcs / max(len(order), 1), "ent_match": None}) + "\n")
    f.close()


if __name__ == "__main__":
    main()
