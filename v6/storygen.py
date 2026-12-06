"""EXPLORATORY (2026-12-05, QLM-GEN-001): story generation through the engine's native story execution (qlm.StorySession,
qlm-block::story), with sampling policies applied to the engine's next-token distribution. Generation-first: the
sampling policy is orchestration here (one documented transform of the engine's log-probabilities); the model's
distribution is the engine's, unchanged.

A story: the prompt (text, normalised as tools/ts_prep.py; complete sentences are pushed with END, a trailing partial
sentence is continued), then sentences until the story has at least MIN_WORDS words (stopping only at a sentence end), at
most MAX_WORDS words or MAX_SENT sentences; a sentence reaching SENT_CAP tokens is closed with END (a cap hit, recorded).
The length rule is fixed for every arm and says nothing about the content (no narrative rule, no names, no expected text).

Sampling policy (per arm): temperature T, nucleus top_p, top_k, min_p (relative to the top token), and an optional
penalty on tokens already generated in the story (rep: logit -= rep * log1p(count), content tokens only; off by default).
Draws: numpy default_rng([seed, prompt index]); one uniform per token (inverse CDF over the transformed distribution).

Usage: QLM_REPR=<engine build> python3 v6/storygen.py ARM [--prompts dev|suite|all] [--seeds N] [--out DIR]
Arms are defined in ARMS below. Output: DIR/ARM.jsonl (one story per line) and DIR/ARM.meta.json (timing, peak RSS,
engine and checkpoint identities, the policy). confirm5 is not read.
Prototype status: experiment harness (QLM-GEN-001)."""
import argparse, json, os, re, resource, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if os.environ.get("QLM_REPR"):
    sys.path.insert(0, os.environ["QLM_REPR"])
import qlm  # noqa: E402

FR = "ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR"
FRS = FR + "-story"
IDS = {FR: "5082d7da21961f26a1e4b428e41c25d43b674ed61ccea67f45a0e0076f56f81f",
       FRS: "0d3e1592562e2358127afec95ad186e1db0692dc86539bbd59e96c381d5d428e",
       FRS + "-open": "fa8beefa8328f94c5e7be5d72dc82a6ebdcd256037a433b20ecc9dfd512653fa"}  # v6/derive_story_open.py
# exploratory derived checkpoints (QLM-GEN-003): recorded by their derivation in docs/tables/explore/gen003-derive-*.json
for _f in sorted(__import__("glob").glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs/tables/explore/gen003-derive-*.json"))):
    _r = json.load(open(_f))
    IDS[_r["checkpoint"]] = _r["checkpoint_id"]
MIN_WORDS, MAX_WORDS, MAX_SENT, SENT_CAP = 120, 220, 24, 40
MAX_TOKENS = 4000  # the story bound given to the engine (well above MAX_WORDS with punctuation)

# The development prompt suite (proposed development examples, not confirmation prompts), and the kind of failure
# each is meant to expose.
SUITE = [
    ("Once upon a time, there was a little girl named Lily.", "basic narrative coherence"),
    ("Tom had a red ball and Lucy had a blue ball.", "entity and attribute binding"),
    ("Ben put his toy inside a little wooden box.", "object persistence"),
    ("A little rabbit wanted to find his way home.", "goal persistence"),
    ("Emma was sad because she had lost her teddy bear.", "narrative progression"),
    ("One day, a dragon met a tiny mouse.", "unusual combinations"),
    ("The little dog wanted to", "unstructured continuation"),
]

BASE = {"model": FRS, "T": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "rep": 0.0, "story": {}, "cache_cap": 0,
        "open_prior": 0.0, "in_content": 0.0, "induction": 0.0,
        "copy_block": None}
# copy_block [n, x] (SCREENING, QLM-COHERENCE-002, applied here, not in the engine): a soft penalty on repeating an
# earlier sentence. logit -= x for every token that would complete an n-gram (sentence-start padded, END included)
# already present in an earlier sentence of the story (prompt or generated). Generic (no lexicon, no story knowledge);
# it targets the loops cooler decoding exposes.
# induction lam > 0 (QLM-GEN-002 SCREENING, applied here, first of the harness steps): the engine's distribution p is
# mixed with an induction copy distribution, p' = (1 - lam) p + lam p_ind, where p_ind(y) is the share of y among the
# words that followed earlier occurrences of the current word in the story so far (pairs within a sentence; none at a
# sentence start, nor when the current word has not occurred before). Counted from the story, no parameters but lam
# (chosen on dev 0-999 in v6/gen002_ctx.py: 0.1 for FR-story). Not in the engine.
# in_content x > 0 (SCREENING, applied here): an extra in-sentence penalty on content words only (the checkpoint's
# stopword mask): logit -= x * log1p(m), m the word's count in the current sentence; the engine's in-sentence term
# covers every token (function words and punctuation included).
# open_prior w > 0 (SCREENING, applied here): at the first token of every sentence after the story's first, add
# w * delta(t), delta(t) = log P(t opens a later sentence) - log P(t opens any sentence), estimated with add-one
# smoothing from the training stories (data/ts/train-100000.txt by data/ts/story001/train-100000-chunks.tsv; no dev,
# select or confirm5 data). The sentence model is trained on sentences from every position, so its opening
# distribution is the all-sentence one; delta moves it to the later-sentence one (a statistical estimate, not a rule).
# cache_cap c > 0 (SCREENING, an approximation applied here, not in the engine): the cache term b * log1p(n) becomes
# b * log1p(min(n, c)) (a saturating cache), by subtracting b * (log1p(n) - log1p(c)) from the engine's corrected
# log-probabilities of words counted more than c times, then renormalising. The engine adds the cache before its
# softmax and the signed class redistribution; applying the difference after them is approximate. Ported to the
# engine only if it earns it.
# story-correction calibration: "story" scales the checkpoint's fitted coefficients (BlockModel.with_story_params);
# the tables and the sentence model are the checkpoint's
S08 = {**BASE, "T": 0.8, "top_p": 0.9}
ARMS = {
    # baselines: the engine's distributions as they are
    "fr-T1": {**BASE, "model": FR},
    "frs-T1": BASE,
    # sampling calibration (FR-story)
    "frs-T0.8": {**BASE, "T": 0.8},
    "frs-T0.7": {**BASE, "T": 0.7},
    "frs-T0.6": {**BASE, "T": 0.6},
    "frs-p0.9": {**BASE, "top_p": 0.9},
    "frs-p0.8": {**BASE, "top_p": 0.8},
    "frs-T0.8-p0.9": {**BASE, "T": 0.8, "top_p": 0.9},
    "frs-k40": {**BASE, "top_k": 40},
    "frs-minp0.05": {**BASE, "min_p": 0.05},
    "frs-minp0.1": {**BASE, "min_p": 0.1},
    "fr-T0.8-p0.9": {**BASE, "model": FR, "T": 0.8, "top_p": 0.9},
    # story-correction calibration at T 0.8, top-p 0.9
    "s08-cache0.5": {**S08, "story": {"cache_content": 0.5, "cache_stop": 0.5}},
    "s08-cache0": {**S08, "story": {"cache_content": 0.0, "cache_stop": 0.0}},
    "s08-in2": {**S08, "story": {"in_sentence": 2.0}},
    "s08-in3": {**S08, "story": {"in_sentence": 3.0}},
    "s08-cache0.5-in2": {**S08, "story": {"cache_content": 0.5, "cache_stop": 0.5, "in_sentence": 2.0}},
    "s08-cache0.5-in3": {**S08, "story": {"cache_content": 0.5, "cache_stop": 0.5, "in_sentence": 3.0}},
    "s08-trig0.5": {**S08, "story": {"trigger": 0.5}},
    "s08-signed0": {**S08, "story": {"signed": 0.0}},
    "s08-cc0.5": {**S08, "story": {"cache_content": 0.5}},
    # round 2: keep the cache (persistence), cancel it within the sentence (in_sentence >= cache_content)
    "s08-in5": {**S08, "story": {"in_sentence": 5.0}},
    "s08-in6": {**S08, "story": {"in_sentence": 6.0}},
    "s08-c0.75-in5": {**S08, "story": {"cache_content": 0.75, "cache_stop": 0.5, "in_sentence": 5.0}},
    "s08-in5-trig0.5": {**S08, "story": {"in_sentence": 5.0, "trigger": 0.5}},
    "s08-c0.75-in5-trig0.5": {**S08, "story": {"cache_content": 0.75, "cache_stop": 0.5, "in_sentence": 5.0, "trigger": 0.5}},
    "s07-c0.75-in5": {**S08, "T": 0.7, "story": {"cache_content": 0.75, "cache_stop": 0.5, "in_sentence": 5.0}},
    # round 3: a saturating cache (screening approximation)
    "s08-in5-cap1": {**S08, "story": {"in_sentence": 5.0}, "cache_cap": 1},
    "s08-in5-cap2": {**S08, "story": {"in_sentence": 5.0}, "cache_cap": 2},
    "s08-c1.25-in5-cap1": {**S08, "story": {"cache_content": 1.25, "in_sentence": 5.0}, "cache_cap": 1},
    "s07-in5-cap1": {**S08, "T": 0.7, "story": {"in_sentence": 5.0}, "cache_cap": 1},
    "s08-in5-cap1-trig0.5": {**S08, "story": {"in_sentence": 5.0, "trigger": 0.5}, "cache_cap": 1},
    # round 4: the sentence-opening prior
    "s08-c0.75-in5-open1": {**S08, "story": {"cache_content": 0.75, "cache_stop": 0.5, "in_sentence": 5.0}, "open_prior": 1.0},
    "s08-in6-open1": {**S08, "story": {"in_sentence": 6.0}, "open_prior": 1.0},
    "fr-s08-open1": {**S08, "model": FR, "open_prior": 1.0},
    # round 5: the full cache, capped at a few occurrences, with the opening prior
    "s08-in6-open1-cap3": {**S08, "story": {"in_sentence": 6.0}, "open_prior": 1.0, "cache_cap": 3},
    # QLM-GEN-002 (screening): induction copying on top of GEN-001's leading arm, and on the raw engine
    "g2-ind0.1": {**S08, "story": {"in_sentence": 6.0}, "open_prior": 1.0, "cache_cap": 3, "induction": 0.1},
    "g2-ind0.2": {**S08, "story": {"in_sentence": 6.0}, "open_prior": 1.0, "cache_cap": 3, "induction": 0.2},
    "g2-frs-ind0.1": {**BASE, "induction": 0.1},
    "s08-in6-open1-cap2": {**S08, "story": {"in_sentence": 6.0}, "open_prior": 1.0, "cache_cap": 2},
    "s08-c0.85-in5-open1": {**S08, "story": {"cache_content": 0.85, "cache_stop": 0.5, "in_sentence": 5.0}, "open_prior": 1.0},
    "s08-ic2.7-open1-cap3": {**S08, "in_content": 2.7, "open_prior": 1.0, "cache_cap": 3},
    "s08-ic2.7-open1-cap2": {**S08, "in_content": 2.7, "open_prior": 1.0, "cache_cap": 2},
    "s08-ic4-open1-cap3": {**S08, "in_content": 4.0, "open_prior": 1.0, "cache_cap": 3},
    "s07-ic2.7-open1-cap3": {**S08, "T": 0.7, "in_content": 2.7, "open_prior": 1.0, "cache_cap": 3},
    "s07-c0.85-in5-open1-cap3": {**S08, "T": 0.7, "story": {"cache_content": 0.85, "cache_stop": 0.5, "in_sentence": 5.0}, "open_prior": 1.0, "cache_cap": 3},
}


def tokenize(text):
    """tools/ts_prep.py's normalisation (as qlm-cli's text.rs): lowercase; [a-z]+ | [0-9]+ | one other character."""
    out = []
    for i, part in enumerate(text.lower().split("<unk>")):
        out += (["<unk>"] if i else []) + re.findall(r"[a-z]+|[0-9]+|[^\sa-z0-9]", part)
    return out


DEV0 = 0  # the first dev prompt row used (--dev0): screening used rows 0-24, the fresh evaluation rows 25-59


def dev_rows(n):
    rows = [l.split("\t") for l in open(os.path.join(ROOT, "data/ts/story001/prompts.tsv")) if not l.startswith("#")]
    return [(int(a), int(b), int(c)) for a, b, c in rows[DEV0:DEV0 + n]]


def dev_prompts(n):
    """The first sentence of the first n dev stories in data/ts/story001/prompts.tsv (dev 0-999 only)."""
    dev = open(os.path.join(ROOT, "data/ts/dev.txt")).read().splitlines()
    out = []
    for story, first, ns in dev_rows(n):
        assert first + ns <= 1000, "dev 0-999 only"
        out.append((dev[first], f"dev story {story}"))
    return out


def human(n, n_suite):
    """The human reference for the dev prompts: the story's own following sentences, by the same length rule."""
    dev = open(os.path.join(ROOT, "data/ts/dev.txt")).read().splitlines()
    out = []
    for i, (story, first, ns) in enumerate(dev_rows(n)):
        gen, words = [], 0
        for line in dev[first + 1:first + ns]:
            gen.append(tokenize(line))
            words = sum(w.isalpha() for x in gen for w in x)
            if words >= MIN_WORDS or len(gen) >= MAX_SENT:
                break
        out.append({"arm": "human", "prompt_index": n_suite + i, "prompt_text": dev[first], "tests": f"dev story {story}",
                    "seed": 0, "prompt": [tokenize(dev[first])], "gen": gen, "caps": 0, "words": words})
    return out


def prompts(which, n_dev):
    s = [(t, w) for t, w in SUITE]
    return {"suite": s, "dev": dev_prompts(n_dev), "all": s + dev_prompts(n_dev)}[which]


def transform(lp, pol, counts, content):
    """The sampling distribution from the engine's log-probabilities `lp` under the policy."""
    z = lp / pol["T"]
    if pol["rep"] and counts:
        for t, c in counts.items():
            if content[t]:
                z[t] -= pol["rep"] * np.log1p(c)
    z = z - z.max()
    p = np.exp(z)
    p /= p.sum()
    keep = np.ones_like(p, dtype=bool)
    if pol["min_p"] > 0:
        keep &= p >= pol["min_p"] * p.max()
    if pol["top_k"]:
        keep &= p >= np.sort(p)[-pol["top_k"]]
    if pol["top_p"] < 1.0:
        o = np.argsort(-p, kind="stable")
        c = np.cumsum(p[o])
        n = int(np.searchsorted(c, pol["top_p"])) + 1
        m = np.zeros_like(keep)
        m[o[:n]] = True
        keep &= m
    p = np.where(keep, p, 0.0)
    return p / p.sum()


class Model:
    def __init__(self, path):
        self.path = path
        self.m = qlm.BlockModel(os.path.join(ROOT, path))
        assert self.m.id == IDS[path], f"{path}: identity {self.m.id} is not the recorded {IDS[path]}"
        self.fitted = self.m.story()["params"] if self.m.story() else None
        self.vocab = open(os.path.join(ROOT, path, "vocab.txt")).read().splitlines()
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.END = len(self.vocab)
        self.content = np.array([w.isalpha() for w in self.vocab] + [False])
        sp = os.path.join(ROOT, path, "arrays", "story_stop.npy")
        self.stop = np.load(sp).astype(bool) if os.path.exists(sp) else None

    def ids(self, toks):
        unk = self.index.get("<unk>")
        return [self.index.get(w, unk) for w in toks]


def generate(model, prompt_text, seed, pidx, pol):
    rng = np.random.default_rng([seed, pidx])
    s = model.m.story_session(MAX_TOKENS)
    toks = tokenize(prompt_text)
    sents, cur = [], []
    for w in toks:
        cur.append(w)
        if w in (".", "!", "?"):
            sents.append(cur)
            cur = []
    prompt = sents + ([cur] if cur else [])
    cont = {}  # induction statistics: word id -> ids that followed it (within a sentence)

    def note(ids):
        for a_, b_ in zip(ids, ids[1:]):
            cont.setdefault(a_, []).append(b_)

    for sent in sents:
        for t in model.ids(sent):
            s.push_unscored(t)
        s.push_unscored(model.END)
        note(model.ids(sent) + [model.END])
    for t in model.ids(cur):
        s.push_unscored(t)
    note(model.ids(cur))
    cb = pol.get("copy_block")
    seen = {}  # copy_block: (n-1)-token prefix -> ids completing an n-gram seen in an earlier sentence

    def remember(ids):
        if cb:
            n = int(cb[0])
            pad = [-1] * (n - 1) + list(ids)
            for k in range(len(ids)):
                seen.setdefault(tuple(pad[k:k + n - 1]), set()).add(pad[k + n - 1])

    for sent in sents:
        remember(model.ids(sent) + [model.END])
    if getattr(model, "set_prev", None):  # BND-001: the last complete prompt sentence, if any
        model.hist = []  # COHERENCE-002: the earlier sentences of this story (for a read window over several)
        if getattr(model, "hist_all", False):  # BND-005: every complete prompt sentence, in order
            model.gm.reset()
            for sent in sents:
                model.set_prev(model.ids(sent))
        else:
            model.set_prev(model.ids(sents[-1]) if sents else [])
    counts, gen, line, caps, words = {}, [], list(cur), 0, 0
    partial = bool(cur)
    cp = model.m.story()["params"] if pol["cache_cap"] else None
    while True:
        if getattr(model, "lm", None):  # a research sentence model (QLM-GEN-003): its logits, the engine's story memory
            lp = np.asarray(s.log_probs_from(np.ascontiguousarray(model.lm(list(s.current)), dtype=float)))
        else:
            lp = np.asarray(s.next_log_probs())
        if pol["induction"] and line and cont.get(model.index.get(line[-1], -1)):
            c = cont[model.index[line[-1]]]
            pind = np.bincount(c, minlength=len(lp)) / len(c)
            lp = np.log(np.maximum((1 - pol["induction"]) * np.exp(lp) + pol["induction"] * pind, 1e-300))
        if pol["in_content"] and line:
            for w in set(line):
                t = model.index.get(w)
                if t is not None and not model.stop[t]:
                    lp[t] -= pol["in_content"] * np.log1p(line.count(w))
            mx = lp.max()
            lp -= mx + np.log(np.exp(lp - mx).sum())
        if pol["open_prior"] and not line:
            lp = lp + pol["open_prior"] * model.delta
            mx = lp.max()
            lp -= mx + np.log(np.exp(lp - mx).sum())
        if pol["cache_cap"]:
            c = pol["cache_cap"]
            for w, n, _ in s.story_counts():
                if n > c:
                    lp[w] -= (cp["cache_stop"] if model.stop[w] else cp["cache_content"]) * (np.log1p(n) - np.log1p(c))
        if cb:
            n = int(cb[0])
            ctx = ([-1] * (n - 1) + model.ids(line))[-(n - 1):]
            nxt = seen.get(tuple(ctx))
            if nxt:
                lp = lp.copy()
                lp[list(nxt)] -= float(cb[1])
        p = transform(lp, pol, counts, model.content)
        u = rng.random()
        t = int(min(np.searchsorted(np.cumsum(p), u, side="right"), len(p) - 1))
        while p[t] == 0.0:  # a rounding edge of the cumulative sum: the nearest kept token below
            t -= 1
        if t != model.END and len(line) >= SENT_CAP:
            t, caps = model.END, caps + 1
        s.push_unscored(t)
        if line:
            cont.setdefault(model.index.get(line[-1], -1), []).append(t)
        if t == model.END:
            remember(model.ids(line) + [model.END])
            if getattr(model, "set_prev", None):
                model.set_prev(model.ids(line))
            gen.append(line[len(cur):] if partial else line)
            partial, line = False, []
            words = sum(w.isalpha() for x in gen for w in x)
            if words >= MIN_WORDS or len(gen) >= MAX_SENT or words >= MAX_WORDS:
                break
            continue
        w = model.vocab[t]
        line.append(w)
        if model.content[t]:
            counts[t] = counts.get(t, 0) + 1
    return {"prompt": prompt, "gen": gen, "caps": caps, "words": words}


def opening_delta(model):
    lines = open(os.path.join(ROOT, "data/ts/train-100000.txt")).read().splitlines()
    rows = [l.split("\t") for l in open(os.path.join(ROOT, "data/ts/story001/train-100000-chunks.tsv")) if not l.startswith("#")]
    later = np.zeros(model.END + 1)
    allc = np.zeros(model.END + 1)
    unk = model.index.get("<unk>")
    for r in rows:
        first, n = int(r[1]), int(r[2])
        for k in range(n):
            ws = lines[first + k].split()
            if not ws:
                continue
            t = model.index.get(ws[0], unk)
            allc[t] += 1
            if k > 0:
                later[t] += 1
    a = 1.0
    return np.log((later + a) / (later.sum() + a * len(later))) - np.log((allc + a) / (allc.sum() + a * len(allc)))


def git_rev(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("--prompts", default="all")
    ap.add_argument("--dev", type=int, default=25, help="dev story prompts")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--dev0", type=int, default=0)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/stories/qlm-gen-001"))
    ap.add_argument("--policy", default=None, help="a JSON policy overriding ARMS[arm]")
    ap.add_argument("--prompt", default=None, help="one prompt text instead of a prompt set")
    ap.add_argument("--prompt-file", default=None, help="a prompt pool (training-corpus pretrain/data/devprompts-v1/prompts.tsv): "
                    "row, story, sentences, distinct, prompt; with --rows A:B and --distinct")
    ap.add_argument("--rows", default=None)
    ap.add_argument("--distinct", action="store_true")
    a = ap.parse_args()
    global DEV0
    DEV0 = a.dev0
    if a.arm == "human":
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "human.jsonl"), "w") as f:
            for r in human(a.dev, len(SUITE)):
                f.write(json.dumps(r) + "\n")
        return
    pol = json.loads(a.policy) if a.policy else ARMS[a.arm]
    pol = {**BASE, **pol}
    os.makedirs(a.out, exist_ok=True)
    model = Model(pol["model"])
    if pol.get("lm"):  # QLM-GEN-003: v6/gen003.py's arm as the sentence model (story memory from pol["model"])
        import gen003
        model.lm = gen003.sentence_lm(pol["lm"])
        if pol.get("prev_read"):  # QLM-BND-001: the previous sentence's read (v6/bnd001.py's VP table)
            VP = np.load(pol["prev_read"]).reshape(gen003.V + 2, gen003.D)
            WR = gen003.readout(pol["lm"])
            base_lm = model.lm

            PA = pol.get("prev_addr")  # QLM-BND-002: [arm, path]: addressed read, b = softmax((s1(t) Q).(e(w) K)) (PQC)
            if PA:
                assert PA[0] == "PQC", PA
                xa = np.load(PA[1])
                Qa, Ka = xa[:128 * 8].reshape(128, 8), xa[128 * 8:].reshape(gen003.D, 8)

            BK = pol.get("block2")  # QLM-BLK-001: [arm, path]: the second contextual block (v6/block2.py) on the full state
            if BK:
                if len(BK) > 2:  # the INT rank it was fitted at
                    os.environ["BLK_M"] = str(BK[2])
                import block2
                assert PA, "block2 was fitted on H2xL+R + PQC"
                xb, nrm = np.load(BK[1]), np.load("runs/explore/blk001-norm.npz")

            def lm_block2(prefix):
                seq = list(prefix) + [gen003.V]
                F = gen003.frame(gen003.pairs_safe([seq]), [seq], gen003.pF, p2=gen003.p2_of(pol["lm"]))
                X = gen003.X_of(F, gen003.theta(pol["lm"]))
                if model.prev_toks is not None:  # the previous-sentence read at every position (as in the fit)
                    sc = (F["X0"][:, gen003.D:] @ Qa) @ (gen003.EMB[model.prev_toks] @ Ka).T
                    b = np.exp(sc - sc.max(1, keepdims=True))
                    b /= b.sum(1, keepdims=True)
                    X[:, gen003.D:2 * gen003.D] += b @ VP[model.prev_toks]
                S = (X - nrm["mu"]) / nrm["sd"]
                pr = block2.Pairs(F["d"]["pos"], F["kn"], len(seq))
                X[:, :block2.DO] += block2.forward(BK[0], xb, S, pr)
                return X[len(prefix)] @ WR[:-1] + WR[-1]

            def lm_prev(prefix):
                if BK:
                    return lm_block2(prefix)
                if not PA or model.prev_toks is None:
                    return base_lm(prefix) + model.prev_bias
                seq = list(prefix) + [gen003.V]
                F = gen003.frame(gen003.pairs_safe([seq]), [seq], gen003.pF, p2=gen003.p2_of(pol["lm"]))
                z = gen003.X_of(F, gen003.theta(pol["lm"]))[len(prefix)] @ WR[:-1] + WR[-1]
                s1 = F["X0"][len(prefix), gen003.D:]
                sc = (s1 @ Qa) @ (gen003.EMB[model.prev_toks] @ Ka).T
                b = np.exp(sc - sc.max())
                b /= b.sum()
                return z + (b @ VP[model.prev_toks]) @ WR[gen003.D:2 * gen003.D]

            WIN = int(pol.get("prev_window", 1))  # COHERENCE-002: read over the last WIN sentences (1 = BND's previous sentence)

            def set_prev(ids):
                model.hist = (getattr(model, "hist", []) + [[w for w in ids if w < len(model.vocab)]])[-WIN:]
                toks = [w for h in model.hist for w in h]
                model.prev_toks = np.asarray(toks, dtype=np.int64) if toks else None
                model.prev_bias = (VP[toks].mean(0) @ WR[gen003.D:2 * gen003.D]) if toks else 0.0

            model.lm, model.set_prev = lm_prev, set_prev
        if pol.get("hist"):  # QLM-BND-005: the distance-aware story read (v6/hist.py), INT and readout from one state file
            import hist as HH
            gm = HH.GenModel(gen003, pol["lm"], pol["hist"], pol["prev_read"], len(model.vocab))
            model.gm = gm

            def set_hist(ids):
                gm.push(ids)

            model.lm, model.set_prev, model.hist_all = gm.logits, set_hist, True
    if pol["open_prior"]:
        model.delta = opening_delta(model)
    if pol["story"]:
        model.m = model.m.with_story_params(**{k: model.fitted[k] * f for k, f in pol["story"].items()})
    ps = [(a.prompt, "given prompt")] if a.prompt else prompts(a.prompts, a.dev)
    pidx = None
    if a.prompt_file:  # the pool's rows keep their own index (prompt_index = pool row), so arms and runs pair by row
        rows = [l.rstrip("\n").split("\t") for l in open(a.prompt_file) if not l.startswith("#")]
        lo, hi = map(int, a.rows.split(":")) if a.rows else (0, len(rows))
        rows = [r for r in rows if lo <= int(r[0]) < hi and (not a.distinct or r[3] == "1")]
        ps, pidx = [(r[4], f"pool story {r[1]}") for r in rows], [int(r[0]) for r in rows]
    t0, n_tok = time.time(), 0
    with open(os.path.join(a.out, f"{a.arm}.jsonl"), "w") as f:
        for i, (text, what) in enumerate(ps):
            for k in range(a.seeds):
                seed = a.seed0 + k
                pi = pidx[i] if pidx else i
                r = generate(model, text, seed, pi, pol)
                n_tok += sum(len(x) + 1 for x in r["gen"])
                f.write(json.dumps({"arm": a.arm, "prompt_index": pi, "prompt_text": text, "tests": what, "seed": seed,
                                    **r}) + "\n")
    wall = time.time() - t0
    import hashlib
    files = [v for v in pol.values() if isinstance(v, str) and os.path.isfile(os.path.join(ROOT, v))]
    files += [x for v in pol.values() if isinstance(v, list) for x in v if isinstance(x, str) and os.path.isfile(os.path.join(ROOT, x))]
    if pol.get("lm"):  # the sentence model's tables and readout, and the INT block's fixed standardisation
        base = pol["lm"].split("+")[0]
        files += [f for f in (f"runs/explore/gen003-{base}.npy", f"runs/explore/gen003-{pol['lm']}-W.npy", "runs/explore/coop100k-FR-p.npy",
                              "runs/explore/coop100k-FR-W.npy", "runs/explore/blk001-norm.npz") if os.path.isfile(os.path.join(ROOT, f))]
    if a.prompt_file:
        files.append(os.path.abspath(a.prompt_file))
    arts = {f: hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest() for f in sorted(set(files))}
    meta = {"arm": a.arm, "policy": pol, "artifacts": arts, "prompt_file": a.prompt_file, "rows": a.rows, "distinct": a.distinct, "story_params": model.m.story()["params"] if model.m.story() else None, "checkpoint": pol["model"], "checkpoint_id": model.m.id,
            "engine_module": qlm.__file__, "engine_revision": os.environ.get("QLM_ENGINE_REV"),
            "research_revision": git_rev(ROOT), "prompts": a.prompt or a.prompts, "dev0": a.dev0, "n_prompts": len(ps), "seeds": a.seeds,
            "seed0": a.seed0, "length_rule": {"min_words": MIN_WORDS, "max_words": MAX_WORDS, "max_sentences": MAX_SENT,
                                              "sentence_cap": SENT_CAP},
            "generated_tokens": n_tok, "wall_s": round(wall, 2), "tokens_per_s": round(n_tok / wall, 1),
            "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 3)}
    json.dump(meta, open(os.path.join(a.out, f"{a.arm}.meta.json"), "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
