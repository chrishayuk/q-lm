"""ORACLE-GEN (2026-12-08 night): does QLM generate better continuations than it knows how to select?

Prompts: fresh dev stories from dev lines 13000-13958 (untouched by earlier experiments), >= 5 sentences, every word in
the vocabulary. Prompt = true sentences 1-2; a continuation is 3 generated sentences (END ends a sentence; cap 40).
Arms, each with the same K samples per prompt under the same decoding rule (T 0.7, top-k 20; common seeds):
  qlm  dv3c through the engine's story session (engine_candidate.CandidateBackend)
  tf   the matched transformer (STORY=1 checkpoint: START before every sentence, END never an input; EVALUATION ONLY)
Per candidate: the arm's own log-probability (conditional on the prompt), the same continuation's log-probability with
no prompt (for a document-conditioned score: cond - uncond), length, repeated-trigram rate, prompt-name reuse.
Writes one JSON line per (story, arm, sample). Judges are a separate stage (judge.py, evaluation only).
    python3 gen.py qlm OUT_QLM.jsonl N K                  (system Python with qlm: chooses the prompts)
    .venv-gpt2/bin/python gen.py tf OUT_TF.jsonl OUT_QLM.jsonl K   (the same prompts, read from the qlm output)"""
import json, os, re, sys
import numpy as np

ARCH = os.path.expanduser("~/chris-source/esoteric/q-lm-arch")
QLM_ROOT = os.path.expanduser("~/chris-source/esoteric/q-lm")
TF_DIR = f"{QLM_ROOT}/data/ts/llama-L1-nomlp-story-b5-st5891-sel-100000-s1"
SPEC = "docs/tables/explore/candidates/dv3c-ro100k-engine.json"
ARM, OUT = sys.argv[1], os.path.abspath(sys.argv[2])
N_OR_SRC, K = sys.argv[3], int(sys.argv[4])
SRC = os.path.abspath(N_OR_SRC) if ARM == "tf" else None
LO, HI, CAP, NSENT = 13000, 13958, 40, 3
RULE = {"T": 0.7, "k": 20}

sys.path.insert(0, f"{ARCH}/v6")
os.chdir(ARCH)  # the candidate spec and data are relative to the research root (read only)
NAMES = set(json.load(open("data/ts/story001/lexicons.json"))["names"])


def stories():
    lines = open("data/ts/dev.txt").read().split("\n")[LO:HI]
    sid = [int(x) for x in open("data/ts/dev.txt.story")][LO:HI]
    out, cur, last, ok = [], [], None, True
    for l, s in zip(lines, sid):
        if s != last:
            if cur and ok:
                out.append(cur)
            cur, ok = [], True
        last = s
        ws = l.split()
        if not ws or not all(w in IX for w in ws):
            ok = False  # keep only stories whose every sentence is in the vocabulary
        cur.append(l)
    if cur and ok:
        out.append(cur)
    return [s for s in out if len(s) >= 5]


def pick(lp, u):
    z = lp / RULE["T"]
    kth = np.partition(z, -RULE["k"])[-RULE["k"]]
    z = np.where(z >= kth, z, -np.inf)
    p = np.exp(z - z.max()); p /= p.sum()
    return int(min(np.searchsorted(np.cumsum(p), u), len(p) - 1))


# ---- QLM (engine) ----
if ARM == "qlm":
    import engine_candidate as EC

    B = EC.CandidateBackend(SPEC)
    END, IX = B.END, B.model.index

def q_session(ctx):
    s = B.session(4000)
    for c in ctx:
        for w in c.split():
            s.push(IX[w])
        s.push(END)
    return s


def q_generate(prompt, rng):
    s = q_session(prompt); sents, lp_sum, n = [], 0.0, 0
    for _ in range(NSENT):
        out = []
        for i in range(CAP + 1):
            lp = np.asarray(s.next_log_probs(), dtype=float)
            t = END if i == CAP else pick(lp, rng.random())
            lp_sum += lp[t]; n += 1
            s.push(t)
            if t == END:
                break
            out.append(B.model.word(t))
        sents.append(" ".join(out))
    return sents, lp_sum, n


def q_score(ctx, sents):
    s = q_session(ctx); tot = 0.0
    for c in sents:
        for w in c.split() + [None]:
            t = END if w is None else IX[w]
            tot += float(np.asarray(s.next_log_probs())[t]); s.push(t)
    return tot


# ---- matched transformer (evaluation only) ----
if ARM == "tf":
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(TF_DIR); tfm = AutoModelForCausalLM.from_pretrained(TF_DIR).eval()
    for layer in tfm.model.layers:  # trained with the feed-forward ablated (as v6/pre01_tfm.py)
        torch.nn.init.zeros_(layer.mlp.down_proj.weight)
    VOC = tok.get_vocab(); INV = {i: w for w, i in VOC.items()}
    PAD, BOS, EOS = 0, 1, VOC["END"]
    MASK = [PAD, BOS] + ([VOC["<STORY_END>"]] if "<STORY_END>" in VOC else [])


def t_logp(x):
    with torch.no_grad():
        o = tfm(torch.tensor([x[-256:]])).logits[0, -1].float()
    o[MASK] = -1e9
    return torch.log_softmax(o, -1).numpy().astype(float)


def t_ctx(ctx):
    return [t for c in ctx for t in [BOS] + [VOC.get(w, PAD) for w in c.split()]] + [BOS]


def t_generate(prompt, rng):
    x = t_ctx(prompt); sents, lp_sum, n = [], 0.0, 0
    for _ in range(NSENT):
        out = []
        for i in range(CAP + 1):
            lp = t_logp(x)
            t = EOS if i == CAP else pick(lp, rng.random())
            lp_sum += lp[t]; n += 1
            if t == EOS:
                x.append(BOS); break
            x.append(t); out.append(INV[t])
        sents.append(" ".join(out))
    return sents, lp_sum, n


def t_score(ctx, sents):
    x = t_ctx(ctx); tot = 0.0
    for c in sents:
        for w in c.split() + [None]:
            t = EOS if w is None else VOC.get(w, PAD)
            if t != PAD:
                tot += float(t_logp(x)[t])
            x.append(BOS if t == EOS else t)
    return tot


def stats(prompt, sents):
    ws = " ".join(sents).split()
    tri = [tuple(ws[i:i + 3]) for i in range(len(ws) - 2)]
    pn = {w for c in prompt for w in c.split() if w in NAMES}
    return {"len": len(ws), "rep3": (1 - len(set(tri)) / len(tri)) if tri else 0.0,
            "names_kept": (len(pn & set(ws)) / len(pn)) if pn else None,
            "new_names": len({w for w in ws if w in NAMES} - pn), "empty": sum(1 for c in sents if not c)}


def main():
    if ARM == "qlm":
        S = [st for st in stories()][:int(N_OR_SRC)]
        prompts = [(st[:2], st[2:2 + NSENT]) for st in S]
        gen, score = q_generate, q_score
    else:
        rows = [json.loads(l) for l in open(SRC)]
        prompts = [(r["prompt"], r["gen"]) for r in rows if r["arm"] == "true"]
        gen, score = t_generate, t_score
    print(f"{len(prompts)} fresh stories (dev {LO}-{HI}); arm {ARM}; K={K}; rule {RULE}", flush=True)
    with open(OUT, "w") as f:
        for si, (prompt, true) in enumerate(prompts):
            if ARM == "qlm":
                f.write(json.dumps({"story": si, "arm": "true", "prompt": prompt, "gen": true, **stats(prompt, true)}) + "\n")
            for k in range(K):
                sents, lp, n = gen(prompt, np.random.default_rng([si, k, 7]))
                unc = score([], sents)
                f.write(json.dumps({"story": si, "arm": ARM, "k": k, "prompt": prompt, "gen": sents, "lp": lp,
                                    "ntok": n, "lp_uncond": unc, **stats(prompt, sents)}) + "\n")
            f.flush()
            print(f"story {si + 1}/{len(prompts)}", flush=True)


main()
