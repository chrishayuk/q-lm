"""QLM-GENERATION-001 (docs/qlm-generation-001-protocol.md): generation from Q-LM's attention
arms and the one-block transformer references, under identical prompts and sampling, scored by
fixed judges.

    .venv-gpt2/bin/python -u v6/gen001.py qual     # reproduction checks (section 4); no generation
    .venv-gpt2/bin/python -u v6/gen001.py gen      # section 2, after the protocol is frozen
    .venv-gpt2/bin/python -u v6/gen001.py score    # sections 3 and 5

One CPU thread (the host's LEARNING-CURVE-001 work has priority); transformers on MPS. Steps
heavier than a few seconds log their UTC start and end to docs/tables/gen001.log.
Prototype status: comparator or judge (neural, evaluation only); GENERATION-001: Q-LM generation and transformer
references, fixed judges; uses qlm-cli::block (CLI `qlm block`).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"

import json, math, random, subprocess, sys, time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
DIR = "data-ts"
QLM = os.environ.get("QLM_BIN", os.path.expanduser("~/chris-source/qlm/target/release/qlm"))
LOG = "docs/tables/gen001.log"
OUT = "docs/stories/gen001"
CAP, PROMPT_LEN, N_PROMPTS, PER_PROMPT, N_EMPTY = 40, 3, 100, 4, 100
SEED_P, SEED_E = 1000, 9000
device = "mps" if torch.backends.mps.is_available() else "cpu"

QLM_ARMS = {
    "U": "ckpt/fblock-F1-100k-att-uniformU",
    "B": "ckpt/fblock-F1-100k-att-learnB",
    "BC": "ckpt/fblock-F1-100k-att-learnBC",
}
# Amendment 1 (docs/qlm-generation-001-protocol.md, Amendments): U replaced by the refit-matched
# U-100k (three extra readout refits, attention uniform); everything else unchanged and reused.
AMEND = os.environ.get("AMEND") in ("1", "2")
DAY = os.environ.get("AMEND") == "2"  # EXPLORATORY daytime programme 2026-12-01 (not a registered amendment)
REGEN = {"U"}
if AMEND:
    QLM_ARMS["U"] = "ckpt/fblock-F1-100k-att-uniformU-refit3"
    OUT, LOG = "docs/stories/gen001-amend1", "docs/tables/gen001-amend1.log"
if DAY:
    # the penalised-readout 100k models (v6/day100k.py, checkpointed by v6/derive_day.py) replace each Q-LM arm
    # that has one; arms without one keep their gen001 / Amendment 1 checkpoint and reuse its outputs byte for byte
    REGEN = set()
    for _arm, _ck in (("U", "ckpt/day-100k-U-pen"), ("B", "ckpt/day-100k-B-pen"), ("BC", "ckpt/day-100k-BC-pen")):
        if os.path.exists(_ck):
            QLM_ARMS[_arm] = _ck
            REGEN.add(_arm)
    OUT, LOG = "docs/stories/gen-day-2026-12-01", "docs/tables/gen-day-2026-12-01.log"
TF_ARMS = {f"TF-ATT-1-s{s}": (f"llama-L1-nomlp-H1-sel-100000-s{s}", 1, 1, "mlp") for s in (1, 2, 3)}
TF_ARMS |= {f"TF-ATT-4-s{s}": (f"llama-L1-nomlp-sel-100000-s{s}", 1, 4, "mlp") for s in (1, 2, 3)}
JUDGE = ("llama-100000-s1", 4, 4, "")  # J1
UNI = "UNI"  # floor: v6/fblock.py's reference unigram, (n_c + 0.5) / (N + 0.5 V1) over train.txt[:100000], END included
J1_LEN = 10  # length-matched J1: the first 10 continuation tokens (END excluded)


def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def read(path):
    with open(path) as f:
        return [line.rstrip("\n").split("\t")[-1].split() for line in f if line.strip()]


# --- the transformer, as transformer/train.py builds it (llama arm) -------------------------------
vocab = ["<PAD>", "<S>", "END"] + [w for w in open(f"{DIR}/vocab.txt").read().split() if w != "END"]
index = {w: i for i, w in enumerate(vocab)}
PAD, BOS, EOS = 0, 1, 2


class _ZeroMLP(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


class TF(nn.Module):
    def __init__(self, layers, heads, ablate, d=128, max_len=256):
        super().__init__()
        from transformers import LlamaConfig, LlamaForCausalLM

        cfg = LlamaConfig(
            vocab_size=len(vocab), hidden_size=d, intermediate_size=4 * d, num_hidden_layers=layers,
            num_attention_heads=heads, num_key_value_heads=heads, max_position_embeddings=max_len,
            tie_word_embeddings=True, attention_dropout=0.0, bos_token_id=BOS, eos_token_id=EOS,
            pad_token_id=PAD,
        )
        self.hf = LlamaForCausalLM(cfg)
        if ablate == "mlp":
            for layer in self.hf.model.layers:
                layer.mlp = _ZeroMLP()

    def forward(self, ids):
        return self.hf(input_ids=ids).logits


def load_tf(spec):
    name, layers, heads, ablate = spec
    m = TF(layers, heads, ablate)
    m.load_state_dict(torch.load(f"{DIR}/{name}.pt", map_location="cpu"), strict=True)
    return m.to(device).eval()


def predict(model, x):
    logits = model(x)
    logits[..., PAD] = float("-inf")
    logits[..., BOS] = float("-inf")
    return logits


def tf_token_bits(model, sents, prefix_lens=None):
    """log2 cost of every token after the prefix (END included), per sentence, in order."""
    out = []
    with torch.no_grad():
        for i in range(0, len(sents), 256):
            chunk = sents[i:i + 256]
            seqs = [[BOS] + [index[w] for w in s] + [EOS] for s in chunk]
            L = max(len(s) for s in seqs)
            ids = torch.tensor([s + [PAD] * (L - len(s)) for s in seqs], device=device)
            x, y = ids[:, :-1], ids[:, 1:]
            lp = F.log_softmax(predict(model, x).float().cpu().double(), -1).gather(-1, y.cpu().unsqueeze(-1)).squeeze(-1)
            for k, (row, yy) in enumerate(zip(lp.numpy(), y.cpu().numpy())):
                b = -row[yy != PAD] / math.log(2)
                skip = prefix_lens[i + k] if prefix_lens else 0
                out.append(b[skip:])
    return out


# --- prompts --------------------------------------------------------------------------------------
def prompts():
    dev = read(f"{DIR}/dev.txt")[:1000]
    return [s[:PROMPT_LEN] for s in dev if len(s) >= 8][:N_PROMPTS]


def unigram():
    """(words, probabilities): every class the transformers can emit after the start (words and END)."""
    words = vocab[3:] + ["END"]
    pos = {w: i for i, w in enumerate(words)}
    n = np.zeros(len(words))
    for s in read(f"{DIR}/train.txt")[:100000]:
        for w in s + ["END"]:
            n[pos[w]] += 1
    return words, (n + 0.5) / (n.sum() + 0.5 * len(words))


def uni_generate(words, p, n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        cont, stop = [], "cap"
        while len(cont) < CAP:
            w = words[int(rng.choice(len(words), p=p))]
            if w == "END":
                stop = "end"
                break
            cont.append(w)
        rows.append((cont, stop))
    return rows


# --- qualification (section 4) --------------------------------------------------------------------
def qual():
    sel = read(f"{DIR}/dev.txt")[1000:3000]
    ok = True
    for arm, spec in TF_ARMS.items():
        t0 = time.time()
        m = load_tf(spec)
        got = np.concatenate(tf_token_bits(m, sel))
        ref = -np.load(f"{DIR}/{spec[0]}.tok.npy")
        gm, gx = abs(got.mean() - ref.mean()), float(np.abs(got - ref).max())
        good = len(got) == len(ref) and gm < 1e-4 and gx < 1e-3
        ok &= good
        log(f"qual {arm}: select {got.mean():.6f} vs recorded {ref.mean():.6f}; mean gap {gm:.1e}, max {gx:.1e}; "
            f"{'PASS' if good else 'FAIL'} ({time.time() - t0:.0f}s, {device})")
    t0 = time.time()
    j = load_tf(JUDGE)
    dev = read(f"{DIR}/dev.txt")
    got = np.concatenate(tf_token_bits(j, dev)).mean()
    rec = float(open(f"{DIR}/{JUDGE[0]}.bits").read().split()[0])
    good = abs(got - rec) < 1e-4
    ok &= good
    log(f"qual J1 {JUDGE[0]}: held {got:.6f} vs recorded {rec:.6f}; {'PASS' if good else 'FAIL'} ({time.time() - t0:.0f}s)")
    log(f"qualification {'PASSED' if ok else 'FAILED'}")
    return ok


# --- generation (section 2) -----------------------------------------------------------------------
def qlm_generate(ck, prompt, n, seed):
    args = [QLM, "block", "generate", ck, "--samples", str(n), "--seed", str(seed), "--max", str(len(prompt) + CAP)]
    if prompt:
        args += ["--prompt", " ".join(prompt)]
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(out) == n
    rows = []
    for line in out:
        toks = line.split()
        assert toks[:len(prompt)] == prompt, (toks, prompt)
        cont = toks[len(prompt):]
        rows.append((cont, "cap" if len(cont) >= CAP else "end"))
    return rows


def tf_generate(model, prompt, n, seed):
    gen = torch.Generator().manual_seed(seed)
    rows = []
    with torch.no_grad():
        for _ in range(n):
            ids = [BOS] + [index[w] for w in prompt]
            cont, stop = [], "cap"
            while len(cont) < CAP:
                logits = predict(model, torch.tensor([ids], device=device))[0, -1].float().cpu()
                nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=gen).item()
                if nxt == EOS:
                    stop = "end"
                    break
                ids.append(nxt)
                cont.append(vocab[nxt])
            rows.append((cont, stop))
    return rows


def write(arm, kind, recs):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{arm}-{kind}.txt", "w") as f, open(f"{OUT}/{arm}-{kind}.meta.jsonl", "w") as mf:
        for r in recs:
            f.write(" ".join(r["prompt"] + r["cont"]) + "\n")
            mf.write(json.dumps({k: r[k] for k in ("prompt_index", "seed", "tokens", "stopped")}) + "\n")


def generate():
    P = prompts()
    assert len(P) == N_PROMPTS
    if AMEND:  # every arm but U is unchanged: reuse its recorded outputs byte for byte
        import shutil
        os.makedirs(OUT, exist_ok=True)
        for src in (("docs/stories/gen001",) if not DAY else ("docs/stories/gen001", "docs/stories/gen001-amend1")):
            for fn in os.listdir(src):
                if fn.split("-")[0] not in REGEN and fn.endswith((".txt", ".jsonl")) and not fn.startswith("blind"):
                    shutil.copyfile(f"{src}/{fn}", f"{OUT}/{fn}")
    for arm, ck in QLM_ARMS.items():
        if AMEND and arm not in REGEN:
            continue
        t0 = time.time()
        for kind, plist, n, seeds in (("P", P, PER_PROMPT, [SEED_P + i for i in range(len(P))]), ("E", [[]], N_EMPTY, [SEED_E])):
            recs = []
            for i, (pr, sd) in enumerate(zip(plist, seeds)):
                for cont, stop in qlm_generate(ck, pr, n, sd):
                    recs.append({"prompt_index": i, "seed": sd, "prompt": pr, "cont": cont, "tokens": len(cont), "stopped": stop})
            write(arm, kind, recs)
        log(f"gen {arm}: {time.time() - t0:.0f}s")
    t0 = time.time()
    if AMEND:
        return
    words, pu = unigram()
    for kind, plist, n, seeds in (("P", P, PER_PROMPT, [SEED_P + i for i in range(len(P))]), ("E", [[]], N_EMPTY, [SEED_E])):
        recs = []
        for i, (pr, sd) in enumerate(zip(plist, seeds)):
            for cont, stop in uni_generate(words, pu, n, sd):
                recs.append({"prompt_index": i, "seed": sd, "prompt": pr, "cont": cont, "tokens": len(cont), "stopped": stop})
        write(UNI, kind, recs)
    log(f"gen {UNI}: {time.time() - t0:.0f}s")
    for arm, spec in TF_ARMS.items():
        t0 = time.time()
        m = load_tf(spec)
        for kind, plist, n, seeds in (("P", P, PER_PROMPT, [SEED_P + i for i in range(len(P))]), ("E", [[]], N_EMPTY, [SEED_E])):
            recs = []
            for i, (pr, sd) in enumerate(zip(plist, seeds)):
                for cont, stop in tf_generate(m, pr, n, sd):
                    recs.append({"prompt_index": i, "seed": sd, "prompt": pr, "cont": cont, "tokens": len(cont), "stopped": stop})
            write(arm, kind, recs)
        log(f"gen {arm}: {time.time() - t0:.0f}s on {device}")


# --- scoring (sections 3 and 5) -------------------------------------------------------------------
def load(arm, kind):
    lines = open(f"{OUT}/{arm}-{kind}.txt").read().splitlines()
    meta = [json.loads(x) for x in open(f"{OUT}/{arm}-{kind}.meta.jsonl")]
    recs = []
    for line, m in zip(lines, meta):
        toks = line.split()
        k = len(toks) - m["tokens"]
        recs.append(dict(m, prompt=toks[:k], cont=toks[k:]))
    return recs


def cont_costs(per, recs):
    """(bits, tokens) of each continuation from per-sentence costs over prompt + continuation + END
    (prompt already dropped): END counted only when it was generated."""
    return [(float(b.sum() if r["stopped"] == "end" else b[:-1].sum()), len(r["cont"]) + (r["stopped"] == "end"))
            for b, r in zip(per, recs)]


def j1_costs(judge, recs):
    """J1: per-token log2 costs of each continuation given its prompt (END last)."""
    return tf_token_bits(judge, [r["prompt"] + r["cont"] for r in recs], [len(r["prompt"]) for r in recs])


def j1_bits(per, recs):
    return cont_costs(per, recs)


def j1_len(per, recs):
    """Length-matched J1: the first J1_LEN continuation tokens, END excluded."""
    return [(float(b[:min(J1_LEN, len(r["cont"]))].sum()), min(J1_LEN, len(r["cont"]))) for b, r in zip(per, recs)]


def self_bits(arm, recs):
    """Each arm's own log2 cost of its continuations given their prompts."""
    if arm in QLM_ARMS:
        tmp = f"{OUT}/.self-{arm}"
        with open(f"{tmp}.txt", "w") as f:
            f.write("".join(" ".join(r["prompt"] + r["cont"]) + "\n" for r in recs))
        subprocess.run([QLM, "block", "score", QLM_ARMS[arm], f"{tmp}.txt", "--tokens", f"{tmp}.tok"], check=True, capture_output=True)
        flat = np.loadtxt(f"{tmp}.tok")
        os.remove(f"{tmp}.txt"); os.remove(f"{tmp}.tok")
        per, k = [], 0
        for r in recs:
            n = len(r["prompt"]) + len(r["cont"]) + 1
            per.append(flat[k + len(r["prompt"]):k + n])
            k += n
        assert k == len(flat)
    elif arm == UNI:
        words, p = unigram()
        lp = {w: -math.log2(x) for w, x in zip(words, p)}
        per = [np.array([lp[w] for w in r["cont"]] + [lp["END"]]) for r in recs]
    else:
        per = tf_token_bits(load_tf(TF_ARMS[arm]), [r["prompt"] + r["cont"] for r in recs], [len(r["prompt"]) for r in recs])
    return cont_costs(per, recs)


def j2_bits(gpt, tok, recs):
    """J2: GPT-2 small, bits per word of the continuation given the prompt (END not scored)."""
    res = []
    with torch.no_grad():
        for r in recs:
            ctx = [tok.bos_token_id] + (tok.encode(" ".join(r["prompt"])) if r["prompt"] else [])
            cont = tok.encode((" " if r["prompt"] else "") + " ".join(r["cont"])) if r["cont"] else []
            if not cont:
                res.append((0.0, 0))
                continue
            ids = torch.tensor([ctx + cont], device=device)
            lp = F.log_softmax(gpt(ids).logits[0, :-1].float().cpu().double(), -1)
            tgt = ids[0, 1:].cpu()
            b = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[len(ctx) - 1:] / math.log(2)
            res.append((float(b.sum()), len(r["cont"])))
    return res


def ngrams(t, n):
    return [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]


def text_stats(recs):
    toks = [w for r in recs for w in r["cont"]]
    bi = [g for r in recs for g in ngrams(r["cont"], 2)]
    rep = sum(len(ngrams(r["cont"], 2)) - len(set(ngrams(r["cont"], 2))) for r in recs)
    return {
        "continuations": len(recs),
        "tokens": len(toks),
        "mean_length": len(toks) / len(recs),
        "end_rate": sum(r["stopped"] == "end" for r in recs) / len(recs),
        "distinct_1": len(set(toks)) / max(len(toks), 1),
        "distinct_2": len(set(bi)) / max(len(bi), 1),
        "repeated_bigram_rate": rep / max(len(bi), 1),
        "unk_rate": toks.count("<unk>") / max(len(toks), 1),
    }


def by_prompt(recs, scores, n_prompts):
    b, t = np.zeros(n_prompts), np.zeros(n_prompts)
    for r, (bits, n) in zip(recs, scores):
        b[r["prompt_index"]] += bits
        t[r["prompt_index"]] += n
    return b, t


def ratio_boot(a, b, rng, reps=10000):
    """Paired bootstrap over prompts of (Σ bits / Σ tokens) for a minus the same for b."""
    (ba, ta), (bb, tb) = a, b
    n = len(ba)
    idx = rng.integers(0, n, size=(reps, n))
    d = ba[idx].sum(1) / ta[idx].sum(1) - bb[idx].sum(1) / tb[idx].sum(1)
    point = ba.sum() / ta.sum() - bb.sum() / tb.sum()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def score():
    arms = list(QLM_ARMS) + list(TF_ARMS) + [UNI]
    t0 = time.time()
    judge = load_tf(JUDGE)
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    gtok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    gpt = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").to(device).eval()
    res = {"arms": {}, "readings": {}}
    agg = {}
    for arm in arms:
        res["arms"][arm] = {}
        for kind in ("P", "E"):
            recs = load(arm, kind)
            jc = j1_costs(judge, recs)
            s1, s1l, s2, ss = j1_bits(jc, recs), j1_len(jc, recs), j2_bits(gpt, gtok, recs), self_bits(arm, recs)
            np_ = N_PROMPTS if kind == "P" else 1
            agg[(arm, kind, "J1")] = by_prompt(recs, s1, np_)
            agg[(arm, kind, "J1-10")] = by_prompt(recs, s1l, np_)
            agg[(arm, kind, "J2")] = by_prompt(recs, s2, np_)
            rate = lambda sc: sum(b for b, _ in sc) / max(sum(n for _, n in sc), 1)  # noqa: E731
            res["arms"][arm][kind] = dict(text_stats(recs), J1_bits_per_token=rate(s1), J1_first10_bits_per_token=rate(s1l),
                                          J2_bits_per_word=rate(s2), self_bits_per_token=rate(ss))
    log(f"score: judged {len(arms)} arms ({time.time() - t0:.0f}s)")

    def pooled(names, kind, j):
        return tuple(sum(agg[(a, kind, j)][k] for a in names) for k in (0, 1))

    tf1 = [a for a in TF_ARMS if a.startswith("TF-ATT-1")]
    tf4 = [a for a in TF_ARMS if a.startswith("TF-ATT-4")]
    group = {"U": ["U"], "B": ["B"], "BC": ["BC"], "TF-ATT-1": tf1, "TF-ATT-4": tf4, UNI: [UNI]}
    rng = np.random.default_rng(0)
    contrasts = [("BC", "U"), ("B", "U"), ("BC", "B"), ("BC", "TF-ATT-1")] + [("BC", s) for s in tf1]
    for j in ("J1", "J2", "J1-10"):
        for a, b in contrasts:
            ga, gb = group.get(a, [a]), group.get(b, [b])
            pt, lo, hi = ratio_boot(pooled(ga, "P", j), pooled(gb, "P", j), rng)
            key = f"{a} - {b} ({j}, P)"
            counts = j == "J1" and (lo > 0 or hi < 0) and abs(pt) >= 0.05
            res["readings"][key] = {"diff": pt, "ci95": [lo, hi], "counts": bool(counts)}
            log(f"{key}: {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]{' counts' if counts else ''}")
        if j == "J1-10":
            continue
        for a, b in contrasts[:4]:
            ga, gb = group.get(a, [a]), group.get(b, [b])
            pa, pb = pooled(ga, "E", j), pooled(gb, "E", j)
            res["readings"][f"{a} - {b} ({j}, E)"] = {"diff": float(pa[0].sum() / pa[1].sum() - pb[0].sum() / pb[1].sum())}
    # BC - TF-ATT-1 counts only if J1 and J2 agree in sign (registered: judge bias)
    k1, k2 = res["readings"]["BC - TF-ATT-1 (J1, P)"], res["readings"]["BC - TF-ATT-1 (J2, P)"]
    k1["counts"] = bool(k1["counts"] and np.sign(k1["diff"]) == np.sign(k2["diff"]))
    k1["judges_agree_in_sign"] = bool(np.sign(k1["diff"]) == np.sign(k2["diff"]))
    # the unigram floor on the judge scales
    for j in ("J1", "J2"):
        res["readings"][f"floor {UNI} ({j}, P)"] = float((lambda p: p[0].sum() / p[1].sum())(pooled([UNI], "P", j)))
    # ordering (reading 4)
    select = {"U": 4.7547 if AMEND else 4.8069, "B": 4.6790, "BC": 4.6474, "TF-ATT-1": 4.472, "TF-ATT-4": 4.176}
    if DAY:
        res["day_arms"] = {a: QLM_ARMS[a] for a in QLM_ARMS}
        for a in REGEN:
            select[a] = json.load(open("docs/tables/day100k-ckpts.json"))[QLM_ARMS[a]]["select"]
    j1 = {g: (lambda p: p[0].sum() / p[1].sum())(pooled(n, "P", "J1")) for g, n in group.items() if g != UNI}
    rs = np.argsort(np.argsort([select[g] for g in j1])), np.argsort(np.argsort([j1[g] for g in j1]))  # the five arms; UNI is a floor, not ranked
    d2 = float(((rs[0] - rs[1]) ** 2).sum())
    res["readings"]["ordering"] = {"select": select, "J1": j1, "spearman": 1 - 6 * d2 / (5 * (25 - 1))}
    # guard (section 5)
    for a, b in contrasts[:4]:
        sa = [res["arms"][x]["P"] for x in group[a]]
        sb = [res["arms"][x]["P"] for x in group[b]]
        dd2 = np.mean([s["distinct_2"] for s in sa]) - np.mean([s["distinct_2"] for s in sb])
        dend = np.mean([s["end_rate"] for s in sa]) - np.mean([s["end_rate"] for s in sb])
        res["readings"][f"{a} - {b} (J1, P)"]["guard"] = {"distinct_2": float(dd2), "end_rate": float(dend),
                                                          "degenerate": bool(dd2 < -0.05 or dend < -0.10)}
    # blind reading set
    rb = random.Random(42)
    blind = []
    for g in ("U", "B", "BC", "TF-ATT-1-s1", "TF-ATT-4-s1"):
        recs = load(g, "P")
        for r in rb.sample(recs, 20):
            blind.append((g, " ".join(r["prompt"]) + " | " + " ".join(r["cont"])))
    rb.shuffle(blind)
    with open(f"{OUT}/blind.txt", "w") as f:
        f.write("".join(f"{i + 1:3d}. {t}\n" for i, (_, t) in enumerate(blind)))
    json.dump({str(i + 1): g for i, (g, _) in enumerate(blind)}, open(f"{OUT}/blind-key.json", "w"), indent=0)
    json.dump(res, open("docs/tables/gen-day-2026-12-01.json" if DAY else "docs/tables/gen001-amend1.json" if AMEND else "docs/tables/gen001.json", "w"), indent=1)
    log("score: done")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "qual":
        sys.exit(0 if qual() else 1)
    elif cmd == "gen":
        assert "**Status:** frozen" in open("docs/qlm-generation-001-protocol.md").read(), "freeze the protocol first"
        generate()
    elif cmd == "score":
        score()
    else:
        sys.exit(__doc__)
