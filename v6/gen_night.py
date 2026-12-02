"""EXPLORATORY (overnight 2026-12-02, QLM-GENERATION-DIAGNOSTIC): matched sentence-continuation generation with
calibrated temperatures on BOTH sides. gen001's prompts (100 dev prompts x 4 continuations, seeds SEED_P + i), cap 40,
sampler: Q-LM through the engine (`qlm block generate`, checkpoints with W / T for temperature), transformers through
gen001.tf_generate's procedure with logits / T. T* for every model is fitted on dev 0-999 only
(Q-LM: v6/day_temp.py, v6/derive_bch40.py, v6/derive_ctx.py; transformers: v6/tf_temp.py).
Judges (evaluation only, never training): J1 = the 4-layer Llama llama-100000-s1 (bits per token of the continuation),
J2 = GPT-2 small (bits per word). Text statistics: distinct-2, mean length, END rate, and the share of continuations
that repeat a bigram. Readings: paired prompt bootstrap (gen001.ratio_boot, rng 0); TF arms pool their 3 seeds.
Usage: python3 v6/gen_night.py 100k|10k. Output docs/stories/gen-night-<cell>/ (with a blind set, key separate) and
docs/tables/gen-night-<cell>.json.
Prototype status: comparator or judge (neural, evaluation only); matched generation with calibrated temperatures;
transformers and judges; uses qlm-cli::block (CLI `qlm block`)."""
import json, os, random, shutil, sys, time

os.environ.setdefault("AMEND", "")
sys.modules["torchvision"] = None  # the global torchvision 0.21 does not match torch 2.14; transformers works without it
CELL = sys.argv[1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen001 as g  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

N = {"100k": 100000, "10k": 10000}[CELL]
g.OUT, g.LOG = f"docs/stories/gen-night-{CELL}", f"docs/tables/gen-night-{CELL}.log"
os.makedirs(g.OUT, exist_ok=True)
TT = json.load(open("docs/tables/explore/tf-temp.json"))["arms"]
if CELL == "100k":
    QLM = {"BCh40-T1": "ckpt/day-100k-BCh40-pen", "BCh40-Tc": "ckpt/day-100k-BCh40-pen-T",
           "H1@10-T1": "ckpt/ctx100k-H1@10", "H1@10-Tc": "ckpt/ctx100k-H1@10-T", "K2@10-T1": "ckpt/ctx100k-K2@10", "K2@10-Tc": "ckpt/ctx100k-K2@10-T"}
    REUSE = {"BC-T1": "docs/stories/gen001/BC", "BC-Tc": "docs/stories/gen-temp-2026-12-01/BC-Tc", "BCpen-Tc": "docs/stories/gen-temp-2026-12-01/BCpen-Tc"}
    REUSE |= {f"TF-ATT-{h}-T1-s{s}": f"docs/stories/gen001/TF-ATT-{h}-s{s}" for h in (1, 4) for s in (1, 2, 3)}
    TFNEW = {f"TF-ATT-{h}-Tc-s{s}": (h, s) for h in (1, 4) for s in (1, 2, 3)}
    PAIRS = [("BCh40-Tc", "BC-Tc"), ("BCh40-T1", "BC-T1"), ("BCh40-Tc", "BCh40-T1"), ("BCh40-Tc", "TF-ATT-1-Tc"), ("BCh40-Tc", "TF-ATT-4-Tc"),
             ("BC-Tc", "TF-ATT-1-Tc"), ("TF-ATT-1-Tc", "TF-ATT-1-T1"), ("TF-ATT-4-Tc", "TF-ATT-4-T1"), ("BCh40-T1", "TF-ATT-1-T1"),
             ("H1@10-Tc", "BCh40-Tc"), ("H1@10-Tc", "K2@10-Tc"), ("H1@10-Tc", "TF-ATT-1-Tc"), ("H1@10-T1", "TF-ATT-1-T1"), ("H1@10-Tc", "TF-ATT-4-Tc"),
             ("H1@10-T1", "K2@10-T1"), ("H1@10-Tc", "BC-Tc")]
    BLIND = ["H1@10-Tc", "BCh40-Tc", "BC-Tc", "TF-ATT-1-Tc-s1", "TF-ATT-4-Tc-s1"]
else:
    idx = json.load(open("docs/tables/ctx10k-ckpts.json"))
    QLM = {}
    for arm in os.environ.get("CTX_ARMS", "K0 H1@10 K2").split():
        QLM[f"{arm}-T1"] = "ckpt/" + os.path.basename(idx["checkpoints"][arm]["path"]) if "path" in idx["checkpoints"][arm] else f"ckpt/ctx10k-{arm}"
        QLM[f"{arm}-Tc"] = idx["temperature"][arm]["checkpoint"]
    REUSE = {}
    TFNEW = {f"TF-ATT-{h}-{t}-s{s}": (h, s) for h in (1, 4) for s in (1, 2, 3) for t in ("T1", "Tc")}
    have = set(QLM)
    PAIRS = [(a, b) for a, b in (("H1@10-Tc", "K0-Tc"), ("H1@10-Tc", "K2-Tc"), ("K2-Tc", "K0-Tc"), ("H1@10-Tc", "TF-ATT-4-Tc"),
                                 ("H1@10-Tc", "TF-ATT-1-Tc"), ("K0-Tc", "TF-ATT-4-Tc"), ("H1@10-T1", "H1@10-Tc"), ("TF-ATT-1-Tc", "TF-ATT-1-T1"),
                                 ("TF-ATT-4-Tc", "TF-ATT-4-T1"),
                                 ("H1@10-Tc", "K2@10-Tc"), ("H1@10-T1", "K2@10-T1"), ("H1@10-T1", "TF-ATT-4-T1"), ("H1@10-T1", "TF-ATT-1-T1"),
                                 ("K0-T1", "TF-ATT-4-T1"), ("H1@10-Tc", "TF-ATT-4-T1"))
             if all((x in have) or x.startswith("TF") for x in (a, b))]
    BLIND = [a for a in ("H1@10-Tc", "K2@10-Tc", "K0-Tc") if a in have] + ["TF-ATT-1-Tc-s1", "TF-ATT-4-Tc-s1"]
for a, src in REUSE.items():
    for ext in ("-P.txt", "-P.meta.jsonl"):
        shutil.copyfile(src + ext, f"{g.OUT}/{a}{ext}")
P = g.prompts()


def tf_generate_T(model, prompt, n, seed, T):
    gen = torch.Generator().manual_seed(seed)
    rows = []
    with torch.no_grad():
        for _ in range(n):
            ids = [g.BOS] + [g.index[w] for w in prompt]
            cont, stop = [], "cap"
            while len(cont) < g.CAP:
                logits = g.predict(model, torch.tensor([ids], device=g.device))[0, -1].float().cpu()
                nxt = torch.multinomial(F.softmax(logits / T, -1), 1, generator=gen).item()
                if nxt == g.EOS:
                    stop = "end"
                    break
                ids.append(nxt)
                cont.append(g.vocab[nxt])
            rows.append((cont, stop))
    return rows


temps = {}
for a, ck in QLM.items():
    if os.path.exists(f"{g.OUT}/{a}-P.txt"):
        continue
    t0, recs = time.time(), []
    for i, pr in enumerate(P):
        sd = g.SEED_P + i
        for cont, stop in g.qlm_generate(ck, pr, g.PER_PROMPT, sd):
            recs.append({"prompt_index": i, "seed": sd, "prompt": pr, "cont": cont, "tokens": len(cont), "stopped": stop})
    g.write(a, "P", recs)
    g.log(f"gen {a} ({ck}): {time.time() - t0:.0f}s")
for a, (h, s) in TFNEW.items():
    name = f"llama-L1-nomlp{'-H1' if h == 1 else ''}-sel-{N}-s{s}"
    T = TT[f"TF-ATT-{h} {N} s{s}"]["T_star"] if "-Tc-" in a else 1.0
    temps[a] = T
    if os.path.exists(f"{g.OUT}/{a}-P.txt"):
        continue
    m, t0, recs = g.load_tf((name, 1, h, "mlp")), time.time(), []
    for i, pr in enumerate(P):
        sd = g.SEED_P + i
        for cont, stop in tf_generate_T(m, pr, g.PER_PROMPT, sd, T):
            recs.append({"prompt_index": i, "seed": sd, "prompt": pr, "cont": cont, "tokens": len(cont), "stopped": stop})
    g.write(a, "P", recs)
    g.log(f"gen {a} ({name}, T {T:.4f}): {time.time() - t0:.0f}s on {g.device}")
judge = g.load_tf(g.JUDGE)
from transformers import GPT2LMHeadModel, GPT2TokenizerFast  # noqa: E402

gtok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
gpt = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").to(g.device).eval()
arms = list(QLM) + list(REUSE) + list(TFNEW)
agg, res = {}, {"note": __doc__.split("\n")[0], "cell": CELL, "arms": {}, "readings": {}, "checkpoints": QLM, "tf_temperatures": temps}
for a in arms:
    recs = g.load(a, "P")
    jc = g.j1_costs(judge, recs)
    s1, s2 = g.j1_bits(jc, recs), g.j2_bits(gpt, gtok, recs)
    for j, sc in (("J1", s1), ("J2", s2)):
        agg[(a, j)] = g.by_prompt(recs, sc, g.N_PROMPTS)
    rate = lambda sc: sum(b for b, _ in sc) / max(sum(n for _, n in sc), 1)  # noqa: E731
    rep = float(np.mean([len(set(zip(r["cont"], r["cont"][1:]))) < max(len(r["cont"]) - 1, 0) for r in recs]))
    endr = float(np.mean([r.get("stopped", "end") == "end" for r in recs])) if "stopped" in recs[0] else None
    res["arms"][a] = dict(g.text_stats(recs), J1_bits_per_token=rate(s1), J2_bits_per_word=rate(s2), repeats_a_bigram=rep, end_rate=endr)
    g.log(f"{a}: J1 {rate(s1):.3f}; J2 {rate(s2):.3f}; distinct-2 {res['arms'][a]['distinct_2']:.3f}; mean length {res['arms'][a]['mean_length']:.2f}; repeats a bigram {rep:.3f}")


def grp(x):
    if x.startswith("TF-ATT-") and "-s" not in x[8:]:
        return [f"{x}-s{s}" for s in (1, 2, 3)]
    return [x]


pooled = lambda names, j: tuple(sum(agg[(a, j)][k] for a in names) for k in (0, 1))  # noqa: E731
rng = np.random.default_rng(0)
for j in ("J1", "J2"):
    for a, b in PAIRS:
        pt, lo, hi = g.ratio_boot(pooled(grp(a), j), pooled(grp(b), j), rng)
        res["readings"][f"{a} - {b} ({j})"] = {"diff": pt, "ci95": [lo, hi]}
        g.log(f"{a} - {b} ({j}): {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]")
rb = random.Random(42)
blind = []
for a in BLIND:
    for r in rb.sample(g.load(a, "P"), 12):
        blind.append((a, " ".join(r["prompt"]) + " | " + " ".join(r["cont"])))
rb.shuffle(blind)
open(f"{g.OUT}/blind.txt", "w").write("".join(f"{i + 1:3d}. {t}\n" for i, (_, t) in enumerate(blind)))
json.dump({str(i + 1): a for i, (a, _) in enumerate(blind)}, open(f"{g.OUT}/blind-key.json", "w"), indent=0)
json.dump(res, open(f"docs/tables/gen-night-{CELL}.json", "w"), indent=1)
g.log("done")
