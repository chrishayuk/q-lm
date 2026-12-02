"""EXPLORATORY (daytime 2026-12-01, workstream 6): the matched sampling control for the penalised 100k readouts.
gen001's prompts, seeds, sampler (qlm block generate), judges (J1: llama-100000-s1; J2: GPT-2 small) and readings,
for these arms (P set: 100 prompts x 4 continuations):
  BC-T1      historical early-stopped BC at temperature 1        (gen001's BC outputs, reused byte for byte)
  BCpen-T1   penalised BCh at temperature 1                      (gen-day's BC outputs, reused)
  BC-Tc      historical BC at its dev-fitted temperature T* 1.027 (ckpt/day-100k-histBC-T)
  BCpen-Tc   penalised BCh at its dev-fitted temperature T* 0.983 (ckpt/day-100k-BC-pen-T)
  Upen-Tc    penalised U at T* 0.982                              (ckpt/day-100k-U-pen-T)
  TF-ATT-1   seeds 1-3 at temperature 1                           (gen001's outputs, reused)
T* minimises dev 0-999 NLL (v6/day_temp.py). Readings: paired prompt bootstrap (gen001.ratio_boot, rng 0).
Output: docs/tables/gen-temp-2026-12-01.json; samples docs/stories/gen-temp-2026-12-01/ (with a blind set).
Prototype status: comparator or judge (neural, evaluation only); matched sampling control; judges J1 and J2; uses
qlm-cli::block (CLI `qlm block`)."""
import json, os, random, shutil, sys, time

os.environ.setdefault("AMEND", "")
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen001 as g  # noqa: E402
import numpy as np  # noqa: E402

g.OUT, g.LOG = "docs/stories/gen-temp-2026-12-01", "docs/tables/gen-temp-2026-12-01.log"
os.makedirs(g.OUT, exist_ok=True)
NEW = {"BC-Tc": "ckpt/day-100k-histBC-T", "BCpen-Tc": "ckpt/day-100k-BC-pen-T", "Upen-Tc": "ckpt/day-100k-U-pen-T"}
REUSE = {"BC-T1": "docs/stories/gen001/BC", "BCpen-T1": "docs/stories/gen-day-2026-12-01/BC"}
REUSE |= {f"TF-ATT-1-s{s}": f"docs/stories/gen001/TF-ATT-1-s{s}" for s in (1, 2, 3)}
for a, src in REUSE.items():
    for ext in ("-P.txt", "-P.meta.jsonl"):
        shutil.copyfile(src + ext, f"{g.OUT}/{a}{ext}")
P = g.prompts()
for a, ck in NEW.items():
    t0 = time.time()
    recs = []
    for i, (pr, sd) in enumerate(zip(P, [g.SEED_P + i for i in range(len(P))])):
        for cont, stop in g.qlm_generate(ck, pr, g.PER_PROMPT, sd):
            recs.append({"prompt_index": i, "seed": sd, "prompt": pr, "cont": cont, "tokens": len(cont), "stopped": stop})
    g.write(a, "P", recs)
    g.log(f"gen {a} ({ck}): {time.time() - t0:.0f}s")
judge = g.load_tf(g.JUDGE)
from transformers import GPT2LMHeadModel, GPT2TokenizerFast  # noqa: E402

gtok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
gpt = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").to(g.device).eval()
arms = list(NEW) + list(REUSE)
agg, res = {}, {"note": __doc__.split("\n")[0], "arms": {}, "readings": {}, "checkpoints": NEW}
for a in arms:
    recs = g.load(a, "P")
    jc = g.j1_costs(judge, recs)
    s1, s1l, s2 = g.j1_bits(jc, recs), g.j1_len(jc, recs), g.j2_bits(gpt, gtok, recs)
    for j, sc in (("J1", s1), ("J1-10", s1l), ("J2", s2)):
        agg[(a, j)] = g.by_prompt(recs, sc, g.N_PROMPTS)
    rate = lambda sc: sum(b for b, _ in sc) / max(sum(n for _, n in sc), 1)  # noqa: E731
    res["arms"][a] = dict(g.text_stats(recs), J1_bits_per_token=rate(s1), J1_first10_bits_per_token=rate(s1l), J2_bits_per_word=rate(s2))
    g.log(f"{a}: J1 {rate(s1):.3f}; J1-10 {rate(s1l):.3f}; J2 {rate(s2):.3f}; distinct-2 {res['arms'][a]['distinct_2']:.3f}; mean length {res['arms'][a]['mean_length']:.2f}")
TF1 = [f"TF-ATT-1-s{s}" for s in (1, 2, 3)]
grp = lambda x: TF1 if x == "TF-ATT-1" else [x]  # noqa: E731
pooled = lambda names, j: tuple(sum(agg[(a, j)][k] for a in names) for k in (0, 1))  # noqa: E731
rng = np.random.default_rng(0)
for j in ("J1", "J2", "J1-10"):
    for a, b in (("BCpen-Tc", "BC-Tc"), ("BCpen-T1", "BC-T1"), ("BC-Tc", "BC-T1"), ("BCpen-Tc", "BCpen-T1"), ("BCpen-Tc", "Upen-Tc"),
                 ("BC-Tc", "TF-ATT-1"), ("BCpen-Tc", "TF-ATT-1"), ("BC-T1", "TF-ATT-1")):
        pt, lo, hi = g.ratio_boot(pooled(grp(a), j), pooled(grp(b), j), rng)
        res["readings"][f"{a} - {b} ({j})"] = {"diff": pt, "ci95": [lo, hi]}
        g.log(f"{a} - {b} ({j}): {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]")
rb = random.Random(42)
blind = []
for a in ("BC-T1", "BC-Tc", "BCpen-T1", "BCpen-Tc", "TF-ATT-1-s1"):
    for r in rb.sample(g.load(a, "P"), 12):
        blind.append((a, " ".join(r["prompt"]) + " | " + " ".join(r["cont"])))
rb.shuffle(blind)
open(f"{g.OUT}/blind.txt", "w").write("".join(f"{i + 1:3d}. {t}\n" for i, (_, t) in enumerate(blind)))
json.dump({str(i + 1): a for i, (a, _) in enumerate(blind)}, open(f"{g.OUT}/blind-key.json", "w"), indent=0)
json.dump(res, open("docs/tables/gen-temp-2026-12-01.json", "w"), indent=1)
g.log("done")
