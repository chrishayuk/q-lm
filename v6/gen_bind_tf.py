"""EXPLORATORY (overnight 2026-12-03): transformer controls for v6/gen_bind.py's story generation, matched to it (the same
121 select prompts of two sentences, 3 generated sentences, 8 samples, T = 1, cap 40, and the same common-random-number
uniform streams: one per (story, sample, sentence), consumed by inverse-CDF sampling).
  TF-ATT-1-S  / TF-ATT-4-S   sentence-trained (100k, seed 1), every sentence starts afresh: [START] + the new sentence
                             (the same information as the sentence-level Q-LM base)
  TF-ATT-4-ST                story-trained (STORY-CONTEXT-001 ST, seed 1): [START] s1 [START] s2 ... in its own format
                             (the in-distribution story reference; sees the whole story)
Output: docs/stories/gen-bind/<arm>.jsonl.
Usage: python3 v6/gen_bind_tf.py
Prototype status: comparator or judge (neural, evaluation only); transformer story-generation controls."""
import json, os, sys

os.environ.setdefault("AMEND", "")
sys.modules["torchvision"] = None
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen001 as g  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)
g.device = "cpu"
NS, CAP, NSAMP = 3, 40, 8
OUTD = "docs/stories/gen-bind"
rows = [json.loads(l) for l in open(f"{OUTD}/human.jsonl")]


def load(name, heads, extra):
    g.vocab.extend(["<STORY_END>"] * extra)
    try:
        m = g.TF(1, heads, "mlp")
    finally:
        del g.vocab[len(g.vocab) - extra:]
    m.load_state_dict(torch.load(f"{g.DIR}/{name}.pt", map_location="cpu"), strict=True)
    return m.eval()


ARMS = {"TF-ATT-1-S": ("llama-L1-nomlp-H1-sel-100000-s1", 1, 0, False), "TF-ATT-4-S": ("llama-L1-nomlp-sel-100000-s1", 4, 0, False),
        "TF-ATT-4-ST": ("llama-L1-nomlp-story-b5-st5891-sel-100000-s1", 4, 1, True)}
for arm, (name, heads, extra, carry) in ARMS.items():
    path = f"{OUTD}/{arm}.jsonl"
    if os.path.exists(path):
        continue
    m = load(name, heads, extra)
    with open(path + ".tmp", "w") as fh, torch.no_grad():
        for r in rows:
            for smp in range(NSAMP):
                seeds = [700000 + r["story"] * 100 + smp * 10 + j for j in range(NS)]
                story = [list(s) for s in r["prompt"]]
                for j in range(NS):
                    u = np.random.default_rng(seeds[j]).random(CAP + 1)
                    ids = ([x for s in story for x in [g.BOS] + [g.index[w] for w in s]] if carry else []) + [g.BOS]
                    cont = []
                    while len(cont) < CAP:
                        lg = g.predict(m, torch.tensor([ids]))[0, -1].double()[:len(g.vocab)]
                        p = torch.softmax(lg, -1).numpy()
                        nxt = int(min(np.searchsorted(np.cumsum(p), u[len(cont)] * p.sum()), len(p) - 1))
                        if nxt == g.EOS:
                            break
                        ids.append(nxt)
                        cont.append(g.vocab[nxt])
                    story.append(cont)
                fh.write(json.dumps({"story": r["story"], "sample": smp, "seeds": seeds, "prompt": r["prompt"], "gen": story[2:], "mean_gate": None}) + "\n")
    os.replace(path + ".tmp", path)
    print(arm, "done", flush=True)
