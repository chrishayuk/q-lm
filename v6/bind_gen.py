"""BIND-GEN (2026-12-08 night): does cr1-em (collection read: entity-object binding across sentences) generate more
contextually consistent continuations than dv3c under identical decoding? Fresh dev stories 11000-12999 (diag_gen's), the
first 3 true sentences as the prompt, 3 sentences generated with top-k 20 / T 0.7, 2 samples per story, each through
the backend's own story session (dv3c: engine candidate; cr1-em: lamdev). Measured on the continuation:
  kept      the fraction of named characters in the continuation that were named in the prompt
  new       continuations that introduce a name absent from the prompt
  pron      among continuations whose prompt has exactly one named character and uses only one of he/she (its gender)
            and whose continuation uses he/she: the fraction of those pronouns that match
  rep3, runs>=3, END within the cap; the GPT-2 judge afterwards (v6/diag_judge.py).
    python3 v6/bind_gen.py OUT.jsonl NAME=SPEC ..."""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); os.chdir(ROOT)
OUT = sys.argv[1]; ARMS = sys.argv[2:]
sys.argv = [sys.argv[0], "sample", "docs/tables/explore/candidates/dv3c-ro100k-engine.json", "/dev/null"]
import diag_gen as DG  # noqa: E402
import lamdev as LD  # noqa: E402
import engine_candidate as EC  # noqa: E402

LEX = DG.LEX; NAMES = DG.NAMES
stories = DG.stories()[:40]


def load(spec):
    return EC.CandidateBackend(spec) if "engine" in os.path.basename(spec) else LD.load(spec)


def gen_sentence(B, s, rng, cap=40):
    out = []
    for _ in range(cap):
        lp = np.asarray(s.next_log_probs(), dtype=float)
        t = DG.decide(lp, {"kind": "T", "T": 0.7, "k": 20}, rng.random())
        s.push(t)
        if t == B.END:
            return B.decode(out).strip(), True
        out.append(t)
    s.push(B.END)
    return B.decode(out).strip(), False


with open(OUT, "w") as f:
    for arm in ARMS:
        name, spec = arm.split("=", 1); B = load(spec)
        for si, st in enumerate(stories):
            for smp in range(2):
                rng = np.random.default_rng([si, smp, 11]); s = B.session(4000)
                for t in B.encode(" ".join(st[:3])) + [B.END]:
                    s.push(t)
                gens, ends = [], []
                for _ in range(3):
                    g, e = gen_sentence(B, s, rng); gens.append(g.lower()); ends.append(e)
                f.write(json.dumps({"arm": name, "story": si, "sample": smp, "prompt": st[:3], "gen": gens, "ends": ends}) + "\n")
        print(f"{name}: done", flush=True)
