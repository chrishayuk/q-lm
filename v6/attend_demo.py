"""EXPLORATORY (2026-12-05, QLM-GEN-001 / attention video): a causal attention intervention in FR, kept separate from
story memory. FR is the sentence-level checkpoint (no story memory), so every change below comes from attention alone.

For each prompt (one sentence, ending where the next word is to be predicted):
  baseline   the engine's own route: `qlm block explain FR PREFIX`
  attend j   the route replaced by weight 1 on earlier word j: `qlm block explain FR PREFIX --attend j` (qlm PR #33),
             for EVERY earlier position (the named words and every other position as controls)
For each, the top words and the probability of the words of interest; then the effect on what follows: the sentence
continued from the baseline's and from each named intervention's top word, with the same seed (FR story session, no
memory; T 0.8, top-p 0.9), so the continuations differ only through the intervened word.
Usage: QLM_ATTEND_BIN=<qlm with --attend> QLM_REPR=<engine build> python3 v6/attend_demo.py
Output: docs/tables/explore/attend-demo.json and docs/stories/qlm-gen-001/attend-demo.md.
Prototype status: experiment harness."""
import json, os, re, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import storygen as sg  # noqa: E402

BIN = os.environ["QLM_ATTEND_BIN"]
FR = sg.FR
PROMPTS = [
    ("tom had a red ball and lucy had a blue ball , and tom played with the", ["red", "blue"], ["red", "blue", "ball", "yellow"]),
    ("the girl had a big red hat and a small green bag , and she put on her", ["red", "green", "hat", "bag"], ["red", "green", "hat", "bag"]),
    ("the dog wanted to play with the cat , so the dog ran to the", ["dog", "cat", "play"], ["park", "cat", "dog", "tree"]),
]


def explain(prefix, attend=None, top=8):
    cmd = [BIN, "block", "explain", os.path.join(ROOT, FR), prefix, "--top", str(top)]
    if attend:
        cmd += ["--attend", str(attend)]
    out = subprocess.check_output(cmd, text=True)
    rows = []
    sec = out.split("\nnext word", 1)[1].splitlines()[2:]
    for l in sec:
        m = re.match(r"\s+(\S+)\s+([\d.]+)%", l)
        if not m:
            break
        rows.append((m.group(1), float(m.group(2)) / 100))
    return rows, out


def prob_of(prefix, words, attend=None):
    """The probability of each word of interest (from a wide top list; 0 if outside the top 2000)."""
    rows, _ = explain(prefix, attend, top=2000)
    d = dict(rows)
    return {w: d.get(w, 0.0) for w in words}


def continue_from(model, prefix, word, seed):
    pol = {**sg.BASE, "model": FR, "T": 0.8, "top_p": 0.9}
    rng = np.random.default_rng([seed, 0])
    s = model.m.story_session(4000)
    for t in model.ids(sg.tokenize(prefix) + [word]):
        s.push_unscored(t)
    out, sentences = [word], 0
    while sentences < 2 and len(out) < 80:
        p = sg.transform(np.asarray(s.next_log_probs()), pol, {}, model.content)
        t = int(min(np.searchsorted(np.cumsum(p), rng.random(), side="right"), len(p) - 1))
        while p[t] == 0.0:
            t -= 1
        s.push_unscored(t)
        if t == model.END:
            sentences += 1
            out.append("/")
        else:
            out.append(model.vocab[t])
    return " ".join(out)


def main():
    model = sg.Model(FR)
    res, md = [], ["# Causal attention intervention in FR (sentence model, no story memory)", "",
                   "Exploratory, 2026-12-05. `qlm block explain FR PREFIX --attend J` replaces the engine's route at the "
                   "predicted position by weight 1 on word J (qlm PR #33). FR has no story memory, so the changes are "
                   "attention's alone. Unedited output.", ""]
    for prefix, named, interest in PROMPTS:
        toks = sg.tokenize(prefix)
        base, raw = explain(prefix)
        rec = {"prefix": prefix, "baseline": {"top": base[:5], "p": prob_of(prefix, interest)}, "attend": []}
        md += [f"## `{prefix}`", "", f"Engine's route: {', '.join(f'{w} {100 * p:.1f}%' for w, p in base[:5])}", "",
               "| attend to (position) | top 5 under the intervention | " + " | ".join(f"P({w})" for w in interest) + " |",
               "|---|---|" + "---|" * len(interest)]
        for j in range(1, len(toks)):  # every earlier word (the current word, position len(toks), is not a candidate)
            top, _ = explain(prefix, j)
            p = prob_of(prefix, interest, j)
            rec["attend"].append({"position": j, "word": toks[j - 1], "named": toks[j - 1] in named, "top": top[:5], "p": p})
            tag = f"**{toks[j - 1]}** ({j})" if toks[j - 1] in named else f"{toks[j - 1]} ({j})"
            md.append(f"| {tag} | {', '.join(f'{w} {100 * q:.1f}%' for w, q in top[:5])} | " +
                      " | ".join(f"{100 * p[w]:.1f}%" for w in interest) + " |")
        # continuations: the baseline's top word and each named word's intervention's top word, same seed
        md += ["", "Continuations (same seed 1; T 0.8, top-p 0.9; FR, no memory), from the top word chosen:", ""]
        conts = {"baseline": continue_from(model, prefix, base[0][0], 1)}
        md.append(f"- engine's route → **{base[0][0]}**: {conts['baseline']}")
        for a in rec["attend"]:
            if a["named"] and a["word"] not in conts:
                w = a["top"][0][0]
                conts[a["word"]] = continue_from(model, prefix, w, 1)
                md.append(f"- attend **{a['word']}** → **{w}**: {conts[a['word']]}")
        rec["continuations"] = conts
        res.append(rec)
        md.append("")
    json.dump({"checkpoint": FR, "checkpoint_id": model.m.id, "binary": BIN, "prompts": res},
              open(os.path.join(ROOT, "docs/tables/explore/attend-demo.json"), "w"), indent=1)
    open(os.path.join(ROOT, "docs/stories/qlm-gen-001/attend-demo.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
