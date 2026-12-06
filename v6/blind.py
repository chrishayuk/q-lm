"""Blind reading of generated stories (QLM-COHERENCE-001's protocol, as a tracked tool; evaluation only).

    python3 v6/blind.py prep STORIES_DIR OUT_DIR ARM [ARM ...] [--seed N] [--max-sent 12]
        mixes the arms' stories (STORIES_DIR/ARM.jsonl) in a fixed shuffled order with neutral ids; writes
        OUT_DIR/stories.txt (what a reader sees), OUT_DIR/stories-reversed.txt (the same, reverse order, for a second
        reader), OUT_DIR/key.json (id -> arm, prompt, seed: never shown to a reader) and OUT_DIR/INSTRUCTIONS.md.
    python3 v6/blind.py score OUT_DIR READER=FILE.tsv [READER=FILE.tsv ...] [--base ARM]
        reads each reader's judgements and writes OUT_DIR/horizon.json: per arm and reader the horizon (coherent
        sentences before the first break), first-sentence breaks, well-formed share of the first five sentences, break
        types, character consistency and progression; paired differences against --base by prompt and seed (standard
        error clustered by prompt); reader agreement.
Reader file: tab-separated, one story per line:
    id  first_break  type  well_formed_of_first5  same_character  progress  note
Prototype status: evaluation tool."""
import json, os, random, sys
from collections import Counter

import numpy as np

INSTR = """# Blind reading of short generated stories

You are reading children's stories written by several different systems. You do not know which system wrote which
story, and you must not try to find out: read only `{stories}` in this directory and write only `{out}` here.
Do not read any other file anywhere, and do not run any program other than what you need to read and write those two files.

The text is lower-case and tokenised (punctuation separated by spaces); ignore that. Each story has a PROMPT (its first
sentence, given to the system) and numbered generated sentences. Judge each story on its own, as a careful reader of
a simple children's story would. For every story give:

1. `first_break`: the number of the FIRST generated sentence at which the story stops being coherent. A break is any of:
   - `nonsense`: the sentence is ungrammatical, incomplete or meaningless on its own;
   - `character`: a character appears who was never introduced, a name changes, or a pronoun has the wrong gender;
   - `loop`: the sentence repeats or merely restates an earlier sentence instead of moving on;
   - `contradiction`: it contradicts what the story has established;
   - `drift`: it is a fine sentence that has nothing to do with the story so far.
   If no sentence breaks, give the number of sentences plus one, and type `none`.
   Be strict but fair: a slightly odd but understandable sentence is not a break; dull is not a break.
2. `type`: the type of that first break (one word from the list above, or `none`).
3. `well_formed_of_first5`: of generated sentences 1 to 5 (or fewer if the story is shorter), how many are, each on its
   own, grammatically complete and meaningful (ignore whether they fit the story).
4. `same_character`: `y` if, through generated sentence 5, the story stays with the character(s) of the prompt and
   introduces nobody without explanation; otherwise `n`.
5. `progress`: through generated sentence 8, how many sentences add a NEW event or fact that follows from the story
   (not a repeat, not a restatement, not nonsense): a number from 0 to 8.
6. `note`: a few words on the first break.

Write one line per story to `{out}`, tab-separated, in this exact column order, no header:

    id<TAB>first_break<TAB>type<TAB>well_formed_of_first5<TAB>same_character<TAB>progress<TAB>note

Judge every story ({n} of them). Work through the file in the order given. Your final message should be one line saying
how many stories you judged.
"""


def prep(a):
    src, out = a[0], a[1]
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 0
    cap = int(a[a.index("--max-sent") + 1]) if "--max-sent" in a else 12
    arms = [x for x in a[2:] if not x.startswith("--") and not x.isdigit()]
    rows = []
    for arm in arms:
        for l in open(os.path.join(src, f"{arm}.jsonl")):
            r = json.loads(l)
            rows.append((arm, r))
    random.Random(seed).shuffle(rows)
    os.makedirs(out, exist_ok=True)
    key, blocks = [], []
    for i, (arm, r) in enumerate(rows):
        sid = f"S{i + 1:03d}"
        gen = [s for s in r["gen"] if s][:cap]
        total = len([x for x in r["gen"] if x])
        key.append({"id": sid, "arm": arm, "prompt_index": r["prompt_index"], "seed": r["seed"], "n_sentences": len(gen),
                    "n_generated": total, "truncated": total > len(gen)})
        blocks.append(f"=== {sid}\nPROMPT: {r['prompt_text']}\n" + "".join(f"  {k + 1}. {' '.join(s)}\n" for k, s in enumerate(gen)))
    open(os.path.join(out, "stories.txt"), "w").write("\n".join(blocks))
    open(os.path.join(out, "stories-reversed.txt"), "w").write("\n".join(blocks[::-1]))
    json.dump(key, open(os.path.join(out, "key.json"), "w"), indent=0)
    metas = {}
    for arm in arms:  # the exact artifacts behind each arm (storygen's meta: policy and sha256 of every model file)
        mp = os.path.join(src, f"{arm}.meta.json")
        if os.path.exists(mp):
            m = json.load(open(mp))
            metas[arm] = {k: m.get(k) for k in ("policy", "artifacts", "checkpoint_id", "research_revision", "seed0", "seeds", "dev0", "prompts")}
    json.dump(metas, open(os.path.join(out, "arms.json"), "w"), indent=1)
    open(os.path.join(out, "INSTRUCTIONS.md"), "w").write(INSTR.format(stories="stories.txt", out="judgements.tsv", n=len(rows)))
    print(f"{out}: {len(rows)} stories from arms {arms}")


def score(a):
    out = a[0]
    base = a[a.index("--base") + 1] if "--base" in a else None
    readers = dict(x.split("=", 1) for x in a[1:] if "=" in x)
    key = {k["id"]: k for k in json.load(open(os.path.join(out, "key.json")))}
    J = {}
    TYPES = {"nonsense", "character", "loop", "contradiction", "drift", "none"}
    for name, path in readers.items():
        J[name], bad = {}, []
        for ln, l in enumerate(open(path), 1):
            if not l.strip():
                continue
            p = l.rstrip("\n").split("\t")
            if len(p) != 7:
                bad.append(f"line {ln}: {len(p)} fields, not 7")
                continue
            if p[0] not in key:
                bad.append(f"line {ln}: unknown id {p[0]!r}")
                continue
            if p[0] in J[name]:
                bad.append(f"line {ln}: duplicate judgement of {p[0]}")
                continue
            k = key[p[0]]
            n, typ, same = k["n_sentences"], p[2].strip().lower(), p[4].strip().lower()
            try:
                fb, wf, prog = int(p[1]), int(p[3]), float(p[5])
            except ValueError:
                bad.append(f"line {ln}: a number is malformed")
                continue
            errs = []
            if not 1 <= fb <= n + 1:
                errs.append(f"first_break {fb} outside 1..{n + 1}")
            if typ not in TYPES:
                errs.append(f"type {typ!r}")
            elif (typ == "none") != (fb == n + 1):
                errs.append(f"type {typ!r} with first_break {fb} of {n} sentences")
            if not 0 <= wf <= min(5, n):
                errs.append(f"well_formed {wf} outside 0..{min(5, n)}")
            if same not in ("y", "n"):
                errs.append(f"same_character {same!r}")
            if not 0 <= prog <= min(8, n):
                errs.append(f"progress {prog} outside 0..{min(8, n)}")
            if errs:
                bad.append(f"line {ln} ({p[0]}): " + "; ".join(errs))
                continue
            # a story with no break is COMPLETE only if the reader saw all of it; otherwise a coherent truncated prefix
            J[name][p[0]] = {"horizon": fb - 1, "first": fb == 1, "type": typ, "wf": wf / max(min(5, n), 1), "same": same == "y", "progress": prog,
                             "full": fb > n and not k.get("truncated", False), "prefix": fb > n and k.get("truncated", False)}
        missing = sorted(set(key) - set(J[name]))
        if missing:
            bad.append(f"{len(missing)} stories not (validly) judged, e.g. {missing[:5]}")
        if bad:
            sys.exit(f"reader {name} ({path}) REJECTED:\n  " + "\n  ".join(bad[:40]))
    arms = sorted(set(k["arm"] for k in key.values()))
    res = {"readers": list(readers), "stories": len(key)}
    for arm in arms:
        ids = [i for i, k in key.items() if k["arm"] == arm]
        res[arm] = {}
        for name in readers:
            v = [J[name][i] for i in ids]
            res[arm][name] = {"horizon_mean": float(np.mean([x["horizon"] for x in v])), "first_sentence_breaks": float(np.mean([x["first"] for x in v])),
                              "well_formed_first5": float(np.mean([x["wf"] for x in v])), "same_character": float(np.mean([x["same"] for x in v])),
                              "progress_of_8": float(np.mean([x["progress"] for x in v])), "coherent_complete_story": float(np.mean([x["full"] for x in v])),
                              "coherent_truncated_prefix": float(np.mean([x["prefix"] for x in v])),
                              "types": dict(Counter(x["type"] for x in v))}
        res[arm]["pooled"] = {m: float(np.mean([res[arm][n][m] for n in readers])) for m in ("horizon_mean", "first_sentence_breaks", "well_formed_first5", "same_character", "progress_of_8", "coherent_complete_story", "coherent_truncated_prefix")}
        res[arm]["pooled"]["types"] = dict(sum((Counter(res[arm][n]["types"]) for n in readers), Counter()))
    names = list(readers)
    if len(names) >= 2:
        h = np.array([[J[n][i]["horizon"] for i in key] for n in names[:2]])
        res["agreement"] = {"exact": float((h[0] == h[1]).mean()), "within_one": float((np.abs(h[0] - h[1]) <= 1).mean())}
    if base:
        unit = lambda arm: {(k["prompt_index"], k["seed"]): i for i, k in key.items() if k["arm"] == arm}  # noqa: E731
        ub = unit(base)
        res["paired"] = {}
        for arm in arms:
            if arm == base:
                continue
            ua = unit(arm)
            for m in ("horizon", "wf", "progress", "same"):
                d, pr = [], []
                for u in sorted(set(ua) & set(ub)):
                    d.append(np.mean([float(J[n][ua[u]][m]) - float(J[n][ub[u]][m]) for n in names]))
                    pr.append(u[0])
                d, pr = np.array(d), np.array(pr)
                # prompt-clustered standard error of the mean difference: cluster sums of the CENTRED differences
                byp = np.array([(d[pr == p] - d.mean()).sum() for p in np.unique(pr)])
                se = float(np.sqrt(len(byp) / (len(byp) - 1) * (byp ** 2).sum()) / len(d)) if len(byp) > 1 else None
                res["paired"][f"{m}: {arm} - {base}"] = {"diff": float(d.mean()), "se_by_prompt": se, "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "units": len(d)}
    json.dump(res, open(os.path.join(out, "horizon.json"), "w"), indent=1)
    for arm in arms:
        print(arm, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[arm]["pooled"].items()}))
    for k, v in res.get("paired", {}).items():
        print(k, json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()}))
    print("agreement", res.get("agreement"))


{"prep": prep, "score": score}[sys.argv[1]](sys.argv[2:])
