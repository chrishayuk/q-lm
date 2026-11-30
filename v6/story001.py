"""QLM-STORY-CONTEXT-001 (docs/qlm-story-context-001-protocol.md): one block reading the rest of the
story. The data split, matching checks, budget gate and lexicons (step 1); the transformer ST token
matching and the interim transformer readings (step 3). No Q-LM fitting here (step 4 belongs to the
research session).

    .venv-gpt2/bin/python -u v6/story001.py data    # step 1: chunks, select stories, prompts, checks, gate, lexicons
    .venv-gpt2/bin/python -u v6/story001.py plan    # step 3: S's exact target tokens; the ST batch and steps that match them
    .venv-gpt2/bin/python -u v6/story001.py score   # step 3: S on the story-level select tokens; interim readings 0, 1, 3

One CPU thread (another session's all-core work has priority); transformers on MPS. Steps heavier
than a few seconds log their UTC start and end to docs/tables/story001-step{1,3}.log.

Conventions (registered in the protocol, section 1):
- a sentence is its words plus END; a chunk is a run of whole sentences of one story, built greedily
  in story order, of at most 256 target tokens counting a story-end token on a story's final chunk;
- in ST the current-word input before each sentence's first word is START, exactly as in S, and the
  story-end token's input is START as well (it follows the last END);
- the story cut at the 100,000 boundary (story 6684) is kept, cut. It does not end in the data, so
  its final chunk carries no story-end token;
- a sentence too long for a chunk alone is its own chunk, truncated to 256 targets, and counted.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"

import collections, hashlib, json, math, random, resource, subprocess, sys, time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
DIR = "data-ts"
OUT = f"{DIR}/story001"
N_TRAIN, MAX_LEN, FIT_STORIES = 100000, 256, 917
SEL, PROMPT = (1000, 3000), (0, 1000)
BANDS = (1, 3, 7)
LOG = {"data": "docs/tables/story001-step1.log", "pairs": "docs/tables/story001-step1.log",
       "plan": "docs/tables/story001-step3.log", "score": "docs/tables/story001-step3.log"}
CMD = sys.argv[1] if len(sys.argv) > 1 else ""
FEMALE = ["girl", "woman", "mom", "mommy", "mother", "princess", "queen", "sister", "grandma", "lady"]
MALE = ["boy", "man", "dad", "daddy", "father", "prince", "king", "brother", "grandpa"]
PRONOUNS = {"female": ["she", "her", "hers"], "male": ["he", "him", "his"]}


def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    with open(LOG.get(CMD, "docs/tables/story001-step1.log"), "a") as f:
        f.write(line + "\n")


def read(path):
    with open(path) as f:
        return [line.rstrip("\n").split("\t")[-1].split() for line in f if line.strip()]


def stories_of(ids, lo, hi):
    """{story: [lines]} for the stories wholly inside lines [lo, hi), in order; and the straddlers."""
    by = collections.OrderedDict()
    for i, s in enumerate(ids):
        by.setdefault(int(s), []).append(i)
    whole = collections.OrderedDict((s, l) for s, l in by.items() if l[0] >= lo and l[-1] < hi)
    straddle = [s for s, l in by.items() if (l[0] < lo <= l[-1]) or (l[0] < hi <= l[-1])]
    return whole, straddle


def chunk_story(story, lines, lens, ends):
    """Greedy chunks of one story: (story, first line, n sentences, first sentence index in the story
    (0-based), story_end 0/1, truncated 0/1). lens[i] counts the sentence's END."""
    out, cur, used = [], [], 0
    for k, (ln, n) in enumerate(zip(lines, lens)):
        last = ends and k == len(lines) - 1
        need = n + (1 if last else 0)
        if cur and used + need > MAX_LEN:
            out.append([story, cur[0][0], len(cur), cur[0][1], 0, 0])
            cur, used = [], 0
        cur.append((ln, k))
        used += need
        if used > MAX_LEN:  # a single sentence too long for a chunk alone: its own chunk, truncated
            assert len(cur) == 1
            out.append([story, ln, 1, k, 0, 1])
            cur, used = [], 0
    if cur:
        out.append([story, cur[0][0], len(cur), cur[0][1], 1 if ends else 0, 0])
    return out


def chunk_all(sents, story_ids, whole, cut=()):
    chunks = []
    for st, lines in whole.items():
        chunks += chunk_story(st, lines, [len(sents[i]) + 1 for i in lines], st not in cut)
    return chunks


def st_sequence(sents, ch, start="<S>", end="END", send="<STORY_END>"):
    """ST input and target tokens of one chunk: START before each sentence (never END), the
    story-end token's input is START; truncated to MAX_LEN targets."""
    _, first, n, _, se, _ = ch
    x, y = [], []
    for s in sents[first:first + n]:
        x += [start] + s
        y += s + [end]
    if se:
        x.append(start)
        y.append(send)
    return x[:MAX_LEN], y[:MAX_LEN]


def write_chunks(path, chunks):
    with open(path, "w") as f:
        f.write("# story\tfirst_line\tn_sentences\tfirst_sentence_index\tstory_end\ttruncated\n")
        f.writelines("\t".join(map(str, c)) + "\n" for c in chunks)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def band(dist):
    return 0 if dist <= BANDS[0] else 1 if dist <= BANDS[1] else 2 if dist <= BANDS[2] else 3


# --- step 1 ---------------------------------------------------------------------------------------
def pairs_probe():
    """Child process: build the 917-story ST (query, key) arrays the way v6/lcurve.py's pairs() does
    (Python lists, then int64 arrays), across sentences within each chunk; print counts and peak RSS."""
    keys = sys.argv[2]  # "words": earlier words only; "words+end": earlier END tokens as keys too
    sents = read(f"{DIR}/train.txt")[:N_TRAIN]
    chunks = [c for c in map(lambda l: list(map(int, l.split("\t"))), open(f"{OUT}/train-100000-chunks.tsv").read().splitlines()[1:]) if c[0] < FIT_STORIES]
    vocab = [w for w in open(f"{DIR}/vocab.txt").read().split() if w != "END"]
    wid = {w: i for i, w in enumerate(vocab)}
    END, START = len(vocab), len(vocab) + 1
    t0 = time.time()
    pos, qt, kt, bd, cur, y = [], [], [], [], [], []
    n = 0
    for ch in chunks:
        _, first, k, _, _, _ = ch
        toks = []
        for s in sents[first:first + k]:
            toks += [wid[w] for w in s] + [END]
        for t in range(len(toks)):  # readout positions: every word and END (never the story-end token)
            c = START if t == 0 or toks[t - 1] == END else toks[t - 1]
            cur.append(c)
            y.append(toks[t])
            for j in range(t - 1):
                if toks[j] == END and keys == "words":
                    continue
                pos.append(n), qt.append(c), kt.append(toks[j]), bd.append(band(t - 1 - j))
            n += 1
    d = {k_: np.array(v, dtype=np.int64) for k_, v in dict(pos=pos, q=qt, k=kt, b=bd, cur=cur, y=y).items()}
    del pos, qt, kt, bd, cur, y
    st_ = np.flatnonzero(np.r_[True, d["pos"][1:] != d["pos"][:-1]])
    d["starts"], d["segpos"] = st_, d["pos"][st_]
    pair_bytes = sum(d[k_].nbytes for k_ in ("pos", "q", "k", "b"))
    print(json.dumps({"keys": keys, "chunks": len(chunks), "positions": n, "pairs": int(len(d["pos"])),
                      "pair_array_bytes_4": int(pair_bytes), "pair_array_bytes_5_with_segment_index": int(pair_bytes + len(d["pos"]) * 8),
                      "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), "seconds": time.time() - t0}))


def data():
    t_start = time.time()
    log("=== STORY-CONTEXT-001 step 1 (data split, matching checks, budget gate, lexicons)")
    os.makedirs(OUT, exist_ok=True)
    res = {"protocol": "docs/qlm-story-context-001-protocol.md (frozen at 0bd48f3)"}
    sents = read(f"{DIR}/train.txt")[:N_TRAIN]
    assert sents == read(f"{DIR}/train-100000.txt")
    sid = [int(l) for l in open(f"{DIR}/train.txt.story")][:N_TRAIN]
    sid_next = int(open(f"{DIR}/train.txt.story").read().split("\n")[N_TRAIN])
    whole_all = collections.OrderedDict()
    for i, s in enumerate(sid):
        whole_all.setdefault(s, []).append(i)
    cut = {sid[-1]} if sid_next == sid[-1] else set()
    n_story = len(whole_all)
    tok = [len(s) + 1 for s in sents]
    res["stories"] = {"n": n_story, "mean_sentences": N_TRAIN / n_story, "mean_tokens_END_included": sum(tok) / n_story,
                      "cut_story": sorted(cut), "cut_story_sentences_kept": len(whole_all[sid[-1]]) if cut else 0,
                      "stories_over_256_with_story_end": sum(1 for s, l in whole_all.items() if sum(tok[i] for i in l) + (0 if s in cut else 1) > MAX_LEN)}
    log(f"stories {n_story}; mean {N_TRAIN / n_story:.2f} sentences, {sum(tok) / n_story:.2f} tokens (END included); "
        f"cut at the boundary: {sorted(cut)} ({res['stories']['cut_story_sentences_kept']} sentences kept, no story-end token); "
        f"over 256 with the story-end token: {res['stories']['stories_over_256_with_story_end']}")

    # chunks of train.txt[:100000]
    chunks = chunk_all(sents, sid, whole_all, cut)
    write_chunks(f"{OUT}/train-100000-chunks.tsv", chunks)
    n_trunc = sum(c[5] for c in chunks)
    lens = np.array([len(st_sequence(sents, c)[1]) for c in chunks])
    res["chunks"] = {"n": len(chunks), "share_of_sentences_starting_a_chunk": len(chunks) / N_TRAIN, "truncated": n_trunc,
                     "story_end_tokens": sum(c[4] for c in chunks), "multi_chunk_stories": sum(1 for s in whole_all if sum(1 for c in chunks if c[0] == s) > 1),
                     "target_tokens_mean": float(lens.mean()), "target_tokens_max": int(lens.max()), "target_tokens_min": int(lens.min())}
    log(f"train chunks {len(chunks)}: {len(chunks) / N_TRAIN:.4f} of sentences start a chunk; truncated {n_trunc}; "
        f"story-end tokens {res['chunks']['story_end_tokens']}; stories in more than one chunk {res['chunks']['multi_chunk_stories']}; "
        f"targets per chunk mean {lens.mean():.1f}, max {lens.max()}")

    # matching checks: identical sentence multiset; identical targets apart from story-end; identical (input, target) pairs
    st_sents = [tuple(s) for c in chunks for s in sents[c[1]:c[1] + c[2]]]
    m1 = collections.Counter(map(tuple, sents)) == collections.Counter(st_sents)
    s_x, s_y, t_x, t_y = [], [], [], []
    for s in sents:
        s_x += ["<S>"] + s
        s_y += s + ["END"]
    for c in chunks:
        x, y = st_sequence(sents, c)
        for a, b in zip(x, y):
            if b != "<STORY_END>":
                t_x.append(a), t_y.append(b)
    m2 = s_y == t_y
    m3 = s_x == t_x
    assert m1 and m2 and m3, (m1, m2, m3)
    res["matching"] = {"sentence_multiset_identical": m1, "targets_identical_apart_from_story_end": m2,
                       "current_word_inputs_identical_START_after_END": m3, "target_tokens": len(s_y),
                       "story_end_targets_ST_only": sum(c[4] for c in chunks)}
    log(f"matching: sentence multiset identical {m1}; targets identical (story-end excluded) {m2} ({len(s_y)} tokens); "
        f"current-word inputs identical, START after every END {m3}")

    # the 917-story Q-LM fitting subset
    fit_lines = [i for i, s in enumerate(sid) if s < FIT_STORIES]
    assert all(s not in cut for s in range(FIT_STORIES)) and fit_lines == list(range(len(fit_lines)))
    fit_pos = sum(tok[i] for i in fit_lines)
    fit_chunks = [c for c in chunks if c[0] < FIT_STORIES]
    s_pairs = sum((L - 1) * (L - 2) // 2 for L in (tok[i] for i in fit_lines))
    res["fit917"] = {"stories": FIT_STORIES, "sentences": len(fit_lines), "positions": fit_pos, "chunks": len(fit_chunks), "S_pairs": s_pairs}
    assert len(fit_lines) == 15000 and fit_pos == 199474, (len(fit_lines), fit_pos)
    log(f"fit subset: first {FIT_STORIES} whole stories = {len(fit_lines)} sentences, {fit_pos} positions (registered 15,000 / 199,474: PASS); "
        f"{len(fit_chunks)} chunks; S pairs {s_pairs}")

    # budget gate: the ST pair count and peak memory, built in a child process (its own peak RSS)
    res["gate"] = {"limit_pairs": 30_000_000, "limit_peak_bytes": 6 * 10**9, "probes": {}}
    for keys in ("words", "words+end"):
        t0 = time.time()
        log(f"gate probe ({keys}) start")
        out = subprocess.run([sys.executable, "-u", __file__, "pairs", keys], capture_output=True, text=True, check=True).stdout
        p = json.loads(out.strip().splitlines()[-1])
        assert p["positions"] == fit_pos
        res["gate"]["probes"][keys] = p
        log(f"gate probe ({keys}) end: {p['pairs']} pairs ({p['pairs'] / s_pairs:.2f}x S) over {p['positions']} positions; "
            f"pair arrays {p['pair_array_bytes_4'] / 1e9:.3f} GB (4 x int64), {p['pair_array_bytes_5_with_segment_index'] / 1e9:.3f} GB (5 x int64); "
            f"peak RSS {p['peak_rss_bytes'] / 1e9:.2f} GB; {time.time() - t0:.0f}s")
    worst = max(res["gate"]["probes"].values(), key=lambda p: p["pairs"])
    q1 = 17  # ckpt/fblock-F1-100k eq1 is (8527, 17)
    res["gate"]["attend_float64_temporary_bytes_per_array"] = worst["pairs"] * q1 * 8
    res["gate"]["pass"] = bool(all(p["pairs"] <= 30_000_000 and p["peak_rss_bytes"] <= 6 * 10**9 for p in res["gate"]["probes"].values()))
    log(f"budget gate (30M pairs, 6 GB peak): {'PASS' if res['gate']['pass'] else 'FAIL'}. Note: v6/lcurve.py attend() also forms "
        f"pairs x q1 float64 temporaries (EQ[q], Q @ M, EQ[k], their product): {worst['pairs'] * q1 * 8 / 1e9:.2f} GB each at q1 {q1}, unless blocked")

    # the registered approximate figures, against how they appear to have been counted
    story_tok = [sum(tok[i] for i in l) for l in whole_all.values()]
    fit_ch_n = [sum(tok[i] for i in range(c[1], c[1] + c[2])) for c in fit_chunks]
    res["registered_vs_measured"] = {
        "stories_over_256": {"registered": 849, "measured_targets_incl_story_end_gt_256": res["stories"]["stories_over_256_with_story_end"],
                             "if_START_and_story_end_both_counted_gt_256": sum(1 for t in story_tok if t + 2 > MAX_LEN)},
        "S_pairs_fit917": {"registered": "1.47M", "measured_lcurve_keys_before_current_word": s_pairs,
                           "if_keys_include_current_word_L(L-1)/2": sum(L * (L - 1) // 2 for L in (tok[i] for i in fit_lines))},
        "ST_pairs_fit917": {"registered": "20.0M", "if_keys_include_current_word_n(n-1)/2": sum(n * (n - 1) // 2 for n in fit_ch_n)}}
    log(f"registered vs measured: {json.dumps(res['registered_vs_measured'])}")

    # story-level select and prompts (dev)
    dev = read(f"{DIR}/dev.txt")
    did = [int(l) for l in open(f"{DIR}/dev.txt.story")]
    sel, sel_x = stories_of(did, *SEL)
    pr, pr_x = stories_of(did, *PROMPT)
    sel_chunks = chunk_all(dev, did, sel)
    write_chunks(f"{OUT}/select-chunks.tsv", sel_chunks)
    with open(f"{OUT}/prompts.tsv", "w") as f:
        f.write("# story\tfirst_line\tn_sentences\n")
        f.writelines(f"{s}\t{l[0]}\t{len(l)}\n" for s, l in pr.items())
    sel_lines = [i for l in sel.values() for i in l]
    res["select"] = {"stories": len(sel), "excluded_straddling": sel_x, "sentences": len(sel_lines),
                     "tokens": sum(len(dev[i]) + 1 for i in sel_lines), "chunks": len(sel_chunks),
                     "multi_chunk_stories": sum(1 for s in sel if sum(1 for c in sel_chunks if c[0] == s) > 1),
                     "truncated": sum(c[5] for c in sel_chunks)}
    res["prompts"] = {"stories": len(pr), "excluded_straddling": pr_x, "first_story": next(iter(pr)), "last_story": next(reversed(pr))}
    assert len(sel) == 121 and sorted(sel_x) == [82, 204] and len(pr) == 82
    log(f"story-level select: {len(sel)} stories wholly inside dev {SEL[0]}-{SEL[1] - 1} (excluded {sel_x}), {len(sel_lines)} sentences, "
        f"{res['select']['tokens']} tokens, {len(sel_chunks)} chunks ({res['select']['multi_chunk_stories']} stories in more than one); "
        f"prompts: {len(pr)} stories wholly inside dev 0-999 (excluded {pr_x})")

    # lexicons, from train.txt[:100000] only
    after = collections.Counter(s[i + 1] for s in sents for i in range(len(s) - 1) if s[i] == "named")
    names = sorted(w for w, c in after.items() if c >= 5)
    spot = random.Random(3).sample(names, 20)
    freq = collections.Counter(w for s in sents for w in s)
    stop = [w for w, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:150]]
    lex = {"names": names, "names_rule": "words following 'named' at least 5 times in train.txt[:100000]",
           "names_counts": {w: after[w] for w in names}, "female_cues": FEMALE, "male_cues": MALE, "pronouns": PRONOUNS,
           "stopwords": stop, "stopwords_rule": "the 150 most frequent words of train.txt[:100000] (END excluded; ties by word)",
           "names_spot_check_seed3": spot}
    json.dump(lex, open(f"{OUT}/lexicons.json", "w"), indent=1)
    res["lexicons"] = {"names": len(names), "spot_check_seed3": {w: after[w] for w in spot}, "stopwords_150": stop,
                       "names_in_stopwords": sorted(set(names) & set(stop)),
                       "cues_missing_from_vocab": [w for w in FEMALE + MALE + PRONOUNS["female"] + PRONOUNS["male"] if w not in freq]}
    log(f"lexicons: {len(names)} names (after 'named' >= 5); spot check (seed 3): " + ", ".join(f"{w} {after[w]}" for w in spot))
    # spot-check judgement (made by reading the contexts after the list was built; the lexicon is not edited)
    flags = {"the": "false positive: a determiner ('she named the kitten snowy'), 8 times",
             "mr": "false positive (outside the sample): a title, 'a man named mr . ...', 5 times"}
    res["lexicons"]["spot_check_flags"] = {w: f for w, f in flags.items() if w in spot}
    res["lexicons"]["other_flags_full_list"] = {w: f for w, f in flags.items() if w not in spot}
    res["lexicons"]["adjectives_found"] = "none: 'blue', 'fluffy', 'spot', 'kitty', 'ducky' are pet names in context ('a bird named blue .', 'a cat named fluffy .')"
    log(f"lexicons: spot check flags {res['lexicons']['spot_check_flags']}; elsewhere {res['lexicons']['other_flags_full_list']}; no adjectives")
    log(f"lexicons: {len(stop)} stopwords; names among them {res['lexicons']['names_in_stopwords']}; cues absent from train {res['lexicons']['cues_missing_from_vocab']}")

    # per-token metadata for the story-level select tokens, in ST target order (story-end excluded) = corpus order
    nameset = set(names)
    meta = collections.defaultdict(list)
    for ci, c in enumerate(sel_chunks):
        story, first, n, k0, _, _ = c
        seen_before = collections.Counter()  # words in earlier sentences of the chunk
        for k in range(n):
            s = dev[first + k]
            for t, w in enumerate(s + ["END"]):
                if w == "END":
                    cls = 0
                elif w in s[:t]:
                    cls = 1  # (a) earlier in the same sentence
                elif seen_before[w]:
                    cls = 2  # (b) only in an earlier sentence of the chunk
                else:
                    cls = 3  # (c) not earlier
                meta["line"].append(first + k), meta["story"].append(story), meta["chunk"].append(ci)
                meta["sent_index"].append(k0 + k + 1), meta["pos"].append(t), meta["cls"].append(cls)
                meta["name"].append(w in nameset), meta["name_earlier_sentence"].append(w in nameset and seen_before[w] > 0)
            seen_before.update(s)
    meta = {k: np.array(v) for k, v in meta.items()}
    assert list(meta["line"]) == [i for i in sel_lines for _ in range(len(dev[i]) + 1)]
    np.savez(f"{OUT}/select-tokens.npz", **meta)
    cls_n = {name: int((meta["cls"] == v).sum()) for name, v in (("END", 0), ("a_same_sentence", 1), ("b_earlier_sentence_only", 2), ("c_new", 3))}
    si = meta["sent_index"]
    res["select"]["token_classes"] = cls_n
    res["select"]["tokens_by_sentence_index"] = {"1": int((si == 1).sum()), "2": int((si == 2).sum()), "3-5": int(((si >= 3) & (si <= 5)).sum()), "6+": int((si >= 6).sum())}
    res["select"]["name_tokens"] = {"all": int(meta["name"].sum()), "earlier_sentence": int(meta["name_earlier_sentence"].sum()),
                                    "first_mention": int((meta["name"] & (meta["cls"] == 3)).sum())}
    log(f"select tokens by class {cls_n}; by sentence index {res['select']['tokens_by_sentence_index']}; names {res['select']['name_tokens']}")

    files = ["train-100000-chunks.tsv", "select-chunks.tsv", "prompts.tsv", "lexicons.json", "select-tokens.npz"]
    manifest = {"protocol": res["protocol"], "built_by": "v6/story001.py data", "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "sources": {f: sha(f"{DIR}/{f}") for f in ("train.txt", "train.txt.story", "dev.txt", "dev.txt.story", "vocab.txt")},
                "files": {f: sha(f"{OUT}/{f}") for f in files}}
    json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)
    res["manifest"] = manifest
    json.dump(res, open("docs/tables/story001-step1.json", "w"), indent=1)
    log(f"step 1 done ({time.time() - t_start:.0f}s); outputs in {OUT}/ with manifest.json")


if __name__ == "__main__":
    if CMD == "data":
        data()
    elif CMD == "pairs":
        pairs_probe()
    else:
        sys.exit(__doc__)
