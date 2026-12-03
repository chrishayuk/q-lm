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
Prototype status: comparator or judge (neural, evaluation only); STORY-CONTEXT-001 data split and transformer
readings; no qlm engine use.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"

import collections, hashlib, json, math, random, resource, subprocess, sys, time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
DIR = "data/ts"
OUT = f"{DIR}/story001"
N_TRAIN, MAX_LEN, FIT_STORIES = 100000, 256, 917
SEL, PROMPT = (1000, 3000), (0, 1000)
BANDS = (1, 3, 7)
LOG = {"data": "docs/tables/story001-step1.log", "pairs": "docs/tables/story001-step1.log",
       "plan": "docs/tables/story001-step3.log", "score": "docs/tables/story001-step3.log",
       "diag": "docs/tables/story001-step3.log"}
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


# --- step 3 ---------------------------------------------------------------------------------------
S_STEPS, S_BATCH, SEEDS = 6000, 64, (1, 2, 3)
STEP3 = "docs/tables/story001-step3.json"
TF = {"TF-ATT-1": ("llama-L1-nomlp-H1", 1), "TF-ATT-4": ("llama-L1-nomlp", 4)}


def s_presented(seed, lens):
    """S's exact presentations: transformer/train.py's Python random calls, replayed (sentences)."""
    random.seed(seed)
    order0 = list(range(len(lens)))
    random.shuffle(order0)  # random.shuffle(train_all)
    k = max(10, len(lens) // 10)
    train = [lens[i] for i in order0[k:]]
    return replay(train, S_BATCH, S_STEPS) | {"train": len(train), "holdback": k}


def replay(train, batch, steps):
    """The training loop's batches: a fresh shuffle each epoch; targets presented, with padding."""
    step, tok, pad = 0, 0, 0
    while step < steps:
        order = list(range(len(train)))
        random.shuffle(order)
        for i in range(0, len(order), batch):
            b = [train[j] for j in order[i:i + batch]]
            tok += sum(b)
            pad += len(b) * max(b)
            step += 1
            if step >= steps:
                break
    return {"targets": tok, "with_padding": pad}


def st_presented(seed, chunks, lens_se, lens_no, batch, steps):
    random.seed(seed)
    random.shuffle(list(range(N_TRAIN)))  # train.py still shuffles train_all first in ST mode
    stories = sorted({c[0] for c in chunks})
    random.shuffle(stories)
    hold = set(stories[: max(10, len(stories) // 10)])
    keep = [i for i, c in enumerate(chunks) if c[0] not in hold]
    state = random.getstate()
    a = replay([lens_no[i] for i in keep], batch, steps)
    random.setstate(state)
    b = replay([lens_se[i] for i in keep], batch, steps)  # same order: replay only reads lengths
    return {"targets_no_story_end": a["targets"], "targets": b["targets"], "with_padding": b["with_padding"],
            "train_chunks": len(keep), "holdback_chunks": len(chunks) - len(keep), "holdback_stories": len(hold)}


def plan():
    t0 = time.time()
    log("=== STORY-CONTEXT-001 step 3 plan: token matching (S's exact presentations replayed from train.py's seeds)")
    sents = read(f"{DIR}/train-100000.txt")
    lens = [len(s) + 1 for s in sents]
    chunks = [list(map(int, l.split("\t"))) for l in open(f"{OUT}/train-100000-chunks.tsv").read().splitlines()[1:]]
    lens_no = [sum(lens[c[1]:c[1] + c[2]]) for c in chunks]
    lens_se = [n + c[4] for n, c in zip(lens_no, chunks)]
    assert max(lens_se) <= MAX_LEN
    S = {s: s_presented(s, lens) for s in SEEDS}
    s_mean = np.mean([S[s]["targets"] for s in SEEDS])
    for s in SEEDS:
        log(f"S seed {s}: {S_STEPS} steps x {S_BATCH} sentences: {S[s]['targets']} target tokens presented, {S[s]['with_padding']} with padding "
            f"(train {S[s]['train']}, holdback {S[s]['holdback']})")
    per_step = s_mean / S_STEPS
    batch = max(1, round(per_step / np.mean(lens_no)))
    guess = round(s_mean / (batch * np.mean(lens_no)))
    best = None
    for steps in range(int(guess * 0.97), int(guess * 1.03) + 1):
        dev_ = []
        for s in SEEDS:
            st = st_presented(s, chunks, lens_se, lens_no, batch, steps)
            dev_.append(abs(st["targets_no_story_end"] - S[s]["targets"]) / S[s]["targets"])
        if best is None or max(dev_) < best[1]:
            best = (steps, max(dev_))
    steps = best[0]
    ST = {s: st_presented(s, chunks, lens_se, lens_no, batch, steps) for s in SEEDS}
    for s in SEEDS:
        d = ST[s]["targets_no_story_end"] / S[s]["targets"] - 1
        log(f"ST seed {s}: {steps} steps x {batch} chunks: {ST[s]['targets_no_story_end']} target tokens (story-end excluded; {d:+.4%} vs S), "
            f"{ST[s]['targets']} with story-end, {ST[s]['with_padding']} with padding (train chunks {ST[s]['train_chunks']}, "
            f"holdback {ST[s]['holdback_chunks']} chunks / {ST[s]['holdback_stories']} stories)")
        assert abs(d) <= 0.01
    res = {"S": {"steps": S_STEPS, "batch": S_BATCH, "per_seed": S}, "ST": {"steps": steps, "batch": batch, "per_seed": ST},
           "rule": "ST batch = round(S target tokens per step / mean chunk targets); steps = the one value, near S tokens / (batch x mean chunk), "
                   "minimising the largest per-seed relative difference in target tokens (story-end excluded) against the same seed's S",
           "max_relative_difference": best[1]}
    out = json.load(open(STEP3)) if os.path.exists(STEP3) else {}
    out["plan"] = res
    json.dump(out, open(STEP3, "w"), indent=1)
    log(f"plan: ST batch {batch}, steps {steps}; largest per-seed difference {best[1]:.4%} ({time.time() - t0:.0f}s)")


def ratio_boot(a, b, rng, reps=10000):
    """Paired bootstrap over stories of (sum bits / sum tokens) for a minus the same for b (GENERATION-001's)."""
    (ba, ta), (bb, tb) = a, b
    n = len(ba)
    idx = rng.integers(0, n, size=(reps, n))
    with np.errstate(invalid="ignore", divide="ignore"):  # a resample can hold no token of a small group: dropped (amendment 2026-12-01T00:05Z)
        d = ba[idx].sum(1) / ta[idx].sum(1) - bb[idx].sum(1) / tb[idx].sum(1)
    point = ba.sum() / ta.sum() - bb.sum() / tb.sum()
    EMPTY.append(int(np.isnan(d).sum()))
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return float(point), float(lo), float(hi)


EMPTY = []


def load_tf_any(gen001, name, heads, extra, device):
    """A TF-ATT checkpoint through GENERATION-001's loader; extra=1 for ST's story-end class."""
    import torch

    gen001.vocab.extend(["<STORY_END>"] * extra)
    try:
        m = gen001.TF(1, heads, "mlp")
    finally:
        del gen001.vocab[len(gen001.vocab) - extra:]
    m.load_state_dict(torch.load(f"{DIR}/{name}.pt", map_location="cpu"), strict=True)
    return m.to(device).eval()


def net_boot(st_g, s_g, st_1, s_1, rng, reps=10000):
    """(ST - S on a group) - (ST - S at sentence index 1), resampling stories once for all four."""
    r = lambda p, i: p[0][i].sum(-1) / p[1][i].sum(-1)  # noqa: E731
    n = len(st_g[0])
    idx = rng.integers(0, n, size=(reps, n))
    d = (r(st_g, idx) - r(s_g, idx)) - (r(st_1, idx) - r(s_1, idx))
    allidx = np.arange(n)
    point = (r(st_g, allidx) - r(s_g, allidx)) - (r(st_1, allidx) - r(s_1, allidx))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def score():
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(1)
    sys.path.insert(0, os.path.join(HERE, "v6"))
    import gen001  # the transformer loader and per-sentence scorer of GENERATION-001 (S, each sentence in isolation)

    t0 = time.time()
    log("=== STORY-CONTEXT-001 step 3 score: S and ST transformers on the story-level select tokens (INTERIM: readings 0, 1, 3)")
    out = json.load(open(STEP3))
    steps, batch = out["plan"]["ST"]["steps"], out["plan"]["ST"]["batch"]
    meta = dict(np.load(f"{OUT}/select-tokens.npz"))
    dev = read(f"{DIR}/dev.txt")
    sel_lines = sorted(set(meta["line"].tolist()))
    # S: the saved per-token dumps over dev 1000-2999 (each sentence in isolation), sliced to the select stories
    off = np.cumsum([0] + [len(dev[i]) + 1 for i in range(*SEL)])
    take = np.concatenate([np.arange(off[i - SEL[0]], off[i - SEL[0] + 1]) for i in sel_lines])
    bits, gate0a = {}, {}
    for fam, (stem, heads) in TF.items():
        for seed in SEEDS:
            s_name, st_name = f"{stem}-sel-100000-s{seed}", f"{stem}-story-b{batch}-st{steps}-sel-100000-s{seed}"
            s_dump = -np.load(f"{DIR}/{s_name}.tok.npy")[take]
            # re-score S on exactly these sentences, alone, as a check on the slice
            m = gen001.load_tf((s_name, 1, heads, "mlp"))
            rs = np.concatenate(gen001.tf_token_bits(m, [dev[i] for i in sel_lines]))
            gap = float(np.abs(rs - s_dump).max())
            st_dump = -np.load(f"{DIR}/{st_name}.tok.npy")
            assert len(st_dump) == len(s_dump) == len(meta["line"]), (len(st_dump), len(s_dump))
            bits[(fam, seed, "S")], bits[(fam, seed, "ST")] = s_dump, st_dump
            # reading 0a (amendment 2026-11-30T23:39Z): the same ST checkpoint on each story's first sentence,
            # within its chunk (the saved ST dump) and as an isolated sentence (S execution)
            stm = load_tf_any(gen001, st_name, heads, 1, gen001.device)
            firsts = [i for i in sel_lines if meta["sent_index"][meta["line"] == i][0] == 1]
            iso = np.concatenate(gen001.tf_token_bits(stm, [dev[i] for i in firsts]))
            within = st_dump[np.isin(meta["line"], firsts)]
            assert len(iso) == len(within)
            g0 = {"max": float(np.abs(iso - within).max()), "mean": float(np.abs(iso - within).mean()), "tokens": len(iso), "sentences": len(firsts)}
            g0["pass"] = g0["max"] <= 1e-4 and g0["mean"] <= 1e-5
            gate0a[f"{fam}-s{seed}"] = g0
            log(f"reading 0a {fam} s{seed}: first sentences ({len(firsts)}, {len(iso)} tokens) within the chunk vs alone, same checkpoint: "
                f"max {g0['max']:.1e}, mean {g0['mean']:.1e} bits: {'PASS' if g0['pass'] else 'FAIL'}")
            log(f"{fam} s{seed}: S {s_dump.mean():.4f} (re-scored alone: max gap {gap:.1e}), ST {st_dump.mean():.4f} bits/token over {len(st_dump)} tokens")
            out.setdefault("per_arm", {})[f"{fam}-s{seed}"] = {"S": float(s_dump.mean()), "ST": float(st_dump.mean()), "S_rescore_max_gap": gap,
                                                              "S_name": s_name, "ST_name": st_name}
    out["reading_0a"] = gate0a
    if not all(g["pass"] for g in gate0a.values()):
        json.dump(out, open(STEP3, "w"), indent=1)
        log(f"reading 0a FAILED for {[k for k, g in gate0a.items() if not g['pass']]}: no further reading is computed; investigate first")
        return
    stories = np.unique(meta["story"])
    sidx = np.searchsorted(stories, meta["story"])
    si, cls = meta["sent_index"], meta["cls"]
    groups = {"index 1": si == 1, "index >= 2": si >= 2, "index 2": si == 2, "index 3-5": (si >= 3) & (si <= 5), "index 6+": si >= 6,
              "(a) same sentence": cls == 1, "(b) earlier sentence only": cls == 2, "(c) new": cls == 3,
              "(b) at index >= 2": (cls == 2) & (si >= 2), "END": cls == 0,
              "names, in an earlier sentence": meta["name_earlier_sentence"], "names, first mention": meta["name"] & (cls == 3), "all": si > 0}
    # reading 6 (amendment 2026-11-30T23:22Z): name tokens by the sentence distance k to the previous mention in the chunk
    words = np.array([w for i in sel_lines for w in dev[i] + ["END"]])
    k_dist = np.full(len(words), -1)
    last = {}
    for t in range(len(words)):
        if t == 0 or meta["chunk"][t] != meta["chunk"][t - 1]:
            last = {}
        if meta["name"][t] and words[t] in last:
            k_dist[t] = si[t] - last[words[t]]
        last[words[t]] = si[t]
    the = words == "the"
    buckets = {"k=0": (0, 0), "k=1": (1, 1), "k=2": (2, 2), "k=3-4": (3, 4), "k=5-9": (5, 9), "k=10+": (10, 10**6)}
    for lab, ex in (("with 'the'", np.zeros(len(words), bool)), ("without 'the'", the)):
        groups[f"names, in an earlier sentence ({lab})"] = meta["name_earlier_sentence"] & ~ex
        groups[f"names, first mention ({lab})"] = meta["name"] & (cls == 3) & ~ex
        for b, (lo_, hi_) in buckets.items():
            groups[f"reading 6 {b} ({lab})"] = (k_dist >= lo_) & (k_dist <= hi_) & ~ex
    out["name_tokens_the"] = {"name tokens": int(meta["name"].sum()), "of which 'the'": int((meta["name"] & the).sum())}
    log(f"name lexicon's flagged 'the': {out['name_tokens_the']}")

    def per_story(v, mask):
        return np.bincount(sidx[mask], v[mask], minlength=len(stories)), np.bincount(sidx[mask], minlength=len(stories)).astype(float)

    rng = np.random.default_rng(0)
    res = {}
    for g, mask in groups.items():
        res[g] = {"tokens": int(mask.sum())}
        for fam in TF:
            for seeds in [SEEDS] + [(s,) for s in SEEDS]:
                pool = lambda c: tuple(sum(x) for x in zip(*(per_story(bits[(fam, s, c)], mask) for s in seeds)))  # noqa: E731
                a, b = pool("ST"), pool("S")
                pt, lo, hi = ratio_boot(a, b, rng)
                key = fam if len(seeds) == 3 else f"{fam}-s{seeds[0]}"
                res[g][key] = {"S": float(b[0].sum() / b[1].sum()), "ST": float(a[0].sum() / a[1].sum()), "ST-S": pt, "ci95": [lo, hi], "empty_resamples": EMPTY[-1],
                               "counts": bool((lo > 0 or hi < 0) and abs(pt) >= 0.05)}
                if len(seeds) == 3 or g == "index 1":
                    log(f"{g} ({int(mask.sum())} tokens) {key}: S {res[g][key]['S']:.4f}, ST {res[g][key]['ST']:.4f}, ST - S {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                        + (" counts" if res[g][key]["counts"] else ""))
    for g in res:
        if g.startswith("reading 6"):
            res[g]["descriptive_only"] = res[g]["tokens"] < 100
            for v in res[g].values():
                if isinstance(v, dict) and res[g]["tokens"] < 100:
                    v["counts"] = False
    # readings 1 and 3 net of 0b (the index-1 training-regime effect): (ST - S on the group) - (ST - S at index 1)
    m1 = groups["index 1"]
    for g, mask in groups.items():
        if g in ("index 1", "all", "END") or g.startswith("reading 6"):
            continue
        res[g]["net_of_0b"] = {}
        for fam in TF:
            pool = lambda c, mk: tuple(sum(x) for x in zip(*(per_story(bits[(fam, s, c)], mk) for s in SEEDS)))  # noqa: E731
            pt, lo, hi = net_boot(pool("ST", mask), pool("S", mask), pool("ST", m1), pool("S", m1), rng)
            res[g]["net_of_0b"][fam] = {"diff": pt, "ci95": [lo, hi], "counts": bool((lo > 0 or hi < 0) and abs(pt) >= 0.05)}
            log(f"{g} net of 0b, {fam}: {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]" + (" counts" if res[g]["net_of_0b"][fam]["counts"] else ""))
    out["interim"] = {"label": "INTERIM: transformer readings 0a, 0b, 1, 3, 6 only; Q-LM arms not yet fitted",
                      "order": "0a gate first; 0b = 'index 1' ST - S (descriptive); readings 1 and 3 as registered and net of 0b", "bootstrap": "paired over the 121 stories, 95%, 10,000 resamples, seeds pooled per family",
                      "readings": res}
    json.dump(out, open(STEP3, "w"), indent=1)
    log(f"score done ({time.time() - t0:.0f}s)")


def diag():
    """Reading 0 investigation (sentence index 1): causality, the ST model on sentences in isolation,
    and where in the first sentence the difference sits. CPU, one thread."""
    import torch
    import torch.nn.functional as F
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.set_num_threads(1)
    fam, seed = sys.argv[2], int(sys.argv[3])
    stem, heads = TF[fam]
    plan_ = json.load(open(STEP3))["plan"]["ST"]
    vocab = ["<PAD>", "<S>", "END"] + [w for w in open(f"{DIR}/vocab.txt").read().split() if w != "END"]

    sys.path.insert(0, os.path.join(HERE, "v6"))
    import gen001

    load = lambda name, extra: load_tf_any(gen001, name, heads, extra, "cpu")  # noqa: E731

    st = load(f"{stem}-story-b{plan_['batch']}-st{plan_['steps']}-sel-100000-s{seed}", 1)
    sm = load(f"{stem}-sel-100000-s{seed}", 0)
    index = {w: i for i, w in enumerate(vocab)}
    SEND = len(vocab)

    def cost(m, x, y):
        with torch.no_grad():
            lg = m(torch.tensor([x]))[0].double()
        lg[:, 0] = lg[:, 1] = float("-inf")
        return (-F.log_softmax(lg, -1).gather(-1, torch.tensor(y)[:, None])[:, 0] / math.log(2)).numpy()

    dev = read(f"{DIR}/dev.txt")
    chunks = [list(map(int, l.split("\t"))) for l in open(f"{OUT}/select-chunks.tsv").read().splitlines()[1:]]
    seqs = [st_sequence(dev, c) for c in chunks]
    enc = lambda ws: [index[w] if w in index else SEND for w in ws]  # noqa: E731
    # 1. causality: replace everything from a cut point on with random tokens; earlier costs must not move
    rng = np.random.default_rng(0)
    worst = 0.0
    for x, y in seqs[:30]:
        x, y = enc(x), enc(y)
        cut = len(x) // 2
        x2 = x[:cut] + list(rng.integers(3, len(vocab), len(x) - cut))
        worst = max(worst, float(np.abs(cost(st, x, y)[:cut] - cost(st, x2, y)[:cut]).max()))
    log(f"diag {fam}-s{seed}: causality: max change in costs before the cut when everything after it is randomised: {worst:.2e} (30 chunks)")
    # 2. every select sentence alone ([START] + words -> words + END), under ST and S
    meta = dict(np.load(f"{OUT}/select-tokens.npz"))
    lines = sorted(set(meta["line"].tolist()))
    si_line = {int(l): int(k) for l, k in zip(meta["line"], meta["sent_index"])}
    first_in_chunk = {c[1] for c in chunks}
    alone = {"ST": {}, "S": {}}
    for name, m in (("ST", st), ("S", sm)):
        for l in lines:
            s_ = dev[l]
            alone[name][l] = cost(m, enc(["<S>"] + s_), enc(s_ + ["END"]))
    in_chunk = []
    for (x, y) in seqs:
        c_ = cost(st, enc(x), enc(y))
        in_chunk.append(c_[np.array(y) != "<STORY_END>"])
    in_chunk = np.concatenate(in_chunk)
    rows = {}
    for lab, sel_ in (("index 1", lambda l: si_line[l] == 1), ("index >= 2, first in its chunk", lambda l: si_line[l] >= 2 and l in first_in_chunk),
                      ("index >= 2", lambda l: si_line[l] >= 2), ("index 2", lambda l: si_line[l] == 2), ("index 6+", lambda l: si_line[l] >= 6)):
        ls = [l for l in lines if sel_(l)]
        mask = np.isin(meta["line"], ls)
        rows[lab] = {"sentences": len(ls), "tokens": int(mask.sum()), "ST in chunk": float(in_chunk[mask].mean()),
                     "ST alone": float(np.concatenate([alone["ST"][l] for l in ls]).mean()),
                     "S alone": float(np.concatenate([alone["S"][l] for l in ls]).mean())}
        log(f"diag {fam}-s{seed}: {lab} ({len(ls)} sentences, {int(mask.sum())} tokens): ST in its chunk {rows[lab]['ST in chunk']:.4f}, "
            f"ST on the sentence alone {rows[lab]['ST alone']:.4f}, S alone {rows[lab]['S alone']:.4f}")
    # 3. index-1 cost by position in the sentence; how formulaic story openings are
    ones = [l for l in lines if si_line[l] == 1]
    bypos = {p_: (float(np.mean([alone["S"][l][p_] for l in ones if len(alone["S"][l]) > p_])), float(np.mean([alone["ST"][l][p_] for l in ones if len(alone["ST"][l]) > p_])))
             for p_ in range(8)}
    log(f"diag {fam}-s{seed}: index 1 by position (S alone, ST alone): " + ", ".join(f"{p_} {a:.2f}/{b:.2f}" for p_, (a, b) in bypos.items()))
    opens = collections.Counter(" ".join(dev[l][:4]) for l in ones).most_common(3)
    tr_open = collections.Counter()
    sents = read(f"{DIR}/train.txt")[:N_TRAIN]
    sid = [int(l) for l in open(f"{DIR}/train.txt.story")][:N_TRAIN]
    firsts = [i for i in range(N_TRAIN) if i == 0 or sid[i] != sid[i - 1]]
    share = lambda idx: sum(1 for i in idx if sents[i][:4] == ["once", "upon", "a", "time"]) / len(idx)  # noqa: E731
    log(f"diag: select first sentences' commonest openings {opens}; train: 'once upon a time' opens {share(firsts):.1%} of first sentences, "
        f"{sum(1 for s_ in sents if s_[:4] == ['once', 'upon', 'a', 'time']) / N_TRAIN:.1%} of all sentences")
    out = json.load(open(STEP3))
    out.setdefault("diag_reading0", {})[f"{fam}-s{seed}"] = {"causality_max_change": worst, "rows": rows,
                                                            "index1_by_position_S_ST_alone": bypos, "select_first_sentence_openings": opens,
                                                            "train_once_upon_a_time_share_first_sentences": share(firsts)}
    json.dump(out, open(STEP3, "w"), indent=1)


if __name__ == "__main__":
    if CMD == "data":
        data()
    elif CMD == "pairs":
        pairs_probe()
    elif CMD == "plan":
        plan()
    elif CMD == "score":
        score()
    elif CMD == "diag":
        diag()
    else:
        sys.exit(__doc__)
