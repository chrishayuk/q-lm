"""EXPLORATORY (2026-12-05): benchmark of native FR and FR-story inference through the engine (qlm main b038707):
checkpoint size and load, incremental story generation and scoring throughput, the per-token cost against the position
in the story (context-length scaling), and peak memory. Single thread unless stated (the session path is one
thread; score_stories runs stories in parallel).
  load      BlockModel load time; resident memory after load (separate subprocess per checkpoint)
  score     score_stories (full path, parallel over stories) and a StorySession push loop, tokens per second
  generate  StorySession next_log_probs + sample per token (the engine's own inverse-CDF sampler), tokens per second
  scaling   ms per pushed token by story position bucket over long synthetic stories made by concatenating dev stories
            (the story memory's cost grows with the story's distinct words; the block's with the sentence prefix)
Usage: QLM_REPR=<engine build> python3 v6/bench_story_native.py [--quick]. Output: docs/tables/explore/bench-story-native.json.
Dev stories only (data/ts/dev.txt, lines 0-999); confirm5 is not read.
Prototype status: experiment harness (benchmark)."""
import argparse, json, os, resource, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if os.environ.get("QLM_REPR"):
    sys.path.insert(0, os.environ["QLM_REPR"])
import qlm  # noqa: E402

FR = "ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR"
CKPTS = {"FR": FR, "FR-story": FR + "-story"}


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def du(path):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def dev_stories(vocab):
    """Dev stories 0-999 lines as token-id sentences (END appended), grouped by data/ts/dev.txt.story."""
    idx = {w: i for i, w in enumerate(vocab)}
    unk, end = idx.get("<unk>"), len(vocab)
    lines = open(os.path.join(ROOT, "data/ts/dev.txt")).read().splitlines()[:1000]
    sid = [int(x) for x in open(os.path.join(ROOT, "data/ts/dev.txt.story"))][:1000]
    out, cur, last = [], [], None
    for l, s in zip(lines, sid):
        if s != last and cur:
            out.append(cur)
            cur = []
        last = s
        if l.split():
            cur.append([idx.get(w, unk) for w in l.split()] + [end])
    if cur:
        out.append(cur)
    return out


def load_child(path):
    code = (f"import sys,time,resource;sys.path.insert(0,{os.environ.get('QLM_REPR', '')!r});import qlm;t=time.time();"
            f"m=qlm.BlockModel({path!r});print(time.time()-t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30)")
    o = subprocess.check_output([sys.executable, "-c", code], text=True).split()
    return {"load_s": round(float(o[0]), 3), "peak_rss_gb_after_load": round(float(o[1]), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    res = {"engine_module": qlm.__file__, "engine_revision": getattr(qlm, "ENGINE_REVISION", None),
           "machine": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
           "cores": os.cpu_count(), "checkpoints": {}}
    for name, path in CKPTS.items():
        r = {"path": path, "size_mb": round(du(path) / 2**20, 1), **load_child(path)}
        m = qlm.BlockModel(path)
        r["id"] = m.id
        vocab = open(os.path.join(path, "vocab.txt")).read().splitlines()
        stories = dev_stories(vocab)
        if a.quick:
            stories = stories[:20]
        ntok = sum(len(s) for st in stories for s in st)
        maxt = max(sum(len(s) for s in st) for st in stories) + 1
        # score: full path (parallel) and the session (one thread)
        t = time.time()
        m.score_stories(stories, maxt)
        r["score_parallel_tok_s"] = round(ntok / (time.time() - t))
        t, n = time.time(), 0
        for st in stories[:40]:
            s = m.story_session(maxt)
            for sent in st:
                for tok in sent:
                    s.push(tok)
                    n += 1
        r["score_session_tok_s"] = round(n / (time.time() - t))
        # generate: next_log_probs + the engine's sampler, one thread
        rng = np.random.default_rng(0)
        t, n = time.time(), 0
        for k in range(10 if a.quick else 40):
            s = m.story_session(4000)
            words = 0
            while words < 150:
                tok = s.sample(rng.random())
                s.push_unscored(tok)
                n += 1
                words += tok < len(vocab) and vocab[tok].isalpha()
        r["generate_tok_s"] = round(n / (time.time() - t))
        # scaling: concatenate dev stories into stories of ~3000 tokens; ms per push by position bucket
        flat = [s for st in stories for s in st]
        buckets = [0, 250, 500, 1000, 2000, 3000]
        times = {b: [] for b in buckets[:-1]}
        for rep in range(3 if a.quick else 6):
            s = m.story_session(4000)
            pos, i = 0, rep * 37
            while pos < buckets[-1]:
                sent = flat[i % len(flat)]
                i += 1
                for tok in sent:
                    t0 = time.perf_counter()
                    s.next_log_probs()
                    s.push_unscored(tok)
                    dt = time.perf_counter() - t0
                    b = max(x for x in buckets[:-1] if x <= pos) if pos < buckets[-1] else None
                    if b is not None:
                        times[b].append(dt)
                    pos += 1
        r["scaling_ms_per_token"] = {f"{lo}-{hi}": round(1000 * float(np.median(times[lo])), 4)
                                     for lo, hi in zip(buckets, buckets[1:])}
        r["stories"], r["tokens"] = len(stories), ntok
        res["checkpoints"][name] = r
        print(name, json.dumps(r), flush=True)
    res["peak_rss_gb_process"] = round(rss_gb(), 3)
    out = "docs/tables/explore/bench-story-native.json"
    json.dump(res, open(out, "w"), indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
