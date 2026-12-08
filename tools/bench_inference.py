"""Inference performance baseline (2026-12-03): Q-LM engine against the matched transformers, CPU only, same machine.
Q-LM (the canonical engine CLI, target/release/qlm; checkpoints ctx100k-H1@10-T: 100k, HMM role filter + attention +
full-vocabulary readout; day-100k-BCh40-pen-T: no role block; ctx10k-H1@10-T: 10k):
  1. single-stream generation: `qlm block bench` (incremental session, one thread, sample to END or 40 tokens);
  2. per-step cost against context length: `qlm block score --session` (the generation path: one token appended at a
     time through the session, no sampling) on sentences of fixed length L, one thread; and the batched Fast path
     (`score`, one thread) for comparison;
  3. parallel throughput: `bench`'s parallel evaluation at RAYON_NUM_THREADS 1/4/8, and P concurrent single-stream
     generators (P processes of `bench`), aggregate steps/s.
Transformers (torch CPU; comparators, never part of Q-LM): TF-ATT-1 and TF-ATT-4 (1 layer, no MLP, d 128; the
programme's matched attention comparators, 100k seed 1) and the 4-layer llama J1 (d 128, with MLP):
  1. single-stream generation with a KV cache, one thread (torch.set_num_threads(1)), sampling to END or 40 tokens;
  2. per-token cost against context length L, one thread: incremental decoding with the cache, and full-sequence
     scoring;
  3. parallel throughput: batched scoring (batch 64) and batched generation (64 streams) at 1/4/8 threads.
Both systems use the same word-level vocabulary, so tokens are words (and punctuation): tokens/s compare like for
like here. For conventional subword LLMs the GPT-2 BPE tokenizer's tokens per word-token on dev text is reported.
Machine load (another session's job) is recorded; figures are medians of 3 repeats.
Usage: python3 tools/bench_inference.py. Output: docs/tables/bench-inference.json.
Prototype status: comparator or judge (neural, evaluation only); inference timing of the Q-LM engine CLI and the
transformer comparators; uses qlm-cli::block (bench, score), qlm-block::session."""
import json, os, platform, statistics, subprocess, sys, time

import numpy as np

QLM = os.environ.get("QLM_BIN", os.path.expanduser("~/chris-source/qlm/target/release/qlm"))
CKS = ["ckpt/ctx100k-H1@10-T", "ckpt/day-100k-BCh40-pen-T", "ckpt/ctx10k-H1@10-T"]
LENS = [5, 10, 20, 40, 80, 160]
REP = 3
SCR = "runs/bench-inference"
os.makedirs(SCR, exist_ok=True)
res = {"note": __doc__.split("\n")[0], "machine": {"cpu": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
       "logical_cpus": os.cpu_count(), "platform": platform.platform(), "load_at_start": os.getloadavg()}, "qlm": {}, "transformer": {}}
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v6"))
import qlm_build  # noqa: E402  the engine build loaded (QLM_PKG, default; QLM_REPR, explicit): recorded, the timings use QLM_BIN
res["qlm_build"] = qlm_build.build()


def run(args, env=None):
    t = time.perf_counter()
    out = subprocess.run(args, capture_output=True, text=True, check=True, env={**os.environ, **(env or {})}).stdout
    return out, time.perf_counter() - t


def bench_lines(out):
    r = {}
    for line in out.splitlines():
        if "steps/s" in line or "tokens/s" in line:
            k = line.split(":")[0].strip()
            r[k] = float(line.split("=")[-1].split()[0])
    return r


# dev text for fixed-length sentences (concatenated words, END removed; out of distribution beyond ~40, timing only)
words = [w for line in open("data/ts/dev.txt").read().splitlines()[:3000] for w in line.split("\t")[-1].split() if w != "END"]
for L in LENS:
    with open(f"{SCR}/len-{L}.txt", "w") as f:
        for i in range(max(2, 6000 // L)):
            f.write(" ".join(words[i * L:(i + 1) * L]) + "\n")

for ck in CKS:
    r = {}
    for th in (1, 4, 8):
        reps = [bench_lines(run([QLM, "block", "bench", ck, "--sentences", "2000", "--seed", str(s + 1)], {"RAYON_NUM_THREADS": str(th)})[0]) for s in range(REP)]
        r[f"bench RAYON {th}"] = {k: statistics.median(x[k] for x in reps) for k in reps[0]}
    for L in LENS:
        f = f"{SCR}/len-{L}.txt"
        n_tok = sum(len(l.split()) + 1 for l in open(f) if l.strip())
        base = statistics.median(run([QLM, "block", "inspect", ck], {"RAYON_NUM_THREADS": "1"})[1] for _ in range(REP))  # process start + checkpoint load
        ses = statistics.median(run([QLM, "block", "score", ck, f, "--session"], {"RAYON_NUM_THREADS": "1"})[1] for _ in range(REP))
        fast = statistics.median(run([QLM, "block", "score", ck, f], {"RAYON_NUM_THREADS": "1"})[1] for _ in range(REP))
        r[f"context {L}"] = {"tokens": n_tok, "startup_s": base, "session_tokens_per_s": n_tok / max(ses - base, 1e-9), "fast_tokens_per_s": n_tok / max(fast - base, 1e-9)}
    for P in (1, 4, 8):
        t = time.perf_counter()
        ps = [subprocess.Popen([QLM, "block", "bench", ck, "--sentences", "1000", "--seed", str(100 + i)], stdout=subprocess.PIPE, text=True, env={**os.environ, "RAYON_NUM_THREADS": "1"}) for i in range(P)]
        outs = [p.communicate()[0] for p in ps]
        steps = sum(int(o.split("generation")[1].split(":")[1].split()[0]) for o in outs)
        gen_rates = [bench_lines(o)["generation (incremental session, one thread)"] for o in outs]
        r[f"{P} concurrent generators"] = {"aggregate_steps_per_s": float(sum(gen_rates)), "per_stream_median": float(statistics.median(gen_rates)), "steps": steps}
    r["checkpoint_MB"] = sum(os.path.getsize(os.path.join(ck, x)) for x in os.listdir(ck)) / 1e6
    res["qlm"][ck] = r
    print(ck, json.dumps(r)[:600], flush=True)

# ---- transformers (comparators)
sys.argv = [sys.argv[0]]
sys.modules["torchvision"] = None
os.environ.setdefault("AMEND", "")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v6"))
import gen001 as g  # noqa: E402
import torch  # noqa: E402

g.device = "cpu"
TFS = {"TF-ATT-1": ("llama-L1-nomlp-H1-sel-100000-s1", 1, 1, "mlp"), "TF-ATT-4": ("llama-L1-nomlp-sel-100000-s1", 1, 4, "mlp"), "J1 llama 4-layer": ("llama-100000-s1", 4, 4, "")}
ids_text = [[g.index[w] for w in words[i * 40:(i + 1) * 40]] for i in range(200)]


def tf_generate(m, n_streams, steps_cap=40, seed=0):
    """Batched sampling with a KV cache; streams finish at END. Returns generated tokens."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.full((n_streams, 1), g.BOS, dtype=torch.long)
    past, alive, tot = None, torch.ones(n_streams, dtype=torch.bool), 0
    with torch.no_grad():
        for _ in range(steps_cap):
            o = m.hf(input_ids=x, past_key_values=past, use_cache=True)
            past = o.past_key_values
            lg = o.logits[:, -1].float()
            lg[:, g.PAD] = float("-inf")
            lg[:, g.BOS] = float("-inf")
            nxt = torch.multinomial(torch.softmax(lg, -1), 1, generator=gen)
            tot += int(alive.sum())
            alive &= nxt[:, 0] != g.EOS
            if not alive.any():
                break
            x = nxt
    return tot


for name, spec in TFS.items():
    m = g.load_tf(spec).to("cpu").eval()
    r = {"parameters": int(sum(p.numel() for p in m.parameters()))}
    for th in (1, 4, 8):
        torch.set_num_threads(th)
        rs = []
        for s in range(REP):
            t = time.perf_counter()
            n = sum(tf_generate(m, 1, seed=1000 * s + i) for i in range(100 if th == 1 else 30))
            rs.append(n / (time.perf_counter() - t))
        r[f"single-stream generation, {th} threads"] = statistics.median(rs)
        rs = []
        for s in range(REP):
            t = time.perf_counter()
            n = tf_generate(m, 64, seed=s)
            rs.append(n / (time.perf_counter() - t))
        r[f"64-stream batched generation, {th} threads"] = statistics.median(rs)
        rs = []
        for s in range(REP):
            batch = torch.tensor([[g.BOS] + q for q in ids_text[:64]])
            t = time.perf_counter()
            with torch.no_grad():
                m.hf(input_ids=batch).logits.float().log_softmax(-1)
            rs.append(batch.numel() / (time.perf_counter() - t))
        r[f"batched scoring (64 x 41), {th} threads"] = statistics.median(rs)
    torch.set_num_threads(1)
    for L in LENS:
        ctx = torch.tensor([[g.BOS] + (words_ids := [g.index[w] for w in words[:L]])])
        with torch.no_grad():
            o = m.hf(input_ids=ctx[:, :-1], use_cache=True)
            rs = []
            for s in range(REP):
                past = o.past_key_values
                t = time.perf_counter()
                k = 0
                for _ in range(20):  # 20 incremental steps at context ~L (cache copied per step is avoided: past grows)
                    o2 = m.hf(input_ids=ctx[:, -1:], past_key_values=past, use_cache=True)
                    k += 1
                    o2.logits.float().log_softmax(-1)
                rs.append(k / (time.perf_counter() - t))
                o = m.hf(input_ids=ctx[:, :-1], use_cache=True)
            t = time.perf_counter()
            for _ in range(5):
                m.hf(input_ids=ctx).logits.float().log_softmax(-1)
            full = 5 * ctx.numel() / (time.perf_counter() - t)
        r[f"context {L}"] = {"incremental_steps_per_s": statistics.median(rs), "full_scoring_tokens_per_s": full}
    res["transformer"][name] = r
    print(name, json.dumps(r)[:600], flush=True)

# ---- word-level tokens vs subword (GPT-2 BPE)
from transformers import GPT2TokenizerFast  # noqa: E402

tok = GPT2TokenizerFast.from_pretrained("gpt2")
text = [l.split("\t")[-1].replace(" END", "") for l in open("data/ts/dev.txt").read().splitlines()[:2000]]
nw = sum(len(t.split()) for t in text)
nb = sum(len(tok(" ".join(t.split())).input_ids) for t in text)
res["gpt2_bpe_tokens_per_word_token"] = nb / nw
res["load_at_end"] = os.getloadavg()
json.dump(res, open("docs/tables/bench-inference.json", "w"), indent=1)
print("done", json.dumps({"bpe_per_word": nb / nw, "load": os.getloadavg()}), flush=True)
