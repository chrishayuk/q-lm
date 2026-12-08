"""COPY-ABLATE (2026-12-08 night): which existing mechanism makes dv3c's generation reinforce its own repeated words?
Everything frozen; one component removed per arm, through the engine:
  full          dv3c as fitted
  -cache        story-memory cache_content = 0 (the content-word cache)
  -stop         cache_stop = 0          -trigger   trigger = 0          -signed   signed = 0
  -insent       in_sentence = 0 (the current sentence's own words)
  -memory       all five story coefficients = 0
  -read         the story read removed (states without the vector read of earlier sentences)
FEEDBACK (teacher-forced on the SAME text, dv3c's own top-k 20 / T 0.7 generations from runs/diag/gen-sample.jsonl):
for every generated content word w at position t, log P_t(w) (when it was generated) and log P_{t+1}(w) (that the very
next token is w again); feedback = mean[log P_{t+1}(w) - log P_t-baseline], reported as the mean log P_{t+1}(w) and the
mean change in log P(w) from position t to t+1. Also at LOOP positions (w_t = w_{t-1}): log P(w once more).
GENERATION: the same 40 fresh prompts, top-k 20 / T 0.7, 3 sentences, one sample per arm (common random numbers):
repeated-trigram rate, runs of >= 3 identical tokens, distinct-2.
    python3 v6/copy_ablate.py OUT.json"""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); os.chdir(ROOT)
import engine_candidate as EC  # noqa: E402
OUT = sys.argv[1] if len(sys.argv) > 1 else "runs/diag/copy-ablate.json"
sys.argv = [sys.argv[0], "sample", "docs/tables/explore/candidates/dv3c-ro100k-engine.json", "/dev/null"]
import diag_gen as DG  # noqa: E402  (reuses its backend, decoding and fresh stories)
B = DG.B; base = B.engine; P0 = base.story()["params"]


def arm_engine(name):
    if name == "full":
        return base
    if name == "-read":
        M, _, spec = EC.build("docs/tables/explore/candidates/dv3c-ro100k-engine.json")
        z = np.load(os.path.join(ROOT, spec["state"])); st = {k: z[k] for k in z.files}; nrm = np.load(os.path.join(ROOT, spec["norm"]))
        x = st["INT"]; m = len(x) // (2 * EC.DS + EC.DO); c = np.ascontiguousarray
        P, R, O = x[:EC.DS * m].reshape(EC.DS, m), x[EC.DS * m:2 * EC.DS * m].reshape(EC.DS, m), x[2 * EC.DS * m:].reshape(m, EC.DO)
        import qlm
        blk = qlm.Interaction(c(P), c(R), c(O), c(nrm["mu"]), c(nrm["sd"]))
        return M.engine.with_readout(c(st["W"])).with_interaction(blk)
    if name == "-memory":
        return base.with_story_params(**{k: 0.0 for k in P0})
    key = {"-cache": "cache_content", "-stop": "cache_stop", "-trigger": "trigger", "-signed": "signed", "-insent": "in_sentence"}[name]
    return base.with_story_params(**{key: 0.0})


def is_content(w):
    return w not in DG.STOP and re.match(r"^[a-z]+$", w) is not None


ARMS = ["full", "-cache", "-stop", "-trigger", "-signed", "-insent", "-memory", "-read"]
texts = [json.loads(l) for l in open("runs/diag/gen-sample.jsonl")]
texts = [t for t in texts if t["rule"] == "k20T0.7"]
stories = DG.stories()[:40]
res = {}
for name in ARMS:
    B.engine = arm_engine(name)
    fb, loop, d_up = [], [], []
    for t in texts:
        s = DG.session_with(t["prompt"])
        for g in t["gen"]:
            ws = g.split(); toks = [DG.IX[w] for w in ws]
            prev_lp = None
            for i, (w, tok) in enumerate(zip(ws, toks)):
                lp = np.asarray(s.next_log_probs())
                if i > 0 and ws[i - 1] == w and is_content(w):
                    loop.append(lp[tok])  # w generated at t-1 and again at t: log P at t of the repeat
                s.push(tok)
                if is_content(w):
                    nxt = np.asarray(s.next_log_probs())[tok]
                    fb.append(nxt); d_up.append(nxt - lp[tok])
            s.push(DG.END)
    # generation under the arm
    rep3, runs3, d2 = [], [], []
    for si, st in enumerate(stories):
        rng = np.random.default_rng([si, 0, 7]); s = DG.session_with(st[:2]); gens = []
        for _ in range(3):
            g, _ = DG.generate(s, {"kind": "T", "T": 0.7, "k": 20}, rng); gens.append(g)
        ws = " ".join(gens).split()
        tri = [tuple(ws[i:i + 3]) for i in range(len(ws) - 2)]
        rep3.append(1 - len(set(tri)) / len(tri) if tri else 0.0)
        runs3.append(any(ws[i] == ws[i + 1] == ws[i + 2] for i in range(len(ws) - 2)))
        bg = list(zip(ws, ws[1:])); d2.append(len(set(bg)) / max(len(bg), 1))
    res[name] = {"next_lp_same_word": float(np.mean(fb)), "delta_lp_t_to_t1": float(np.mean(d_up)),
                 "p_repeat_again_at_loop": float(np.mean(np.exp(loop))) if loop else None, "n_loop_positions": len(loop),
                 "gen_rep3": float(np.mean(rep3)), "gen_runs3": float(np.mean(runs3)), "gen_distinct2": float(np.mean(d2)),
                 "params": B.engine.story()["params"] if B.engine.story() else None}
    r = res[name]
    print(f"{name:9s} logP(w at t+1) {r['next_lp_same_word']:7.3f}  dlogP t->t+1 {r['delta_lp_t_to_t1']:+7.3f}  "
          f"P(repeat | loop) {r['p_repeat_again_at_loop'] or float('nan'):.3f} (n {len(loop)}) | gen rep3 {r['gen_rep3']:.3f} "
          f"runs>=3 {r['gen_runs3']:.2f} dist2 {r['gen_distinct2']:.3f}", flush=True)
json.dump(res, open(OUT, "w"), indent=1)
