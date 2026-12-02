"""QLM-BLOCK-PARITY-001 step 6: the frozen comparisons on the select split (dev 1000-2999).

Reads the per-token dumps (Q-LM: runs/parity/fblock-*.tok.npy, memory arms under memory
semantics v2, "-m2"; transformers: data-ts/llama*-sel-N-sS.tok.npy), all over the same 25,865
select-split tokens in corpus order.

- **Admission:** every expected arm and seed must be present and qualified; otherwise the
  analysis stops and lists what is missing (no partial analysis is admitted).
- Breakdowns: position (0, 1, 2, 3, 4, 5-9, 10+; 0-1, 2-4, 5+), frequency (rank by
  train-100000 counts: top 50, 51-500, rarer, END), retrieval-eligible (the target word occurred
  earlier in the same sentence).
- Transformer arms: per-token bits averaged over seeds; the range of the arm's total across seeds.
- Paired differences, and component shortfalls as differences of differences, each with a 95%
  interval from 10,000 bootstrap resamples of select-split stories.
- A difference counts if its interval excludes 0, |d| >= 0.05, and |d| exceeds the transformer
  seed range of the contrast (paired by seed).
- The compression record: one entry per model, with cost, exposure and budget fields; every
  entry is validated before any is appended.

    <qlm venv python> -E -P -u v6/parity_analysis.py               # the full experiment
    <qlm venv python> -E -P -u v6/parity_analysis.py --stage primary   # revision 4: the primary
                      grid and the width-32 ladder; every sensitivity control reported as pending
    <qlm venv python> -E -P -u v6/parity_analysis.py --stage controls  # later: the sensitivity
                      controls and trigger evaluation; appends only the control entries
    <qlm venv python> -E -P -u v6/parity_analysis.py --pipeline 1k  # pipeline check: 1k only, no
                      record, results not printed (pass/fail of admission, contrasts and validation)
Prototype status: analysis or report; BLOCK-PARITY-001 frozen comparisons (reads transformer .pt sizes only); no qlm
engine use.
"""
import collections, glob, hashlib, json, math, os, re, subprocess, sys, time

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(R)
PIPE = sys.argv[sys.argv.index("--pipeline") + 1] if "--pipeline" in sys.argv else None
SIZES = {1000: "1k", 10000: "10k", 100000: "100k"}
if PIPE:
    SIZES = {n: t for n, t in SIZES.items() if t == PIPE}
SEEDS = (1, 2, 3)
STAGE = sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else "full"
assert STAGE in ("full", "primary", "controls"), STAGE
TF = {"L0": "llama-L0-sel", "FFN": "llama-L1-noattn-sel", "ATT-1": "llama-L1-nomlp-H1-sel", "ATT-4": "llama-L1-nomlp-sel", "FULL-1": "llama-L1-H1-sel",
      "FULL-2": "llama-L1-H2-sel", "FULL-4": "llama-L1-sel", "FULL-8": "llama-L1-H8-sel", "FULL-4-w64": "llama-L1-w64-sel"}
QARM = {"F0": "fblock-F0-{t}", "F1": "fblock-F1-{t}", "F2": "fblock-F2-{t}-m2", "F3": "fblock-F3-{t}-m2"}
TF_CONTROLS = ["llama-L1-st24000-sel-100000", "llama-L1-nomlp-st24000-sel-100000", "llama-L1-nohold-sel-100000"]
Q_CONTROLS = ["fblock-F3-100k-w32-m2", "fblock-F3-100k-ml40k-m2"]
# Revision 4: the width-32 F3 ladder is a primary comparison; the rest are sensitivity controls.
SENSITIVITY_TF, SENSITIVITY_Q = TF_CONTROLS, ["fblock-F3-100k-ml40k-m2"]

# --- the pre-registered conditional extensions (revision 1, point 2, and the training-length control) ---
EXT = {"tf_24k": False, "qlm_ml40k": False, "evaluated": False}
if not PIPE and STAGE == "primary":
    EXT = {"evaluated": False, "status": "pending: needs the sensitivity controls (run --stage controls)"}
if not PIPE and STAGE != "primary":
    def _mean(prefix, seeds=(1, 2, 3)):
        fs = [f"data-ts/{prefix}-s{s}.tok.npy" for s in seeds]
        return float(np.mean([-np.load(f).mean() for f in fs])) if all(os.path.exists(f) for f in fs) else None
    def _q(name):
        f = f"runs/parity/{name}.tok.npy"
        return float(-np.load(f).mean()) if os.path.exists(f) else None
    base = {"FULL-4": _mean("llama-L1-sel-100000"), "ATT-4": _mean("llama-L1-nomlp-sel-100000")}
    long_ = {"FULL-4": _mean("llama-L1-st24000-sel-100000"), "ATT-4": _mean("llama-L1-nomlp-st24000-sel-100000")}
    q15, q40 = _q("fblock-F3-100k-m2"), _q("fblock-F3-100k-ml40k-m2")
    if None in base.values() or None in long_.values() or q15 is None or q40 is None:
        print("ADMISSION FAILED: the extension controls are incomplete (24k-step transformer controls, F3 15k/40k readout)")
        sys.exit(2)
    EXT = {"tf_24k": any(base[a] - long_[a] >= 0.02 for a in base), "qlm_ml40k": q15 - q40 >= 0.05, "evaluated": True,
           "tf_improvement": {a: base[a] - long_[a] for a in base}, "qlm_improvement": q15 - q40}
    json.dump(EXT, open("runs/parity/extensions.json", "w"), indent=1)
    # Revision 3: the triggers are evaluated and reported as sensitivity results; the 100k arms
    # are NOT switched to extended versions (no extension is run).
    EXT["revision_3"] = "triggers reported, extensions not run; comparisons use the original grid"


def tfname(a, n):
    return TF[a] + f"-{n}"


def qname(a, t):
    return QARM[a].format(t=t)


# --- admission ---
expected_tf = [tfname(a, n) for n in SIZES for a in TF] + ([] if PIPE or STAGE == "primary" else TF_CONTROLS)
expected_q = [qname(a, t) for t in SIZES.values() for a in QARM] + ([] if PIPE else Q_CONTROLS if STAGE != "primary" else Q_CONTROLS[:1])
pending = [k for k in SENSITIVITY_TF + SENSITIVITY_Q] if STAGE == "primary" else []
expected_tf = list(dict.fromkeys(expected_tf))
missing = []
for k in expected_tf:
    for s in SEEDS:
        if not os.path.exists(f"data-ts/{k.rsplit('-', 1)[0]}-{k.rsplit('-', 1)[1]}-s{s}.tok.npy"):
            missing.append(f"{k} seed {s}")
for k in expected_q:
    if not os.path.exists(f"runs/parity/{k}.tok.npy"):
        missing.append(f"{k} (dump)")
    log = f"docs/tables/ckpt-{k}.txt"
    if not (os.path.exists(log) and '"result": "QUALIFIED"' in open(log).read()):
        missing.append(f"{k} (qualification)")
if missing:
    print("ADMISSION FAILED: missing or unqualified:\n  " + "\n  ".join(missing))
    sys.exit(2)

dev = [l.split() for l in open("data-ts/dev.txt")]
story = [int(x) for x in open("data-ts/dev.txt.story")]
SEL = range(1000, 3000)
counts = collections.Counter(w for l in open("data-ts/train-100000.txt") for w in l.split())
rank = {w: i for i, (w, _) in enumerate(counts.most_common())}
pos, freq, elig, tok_story = [], [], [], []
for i in SEL:
    s = dev[i] + ["END"]
    for t, w in enumerate(s):
        pos.append(t)
        r = rank.get(w)
        freq.append("END" if w == "END" else "top50" if r is not None and r < 50 else "51-500" if r is not None and r < 500 else "rarer")
        elig.append(w != "END" and w in s[:t])
        tok_story.append(story[i])
pos, freq, elig, tok_story = np.array(pos), np.array(freq), np.array(elig), np.array(tok_story)
NTOK = len(pos)
assert NTOK == 25865, NTOK
bands = {"0": pos == 0, "1": pos == 1, "2": pos == 2, "3": pos == 3, "4": pos == 4, "5-9": (pos >= 5) & (pos <= 9), "10+": pos >= 10,
         "0-1": pos <= 1, "2-4": (pos >= 2) & (pos <= 4), "5+": pos >= 5}
groups = dict(**{f"pos {k}": v for k, v in bands.items()}, **{f"freq {k}": freq == k for k in ("top50", "51-500", "rarer", "END")},
              **{"retrieval-eligible": elig, "not eligible": ~elig})
us, sidx = np.unique(tok_story, return_inverse=True)
BOOT = np.random.default_rng(0).integers(0, len(us), size=(10000, len(us)))
scnt = np.bincount(sidx, minlength=len(us)).astype(float)


def breakdown(b):
    return {"bits": float(b.mean()), **{g: {"tokens": int(m.sum()), "bits": float(b[m].mean())} for g, m in groups.items()}}


def boot(d):
    ssum = np.bincount(sidx, d, minlength=len(us))
    bs = ssum[BOOT].sum(1) / scnt[BOOT].sum(1)
    return float(d.mean()), [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


models = {}
for k in expected_q:
    models[k] = {"family": "qlm", "seeds": {0: -np.load(f"runs/parity/{k}.tok.npy")}}
for k in expected_tf:
    base, n = k.rsplit("-", 1)
    models[k] = {"family": "tf", "seeds": {s: -np.load(f"data-ts/{base}-{n}-s{s}.tok.npy") for s in SEEDS}}
for k, v in models.items():
    for s, b in v["seeds"].items():
        assert len(b) == NTOK and np.all(np.isfinite(b)), (k, s)
    v["mean"] = np.mean(list(v["seeds"].values()), axis=0)
    v["seed_totals"] = {s: float(b.mean()) for s, b in v["seeds"].items()}


def tf(arm, n):
    return models[tfname(arm, n)]


def q(arm, tag):
    return models[qname(arm, tag)]


def seed_vals(m):
    return m["seed_totals"] if m["family"] == "tf" else None


def seed_range(*terms):
    """Range across seeds of a signed sum of model totals (terms: (sign, model)); Q-LM terms are fixed."""
    vals = []
    for s in SEEDS:
        vals.append(sum(sg * (m["seed_totals"][s] if m["family"] == "tf" else m["seed_totals"][0]) for sg, m in terms))
    return float(max(vals) - min(vals))


def verdict(d, ci, sr):
    return bool((ci[0] > 0 or ci[1] < 0) and abs(d) >= 0.05 and abs(d) > sr)


def contrast(a, b):
    d, ci = boot(a["mean"] - b["mean"])
    sr = seed_range((1, a), (-1, b))
    return {"diff": d, "ci95": ci, "seed_range": sr, "counts": verdict(d, ci, sr)}


def did(qa, qb, ta, tb):
    """Shortfall = (transformer saving) - (Q-LM saving) = (ta - tb) - (qa - qb), per token, story bootstrap."""
    d, ci = boot((ta["mean"] - tb["mean"]) - (qa["mean"] - qb["mean"]))
    sr = seed_range((1, ta), (-1, tb), (-1, qa), (1, qb))
    return {"shortfall": d, "ci95": ci, "seed_range": sr, "counts": verdict(d, ci, sr),
            "qlm_saves": contrast(qa, qb), "tf_saves": contrast(ta, tb)}


out = {"tokens": NTOK, "models": {k: {"family": v["family"], "seed_totals": v["seed_totals"],
                                       "seed_range": seed_range((1, v)) if v["family"] == "tf" else 0.0, **breakdown(v["mean"])} for k, v in models.items()},
       "components": {}, "breadth": {}, "width": {}, "scaling": {}, "controls": {}}
for n, tag in SIZES.items():
    out["components"][tag] = {
        "representation_decoding: F0 - TF-L0": contrast(q("F0", tag), tf("L0", n)),
        "transformation alone: (L0-FFN) - (F0-F2)": did(q("F0", tag), q("F2", tag), tf("L0", n), tf("FFN", n)),
        "retrieval alone: (L0-ATT4) - (F0-F1)": did(q("F0", tag), q("F1", tag), tf("L0", n), tf("ATT-4", n)),
        "transformation on retrieval: (ATT4-FULL4) - (F1-F3)": did(q("F1", tag), q("F3", tag), tf("ATT-4", n), tf("FULL-4", n)),
        "block: F3 - TF-FULL-4": contrast(q("F3", tag), tf("FULL-4", n))}
    out["breadth"][tag] = {"FULL1-FULL4": contrast(tf("FULL-1", n), tf("FULL-4", n)), "ATT1-ATT4": contrast(tf("ATT-1", n), tf("ATT-4", n)),
                           "FULL1-FULL2": contrast(tf("FULL-1", n), tf("FULL-2", n)), "FULL4-FULL8": contrast(tf("FULL-4", n), tf("FULL-8", n))}
    out["width"][tag] = {"FULL4w64-FULL4": contrast(tf("FULL-4-w64", n), tf("FULL-4", n))}
if not PIPE:
    w32 = {"1k": models["fblock-F3-1k-m2"], "10k": models["fblock-F3-10k-m2"], "100k": models[Q_CONTROLS[0]]}
    mixed = {"1k": models["fblock-F3-1k-m2"], "10k": models["fblock-F3-10k-m2"], "100k": q("F3", "100k")}
    for lad, mm in (("width32", w32), ("mixed", mixed)):
        g = {tag: contrast(mm[tag], tf("FULL-4", n)) for n, tag in SIZES.items()}
        tags = list(SIZES.values())
        shape = [{"from": a, "to": b, "change": g[b]["diff"] - g[a]["diff"],
                  "reading": "narrowing" if g[b]["diff"] - g[a]["diff"] <= -0.05 else "widening" if g[b]["diff"] - g[a]["diff"] >= 0.05 else "constant"}
                 for a, b in zip(tags, tags[1:])]
        out["scaling"][lad] = {"gap": g, "shape": shape}
    out["extensions"] = EXT
    out["stage"] = STAGE
    out["pending_sensitivity_controls"] = pending
    if STAGE == "primary":
        out["controls"] = {k: "pending (not admitted in the primary stage)" for k in (
            "sensitivity: FULL4 6k vs 24k steps (100k)", "sensitivity: ATT4 6k vs 24k steps (100k)",
            "sensitivity: F3 readout 15k vs 40k (100k)", "sensitivity: FULL4 holdback vs none (100k)")}
    else:
        out["controls"] = {"sensitivity: FULL4 6k vs 24k steps (100k)": contrast(tf("FULL-4", 100000), models["llama-L1-st24000-sel-100000"]),
                           "sensitivity: ATT4 6k vs 24k steps (100k)": contrast(tf("ATT-4", 100000), models["llama-L1-nomlp-st24000-sel-100000"]),
                           "sensitivity: F3 readout 15k vs 40k (100k)": contrast(q("F3", "100k"), models["fblock-F3-100k-ml40k-m2"]),
                           "sensitivity: FULL4 holdback vs none (100k)": contrast(tf("FULL-4", 100000), models["llama-L1-nohold-sel-100000"])}
out["generated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

# --- compression-record entries (validated before any is appended) ---
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
eng = subprocess.run(["git", "-C", os.path.expanduser("~/chris-source/qlm"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
sel_text = "".join(" ".join(dev[i]) + "\n" for i in SEL).encode()


def qlm_costs(k):
    man = json.load(open(f"ckpt/{k}/manifest.json"))
    cfg = man["config"]
    log = open(f"docs/tables/ckpt-{k}.txt").read()
    real = re.search(r"([\d.]+) real", log)
    rss = re.search(r"(\d+)\s+maximum resident set size", log)
    att = re.search(r"attention fitted on (\d+) .* from (\d+) sentences", log)
    mlr = re.search(r"ML readout on (\d+) training positions \((\d+) sentences\)", log)
    mem = re.search(r"K_eff (\d+)", log)
    qual = json.loads(log.split("ENGINE QUALIFICATION ", 1)[1].split("\n", 1)[0])
    n = man["data"]["train_sentences"]
    return {"parameters": int(sum(int(np.prod(a["shape"])) for nm, a in man["arrays"].items() if nm != "a_map")),
            "serialised_bytes": int(sum(os.path.getsize(os.path.join("ckpt", k, a["file"])) for a in man["arrays"].values())),
            "training_seconds": float(real.group(1)) if real else None, "peak_rss_bytes": int(rss.group(1)) if rss else None, "device": "cpu",
            "inference_tokens_per_sec": NTOK / qual["seconds"]["select_engine"] * 2000 / 2000 if qual["seconds"]["select_engine"] else None,
            "precision": "f64", "training_algorithm": "closed-form estimation; ML readout by L-BFGS",
            "exposure": {"train_sentences": n, "embeddings": n, "attention_sentences": int(att.group(2)) if att else 0,
                         "memory_positions": cfg.get("memory_positions"), "readout_ml_sentences": int(mlr.group(2)) if mlr else None},
            "budget": {"read_slots": cfg["top"] if cfg["use_att"] else 0, "heads": 1 if cfg["use_att"] else 0, "passes": 1,
                       "memory_keys": int(mem.group(1)) if mem else (man["arrays"]["keys"]["shape"][0] if "keys" in man["arrays"] else 0),
                       "memory_semantics": cfg.get("memory_semantics", 1) if cfg["use_ffn"] else None},
            "checkpoint_id": man["checkpoint_id"], "train_sha256": man["data"]["train_sha256"]}


def tf_env_tag(base):
    """The job runner's log tag for a transformer name (tags in train.py's order: L, no, H, w, nohold, st)."""
    parts = []
    m_ = re.search(r"-L(\d+)", base)
    parts.append(f"LAYERS-{m_.group(1)}")
    if (a := re.search(r"-no(attn|mlp)", base)):
        parts.append(f"ABLATE-{a.group(1)}")
    if (h := re.search(r"-H(\d+)", base)):
        parts.append(f"HEADS-{h.group(1)}")
    if (w := re.search(r"-w(\d+)", base)):
        parts.append(f"WIDTH-{w.group(1)}")
    if "-nohold" in base:
        parts.append("NOHOLD-1")
    return "_".join(parts)


def tf_costs(k):
    base, n = k.rsplit("-", 1)
    per = []
    for s in SEEDS:
        line = open(f"data-ts/{base}-{n}-s{s}.bits").read().split()
        kv = dict(x.split("=", 1) for x in line if "=" in x)
        steps = kv["steps"]
        envs = tf_env_tag(base)
        logf = f"runs/parity/tf-{envs}-{steps}-{n}-s{s}.log"
        rss = re.search(r"(\d+)\s+maximum resident set size", open(logf).read()) if os.path.exists(logf) else None
        kv["peak_rss_bytes"] = int(rss.group(1)) if rss else None
        per.append(kv)
    kv = per[0]
    return {"parameters": int(kv["params"]), "serialised_bytes": int(os.path.getsize(f"data-ts/{base}-{n}-s1.pt")),
            "training_seconds": float(np.mean([float(p["train_secs"]) for p in per])), "peak_rss_bytes": max(p["peak_rss_bytes"] for p in per) if all(p["peak_rss_bytes"] for p in per) else None, "device": kv["device"],
            "inference_tokens_per_sec": float(np.mean([float(p["eval_tokens_per_sec"]) for p in per])), "precision": "f32",
            "training_algorithm": "AdamW (lr 3e-4, wd 0.1), early stopping on the holdback" if kv["nohold"] == "0" else "AdamW, fixed steps, no holdback",
            "exposure": {"train_sentences": int(kv["train_sentences"]), "holdback_sentences": int(kv["holdback"]), "presentations": int(kv["presentations"])},
            "budget": {"layers": int(kv["layers"]), "heads": int(kv["heads"]) if kv["ablate"] != "attn" and int(kv["layers"]) else 0,
                       "width": int(kv["width"]), "ablate": kv["ablate"]}, "train_sha256": sha(f"data-ts/train-{n}.txt"),
            "softmax": {"train": kv["train_softmax"], "eval": kv["eval_softmax"]}}


REQUIRED = ["model", "family", "experiment", "provenance", "split", "split_sha256", "tokens", "bits_per_word", "summed_bits", "bits_per_normalised_byte",
            "normalised_bytes", "seeds", "seed_totals", "breakdown", "dataset", "research_revision", "parameters", "serialised_bytes", "training_seconds",
            "device", "inference_tokens_per_sec", "precision", "training_algorithm", "exposure", "budget"]
entries = []
for k, v in models.items():
    if STAGE == "controls" and k not in SENSITIVITY_TF + SENSITIVITY_Q:
        continue  # the primary entries were appended by the primary stage
    bd = breakdown(v["mean"])
    rec = {"model": k, "family": v["family"], "experiment": "QLM-BLOCK-PARITY-001", "provenance": "measured", "split": "select (dev 1000-2999)",
           "split_sha256": hashlib.sha256(sel_text).hexdigest(), "tokens": NTOK, "bits_per_word": bd["bits"], "summed_bits": float(v["mean"].sum()),
           "bits_per_normalised_byte": float(v["mean"].sum() / len(sel_text)), "normalised_bytes": len(sel_text), "seeds": sorted(v["seeds"]),
           "seed_totals": v["seed_totals"], "breakdown": {g: x for g, x in bd.items() if g != "bits"},
           "dataset": {"dev_sha256": sha("data-ts/dev.txt"), "vocab_sha256": sha("data-ts/vocab.txt"), "confirm5_sealed_sha256": sha("data-ts-c5/SEALED.json")},
           "research_revision": rev, "engine_revision": eng if v["family"] == "qlm" else None,
           **(qlm_costs(k) if v["family"] == "qlm" else tf_costs(k))}
    bad = [f for f in REQUIRED + ["peak_rss_bytes"] if rec.get(f) is None]
    nested = {"exposure": ["train_sentences"] + (["embeddings", "attention_sentences", "readout_ml_sentences"] if rec["family"] == "qlm" else ["holdback_sentences", "presentations"]),
              "budget": (["read_slots", "heads", "passes", "memory_keys"] if rec["family"] == "qlm" else ["layers", "heads", "width", "ablate"])}
    for grp, keys_ in nested.items():
        bad += [f"{grp}.{x}" for x in keys_ if rec[grp].get(x) is None]
    if rec["family"] == "qlm":  # memory fields are required exactly when the arm has a memory
        has_mem = rec["budget"]["memory_keys"] > 0
        if has_mem and (rec["exposure"].get("memory_positions") is None or rec["budget"].get("memory_semantics") is None):
            bad.append("memory exposure/semantics")
    if bad:
        print(f"RECORD VALIDATION FAILED for {k}: missing {bad}")
        sys.exit(3)
    entries.append(rec)

if PIPE:
    scratch = os.environ.get("PIPE_OUT", "/tmp/parity-pipeline")
    os.makedirs(scratch, exist_ok=True)
    json.dump(out, open(os.path.join(scratch, "analysis.json"), "w"))
    with open(os.path.join(scratch, "record.jsonl"), "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    n_con = sum(1 for t in out["components"].values() for x in t.values() if x) + sum(1 for t in out["breadth"].values() for x in t.values() if x)
    print(f"PIPELINE CHECK PASSED ({PIPE}): admission complete ({len(models)} models), {n_con} contrasts computed with story intervals, "
          f"{len(entries)} record entries validated; results written to {scratch} and not printed")
    sys.exit(0)
if STAGE == "full" and os.path.exists("runs/parity/analysis-primary.json"):
    print("REFUSED: the primary stage has run; use --stage controls (no entry is appended twice)")
    sys.exit(4)
if STAGE == "controls" and not os.path.exists("runs/parity/analysis-primary.json"):
    print("REFUSED: run --stage primary first")
    sys.exit(4)
json.dump(out, open({"full": "runs/parity/analysis.json", "primary": "runs/parity/analysis-primary.json",
                     "controls": "runs/parity/analysis-controls.json"}[STAGE], "w"), indent=1)
os.makedirs("docs/results", exist_ok=True)
with open("docs/results/compression-record.jsonl", "a") as f:
    for e in entries:
        f.write(json.dumps(e) + "\n")
print(f"analysis written (stage {STAGE}); {len(entries)} record entries appended"
      + (f"; pending sensitivity controls: {', '.join(pending)}" if pending else ""))
