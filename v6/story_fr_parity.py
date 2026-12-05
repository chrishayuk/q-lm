"""EXPLORATORY (2026-12-05): parity of the engine's story execution (qlm-block::story, StorySession / score_stories)
on the derived checkpoint ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story (v6/derive_story_fr.py) against the numpy
reference that produced the recorded result (v6/refit_h1k4.py, via v6/story_ref.py).
 1. tables: the checkpoint's story arrays are the reference's PMI, PMI2, CLS and stopword mask, exactly;
 2. story level, select split: the reference recomputed (numpy FR logits) must reproduce the recorded 4.0712; the engine's
    per-token bits against it (the difference is the sentence model's numpy-vs-engine logits, nothing else);
 3. correction stage: the reference's `bits` on the ENGINE's base logits equals the engine per token (1e-10 bits);
 4. full distributions and state transitions through StorySession on the first stories (counts, last sentences,
    first-occurrence order) against the reference's hist / hsent;
 5. seeded generation: the engine with the recorded seeds' uniform draws against the recorded
    docs/stories/gen-bind/signed-inpen@ro30k-H1@3+K4@3-coopFR.jsonl, divergences explained by their sampling margin;
 6. edge cases: empty history, unknown tokens, sentence boundaries, malformed checkpoints, incremental vs full;
    FR unchanged (id, no story memory, identical sentence model).
Output: docs/tables/explore/story-fr-parity.json. confirm5 is not read.
Usage: QLM_REPR=<engine build with story/1> python3 v6/story_fr_parity.py [--stories N (select stories; default all)]
Prototype status: experiment harness; parity of qlm-block::story with v6/refit_h1k4.py."""
import argparse, json, math, os, shutil, sys, tempfile, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import story_ref  # noqa: E402
import ckpt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stories", type=int, default=0)
ap.add_argument("--detail", type=int, default=12, help="stories checked distribution by distribution")
args = ap.parse_args()
T0 = time.time()
R = story_ref.load()
qlm, END, V1, vocab = R["qlm"], R["END"], R["V1"], R["vocab"]
is_stop, PMI, PMI2, CLS = R["is_stop"], R["PMI"], R["PMI2"], R["CLS"]
OUT = story_ref.FR + "-story"
RECORDED = 4.0711992520456795
MAXT = 100_000  # a story bound well above any select story (recorded)
m, fr = qlm.BlockModel(OUT), qlm.BlockModel(story_ref.FR)
info = m.story()
x = [info["params"][k] for k in ("cache_content", "cache_stop", "trigger", "signed", "in_sentence")]
res = {"note": __doc__.split("\n")[0], "checkpoint": OUT, "engine": {"module": qlm.__file__, "revision": getattr(qlm, "ENGINE_REVISION", None)},
       "research_revision": ckpt.research_revision(story_ref.ROOT), "params": x, "max_tokens": MAXT, "checks": {}}
fails = []


def check(name, ok, **val):
    res["checks"][name] = dict(ok=bool(ok), **val)
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {val if val else ''}", flush=True)
    if not ok:
        fails.append(name)


# 1. tables
man, arr, _ = ckpt.load(OUT)


def dense_eq(prefix, M):
    M = M.tocsr()
    M.sort_indices()
    return (np.array_equal(arr[f"story_{prefix}_indptr"], M.indptr) and np.array_equal(arr[f"story_{prefix}_indices"], M.indices)
            and np.array_equal(arr[f"story_{prefix}_data"], M.data))


check("tables are the reference's", dense_eq("trigger", PMI) and dense_eq("signed", PMI2)
      and np.array_equal(arr["story_classes"], CLS) and np.array_equal(arr["story_stop"].astype(bool), is_stop),
      trigger_nnz=int(PMI.nnz), signed_nnz=int(PMI2.nnz))

# 2./3. story level on the select split
rows, sents, l0 = R["chunks_of"]("sel")
stories = [[[int(w) for w in sents[first + k - l0]] for k in range(n) if 0 <= first + k - l0 < len(sents)] for _, first, n in rows]
if args.stories:
    rows, stories = rows[: args.stories], stories[: args.stories]
assert all(s and s[-1] == END for st in stories for s in st)
TS = R["table"]("sel") if not args.stories else None
if TS is None:  # the reference table of the first stories only: table() over a truncated chunk list
    full_rows = R["chunks_of"]
    R["chunks_of"] = lambda split: (rows, sents, l0)
    TS = R["table"]("sel")
    R["chunks_of"] = full_rows
print(f"reference table {len(TS)} tokens, {time.time() - T0:.0f}s", flush=True)
ref = R["bits"](TS, x)
eng_lp = m.score_stories(stories, MAXT)
eng = np.concatenate([-lp / math.log(2) for lp in eng_lp])
assert len(eng) == len(ref)
res["select"] = {"stories": len(stories), "tokens": int(len(eng)), "recorded": RECORDED, "reference_recomputed": float(ref.mean()),
                 "engine": float(eng.mean()), "engine_minus_reference": float(eng.mean() - ref.mean()),
                 "per_token_max_abs_bits": float(np.max(np.abs(eng - ref))), "per_token_p99_abs_bits": float(np.quantile(np.abs(eng - ref), 0.99))}
print(res["select"], flush=True)
if not args.stories:
    check("reference reproduces the recorded select bits", abs(ref.mean() - RECORDED) < 1e-9, reference=float(ref.mean()))
    check("engine story-level select bits within 1e-4 of the recorded", abs(eng.mean() - RECORDED) < 1e-4, engine=float(eng.mean()))
zs, zmax = [], 0.0
for st, (_, first, n) in zip(stories, rows):
    S = [list(s) for s in st]
    Zn = R["logits"](S, R["np_pairs"](S))
    for k, s in enumerate(st):
        Ze = m.run(s)["logits"]
        zs.append(Ze)
        o = sum(len(t) for t in st[:k])
        zmax = max(zmax, float(np.max(np.abs(Ze - Zn[o:o + len(s)]))))
ZE = np.vstack(zs)
TE = [(t[0], t[1], ZE[i]) + t[3:] for i, t in enumerate(TS)]
stage = R["bits"](TE, x)
d = np.abs(stage - eng)
check("correction stage: reference bits on engine base logits = engine (1e-10 bits)", d.max() <= 1e-10, max_abs_bits=float(d.max()))
res["base_logits_max_abs_numpy_vs_engine"] = zmax


# 4. distributions and state transitions
def ref_dist(t, x):
    bc, bs, bt, b2, bin_ = x
    _, y, z0, ws, lc, gt, gs, mw, ml = t
    z = z0 + bt * gt
    if len(ws):
        z[ws] += np.where(is_stop[ws], bs, bc) * lc
    if len(mw):
        z[mw] -= bin_ * ml
    p = np.exp(z - z.max())
    p /= p.sum()
    if gs is not None and b2 != 0:
        q = p * np.exp(b2 * gs)
        cm, qm = np.bincount(CLS, p, minlength=64), np.bincount(CLS, q, minlength=64)
        p = q * (cm / np.maximum(qm, 1e-300))[CLS]  # as the reference (v6/refit_h1k4.py step)
    return p


worst, states_ok, inc_ok, i = 0.0, True, True, 0
for si, st in enumerate(stories[: args.detail]):
    ses = m.story_session(MAXT)
    hist, hsent = {}, {}
    pushed = []
    for k, s in enumerate(st):
        for y in s:
            p = ref_dist(TE[i], x)
            dp = float(np.max(np.abs(np.exp(ses.next_log_probs()) - p)))
            worst = max(worst, dp if dp == dp else math.inf)  # a NaN fails
            pushed.append(ses.push(y))
            i += 1
        for w in s:
            if w != END:
                hist[w] = hist.get(w, 0) + 1
                hsent[w] = k
        states_ok &= ses.story_counts() == [(w, c, hsent[w]) for w, c in hist.items()] and ses.sentences == k + 1 and ses.current == []
    inc_ok &= np.array_equal(np.array(pushed), eng_lp[si])
check("full distributions = reference (1e-12)", worst <= 1e-12, max_abs_prob=worst, stories=min(args.detail, len(stories)))
check("state transitions = reference hist / hsent after every sentence", states_ok)
check("incremental (StorySession) = full path (score_stories), identical", inc_ok)

# 5. seeded generation against the recorded jsonl
G3 = R["G3"]
NS, CAP = G3["NS"], G3["CAP"]
wid = {w: j for j, w in enumerate(vocab)}
recs = [json.loads(l) for l in open("docs/stories/gen-bind/signed-inpen@ro30k-H1@3+K4@3-coopFR.jsonl")]
same_sent = tot_sent = same_story = 0
margins = []
for rec in recs:
    ses = m.story_session(MAXT)
    for s in rec["prompt"]:
        for w in s:
            ses.push_unscored(wid[w])
        ses.push_unscored(END)
    diverged = False
    for j in range(NS):
        u = np.random.default_rng(rec["seeds"][j]).random(CAP + 1)
        ids = []
        while len(ids) < CAP:
            lp = ses.next_log_probs()
            t = ses.sample(float(u[len(ids)]))
            ses.push(t)
            if not diverged and (j >= len(rec["gen"]) or len(ids) >= len(rec["gen"][j]) or vocab[t] != rec["gen"][j][len(ids)]) \
                    and not (t == END and len(ids) == len(rec["gen"][j])):
                cs = np.cumsum(np.exp(lp))
                margins.append(float(np.min(np.abs(cs - u[len(ids)]))))
                diverged = True
            if t == END:
                break
            ids.append(t)
        if len(ids) == CAP:
            ses.push(END)
        tot_sent += 1
        same_sent += [vocab[w] for w in ids] == rec["gen"][j]
    same_story += not diverged
res["generation"] = {"samples": len(recs), "identical_samples": same_story, "sentences": tot_sent, "identical_sentences": same_sent,
                     "divergence_margins": sorted(margins)}
check("seeded generation: every divergence is a sampling-boundary case (margin < 1e-6)", all(mg < 1e-6 for mg in margins),
      identical_samples=f"{same_story}/{len(recs)}", divergences=len(margins), largest_margin=max(margins, default=0.0))

# 6. edge cases
s0 = stories[0][0]
a, b = m.story_session(MAXT), fr.story_session(MAXT)
check("empty history: the block's own distribution", float(np.max(np.abs(a.next_log_probs() - b.next_log_probs()))) <= 1e-12)
for y in s0:
    a.push(y)
z_next = m.run(stories[0][1])["logits"][0]
check("sentence boundary: after END the base logits restart (= run of the next sentence, position 0)",
      np.array_equal(a.base_logits(), z_next) and a.sentences == 1 and a.current == [])
unk = wid.get("<unk>")
if unk is not None:
    lp = m.score_stories([[[unk, wid["the"], unk, END], [unk, END]]], MAXT)[0]
    check("unknown words (<unk>) score as ordinary tokens", np.all(np.isfinite(lp)))
for what, f in (("token past END", lambda: m.story_session(10).push(V1)), ("story past max_tokens", lambda: m.score_stories([stories[0]], 3))):
    try:
        f()
        check(f"refused: {what}", False)
    except ValueError:
        check(f"refused: {what}", True)
tmp = tempfile.mkdtemp(prefix="story-fr-bad-")
cfg0, data0 = man["config"], man["data"]
bad = {"no requires": (lambda c: {k: v for k, v in c.items() if k != "requires"}, None),
       "requires without section": (lambda c: {k: v for k, v in c.items() if k != "story"}, None),
       "non-numeric coefficient": (lambda c: dict(c, story=dict(c["story"], params=dict(c["story"]["params"], trigger="x"))), None),
       "unknown version": (lambda c: dict(c, story=dict(c["story"], version=2)), None),
       "class id out of range": (None, lambda a: dict(a, story_classes=np.where(np.arange(V1) == 0, 64.0, a["story_classes"]))),
       "truncated indptr": (None, lambda a: dict(a, story_trigger_indptr=a["story_trigger_indptr"][:-1]))}
try:
    for what, (fc, fa) in bad.items():
        out = os.path.join(tmp, what.replace(" ", "-"))
        ckpt.save(out, (fa or (lambda a: a))(dict(arr)), vocab[: V1 - 1], (fc or (lambda c: c))(dict(cfg0)), data0, {"producer": "validation check"})
        try:
            qlm.BlockModel(out)
            check(f"malformed checkpoint refused: {what}", False)
        except (ValueError, OSError, RuntimeError) as e_:
            check(f"malformed checkpoint refused: {what}", True, error=str(e_)[:120])
finally:
    for root, _, files in os.walk(tmp):
        for fn in files:
            os.chmod(os.path.join(root, fn), 0o644)
    shutil.rmtree(tmp, ignore_errors=True)
check("FR unchanged: id, no story memory, identical sentence model",
      ckpt.load(story_ref.FR)[0]["checkpoint_id"] == story_ref.FR_ID and fr.story() is None
      and all(np.array_equal(fr.run(s)["logits"], m.run(s)["logits"]) for s in stories[0]))
res["fails"] = fails
res["seconds"] = round(time.time() - T0)
if not args.stories:
    json.dump(res, open("docs/tables/explore/story-fr-parity.json", "w"), indent=1)
print("STORY-FR PARITY " + ("OK" if not fails else f"FAIL {fails}"), flush=True)
sys.exit(1 if fails else 0)
