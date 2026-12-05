"""EXPLORATORY (2026-12-05): the derived story checkpoint ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story: FR
(ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR, unchanged and still the frozen model) plus its refitted story memory as the
engine's `config.story` section (qlm-block::story, feature "story/1", listed in config.requires). The sentence model's
arrays, vocabulary and configuration are FR's, byte for byte; only the story section is added.
Story memory (v6/refit_h1k4.py, arm "signed + in-sentence term, refit", GENMODEL_RO=30000 GENMODEL_COOP=FR
REFIT_DEV_CHUNKS=256, recorded in docs/tables/explore/refit-h1k4-ro30k-coopFR-dev256.json, select 4.0712 bits):
  params (bc, bs, bt, b2, b_in) -> (cache_content, cache_stop, trigger, signed, in_sentence), the recorded floats exactly;
  trigger table: v6/bind_night.py trigger_pmi() (PMI of content-word history -> next-sentence words, k = 50, > 0);
  signed table:  trigger_pmi(stop_sources=True) with BIND_SIGNED=1 (stopword history, unclipped);
  classes: v6/gen_bind.py's 64 spherical k-means classes of the normalised embedding rows (rng 0, 25 iterations);
  stopword mask: data/ts/story001/lexicons.json stopwords + non-alphabetic tokens, END = True (v6/bind_night.py).
The tables are rebuilt here by the same code the fit used (v6/refit_h1k4.py's definitions, executed), not copied.
Verification: v6/story_fr_parity.py.
Usage: QLM_REPR=<engine build with story/1 (qlm >= consolidation PR 4)> python3 v6/derive_story_fr.py
Prototype status: experiment harness; derived checkpoint of the story memory (qlm-block::story) from the v6/refit_h1k4.py
fit; parity: v6/story_fr_parity.py."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import story_ref  # noqa: E402  (v6/refit_h1k4.py's definitions under FR's settings)
import ckpt  # noqa: E402

R = story_ref.load()
qlm = R["qlm"]
if not hasattr(qlm, "story_section"):
    raise SystemExit(f"engine {qlm.__file__} has no story_section: build qlm with story/1 and set QLM_REPR")
SRC, OUT = story_ref.FR, story_ref.FR + "-story"
FIT = story_ref.FIT_JSON
ARM = "signed + in-sentence term, refit"

man, arrays, vocab = ckpt.load(SRC)
assert man["checkpoint_id"] == story_ref.FR_ID, "FR's checkpoint changed"
V1 = len(vocab) + 1
assert list(R["vocab"])[: len(vocab)] == vocab and R["V1"] == V1, "the story tables' ids must be the block's ids"
fit = json.load(open(FIT))
x = fit["arms"][ARM]["params (bc, bs, bt, b2, b_in)"]
assert abs(fit["arms"][ARM]["select_bits"] - 4.0711992520456795) < 1e-15, "not the recorded fit"
params = dict(zip(("cache_content", "cache_stop", "trigger", "signed", "in_sentence"), map(float, x)))


def csr(m):
    m = m.tocsr()
    m.sort_indices()
    return m.indptr.astype(np.int64), m.indices.astype(np.int64), m.data.astype(np.float64)


status = ("exploratory: FR's story memory (v6/refit_h1k4.py signed + in-sentence term, refit on 256-token dev chunks; "
          "select 4.0712 bits recorded 2026-12-03); FR itself is the frozen model")
sec, st_arrays = qlm.story_section(params, [bool(b) for b in R["is_stop"]], [int(c) for c in R["CLS"]], 64,
                                   csr(R["PMI"]), csr(R["PMI2"]), status)
assert {k: float(v) for k, v in sec["params"].items()} == params, "coefficients must round-trip exactly"

srcs = ["data/ts/story001/train-100000-chunks.tsv", "data/ts/story001/lexicons.json", "data/ts/train-100000.txt",
        R["EMBF"], FIT, "data/ts/story001/select-chunks.tsv", "data/ts/story001/prompts.tsv"]
prov = {"story": {
    "fit": {"record": FIT, "arm": ARM, "select_bits": repr(fit["arms"][ARM]["select_bits"]), "dev_bits": repr(fit["arms"][ARM]["dev_bits"]),
            "procedure": "v6/refit_h1k4.py: L-BFGS-B (25 iterations) on dev 0-999 in 256-token chunks; the four-coefficient "
                         "fit first, then all five from it; run by runs/explore/day4-memory-fr.sh",
            "settings": {"GENMODEL_RO": "30000", "GENMODEL_COOP": "FR", "REFIT_DEV_CHUNKS": "256"}},
    "tables": {"trigger": "v6/bind_night.py trigger_pmi() (k 50, clipped > 0)",
               "signed": "v6/bind_night.py trigger_pmi(stop_sources=True), BIND_SIGNED=1 (finite, unclipped)",
               "classes": "v6/gen_bind.py: 64-class spherical k-means of the normalised EMB[:V1] (rng 0, 25 iterations)",
               "stop": "v6/bind_night.py is_stop (lexicons.json stopwords + non-alphabetic tokens; END true)"},
    "sources": {ckpt.recorded(p): story_ref.sha(p) for p in srcs},
    "code": {p: story_ref.sha(os.path.join(HERE, p)) for p in ("refit_h1k4.py", "gen_model.py", "gen_bind.py", "bind_night.py", "story_ref.py")},
    "status": "exploratory"}}
cid = ckpt.derive(SRC, OUT, "FR plus its exploratory story memory (config.story, story/1); sentence model unchanged",
                  add=st_arrays, config_add={"story": sec, "requires": ["story/1"]}, provenance_add=prov)
m = qlm.BlockModel(OUT)
print(f"{OUT}: {cid}\n  story {m.story()}\n  FR unchanged: {ckpt.load(SRC)[0]['checkpoint_id'] == man['checkpoint_id']}")
