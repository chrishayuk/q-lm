"""ENGINE CANDIDATE LOADER (2026-12-07 overnight): an engine checkpoint composed with fitted research parts, run by the
engine (qlm-engine >= 0.2.2, public API only: qlm.load, BlockModel.with_readout / with_story_read / with_interaction /
with_story_params, story_session).

A candidate is a JSON spec (docs/tables/explore/candidates/NAME.json):
  base        engine checkpoint dir (relative to the q-lm root), e.g. ckpt/...-coopFR-story-open-g3H2xLR
  state       research state file with Q, K, U, beta, M (story read), INT, W (readout), win  (v6/bnd005.py)
  values      the story read's value table VP (.npy, (V+2) x D)
  norm        the INT block's standardisation (.npz: mu, sd)
  engine      optional note of the engine build the spec needs (contextual keys: qlm branch engine/story-read-context-keys)
  story       optional story-memory coefficients to replace (with_story_params), e.g. {"cache_content": 0.0}
  sha256      of every file above (checked on load)
The composition is exact: tools/story_read_distance_parity.py checks the engine's story session against the numpy model
(QLM-BND-005, max |logit diff| < 1e-9). Story memory (cache, opening prior) of the base checkpoint stays on unless the
spec changes its coefficients.

    from engine_candidate import CandidateBackend           # BENCH-001 backend interface
    be = CandidateBackend("docs/tables/explore/candidates/dv3-engine.json")
Loads in seconds (no research frames)."""
import hashlib
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TERMINAL = {".", "!", "?"}
NO_SPACE_BEFORE = re.compile(r" ([.,!?;:%)'])")
NO_SPACE_AFTER = re.compile(r"([($]) ")
DS, DO = 192, 128  # INT: input width (the full state) and output columns (e(cur) | read)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(spec_path, check=True):
    """(qlm.Model wrapper of the base checkpoint, composed engine BlockModel, spec)."""
    import qlm

    spec = json.load(open(spec_path if os.path.isabs(spec_path) else os.path.join(ROOT, spec_path)))
    p = lambda k: os.path.join(ROOT, spec[k])  # noqa: E731
    if check:
        for k in ("state", "values", "norm"):
            want = spec.get("sha256", {}).get(k)
            got = sha(p(k))
            assert want is None or want == got, f"{k}: sha256 {got} != spec {want}"
    M = qlm.load(p("base"), offline=True)
    z = np.load(p("state"))
    st = {k: z[k] for k in z.files}
    assert not np.any(st.get("T", 0)), "state transitions are not in the engine"
    c = np.ascontiguousarray
    V = M.END
    VP = c(np.load(p("values")).reshape(V + 2, -1))
    nrm = np.load(p("norm"))
    win = int(st["win"])
    kw = {}
    if "C" in st and np.any(st["C"]):  # contextual keys (QLM-BND-006/008): needs an engine with them (qlm PR, branch
        kw = dict(context_q=c(st["Qc"]), context_k=c(st["C"]), context_mu=c(nrm["mu"]), context_sd=c(nrm["sd"]))
    assert not np.any(st.get("G1", 0)) and not np.any(st.get("G2", 0)), "mention links are not in the engine"
    read = qlm.StoryRead(VP, c(st["Q"]), c(st["K"]), win, value_maps=c(st["M"]), query_bias=c(st["U"]), bias=c(st["beta"]), **kw)
    x = st["INT"]
    m = len(x) // (2 * DS + DO)
    P, R, O = x[:DS * m].reshape(DS, m), x[DS * m:2 * DS * m].reshape(DS, m), x[2 * DS * m:].reshape(m, DO)
    blk = qlm.Interaction(c(P), c(R), c(O), c(nrm["mu"]), c(nrm["sd"]))
    eng = M.engine.with_readout(c(st["W"])).with_story_read(read).with_interaction(blk)
    if spec.get("story"):
        eng = eng.with_story_params(**spec["story"])
    return M, eng, spec


class CandidateBackend:
    """BENCH-001's backend interface (encode, decode, session; END, unk, n_vocab, empty_context_prefix) over a
    composed engine candidate. Text handling is BENCH-001's QLMBackend's."""

    lossy_text = True

    def __init__(self, spec_path, check=True):
        import qlm

        self.qlm = qlm
        self.model, self.engine, self.spec = build(spec_path, check)
        self.END = self.model.END
        self.unk = self.model.index.get("<unk>")
        self.n_vocab = self.END + 1
        self.empty_context_prefix = []
        self.checkpoint_id = f"candidate:{self.spec['name']}@{self.model.id[:12]}"
        self.path = spec_path

    def words(self, text):
        out = []
        ws = self.qlm.tokenize(text)
        for i, w in enumerate(ws):
            out.append(w)
            nxt = ws[i + 1] if i + 1 < len(ws) else None
            if w in TERMINAL and nxt is not None and nxt != '"':
                out.append(None)
            elif w == '"' and i > 0 and ws[i - 1] in TERMINAL and nxt is not None:
                out.append(None)
        return out

    def encode(self, text):
        return [self.END if w is None else self.model.index.get(w, self.unk) for w in self.words(text)]

    def decode(self, ids):
        words = ["\n" if i == self.END else self.model.word(i) for i in ids]
        text = " ".join(words).replace(" \n ", "\n").replace(" \n", "\n").replace("\n ", "\n")
        return NO_SPACE_AFTER.sub(r"\1", NO_SPACE_BEFORE.sub(r"\1", text))

    def session(self, max_tokens):
        return _Session(self.engine.story_session(max_tokens, None))


class _Session:
    def __init__(self, inner):
        self.inner = inner

    def push(self, tok):
        return self.inner.push(int(tok))

    def push_unscored(self, tok):
        self.inner.push_unscored(int(tok))

    def next_log_probs(self):
        return np.asarray(self.inner.next_log_probs())


def write_spec(name, base, state, values="runs/explore/bnd001-PREV@H2xLR.npy", norm="runs/explore/blk001-norm.npz",
               story=None, note=""):
    spec = {"name": name, "note": note, "base": base, "state": state, "values": values, "norm": norm, "story": story or {},
            "sha256": {k: sha(os.path.join(ROOT, v)) for k, v in (("state", state), ("values", values), ("norm", norm))}}
    spec["base_checkpoint_id"] = json.load(open(os.path.join(ROOT, base, "manifest.json")))["checkpoint_id"]
    os.makedirs(os.path.join(ROOT, "docs/tables/explore/candidates"), exist_ok=True)
    out = os.path.join(ROOT, "docs/tables/explore/candidates", name + ".json")
    json.dump(spec, open(out, "w"), indent=1)
    return out


if __name__ == "__main__":
    import sys
    G3R = "ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xLR"
    print(write_spec("dv3-engine", G3R, "runs/explore/bnd005-dv3.npz",
                     note="BND-005 dv3 (distance-aware 3-sentence read + INT + its readout) on the g3H2xLR checkpoint; story "
                          "memory and opening prior of the checkpoint ON at their fitted coefficients"))
    print(write_spec("dv3-engine-nocache", G3R, "runs/explore/bnd005-dv3.npz", story={"cache_content": 0.0},
                     note="as dv3-engine with the story cache's content term off (generation setting of BND-005)"))
    be = CandidateBackend(sys.argv[1] if len(sys.argv) > 1 else "docs/tables/explore/candidates/dv3-engine.json")
    s = be.session(200)
    ids = be.encode("lily had a red ball. she liked to play with her ball.")
    print(be.checkpoint_id, [round(s.push(t), 3) for t in ids])
