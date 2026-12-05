"""Immutable FBLOCK model checkpoints (shared with the qlm engine's `qlm-format` crate).

A checkpoint is a directory, written once and never modified:

    manifest.json   format, configuration, data identifiers, revisions, and per-array sha256
    vocab.txt       the vocabulary in id order (token ids are line numbers)
    arrays/*.npy    little-endian float64, C order (np.save)

The checkpoint id is the sha256 of the manifest's canonical content (everything but `created`), so
two checkpoints with the same id hold the same model. `load` verifies every array's hash.

Arrays (V words; END = V, START = V + 1; V1 = V + 1 output classes):
    ein   (V + 2, d)          input embeddings (END row zero, START the learned mean)
    eq1   (V + 2, DQ + 1)     addressing vectors: the first DQ dimensions renormalised, then 1
    a_map (d + 1, d)          the baseline map (fitting artefact; not used at inference)
    m     (DQ + 1, DQ + 1)    bilinear relevance;  bb (4,) band biases (distances <=1, <=3, <=7, more)
    qb    (4, DQ + 1)         optional query-dependent band offsets: adds q . qb[band] (learned attention)
    keys  (K, 2d), vals (K, d), tau (1,)   the key-value memory (F2/F3 only)
    key_counts (K,)                        memory semantics v2 only: training positions per key
    w     (D + 1, V1)         the linear-softmax readout (last row the bias), D = d x blocks
Prototype status: shared utility; Python writer and reader of the qlm-format checkpoint format (Rust:
qlm_format::write, Checkpoint::open); parity: engine python/tests/test_block_parity.py loads its checkpoints.
"""
import hashlib, json, os, subprocess, time

import numpy as np

FORMAT, VERSION = "qlm-fblock-checkpoint", 1


def recorded(path):
    """The name of a data path in manifests: data/<x> is recorded as data-<x>, its place until 2026-12-03. Manifest
    content fixes the checkpoint id, so a model exported again keeps its id. Files are read from data/<x>."""
    return "data-" + path[5:] if path.startswith("data/") else path


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def research_revision(repo):
    try:
        head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
        return {"commit": head, "dirty": dirty}
    except OSError:
        return {"commit": None, "dirty": None}


def save(out, arrays, vocab, config, data, provenance):
    """Write a new checkpoint directory; refuses to touch an existing one. Returns the checkpoint id."""
    if os.path.exists(out):
        raise FileExistsError(f"checkpoint {out} exists: checkpoints are immutable")
    tmp = out + f".partial-{os.getpid()}"
    os.makedirs(os.path.join(tmp, "arrays"))
    meta = {}
    for name, arr in arrays.items():
        arr = np.ascontiguousarray(np.asarray(arr, dtype="<f8"))
        p = os.path.join(tmp, "arrays", f"{name}.npy")
        np.save(p, arr)
        meta[name] = {"file": f"arrays/{name}.npy", "dtype": "<f8", "shape": list(arr.shape), "sha256": _sha(p)}
    vp = os.path.join(tmp, "vocab.txt")
    with open(vp, "w") as f:
        f.write("\n".join(vocab) + "\n")
    body = {"format": FORMAT, "format_version": VERSION, "config": config, "data": data, "provenance": provenance,
            "vocab": {"file": "vocab.txt", "size": len(vocab), "sha256": _sha(vp)}, "arrays": meta}
    cid = hashlib.sha256(_canon(body).encode()).hexdigest()
    man = dict(body, checkpoint_id=cid, created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    for root, _, files in os.walk(tmp):
        for fn in files:
            os.chmod(os.path.join(root, fn), 0o444)
    os.rename(tmp, out)
    return cid


def load(path, verify=True):
    """(manifest, {name: array}, vocab). Verifies the format, every hash and the checkpoint id."""
    with open(os.path.join(path, "manifest.json")) as f:
        man = json.load(f)
    if man.get("format") != FORMAT or man.get("format_version") != VERSION:
        raise ValueError(f"{path}: not a {FORMAT} v{VERSION} checkpoint")
    if verify:
        body = {k: v for k, v in man.items() if k not in ("checkpoint_id", "created")}
        if hashlib.sha256(_canon(body).encode()).hexdigest() != man["checkpoint_id"]:
            raise ValueError(f"{path}: manifest does not match its checkpoint id")
        for name, m in list(man["arrays"].items()) + [("vocab", man["vocab"])]:
            if _sha(os.path.join(path, m["file"])) != m["sha256"]:
                raise ValueError(f"{path}: {name} does not match its sha256")
    arrays = {name: np.load(os.path.join(path, m["file"])) for name, m in man["arrays"].items()}
    vocab = open(os.path.join(path, man["vocab"]["file"])).read().split("\n")[: man["vocab"]["size"]]
    return man, arrays, vocab


def engine_revision():
    """The qlm engine's revision (`qlm.ENGINE_REVISION`, a git commit, "-dirty" if built from a modified tree), or
    None when the engine is not importable or predates the constant."""
    try:
        import qlm
    except ImportError:
        return None
    return getattr(qlm, "ENGINE_REVISION", None)


def derive(src, out, note, attention=None, readout=None, replace=None, add=None, config_add=None, provenance_add=None,
           config_replace=None):
    """A new checkpoint from `src`: the same arrays, vocabulary and data, with an attention section
    in its config (the engine's AttentionConfig checkpoint form; floats as strings) and optionally
    a replaced readout `w`. Provenance records the source checkpoint id and the reason.
    `config_add`: config keys the source lacks (e.g. a story section with its requires list; no floats);
    `config_replace`: config keys the source has, replaced (e.g. a longer requires list; no floats);
    `provenance_add`: further provenance. The engine revision is recorded when the engine is importable."""
    man, arrays, vocab = load(src)
    config = dict(man["config"])
    if attention is not None:
        att = dict(attention)
        if isinstance(att.get("temp"), float):
            att["temp"] = repr(att["temp"])
        assert not any(isinstance(v, float) for v in att.values()), "no floats in hashed content"
        config["attention"] = att
    arrays = dict(arrays)
    if readout is not None:
        assert readout.shape == arrays["w"].shape, (readout.shape, arrays["w"].shape)
        arrays["w"] = readout
    for name, arr in (replace or {}).items():  # e.g. learned relevance: m, bb
        assert name in arrays and np.shape(arr) == arrays[name].shape, (name, np.shape(arr))
        arrays[name] = np.asarray(arr, dtype=np.float64)
    for name, arr in (add or {}).items():  # arrays the source lacks, e.g. query-dependent band offsets qb
        assert name not in arrays, f"{name} exists in the source: use replace"
        arrays[name] = np.asarray(arr, dtype=np.float64)
    for k, v in (config_add or {}).items():
        assert k not in config, f"config.{k} exists in the source"
        assert "float" not in _types(v), f"config.{k}: no floats in hashed content"
        config[k] = v
    for k, v in (config_replace or {}).items():
        assert k in config, f"config.{k} is not in the source: use config_add"
        assert "float" not in _types(v), f"config.{k}: no floats in hashed content"
        config[k] = v
    here = os.path.dirname(os.path.abspath(__file__))
    prov = {"producer": "v6/ckpt.py derive", "derived_from": man["checkpoint_id"], "note": note,
            "research_revision": research_revision(os.path.join(here, ".."))}
    rev = engine_revision()
    if rev is not None:
        prov["engine_revision"] = rev
    for k, v in (provenance_add or {}).items():
        assert k not in prov, k
        assert "float" not in _types(v), f"provenance.{k}: no floats in hashed content"
        prov[k] = v
    return save(out, arrays, vocab, config, man["data"], prov)


def _types(v):
    if isinstance(v, dict):
        return set().union(*map(_types, v.values())) if v else set()
    if isinstance(v, (list, tuple)):
        return set().union(*map(_types, v)) if v else set()
    return {type(v).__name__}


def from_fblock(G, out, argv, here):
    """Checkpoint a fitted FBLOCK namespace (v6/fblock.py executed up to `t_learn`)."""
    arm = G["ARM"]
    arrays = {"ein": G["Ein"], "eq1": G["Eq1"], "a_map": G["A"], "m": G["M"], "bb": G["bb"]}
    if G["USE_FFN"]:
        arrays.update(keys=G["keys"], vals=G["vals"], tau=np.array([G["tau"]]))
        if G.get("MEMSEM", 1) == 2:
            arrays["key_counts"] = G["key_counts"]
    if G["W_ml"] is None:
        raise ValueError("only the maximum-likelihood readout is checkpointed (--readout ml)")
    arrays["w"] = G["W_ml"]
    d_dir = G["d_dir"]
    import core  # the research repo's v2/core, already on sys.path via fblock
    config = {"arm": arm, "d": int(G["d"]), "dq": int(G["DQ"]), "top": int(G["TOP"]), "bands": list(G["BANDS"]),
              "kmem": int(G["KMEM"]) if G["USE_FFN"] else 0, "soft": int(G["SOFT"]), "readout": "ml",
              "ml_sents": int(G["ML_SENTS"]), "fit_att": int(G["FIT_ATT"]), "use_att": bool(G["USE_ATT"]), "use_ffn": bool(G["USE_FFN"]),
              "embed": {"path": recorded(G["EMB"]), "sha256": _sha(G["EMB"])}}
    if G.get("MEMSEM", 1) == 2:
        config["memory_semantics"] = 2  # absent means v1, so v1 checkpoints are byte-identical to before
        config["memory_positions"] = int(G["mem_positions"])  # training positions assigned; the key counts must sum to it
    data = {"dir": recorded(d_dir), "train_sentences": int(G["n"]), "train_sha256": _sha(os.path.join(d_dir, "train.txt")),
            "dev_sha256": _sha(os.path.join(d_dir, "dev.txt")), "vocab_sha256": _sha(os.path.join(d_dir, "vocab.txt"))}
    repo = os.path.dirname(here)
    prov = {"producer": "v6/fblock.py", "argv": argv, "fblock_sha256": _sha(os.path.join(here, "fblock.py")),
            "research_revision": research_revision(repo)}
    return save(out, arrays, list(core.vocab), config, data, prov)
