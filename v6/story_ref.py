"""The story-memory reference under FR's settings: v6/refit_h1k4.py's definitions (its tables, `table`, `bits`, `step`,
the numpy FR logits through v6/gen_model.py), executed up to its fits, so the derivation and the parity checks use the
fit's own code. Settings: GENMODEL_RO=30000 GENMODEL_COOP=FR REFIT_DEV_CHUNKS=256 (runs/explore/day4-memory-fr.sh).
Prototype status: shared utility; loads the numpy reference of qlm-block::story (v6/refit_h1k4.py)."""
import atexit, hashlib, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FR = "ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR"
FR_ID = "5082d7da21961f26a1e4b428e41c25d43b674ed61ccea67f45a0e0076f56f81f"
FIT_JSON = "docs/tables/explore/refit-h1k4-ro30k-coopFR-dev256.json"
SETTINGS = {"GENMODEL_RO": "30000", "GENMODEL_COOP": "FR", "REFIT_DEV_CHUNKS": "256"}
# v6/bind_night.py's learning-curve cell appends to its tracked run log when executed; loading the reference is not a
# run, so the log is restored (after loading and at exit) and the research revision stays clean
CELL_LOG = "docs/tables/lcurve-bind-night-100k.log"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load():
    """The namespace of v6/refit_h1k4.py up to its fits, plus `qlm` (the engine module the chain imported, from QLM_REPR
    if set) and `EMBF` (the representation file the classes come from)."""
    os.chdir(ROOT)
    for k, v in SETTINGS.items():
        if os.environ.setdefault(k, v) != v:
            raise SystemExit(f"{k}={os.environ[k]}: the FR story memory needs {k}={v}")
    os.environ["REFIT_NO_GEN"] = "1"
    path = os.path.join(HERE, "refit_h1k4.py")
    src = open(path).read()
    cut = '\nTF, TS = table("fit"), table("sel")'
    assert cut in src, "v6/refit_h1k4.py changed: update the cut"
    argv = sys.argv
    R = {"__file__": path, "__name__": "refit_defs"}
    log0 = open(CELL_LOG, "rb").read() if os.path.exists(CELL_LOG) else None

    def restore():
        if log0 is not None:
            with open(CELL_LOG, "wb") as f:
                f.write(log0)
    atexit.register(restore)
    exec(compile(src.split(cut)[0], path, "exec"), R)
    restore()
    sys.argv = argv
    G = R["G3"]["G2"]["G"]
    R["qlm"], R["EMBF"] = G["qlm"], G["EMBF"]
    for k in ("is_stop", "PMI", "PMI2", "CLS"):
        R[k] = R["G3"][k]
    return R
