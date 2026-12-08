"""Which engine build a script loads, in one place (engine requirement 8, 2026-12-08; the convention of q-lm-arch v6/qexp.py).

- Default: the `qlm` PACKAGE built from engine main, installed in isolation at QLM_PKG (default ~/chris-source/qlm-py-main).
- QLM_REPR, only when set explicitly: a build directory put first instead, e.g. the legacy single-module build
  (~/chris-source/qlm/target/pyrepr, a 3 Dec engine: qlm.so + BUILD.txt).
One engine at one revision per process: importing this module after a `qlm` from elsewhere was imported is an error.

    import qlm_build as B
    qlm = B.qlm
    m = B.block.BlockModel(path)       # qlm.block in the package; the top level of the legacy module
    B.build()                          # what was loaded: version and revision, or the legacy BUILD.txt; the extension's sha256
Prototype status: shared utility (engine loader); no mechanism.
"""
import hashlib, os, sys

PKG_DEFAULT = "~/chris-source/qlm-py-main"
LEGACY = bool(os.environ.get("QLM_REPR"))
PATH = os.path.abspath(os.path.expanduser(os.environ.get("QLM_REPR") or os.environ.get("QLM_PKG", PKG_DEFAULT)))

if "qlm" in sys.modules:
    _f = os.path.abspath(getattr(sys.modules["qlm"], "__file__", "") or "")
    if not _f.startswith(PATH + os.sep):
        raise ImportError(f"qlm was already imported from {_f}, not from the selected build {PATH}: import qlm_build first")
sys.path.insert(0, PATH)
import qlm  # noqa: E402

_f = os.path.abspath(qlm.__file__)
if not _f.startswith(PATH + os.sep):
    raise ImportError(f"qlm was imported from {_f}, not from the selected build {PATH}")

block = getattr(qlm, "block", qlm)
learn = getattr(qlm, "learn", qlm)


def _so():
    if os.path.basename(_f) == "__init__.py":
        d = os.path.dirname(_f)
        return next((os.path.join(d, n) for n in sorted(os.listdir(d)) if n.startswith("_engine") and n.endswith(".so")), None)
    return _f


def build():
    """What was loaded: the package's version and engine revision, or the legacy build's BUILD.txt (last line)."""
    so = _so()
    r = dict(dir=PATH, module=_f, kind="package" if os.path.basename(_f) == "__init__.py" else "single-module",
             version=getattr(qlm, "__version__", None), engine_revision=getattr(qlm, "ENGINE_REVISION", None),
             so_sha256=hashlib.sha256(open(so, "rb").read()).hexdigest() if so else None)
    bt = os.path.join(PATH, "BUILD.txt")
    if os.path.exists(bt):
        lines = [x for x in open(bt).read().splitlines() if x.strip()]
        r["build_txt"] = lines[-1] if lines else ""
    return r


if __name__ == "__main__":
    import json
    print(json.dumps(build(), indent=1))
