"""The engine in-process: capability acquisition and library merging through the `qlm` package
(`qlm.capabilities.acquire` / `merge`, built from chrishayuk/qlm), in place of the `qlm-synth` binary run as a subprocess.

The request and result forms are the binary's (`qlm_synth::json`): `acquire(req)` returns what `qlm-synth -` printed, and
`merge(*docs)` what `qlm-synth merge FILE...` printed. A request carries its own budgets, `time_limit_secs` included;
there is no outer wall-clock timeout as the subprocess had (the request's own limit cancels the search). The engine
releases the GIL while it searches, so threads run acquisitions in parallel. Run a script under `nice -n 10` for the
priority the subprocess calls had. Peak memory per acquisition (`/usr/bin/time -l` on the subprocess) is not measured
in-process: results carry `rss=None`.

Provenance: `provenance()` records the installed package's version and the engine source revision it was built from,
in place of the binary's SHA-256.

    import engine as E
    r, err = E.run(req)          # err: the binary's stderr line ("qlm-synth: ...") for a refused request, else None
    r = E.acquire(req)           # raises E.Refused instead
    store, ids = E.merge(doc, ...)
"""
import qlm

try:                                               # the installable package (qlm.capabilities) ...
    from qlm.capabilities import acquire as _acquire, merge as _merge
except ImportError:                                # ... or the flat extension module (a standalone qlm.so)
    _acquire, _merge = qlm.acquire, qlm.merge


class Refused(ValueError):
    """A request the engine refused or an acquisition that failed (the binary's exit code 1)."""


def provenance():
    """What engine ran: the `qlm` package version and the engine git revision it was built from."""
    return dict(qlm_version=qlm.__version__, engine_revision=qlm.ENGINE_REVISION, engine="qlm.capabilities (in-process)")


def acquire(req):
    """The result of one acquisition request (a dict, as `qlm-synth -` printed it). Raises Refused."""
    try:
        return _acquire(req)
    except ValueError as e:
        raise Refused(str(e)) from None


def run(req):
    """(result, None), or (None, error) for a refused request, `error` as the binary's stderr line."""
    try:
        return acquire(req), None
    except Refused as e:
        return None, f"qlm-synth: {e}"


def merge(*docs):
    """Documents merged by the engine: (store, ids of the library entries, in order). Raises Refused."""
    try:
        r = _merge(list(docs))
    except ValueError as e:
        raise Refused(str(e)) from None
    return r["capabilities"], r["ids"]
