"""A watchable run directory in the engine's format (qlm-metrics RunDir), standard library only.

- events.jsonl: one record per event (t, elapsed, kind, fields), appended and flushed;
- status.json: the latest snapshot, replaced atomically.
Watch from outside with `qlm/python/bin/qlm_watch.py RUN_DIR`.
"""
import json, os, time


class Run:
    def __init__(self, d, **info):
        self.d, self.t0 = d, time.time()
        os.makedirs(d, exist_ok=True)
        self.f = open(os.path.join(d, "events.jsonl"), "a")
        self.event("start", **info)

    def event(self, kind, **fields):
        rec = dict(fields, t=time.time(), elapsed=time.time() - self.t0, kind=kind)
        self.f.write(json.dumps(rec, default=str) + "\n")
        self.f.flush()

    def status(self, **fields):
        tmp = os.path.join(self.d, ".status.json.tmp")
        with open(tmp, "w") as f:
            json.dump(fields, f, indent=1, default=str)
        os.replace(tmp, os.path.join(self.d, "status.json"))


class Null:
    def event(self, *a, **k):
        pass

    def status(self, *a, **k):
        pass
