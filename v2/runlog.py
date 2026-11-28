"""A watchable run directory in the engine's format (qlm-metrics RunDir), standard library only.

- events.jsonl: one record per event (t, elapsed, run_id, kind, fields), appended and flushed;
- status.json: the latest snapshot, replaced atomically, refreshed by a heartbeat every
  HEARTBEAT seconds (state, heartbeat time, resources);
- writer.lock: the single writer (run_id, pid, host); a second writer is refused while it lives;
- cancel: if this file appears, `cancelled()` becomes true (the run stops at its next check).
Lifecycle states: running, completed, failed (an uncaught exception), cancelled.
Watch from outside with `qlm/python/bin/qlm_watch.py RUN_DIR`.
"""
import atexit, json, os, resource, socket, sys, threading, time, uuid

HEARTBEAT = 10.0


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class Run:
    def __init__(self, d, **info):
        self.d, self.t0 = d, time.time()
        self.run_id = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
        os.makedirs(d, exist_ok=True)
        lock = os.path.join(d, "writer.lock")
        if os.path.exists(lock):
            try:
                other = json.load(open(lock))
            except ValueError:
                other = {}
            if other.get("host") == socket.gethostname() and _alive(int(other.get("pid", -1))):
                raise SystemExit(f"run directory {d} already has a live writer ({other.get('run_id')}, pid {other.get('pid')})")
            os.remove(lock)  # a stale lock from a dead writer
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, json.dumps({"run_id": self.run_id, "pid": os.getpid(), "host": socket.gethostname()}).encode())
        os.close(fd)
        self.lock, self.state, self.fields, self.mu = lock, "running", {}, threading.Lock()
        self.f = open(os.path.join(d, "events.jsonl"), "a")
        self.event("start", pid=os.getpid(), host=socket.gethostname(), python=sys.version.split()[0], **info)
        self._write_status()
        self._stop = threading.Event()
        threading.Thread(target=self._beat, daemon=True).start()
        atexit.register(self._atexit)
        self._prev_hook = sys.excepthook
        sys.excepthook = self._excepthook

    def _resources(self):
        ru = resource.getrusage(resource.RUSAGE_SELF)
        rss = ru.ru_maxrss / (1 if sys.platform == "darwin" else 1 / 1024)  # bytes on macOS, KiB on Linux
        return {"max_rss_gb": round(rss / 1e9, 3), "cpu_seconds": round(ru.ru_utime + ru.ru_stime, 1)}

    def event(self, kind, **fields):
        rec = dict(fields, t=time.time(), elapsed=round(time.time() - self.t0, 3), run_id=self.run_id, kind=kind)
        with self.mu:
            self.f.write(json.dumps(rec, default=str) + "\n")
            self.f.flush()

    def _write_status(self):
        snap = dict(self.fields, run_id=self.run_id, state=self.state, heartbeat=time.time(),
                    elapsed=round(time.time() - self.t0, 1), heartbeat_every=HEARTBEAT, **self._resources())
        tmp = os.path.join(self.d, f".status.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            json.dump(snap, f, indent=1, default=str)
        os.replace(tmp, os.path.join(self.d, "status.json"))

    def status(self, **fields):
        with self.mu:
            self.fields = fields
        self._write_status()

    def _beat(self):
        while not self._stop.wait(HEARTBEAT):
            try:
                self._write_status()
            except OSError:
                pass

    def cancelled(self):
        return os.path.exists(os.path.join(self.d, "cancel"))

    def finish(self, state="completed", **fields):
        if self.state != "running":
            return
        self.state = state
        self._stop.set()
        self.event("end", state=state, **fields)
        self._write_status()
        try:
            os.remove(self.lock)
        except OSError:
            pass

    def _excepthook(self, et, ev, tb):
        self.finish("cancelled" if et is KeyboardInterrupt else "failed", error=f"{et.__name__}: {ev}")
        self._prev_hook(et, ev, tb)

    def _atexit(self):
        self.finish("completed")


class Null:
    run_id = None

    def event(self, *a, **k):
        pass

    def status(self, *a, **k):
        pass

    def cancelled(self):
        return False

    def finish(self, *a, **k):
        pass
