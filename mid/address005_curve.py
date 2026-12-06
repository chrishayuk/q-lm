"""MID-ADDRESS-005: budget curves. One (task, arm, allowance) cell per process, so CPU seconds and peak resident memory are the cell's own.

    python3 mid/address005_curve.py OUT.json SET arm EXPANSIONS first:last [name,name,..]

The driver starts one child per task (this file in `cell` mode) and reads its resource usage from wait4: CPU seconds (user + system) of the
child and of the engine processes it waited for, and the largest resident set of any one of them. The cell imports address005 (and with it the
frozen address002 and address003, unedited) and sets the allowance before running the arm exactly as address005.main does:
  expansions E; logical steps 10^10 x E / 12M; stored terms 3M x E / 12M; the stage shares the same fractions of E (join E/3, under E/3,
  wide E/2, frozen-late E/2, no new frozen round after 2E/3); the wall-clock guards (600 s native, 900 s prototype) scaled by E / 12M.
Stored terms: the prototype's table for hierarchical arms; for native arms the largest number of terms the term stage kept in one query.
"""
import json, os, resource, subprocess, sys, time

BASE = 12_000_000


def cell():
    out, which, arm, e, index = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
    sys.argv = [sys.argv[0], out, which, arm, f"{index}:{index + 1}"]
    import address005 as H
    A3, A2 = H.A3, H.A2
    k = e / BASE
    H.E = A3.E = A2.E = e
    H.ST = A3.ST = A2.ST = int(10 ** 10 * k)
    H.TERMS = A3.TERMS = A2.TERMS = int(3_000_000 * k)
    A2.PROBE_E = e * 2 // 3
    H.E_JOIN, H.E_UNDER, H.E_WIDE, H.E_FROZEN_LATE = e // 3, e // 3, e // 2, e // 2
    A3.SECS, A2.PY_SECS = int(600 * k), int(900 * k)
    A3.native.__defaults__ = (None, H.E, H.ST)
    kept, run = [0, 0], A3.subprocess.run

    def spy(*a, **kw):                                     # the engine's own count of terms kept (address003.native keeps only the status)
        p = run(*a, **kw)
        try:
            q = json.loads(p.stdout)["terms"]["queries"]
            kept[0], kept[1] = max([kept[0]] + [x["kept"] for x in q]), max([kept[1]] + [x["bytes"] for x in q])
        except Exception:
            pass
        return p
    A3.subprocess.run = spy
    H.ARGV = list(sys.argv)
    H.main()
    json.dump(dict(native_terms_kept=kept[0], native_term_bytes=kept[1]), open(out + ".kept", "w"))


def main():
    if sys.argv[1] == "cell":
        return cell()
    out, which, arm, e = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    lo, hi = (int(x) for x in sys.argv[5].split(":"))
    only = set(sys.argv[6].split(",")) if len(sys.argv) > 6 else None
    res = json.load(open(out)) if os.path.exists(out) else dict(set=which, arm=arm, expansions=e, rows=[])
    done = {r["index"] for r in res["rows"]}
    names = None
    if only:
        sys.argv = [sys.argv[0]]
        import address005 as H
        names = [t["name"] for t in H.tasks_of(which)]
    for i in range(lo, hi):
        if i in done or (only and names[i] not in only):
            continue
        tmp = f"{out}.cell{i}"
        for f in (tmp, tmp + ".kept"):
            if os.path.exists(f):
                os.remove(f)
        t0 = time.time()
        p = subprocess.Popen(["nice", "-n", "10", sys.executable, os.path.abspath(__file__), "cell", tmp, which, arm, str(e), str(i)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        err = p.stderr.read().decode()[-400:]
        _, status, ru = os.wait4(p.pid, 0)
        row = dict(index=i, arm=arm, allowance=e, cpu_secs=round(ru.ru_utime + ru.ru_stime, 1), peak_rss_mb=round(ru.ru_maxrss / (1 << 20), 1), wall=round(time.time() - t0, 1), exit=status)
        if os.path.exists(tmp):
            r = json.load(open(tmp))["rows"]
            if r:
                row.update(r[0], **(json.load(open(tmp + ".kept")) if os.path.exists(tmp + ".kept") else {}))
        else:
            row["error"] = err
        for f in (tmp, tmp + ".kept"):
            if os.path.exists(f):
                os.remove(f)
        row["allowance"] = e
        res["rows"].append(row)
        print({k: v for k, v in row.items() if k in ("index", "task", "arm", "allowance", "outcome", "success", "found", "expansions", "steps", "cpu_secs", "peak_rss_mb", "wall", "native_terms_kept", "terms", "graph", "error", "by")},
              (row.get("h") or {}).get("status"), flush=True)
        json.dump(res, open(out + ".tmp", "w"), indent=1)
        os.replace(out + ".tmp", out)


main()
