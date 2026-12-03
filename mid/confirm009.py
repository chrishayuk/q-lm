"""MID-CONFIRM-009: sealed confirmation of COMPUTE-009 on the corrected engine. Protocol: docs/mid/confirm-009.md.

    python3 mid/confirm009.py seal DIR           draws the test inputs (from the system's randomness) and prints their hash
    python3 mid/confirm009.py acquire DIR OUT    acquires every program from fresh examples; never reads the tests
    python3 mid/confirm009.py score DIR OUT      once: checks the hash in SEALED.json, scores the saved programs
"""
import concurrent.futures, hashlib, json, os, random, subprocess, sys, threading, time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import compute004 as C  # noqa: E402
import compute009 as P  # noqa: E402

SEEDS = [10, 11, 12, 13, 14]
PER = 40                                  # tests per task and size


def sealed(d):
    return os.path.join(d, "tests.json"), os.path.join(d, "SEALED.json")


def seal(d):
    tests, meta = sealed(d)
    assert not os.path.exists(tests), "already sealed"
    os.makedirs(d, exist_ok=True)
    rng = random.SystemRandom()
    data = {t: {str(z): [gen(rng, z) for _ in range(PER)] for z in sizes} for t, (gen, *_r, sizes) in C.TASKS.items()}
    json.dump(data, open(tests, "w"))
    h = hashlib.sha256(open(tests, "rb").read()).hexdigest()
    json.dump(dict(sha256=h, per=PER, sizes={t: v[-1] for t, v in C.TASKS.items()}), open(meta, "w"), indent=1)
    print(h)


def request(task, seed):
    gen, D, ops, mem, tr, va, _ = C.TASKS[task]
    rng = random.Random(f"confirm009:{task}:{seed}")
    pool = sorted([gen(rng, tr) for _ in range(60)], key=lambda e: e["size"])
    by = {}
    for e in pool:
        by.setdefault(e["size"], e)
    vr = random.Random(f"confirm009-val:{task}:{seed}")
    valid = [gen(vr, va) for _ in range(30)]
    return dict(frame=dict(data=D, constants=[0, 1]), ops=list(ops), read=bool(mem), output=0,
                initial=[P.ex_json(e) for e in list(by.values())[:4]], pool=[P.ex_json(e) for e in pool + valid],
                plan=dict(max_nodes=4, max_expansions_per_query=2_000_000_000, max_steps_per_query=10**11, max_rounds=20,
                          result_bits=1 << 14, work_bits=1 << 15, order="reuse_first"), time_limit_secs=900)


def acquire(out):
    rows, lock = [], threading.Lock()
    meta = dict(engine_sha256=hashlib.sha256(open(P.BIN, "rb").read()).hexdigest(), rows=rows)

    def one(j):
        task, seed = j
        p = subprocess.run(["nice", "-n", "10", P.BIN, "-"], input=json.dumps(request(task, seed)), capture_output=True, text=True, timeout=1000)
        r = json.loads(p.stdout) if p.returncode == 0 else dict(found=False, error=p.stderr, queries=[], secs=None)
        with lock:
            rows.append(dict(task=task, seed=seed, found=r["found"], error=r.get("error"), secs=r["secs"], queries=r["queries"],
                             nodes=r["program"]["nodes"] if r["found"] else None))
            json.dump(meta, open(out, "w"), indent=0)
            print(task, seed, r["found"], r["secs"], flush=True)
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        list(ex.map(one, [(t, s) for t in C.TASKS for s in SEEDS]))


def score(d, out):
    tests, meta = sealed(d)
    raw = open(tests, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == json.load(open(meta))["sha256"], "tests changed since sealing"
    data, res = json.loads(raw), json.load(open(out))
    assert len(res["rows"]) == len(C.TASKS) * len(SEEDS)
    for t in C.TASKS:
        line = []
        for r in sorted((r for r in res["rows"] if r["task"] == t), key=lambda r: r["seed"]):
            D, n, ok = C.TASKS[t][1], 0, 0
            for z, exs in data[t].items():
                for e in exs:
                    e = dict(e, inputs={int(k): v for k, v in e["inputs"].items()})
                    n += 1
                    ok += bool(r["found"]) and P.run(P.to_python(r["nodes"]), e, D, 4 * C.steps_bound(e["size"]) + 20) == e["out"]
            r["sealed"] = [ok, n]
            line.append(f"{ok}/{n}" if r["found"] else "not found")
        print(t, sum(r["sealed"][0] == r["sealed"][1] for r in res["rows"] if r["task"] == t), "of 5 exact:", line)
    json.dump(res, open(out, "w"), indent=0)


if __name__ == "__main__":
    {"seal": lambda: seal(sys.argv[2]), "acquire": lambda: acquire(sys.argv[3]), "score": lambda: score(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
