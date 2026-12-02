"""QLM-NAME-RECALL-002 (docs/qlm-name-recall-002-protocol.md): one stage changed at a time on
BC-100k, through `qlm block probe` (qlm main 5f12ee9), each arm also recomputed independently in
numpy from the checkpoint's arrays. One thread.

    python3 v6/namerecall002.py
Prototype status: experiment harness; NAME-RECALL-002 through `qlm block probe`, recomputed in numpy; uses
qlm-cli::block (CLI `qlm block`).
"""
import json, os, subprocess, time

os.environ["OMP_NUM_THREADS"] = os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
QLM = os.environ.get("QLM_BIN", os.path.expanduser("~/chris-source/qlm/target/release/qlm"))
CK = "ckpt/fblock-F1-100k-att-learnBC"
LOG = "docs/tables/namerecall002.log"
ARMS = ["A0", "A1", "A2", "A3a", "A3b"]
EXCLUDE = {"the", "mr", "blue"}
CONFIRM = os.environ.get("CONFIRM") == "1"  # the sealed C1-C5, run once after A2 was selected
FRAMES_DEV = {
    "F1": "the girl named X had a red ball , and every day the girl named",
    "F2": "a boy named X went to the park , and there the boy named",
    "F3": "once there was a dog named X , and everyone loved the dog named",
    "F4": "the cat named X liked to sleep , so the cat named",
    "F5": "my friend named X came to play , and my friend named",
}
FRAMES_CONFIRM = {
    "C1": "there was a bunny named X who lived in a hole , and one day the bunny named",
    "C2": "the boy named X had a new kite , but the boy named",
    "C3": "a little bird named X sang every morning , so the bird named",
    "C4": "my sister named X found a shiny shell , and my sister named",
    "C5": "the old dog named X slept by the fire , while the old dog named",
}
FRAMES = FRAMES_CONFIRM if CONFIRM else FRAMES_DEV
if CONFIRM:
    LOG = "docs/tables/namerecall002-confirm.log"
A = {k: np.load(f"{CK}/arrays/{k}.npy") for k in ("ein", "eq1", "m", "bb", "qb", "w")}
VOCAB = open(f"{CK}/vocab.txt").read().split("\n")[:8525]
IDX = {w: i for i, w in enumerate(VOCAB)}
D = A["ein"].shape[1]


def log(m):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {m}"
    print(line, flush=True)
    open(LOG, "a").write(line + "\n")


def band(dist):
    return 0 if dist <= 1 else 1 if dist <= 3 else 2 if dist <= 7 else 3


def reference(ids, arm, node):
    """Independent numpy computation of the read and the logits for one arm."""
    t, cur = len(ids), ids[-1]
    q = A["eq1"][cur]
    if arm in ("A0", "A1"):
        s = []
        for j in range(t - 1):
            sc = q @ A["m"] @ A["eq1"][ids[j]]
            if arm == "A0":
                b = band(t - 1 - j)
                sc += A["bb"][b] + q @ A["qb"][b]
            s.append(sc)
        s = np.array(s)
        wts = np.exp(s - s.max())
        wts /= wts.sum()
        read = wts @ A["ein"][ids[:t - 1]]
        wnode = wts[node]
    elif arm in ("A2", "A3a"):
        read, wnode = A["ein"][ids[node]].copy(), 1.0
    else:
        col = A["w"][D:2 * D, ids[node]]
        read = col * np.linalg.norm(A["ein"][ids[node]]) / np.linalg.norm(col)
        wnode = 1.0
    cur_part = A["ein"][cur] @ A["w"][:D]
    read_part = read @ A["w"][D:2 * D]
    bias = A["w"][2 * D]
    return cur_part, read_part, bias, wnode


def probe(text, arm, node):
    out = subprocess.run([QLM, "block", "probe", CK, text, "--arm", arm, "--node", str(node)], capture_output=True,
                         text=True, check=True, env=dict(os.environ, RAYON_NUM_THREADS="1")).stdout.splitlines()
    head = out[0]
    wnode = float(head.split("weight on node ")[1].split(";")[0])
    rows = {}
    for line in out[2:]:
        w, p, c, r, b = line.split("\t")
        rows[w] = (float(p), float(c), float(r), float(b))
    return rows, wnode


def main():
    names = [n for n in json.load(open("data-ts/story001/lexicons.json"))["names"] if n not in EXCLUDE]
    assert len(names) == 54
    nidx = [IDX[n] for n in names]
    log(f"NAME-RECALL-002: {len(names)} names x {len(FRAMES)} frames x {len(ARMS)} arms on {CK}")
    t0 = time.time()
    recs, worst = [], 0.0
    for f, frame in FRAMES.items():
        for n in names:
            text = frame.replace(" X ", f" {n} ")
            toks = text.split()
            ids = [IDX[w] for w in toks]
            node = toks.index(n)
            for arm in ARMS:
                rows, wnode = probe(text, arm, node)
                cp, rp, bs, wref = reference(ids, arm, node)
                # independent check: every class's parts (CLI prints 9 decimals)
                gap = max(np.abs(np.array([rows[w][2] for w in VOCAB]) - rp[:8525]).max(),
                          np.abs(np.array([rows[w][1] for w in VOCAB]) - cp[:8525]).max(), abs(wnode - wref))
                worst = max(worst, gap)
                read = {m: rows[m][2] for m in names}
                full = {m: rows[m][1] + rows[m][2] + rows[m][3] for m in names}
                no = {m: rows[m][1] + rows[m][3] for m in names}
                rank = lambda z: sorted(names, key=lambda m: -z[m]).index(n) + 1  # noqa: E731
                recs.append({"frame": f, "name": n, "arm": arm, "weight_on_X": wnode,
                             "S": read[n] - float(np.mean([read[m] for m in names if m != n])),
                             "rank_with": rank(full), "rank_without": rank(no), "p": rows[n][0]})
    log(f"runs: {len(recs)}; worst CLI vs numpy gap {worst:.2e} ({time.time() - t0:.0f}s)")
    assert worst < 1e-6, f"CLI and the numpy reference disagree ({worst:.2e})"
    # contract: A2 == A3a
    for f in FRAMES:
        for n in names:
            a2 = next(r for r in recs if (r["frame"], r["name"], r["arm"]) == (f, n, "A2"))
            a3 = next(r for r in recs if (r["frame"], r["name"], r["arm"]) == (f, n, "A3a"))
            assert a2["S"] == a3["S"] and a2["p"] == a3["p"], (f, n)
    if CONFIRM:
        g001 = float("nan")
    else:
      # A0 reproduces NAME-RECALL-001 (printed at 3 decimals there)
      r001 = json.load(open("docs/tables/namerecall001.json"))["records"]
      g001 = max(abs(r["S"] - next(x["S"] for x in recs if (x["frame"], x["name"], x["arm"]) == (r["frame"], r["name"], "A0")))
                 for r in r001)
      log(f"A0 against NAME-RECALL-001: max |S gap| {g001:.2e}")
      assert g001 < 2e-3
    rng = np.random.default_rng(0)
    res = {"names": names, "frames": FRAMES, "records": recs, "arms": {}, "differences": {},
           "checks": {"cli_vs_numpy_worst": worst, "a0_vs_001_max_S_gap": g001, "a2_equals_a3a": True}}
    per = {a: np.array([[r["S"] for r in recs if r["arm"] == a and r["name"] == n] for n in names]).mean(1) for a in ARMS}
    idx = rng.integers(0, len(names), (10000, len(names)))
    for a in ARMS:
        b = per[a][idx].mean(1)
        lo, hi = np.percentile(b, [2.5, 97.5])
        ms = float(per[a].mean())
        ra = [r for r in recs if r["arm"] == a]
        res["arms"][a] = {"mean_S": ms, "ci95": [float(lo), float(hi)], "counts": bool((lo > 0 or hi < 0) and ms >= 0.25),
                          "rank_improved": float(np.mean([r["rank_with"] < r["rank_without"] for r in ra])),
                          "top_name": float(np.mean([r["rank_with"] == 1 for r in ra])),
                          "mean_p": float(np.mean([r["p"] for r in ra])),
                          "mean_weight_on_X": float(np.mean([r["weight_on_X"] for r in ra]))}
        log(f"{a}: {json.dumps(res['arms'][a])}")
    for x, y in (("A1", "A0"), ("A2", "A0"), ("A3b", "A3a")):
        d = per[x] - per[y]
        b = d[idx].mean(1)
        lo, hi = np.percentile(b, [2.5, 97.5])
        res["differences"][f"{x} - {y}"] = {"mean": float(d.mean()), "ci95": [float(lo), float(hi)]}
        log(f"{x} - {y}: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    json.dump(res, open("docs/tables/namerecall002-confirm.json" if CONFIRM else "docs/tables/namerecall002.json", "w"), indent=1)
    log("done")


if __name__ == "__main__":
    assert "**Status:** frozen" in open("docs/qlm-name-recall-002-protocol.md").read()
    main()
