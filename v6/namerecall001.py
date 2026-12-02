"""QLM-NAME-RECALL-001 (docs/qlm-name-recall-001-protocol.md): does BC-100k's read raise the
earlier name specifically, or names in general? Uses the qlm CLI's `block explain` (the engine's
own decomposition), one thread.

    python3 v6/namerecall001.py
Prototype status: experiment harness; NAME-RECALL-001 through `qlm block explain` (qlm-block::explain); uses
qlm-cli::block (CLI `qlm block`).
"""
import json, os, re, subprocess, time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
QLM = os.environ.get("QLM_BIN", os.path.expanduser("~/chris-source/qlm/target/release/qlm"))
CK = "ckpt/fblock-F1-100k-att-learnBC"
LOG = "docs/tables/namerecall001.log"
EXCLUDE = {"the", "mr", "blue"}
FRAMES = {
    "F1": "the girl named X had a red ball , and every day the girl named",
    "F2": "a boy named X went to the park , and there the boy named",
    "F3": "once there was a dog named X , and everyone loved the dog named",
    "F4": "the cat named X liked to sleep , so the cat named",
    "F5": "my friend named X came to play , and my friend named",
}
ROW = re.compile(r"^  (\S+)\s+([0-9.]+)%\s+([+-][0-9.]+)\s+([+-][0-9.]+)\s+([+-][0-9.]+)\s+([0-9.]+)%$")
CAND = re.compile(r"^\s+(\d+)\s+(\S+)\s+(\d+)\s+(\S+)\s+([+-][0-9.]+)\s+([+-][0-9.]+)\s+([+-][0-9.]+)\s+([+-][0-9.]+)\s+([0-9.]+)%")


def log(m):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {m}"
    print(line, flush=True)
    open(LOG, "a").write(line + "\n")


def explain(text):
    out = subprocess.run([QLM, "block", "explain", CK, text, "--top", "9000"], capture_output=True, text=True,
                         check=True, env=dict(os.environ, RAYON_NUM_THREADS="1")).stdout.splitlines()
    rows, cands = {}, []
    sec = None
    for line in out:
        if line.startswith("where to look"):
            sec = "look"
        elif line.startswith("next word"):
            sec = "next"
        if sec == "look" and (m := CAND.match(line)):
            cands.append({"pos": int(m.group(1)), "word": m.group(2), "dist": int(m.group(3)), "content": float(m.group(5)),
                          "weight": float(m.group(9)) / 100})
        if sec == "next" and (m := ROW.match(line)):
            rows[m.group(1)] = {"p": float(m.group(2)) / 100, "current": float(m.group(3)), "read": float(m.group(4)),
                                "bias": float(m.group(5)), "p0": float(m.group(6)) / 100}
    return rows, cands


def main():
    lex = json.load(open("data-ts/story001/lexicons.json"))["names"]
    names = [n for n in lex if n not in EXCLUDE]
    assert len(names) == 54, len(names)
    t0 = time.time()
    log(f"NAME-RECALL-001: {len(names)} names x {len(FRAMES)} frames on {CK}")
    recs = []
    for f, frame in FRAMES.items():
        for n in names:
            text = frame.replace(" X ", f" {n} ")
            rows, cands = explain(text)
            assert len(rows) >= 8500, (f, n, len(rows))
            assert all(m in rows for m in names), (f, n)
            rd = {m: rows[m]["read"] for m in names}
            others = [rd[m] for m in names if m != n]
            allread = np.mean([r["read"] for r in rows.values()])
            full = {m: rows[m]["current"] + rows[m]["read"] + rows[m]["bias"] for m in names}
            no = {m: rows[m]["current"] + rows[m]["bias"] for m in names}
            rank = lambda z: sorted(names, key=lambda m: -z[m]).index(n) + 1  # noqa: E731
            x = [c for c in cands if c["word"] == n and c["pos"] == text.split().index(n) + 1]
            assert len(x) == 1, (f, n)
            crank = sorted(cands, key=lambda c: -c["content"]).index(x[0]) + 1
            recs.append({"frame": f, "name": n, "S": rd[n] - float(np.mean(others)),
                         "G": float(np.mean(list(rd.values())) - allread),
                         "rank_with": rank(full), "rank_without": rank(no),
                         "p_with": rows[n]["p"], "p_without": rows[n]["p0"],
                         "weight_on_X": x[0]["weight"], "dist_X": x[0]["dist"], "content_rank_X": crank,
                         "n_candidates": len(cands)})
    log(f"runs: {len(recs)} ({time.time() - t0:.0f}s)")
    S = np.array([[r["S"] for r in recs if r["name"] == n] for n in names])  # names x frames
    G = np.array([[r["G"] for r in recs if r["name"] == n] for n in names])
    per_name = S.mean(1)
    rng = np.random.default_rng(0)
    boots = per_name[rng.integers(0, len(names), (10000, len(names)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    ms = float(per_name.mean())
    counts = bool((lo > 0 or hi < 0) and ms >= 0.25)
    res = {"names": names, "frames": FRAMES, "records": recs,
           "reading1": {"mean_S": ms, "ci95": [float(lo), float(hi)], "counts": counts},
           "reading2": {"mean_G": float(G.mean()), "S_over_G": float(ms / G.mean())},
           "reading3": {"rank_improved": float(np.mean([r["rank_with"] < r["rank_without"] for r in recs])),
                        "rank_worsened": float(np.mean([r["rank_with"] > r["rank_without"] for r in recs])),
                        "top_name_with": float(np.mean([r["rank_with"] == 1 for r in recs])),
                        "top_name_without": float(np.mean([r["rank_without"] == 1 for r in recs]))},
           "reading4": {}, "reading5": {}}
    for f in FRAMES:
        rf = [r for r in recs if r["frame"] == f]
        res["reading4"][f] = {"mean_S": float(np.mean([r["S"] for r in rf])), "mean_G": float(np.mean([r["G"] for r in rf])),
                              "rank_improved": float(np.mean([r["rank_with"] < r["rank_without"] for r in rf])),
                              "top_name_with": float(np.mean([r["rank_with"] == 1 for r in rf])),
                              "top_name_without": float(np.mean([r["rank_without"] == 1 for r in rf]))}
        res["reading5"][f] = {"mean_weight_on_X": float(np.mean([r["weight_on_X"] for r in rf])),
                              "dist_X": rf[0]["dist_X"], "n_candidates": rf[0]["n_candidates"],
                              "mean_content_rank_X": float(np.mean([r["content_rank_X"] for r in rf]))}
    json.dump(res, open("docs/tables/namerecall001.json", "w"), indent=1)
    log(f"reading 1: mean S {ms:+.4f} [{lo:+.4f}, {hi:+.4f}] {'COUNTS' if counts else 'does not count'}")
    log(f"reading 2: mean G {G.mean():+.4f}; S/G {ms / G.mean():+.3f}")
    log(f"reading 3: {json.dumps(res['reading3'])}")
    for f in FRAMES:
        log(f"{f}: {json.dumps(res['reading4'][f])} {json.dumps(res['reading5'][f])}")


if __name__ == "__main__":
    assert "**Status:** frozen" in open("docs/qlm-name-recall-001-protocol.md").read(), "freeze the protocol first"
    main()
