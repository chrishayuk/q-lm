"""EXPLORATORY DIAGNOSTIC (2026-12-01, advisor item 4): does the soft-tied readout give identity-specific
recall at 10k? NOT NAME-RECALL-003 (which is at 100k, frozen separately); development frames only (NAME-
RECALL-001's F1-F5, query word "named"); no confirmation cases are touched.
Models (identical attention, embeddings and values; only the readout differs; v6/tied10k.py):
  untied    ckpt/explore-10k-BC-pen            (beta = 0; lam_t = lam_w = 1e-6, so also the same-penalty control)
  tied      ckpt/explore-10k-BC-pen-tied       (prior E^T)
  shuffled  ckpt/explore-10k-BC-pen-shuffled   (prior columns permuted among seen words, seed 4)
Arms (as NAME-RECALL-002): A0 natural routing; A2 forced routing (weight 1 on the name); A3b oracle read
along the model's W_R[:, N] scaled to |e_N| (descriptive).
Names: the 54 lexicon names minus the 10 that never occur in the 10k corpus (zero embedding, collapsed
readout class): 44 names, used both as targets and as the comparison set.
S = read(N) - mean read(other names); bootstrap over names (frames averaged within a name; 10,000, seed 0).
Every probe through `qlm block probe` is checked against an independent numpy computation (< 1e-6).
Output: docs/tables/explore/namerecall10k.{json,log}.
Prototype status: experiment harness; soft-tied readout identity recall diagnostic; uses qlm-cli::block (CLI `qlm
block`)."""
import collections, json, os, subprocess, time

os.environ["OMP_NUM_THREADS"] = os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import numpy as np  # noqa: E402

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QLM = os.environ.get("QLM_BIN", os.path.expanduser("~/chris-source/qlm/target/release/qlm"))
MODELS = {"untied": "ckpt/explore-10k-BC-pen", "tied": "ckpt/explore-10k-BC-pen-tied", "shuffled": "ckpt/explore-10k-BC-pen-shuffled"}
ARMS = ["A0", "A2", "A3b"]
LOG = "docs/tables/explore/namerecall10k.log"
FRAMES = {
    "F1": "the girl named X had a red ball , and every day the girl named",
    "F2": "a boy named X went to the park , and there the boy named",
    "F3": "once there was a dog named X , and everyone loved the dog named",
    "F4": "the cat named X liked to sleep , so the cat named",
    "F5": "my friend named X came to play , and my friend named",
}


def log(m):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {m}"
    print(line, flush=True)
    open(LOG, "a").write(line + "\n")


def band(dist):
    return 0 if dist <= 1 else 1 if dist <= 3 else 2 if dist <= 7 else 3


def reference(A, ids, arm, node):
    D = A["ein"].shape[1]
    t, cur = len(ids), ids[-1]
    if arm == "A0":
        q = A["eq1"][cur]
        s = np.array([q @ A["m"] @ A["eq1"][ids[j]] + A["bb"][band(t - 1 - j)] + q @ A["qb"][band(t - 1 - j)] for j in range(t - 1)])
        w = np.exp(s - s.max())
        w /= w.sum()
        read, wnode = w @ A["ein"][ids[:t - 1]], w[node]
    elif arm == "A2":
        read, wnode = A["ein"][ids[node]].copy(), 1.0
    else:
        col = A["w"][D:2 * D, ids[node]]
        read, wnode = col * np.linalg.norm(A["ein"][ids[node]]) / np.linalg.norm(col), 1.0
    return A["ein"][cur] @ A["w"][:D], read @ A["w"][D:2 * D], A["w"][2 * D], wnode


def probe(ck, text, arm, node):
    out = subprocess.run([QLM, "block", "probe", ck, text, "--arm", arm, "--node", str(node)], capture_output=True, text=True, check=True,
                         env=dict(os.environ, RAYON_NUM_THREADS="1")).stdout.splitlines()
    wnode = float(out[0].split("weight on node ")[1].split(";")[0])
    rows = {}
    for line in out[2:]:
        w, p, c, r, b = line.split("\t")
        rows[w] = (float(p), float(c), float(r), float(b))
    return rows, wnode


def main():
    for k in [k for k, v in MODELS.items() if not os.path.exists(v)]:
        log(f"model {k} ({MODELS[k]}) not available yet: skipped in this run")
        MODELS.pop(k)
    cnt = collections.Counter(w for l in open("data-ts/train-100000.txt").readlines()[:10000] for w in l.split())
    allnames = [n for n in json.load(open("data-ts/story001/lexicons.json"))["names"] if n not in {"the", "mr", "blue"}]
    names = [n for n in allnames if cnt[n] > 0]
    dropped = [n for n in allnames if cnt[n] == 0]
    log(f"NAME-RECALL 10k diagnostic: {len(names)} names (dropped, unseen at 10k: {' '.join(dropped)}) x {len(FRAMES)} frames x {ARMS} x {list(MODELS)}")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(names), (10000, len(names)))
    res = {"names": names, "dropped_unseen_at_10k": dropped, "name_counts_10k": {n: cnt[n] for n in names}, "models": MODELS, "frames": FRAMES,
           "per_name": {}, "arms": {}, "contrasts": {}}
    worst, t0 = 0.0, time.time()
    for mname, ck in MODELS.items():
        A = {k: np.load(f"{ck}/arrays/{k}.npy") for k in ("ein", "eq1", "m", "bb", "qb", "w")}
        vocab = open(f"{ck}/vocab.txt").read().split("\n")[:8525]
        IDX = {w: i for i, w in enumerate(vocab)}
        nidx = np.array([IDX[n] for n in names])
        for arm in ARMS:
            S = np.zeros((len(names), len(FRAMES)))
            top, pn = [], []
            for fi, frame in enumerate(FRAMES.values()):
                for ni, n in enumerate(names):
                    text = frame.replace(" X ", f" {n} ")
                    toks = text.split()
                    ids = [IDX[w] for w in toks]
                    node = toks.index(n)
                    rows, wnode = probe(ck, text, arm, node)
                    cp, rp, bs, wref = reference(A, ids, arm, node)
                    gap = max(np.abs(np.array([rows[w][2] for w in vocab]) - rp[:8525]).max(),
                              np.abs(np.array([rows[w][1] for w in vocab]) - cp[:8525]).max(), abs(wnode - wref))
                    worst = max(worst, gap)
                    rd = rp[nidx]
                    S[ni, fi] = rd[ni] - (rd.sum() - rd[ni]) / (len(names) - 1)
                    full = (cp + rp + bs)[nidx]
                    top.append(int(np.argmax(full) == ni))
                    pn.append(rows[n][0])
            per = S.mean(1)
            res["per_name"][f"{mname} {arm}"] = per.tolist()
            b = per[idx].mean(1)
            res["arms"][f"{mname} {arm}"] = {"mean_S": float(per.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                                             "top_name": float(np.mean(top)), "mean_p": float(np.mean(pn))}
            log(f"{mname} {arm}: S {per.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]; top-name {np.mean(top):.3f}; mean p(N) {np.mean(pn):.2e}")
    log(f"CLI vs numpy worst gap {worst:.2e} ({time.time() - t0:.0f}s)")
    assert worst < 1e-6
    res["checks"] = {"cli_vs_numpy_worst": worst}
    for a, b_ in (("tied", "untied"), ("tied", "shuffled"), ("shuffled", "untied")):
        if a not in MODELS or b_ not in MODELS:
            continue
        for arm in ARMS:
            d = np.array(res["per_name"][f"{a} {arm}"]) - np.array(res["per_name"][f"{b_} {arm}"])
            bs = d[idx].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res["contrasts"][f"{a} - {b_} {arm}"] = {"mean": float(d.mean()), "ci95": [float(lo), float(hi)], "meets_0.25_rule": bool((lo > 0 or hi < 0) and abs(d.mean()) >= 0.25)}
            log(f"{a} - {b_} ({arm}): {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    json.dump(res, open("docs/tables/explore/namerecall10k.json", "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
