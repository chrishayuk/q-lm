"""E5 pre-check (2026-12-09): the routing ceiling of NAME-RECALL-001 on the published bc and fr. For each of the 54
names x 5 frames (protocol frozen 2026-11-30), S = read(N) - mean read(other names) and whether N is the top name by
full logit, as fitted (A0) and with attention forced onto X (A2, perfect routing: the best any key can do with the
current values and readout). If A2 cannot pass the E5 gate, contextual keys alone cannot."""
import json, sys
import numpy as np
import qlm
NAMES = [n for n in json.load(open("data/ts/story001/lexicons.json"))["names"] if n not in {"the", "mr", "blue"}]
FR = {"F1": "the girl named X had a red ball , and every day the girl named",
      "F2": "a boy named X went to the park , and there the boy named",
      "F3": "once there was a dog named X , and everyone loved the dog named",
      "F4": "the cat named X liked to sleep , so the cat named",
      "F5": "my friend named X came to play , and my friend named"}
out = {}
for ck in ("bc", "fr"):
    m = qlm.load(ck, offline=True)
    for arm in ("A0", "A2"):
        S, top = {}, {}
        for n in NAMES:
            s_, t_ = [], []
            for f, fr in FR.items():
                text = fr.replace("X", n); pos = text.split().index(n) + 1
                parts = m.logit_parts(text, NAMES, attend=None if arm == "A0" else pos)
                rd = np.array([p["read"] for p in parts]); full = np.array([p["logit"] for p in parts])
                i = NAMES.index(n); s_.append(rd[i] - np.delete(rd, i).mean()); t_.append(float(np.argmax(full) == i))
            S[n], top[n] = np.mean(s_), np.mean(t_)
        v = np.array(list(S.values())); b = v[np.random.default_rng(0).integers(0, len(v), (10000, len(v)))].mean(1)
        out[f"{ck}-{arm}"] = {"S": v.mean(), "ci": [np.percentile(b, 2.5), np.percentile(b, 97.5)], "top": np.mean(list(top.values())),
                              "names_top_majority": float(np.mean([t >= 0.5 for t in top.values()]))}
        print(ck, arm, {k: (np.round(x, 3).tolist() if not isinstance(x, float) else round(x, 3)) for k, x in out[f'{ck}-{arm}'].items()}, flush=True)
json.dump(out, open("runs/e5/ceiling.json", "w"), default=float, indent=1)
