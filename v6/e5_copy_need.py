"""E5 pre-check 2: under perfect routing (A2) on fr, the margin a copy term would have to supply. A copy term adds
beta * (attention on the earlier position holding w) to w's logit (pointer read, attended identity). Per case: need =
max over other names of logit - logit(N) (+ small eps); swap succeeds if beta > need. Also with fr's own attention (A0):
weight on X times beta must exceed the need."""
import json
import numpy as np
import qlm
NAMES = [n for n in json.load(open("data/ts/story001/lexicons.json"))["names"] if n not in {"the", "mr", "blue"}]
FR = {"F1": "the girl named X had a red ball , and every day the girl named",
      "F2": "a boy named X went to the park , and there the boy named",
      "F3": "once there was a dog named X , and everyone loved the dog named",
      "F4": "the cat named X liked to sleep , so the cat named",
      "F5": "my friend named X came to play , and my friend named"}
m = qlm.load("fr", offline=True)
rows = []
for n in NAMES:
    for f, fr in FR.items():
        text = fr.replace("X", n); pos = text.split().index(n) + 1; i = NAMES.index(n)
        for arm in ("A0", "A2"):
            full = np.array([p["logit"] for p in m.logit_parts(text, NAMES, attend=None if arm == "A0" else pos)])
            need = np.delete(full, i).max() - full[i]
            w = 1.0 if arm == "A2" else float(list(m.attention(text).weights)[pos - 1])
            rows.append({"name": n, "frame": f, "arm": arm, "need": float(need), "w": w})
json.dump(rows, open("runs/e5/copy-need.json", "w"))
for arm in ("A0", "A2"):
    r = [x for x in rows if x["arm"] == arm]; nd = np.array([x["need"] for x in r])
    w = np.array([x["w"] for x in r])
    print(arm, "need (logits): median %.2f, p75 %.2f, p90 %.2f; weight on X median %.3f; beta for 50%% of cases at this routing: %.1f" % (*np.percentile(nd, [50, 75, 90]), np.median(w), np.median(nd / w)))
