"""Overnight methodology check: across tonight's 1k configurations, does a dev 0-999 difference predict the select
difference against the same reference (each experiment's own baseline)? docs/tables/explore/devsel-1k.json.
Prototype status: analysis or report; does dev predict select; no qlm engine use."""
import json
import numpy as np
pts = []
def add(src, name, dev, sel, dev0, sel0):
    if None not in (dev, sel, dev0, sel0):
        pts.append({"source": src, "config": name, "d_dev": dev - dev0, "d_sel": sel - sel0})
R = json.load(open("docs/tables/explore/repr-1k.json")); U = json.load(open("docs/tables/explore/attreg-1k.json"))["U"]
for k, v in R.items():
    if isinstance(v, dict) and "dev" in v and "select" in v:
        add("repr", k, v["dev"], v["select"]["bits"], U["dev"], U["select"]["bits"])
A = json.load(open("docs/tables/explore/attreg-1k.json"))
for k, v in A.items():
    if isinstance(v, dict) and k.startswith(("B ", "BC ")) and "dev" in v:
        add("attreg", k, v["dev"], v["select"]["bits"], U["dev"], U["select"]["bits"])
I = json.load(open("docs/tables/explore/integrate-1k.json"))
for k, v in I.items():
    if isinstance(v, dict) and "select" in v and not k.endswith("N0"):
        b = I[k.split()[0] + " N0"]
        add("integrate", k, v["dev"], v["select"], b["dev"], b["select"])
B = json.load(open("docs/tables/explore/blockpen-1k.json"))
for arm in ("U", "BC"):
    b = B[arm]["lam_C 1e-05 lam_R 1e-05"]
    for k, v in B[arm].items():
        if isinstance(v, dict) and k != "lam_C 1e-05 lam_R 1e-05":
            add("blockpen", f"{arm} {k}", v["dev"], v["select"], b["dev"], b["select"])
S = json.load(open("docs/tables/explore/shared-1k.json"))
for k, v in S.items():
    if isinstance(v, dict) and "select" in v:
        add("shared", k, v["dev"], v["select"], v["dev_round0"], v["select_round0"])
d = np.array([p["d_dev"] for p in pts]); s = np.array([p["d_sel"] for p in pts])
out = {"n": len(pts), "pearson": float(np.corrcoef(d, s)[0, 1]),
       "sign_agreement": float(np.mean(np.sign(d) == np.sign(s))),
       "small_dev_gains": {"rule": "0 > d_dev > -0.015", "n": int(((d < 0) & (d > -0.015)).sum()),
                           "select_also_better": int(((d < 0) & (d > -0.015) & (s < 0)).sum())},
       "large_dev_gains": {"rule": "d_dev <= -0.015", "n": int((d <= -0.015).sum()), "select_also_better": int(((d <= -0.015) & (s < 0)).sum())},
       "points": pts}
json.dump(out, open("docs/tables/explore/devsel-1k.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "points"})
for p in sorted(pts, key=lambda p: p["d_dev"])[:8]:
    print(f"  {p['source']:9s} {p['config']:34s} d_dev {p['d_dev']:+.4f} d_sel {p['d_sel']:+.4f}")
