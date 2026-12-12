"""The exact memory with one pair of neighbouring rows exchanged, their keys different. usage: unsorted.py ARTIFACT OUT
No key's own rows change order, so every distribution keeps its bits; a kernel that assumes sorted keys would miss them."""
import hashlib, json, os, sys
import numpy as np
A, O = sys.argv[1:3]; M = json.load(open(f"{A}/manifest.json")); M.pop("id", None); os.makedirs(f"{O}/payloads")
for v in [*M["operands"].values(), M["vocabulary"]]:
    if not os.path.exists(f"{O}/payloads/{v['payload']}"): os.link(f"{A}/payloads/{v['payload']}", f"{O}/payloads/{v['payload']}")
get = lambda n: np.fromfile(f"{A}/payloads/{M['operands'][n]['payload']}", "<i8"); c = get("ctx_2"); i = len(c) // 2 + int(np.flatnonzero(np.diff(c[len(c) // 2:]))[0])
for n in ("ctx_2", "next_2", "count_2"):
    x = get(n); x[[i, i + 1]] = x[[i + 1, i]]; b = x.tobytes(); h = hashlib.sha256(b).hexdigest(); open(f"{O}/payloads/{h}", "wb").write(b); M["operands"][n]["payload"] = h
json.dump(M, open(f"{O}/manifest.json", "w")); print("exchanged rows", i, i + 1, "keys", c[i], c[i + 1])
