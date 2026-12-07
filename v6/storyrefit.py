"""ARCH-013: refit dv3-ro100k's five story-memory coefficients (fitted 2026-12-03 for FR and never refitted for the dv3
read + INT + refitted readout), by coordinate search on TinyStories dev fit stories (line < 3000, 80 stories); held-out:
the usual 100 (line >= 3000). Data and model size unchanged; 5 scalars."""
import json, sys, time
import numpy as np
sys.path.insert(0, "v6")
from engine_candidate import build
C = "docs/tables/explore/candidates"
M, eng0, spec = build(f"{C}/dv3-ro100k-engine.json")
lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
st = {}
for i, (s, l) in enumerate(zip(sid, lines)):
    st.setdefault(s, []).append((i, l))
from engine_candidate import CandidateBackend
be = CandidateBackend(f"{C}/dv3-ro100k-engine.json")
enc = lambda d: be.encode(d + " .")
fit = [enc(" ".join(l for _, l in v)) for v in st.values() if v[0][0] < 3000][:80]
held = [enc(" ".join(l for _, l in v)) for v in st.values() if v[0][0] >= 3000][:100]


def bits(p, docs):
    e = eng0.with_story_params(**p); t = n = 0.0
    for ids in docs:
        s = e.story_session(len(ids) + 8, None)
        for y in ids:
            t -= s.push(int(y)); n += 1
    return t / n / np.log(2)


p = {"cache_content": 2.7213416486065447, "cache_stop": 0.4309592699233392, "in_sentence": 0.5288712035818445,
     "signed": 2.011526321466189, "trigger": 1.4797648917324027}
t0 = time.time(); best = bits(p, fit); print(f"start fit {best:.4f} ({time.time() - t0:.0f}s)", flush=True)
for rnd, steps in enumerate((0.5, 0.2)):
    for k in list(p):
        for f in (1 - steps, 1 + steps, 1 - 2 * steps):
            q = dict(p); q[k] = p[k] * f
            b = bits(q, fit)
            if b < best - 1e-4:
                best, p = b, q
        print(f"round {rnd} {k}: {p[k]:.3f} fit {best:.4f}", flush=True)
h0 = bits({}, held); h1 = bits(p, held)
print("refit:", json.dumps(p)); print(f"held-out: fitted {h0:.4f} -> refit {h1:.4f} ({h1 - h0:+.4f} bits/token)")
json.dump(p, open("docs/tables/explore/arch-013-story.json", "w"), indent=1)
