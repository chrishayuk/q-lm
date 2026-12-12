"""QLM-VINDEX-001 probe A: FR as data (fr_program.json), interpreted without the engine, against native qlm."""
import json, os, sys, hashlib
import numpy as np, qlm
CK = sys.argv[1]; P = json.load(open("fr_program.json"))
man = json.load(open(f"{CK}/manifest.json")); assert man["checkpoint_id"] == P["source_checkpoint"]
A = {}
for k, m in man["arrays"].items():
    b = open(f"{CK}/{m['file']}", "rb").read(); assert hashlib.sha256(b).hexdigest() == m["sha256"]
    A[k] = np.load(f"{CK}/{m['file']}")
def interp(seq, dt, off=0, force=None):
    T = {k: v.astype(dt) for k, v in A.items()} if dt is not np.float64 else A
    V = T["ein"].shape[0]; START = V - 1
    st = {n: dict(pred=T[s["init"]].copy(), post=np.zeros_like(T[s["init"]])) for n, s in P["state"].items()}
    rec = []
    for t in range(len(seq)):
        if t:
            for n, s in P["state"].items():
                q = st[n]["pred"] * T[s["emit"]][:, seq[t-1]]; q = q / q.sum()
                st[n] = dict(post=q, pred=q @ T[s["trans"]])
        cur = seq[t-1] if t else START; v = {}
        for o in P["ops"]:
            k = o["op"]
            if k == "lookup": r = T[o["table"]][cur]
            elif k == "bilinear_score":
                q = T[o["keys"]][cur]; js = np.arange(max(t - 1 + off, 0)); d = t - 1 - js
                b = np.digitize(d, np.array(o["bands"]) + 1)
                r = T[o["keys"]][np.array(seq, int)[js]] @ (q @ T[o["m"]]) + T[o["band_bias"]][b] + (T[o["band_query"]] @ q)[b]
            elif k == "select_weigh":
                s = v[o["scores"]]; order = np.lexsort((np.arange(len(s)), -s))
                e = np.exp((s[order] - s.max()) / dt(o["temp"])) if len(s) else s
                r = (order, e / e.sum() if len(s) else e)
                if force and force[0] == t: r = (np.array(force[1]), np.array(force[2], dt))
            elif k == "weighted_read":
                js, w = v[o["route"]]; r = w @ T[o["table"]][np.array(seq, int)[js]] if len(js) else np.zeros(T[o["table"]].shape[1], dt)
            elif k == "state_read": r = st[o["state"]][o["region"]]
            elif k == "project_centre_scale": r = (v[o["in"]] @ T[o["p"]] - T[o["mu"]]) * T[o["scale"]][0]
            elif k == "concat": r = np.concatenate([v[i] for i in o["in"]])
            elif k == "affine": r = v[o["in"]] @ T[o["w"]][:-1] + T[o["w"]][-1]
            else: raise ValueError(k)
            v[o["out"]] = r
        rec.append(v)
    return rec
lsm = lambda z: z - z.max(-1, keepdims=True) - np.log(np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True))
m = qlm.BlockModel(CK) if hasattr(qlm, "BlockModel") else qlm.transitional.BlockModel(CK)
voc = [l for l in open(f"{CK}/vocab.txt").read().split("\n")][:man["vocab"]["size"]]; ix = {w: i for i, w in enumerate(voc)}
END = len(voc)
txt = ["the dog wanted to play with the cat .", "once upon a time there was a little girl named lily .",
       "she was sad because she lost her red ball in the park .", "the boy and the girl went to the store and the boy bought a big cake for the girl ."]
S = [[ix[w] for w in s.split() if w in ix] + [END] for s in txt]
rng = np.random.default_rng(1)
S += [list(map(int, rng.integers(0, END, n))) + [END] for n in (1, 2, 3, 9, 20, 40, 60, 60)]
def cmp(dt, off=0):
    D = dict(score=0, weight=0, u_occ=0, u_att=0, state=0, logit=0, logp=0, prob=0); order = top1 = n = 0
    for s in S:
        N, att, ui = m.run(s), m.attention(s), m.role_inputs(s)
        for t, v in enumerate(interp(s, dt, off)):
            n += 1; nr = N["routes"][t]; js, w = v["route"]
            c = np.array([x[1] for x in att[t]["candidates"]]); a = lambda k, x, y: D.__setitem__(k, max(D[k], float(np.abs(np.asarray(x, np.float64) - y).max(initial=0))))
            if len(c) == len(v["scores"]): a("score", v["scores"], c)
            if [x[0] for x in nr] == list(js): a("weight", w, np.array([x[1] for x in nr]))
            else: order += 1
            a("u_occ", v["u1"], ui[0][t]); a("u_att", v["u2"], ui[1][t]); a("state", v["x"], N["states"][t])
            a("logit", v["logits"], N["logits"][t])
            p, q = lsm(v["logits"].astype(np.float64)), lsm(N["logits"][t]); a("logp", p, q); a("prob", np.exp(p), np.exp(q))
            top1 += int(p.argmax() != q.argmax())
    return n, order, top1, {k: f"{x:.2e}" for k, x in D.items()}
print("engine", qlm.ENGINE_REVISION, "sentences", len(S), "oov-dropped", [w for s in txt for w in s.split() if w not in ix])
for nm, dt, off in (("f64", np.float64, 0), ("f32", np.float32, 0), ("CONTROL f64, current word also a candidate", np.float64, 1)):
    print(nm, "| positions %d, route-order mismatches %d, top1 mismatches %d |" % cmp(dt, off)[:3], cmp(dt, off)[3])
# interventions: native counterfactual replay vs re-execution of the program; sessions vs whole-sentence run
worst = 0; worst_base = 0; k = 0; eff = []
for s in S:
    if len(s) < 5: continue
    N = m.run(s)
    for t in range(3, len(s), 5):
        r = N["routes"][t]; nodes = [x[0] for x in r]; ws = [x[1] for x in r]
        ivs = [("weight", t, 0, 0.5), ("slot", t, 0, nodes[-1]), ("route", t, [(nodes[-1], 1.0)])]
        fs = [(t, nodes, [0.5] + ws[1:]), (t, [nodes[-1]] + nodes[1:], ws), (t, [nodes[-1]], [1.0])]
        for iv, f in zip(ivs, fs):
            lp = lsm(interp(s[:t+1], np.float64, force=f)[t]["logits"])[s[t]]; R = m.replay(s, [iv])
            worst = max(worst, abs(lp - R["logp"][t])); eff.append(abs(R["logp"][t] - R["base"][t])); k += 1
            assert list(R["positions"]) == [t]
print("interventions", k, "max |program - native replay|", f"{worst:.2e}", "median/max effect", f"{np.median(eff):.3f}/{max(eff):.3f}")
