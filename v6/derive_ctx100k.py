"""EXPLORATORY (overnight 2026-12-02): engine checkpoints of the 100k contextual-role arms of v6/ctx10k.py
(CTXCELL=100k: the BCh attention runs/day100k/BCh-p.npy, readout split the first 15k training sentences, the 100k HMM
data/ts/hmm-100000-50.npz), with v6/derive_ctx.py's role block and verification (select per-token parity against
runs/explore/ctx100k-<arm>.tok.npy, feature parity, exact prefix invariance), plus a dev-fitted temperature checkpoint
(<ckpt>-T, W / T*) for generation. Base: ckpt/day-100k-BC-pen (BCh, penalised readout). Index: docs/tables/ctx100k-ckpts.json.
Usage: python3 v6/derive_ctx100k.py
Prototype status: experiment harness; 100k role-block checkpoints and parity of qlm-block::role with v6/ctx10k.py;
uses qlm-block::fit::attention, qlm-block::model, qlm-cli::block (CLI `qlm block`), qlm-block::readout::linear."""
import json, math, os, sys, time

import numpy as np
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "derive-ctx100k", "--d", "64", "--rep", "100000", "--att", "15000", "--ro", "15000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v5"))
import hmm as hmmmod  # noqa: E402
import ckpt, native  # noqa: E402
import qexp  # noqa: E402

MAN = native.install(G, splits=("ro", "fit", "sel"))
qlm, e, DATA, V = (G[k] for k in ("qlm", "e", "DATA", "V"))
states = G["states"]
QBIN = os.environ.get("QLM_BIN", os.path.join(os.path.expanduser(os.environ.get("QLM_ENGINE", "~/chris-source/qlm")), "target", "release", "qlm"))
OUT = "docs/tables/ctx100k-ckpts.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
res["note"] = __doc__.split("\n")[0]
res["engine"] = {"module": qlm.__file__, "binary": QBIN, "module_sha256": native._sha(qlm.__file__), "binary_sha256": native._sha(QBIN),
                 "native_manifest": MAN}
save = lambda: (json.dump(res, open(OUT + ".tmp", "w"), indent=1), os.replace(OUT + ".tmp", OUT))
SRC, K0 = "ckpt/day-100k-BC-pen", "ckpt/day-100k-BC-pen"
q1 = 17

# --- the feature map (v6/ctx10k.py), constants from the readout split ---
H = hmmmod.HMM.load("data/ts/hmm-100000-50.npz", qexp.core.wid)
K = H.E.shape[0]
assert H.E.shape[1] == V + 1 and list(qexp.core.vocab) == ckpt.load(SRC, verify=False)[2], "HMM ids must be the block's ids"
L = np.log(np.maximum(H.A @ H.E, 1e-300))
L -= L.mean(0, keepdims=True)
U_, S_, _ = np.linalg.svd(L, full_matrices=False)
P = U_[:, :32] * S_[:32]
p = np.load("runs/day100k/BCh-p.npy")
W_base = np.load("runs/day100k/BCh-W.npy")


def cur_roles(seqs):
    """(current word or -1 at t = 0, its occurrence role: the forward posterior after it) per position."""
    cur, role = [], []
    for s in seqs:
        post = np.asarray(H.forward(s)[0])
        for t in range(len(s)):
            cur.append(s[t - 1] if t > 0 else -1)
            role.append(post[t - 1] if t > 0 else np.zeros(K))
    return np.asarray(cur), np.asarray(role)


t0 = time.time()
cur_ro, R_ro = cur_roles(e.train[:15000])
cur_sel, R_sel = cur_roles(e.sel)
XB_ro = states(DATA["ro"], p)
base_rms = float(np.sqrt((XB_ro ** 2).mean(0)).mean())
avg = np.zeros((V + 2, K))  # row V + 1 (START) and unseen words stay zero
cnt = np.zeros(V + 2)
m_ = cur_ro >= 0
np.add.at(avg, cur_ro[m_], R_ro[m_])
np.add.at(cnt, cur_ro[m_], 1)
avg[cnt > 0] /= cnt[cnt > 0, None]
static = lambda cur: np.where((cur >= 0)[:, None], avg[np.maximum(cur, 0)], 0.0)


def norm(Z):
    mu = Z.mean(0)
    return mu, base_rms / max(float(np.sqrt(((Z - mu) ** 2).mean(0)).mean()), 1e-12)


NORM = {"occurrence": norm(R_ro @ P), "static": norm(static(cur_ro) @ P)}
FEAT_SEL = {k: (U @ P - NORM[k][0]) * NORM[k][1] for k, U in (("occurrence", R_sel), ("static", static(cur_sel)))}
e.log(f"[derive-ctx] features in {time.time() - t0:.0f}s; K {K}; base_rms {base_rms:.6f}; scl occurrence {NORM['occurrence'][1]:.6f}, static {NORM['static'][1]:.6f}")

# --- checkpoints ---
def derive_role(arm, kind, W):
    out = f"ckpt/ctx100k-{arm}"
    if os.path.exists(out):
        return out
    man, arrays, vocab = ckpt.load(K0)
    assert W.shape == (arrays["w"].shape[0] + 32, V + 1), W.shape
    mu, scl = NORM[kind]
    arrays = dict(arrays, w=W, role_pi=H.pi, role_a=H.A, role_e=H.E, role_p=P, role_mu=mu, role_scl=np.array([scl]))
    if kind == "static":
        arrays["role_table"] = avg
    config = dict(man["config"], role={"kind": kind, "dim": 32, "states": int(K), "hmm": ckpt.recorded("data/ts/hmm-100000-50.npz"),
                                       "hmm_sha256": native._sha("data/ts/hmm-100000-50.npz"), "source": "v6/ctx10k.py CTXCELL=100k arm " + arm})
    prov = {"producer": "v6/derive_ctx.py", "derived_from": man["checkpoint_id"], "note": f"EXPLORATORY overnight 2026-12-02: ctx10k arm {arm} "
            f"({kind} role block; readout runs/explore/ctx10k-{arm}-W.npy)", "research_revision": ckpt.research_revision(os.path.join(HERE, ".."))}
    ckpt.save(out, arrays, vocab, config, man["data"], prov)
    return out



def bits(Z, y):
    Z = Z - Z.max(1, keepdims=True)
    return (np.log(np.exp(Z).sum(1)) - Z[np.arange(len(y)), y]) / math.log(2)


res.setdefault("checkpoints", {})
for arm, kind in (("H1@10", "occurrence"), ("K2@10", "static")):
    out = derive_role(arm, kind, np.load(f"runs/explore/ctx100k-{arm}-W.npy"))
    tok = np.load(f"runs/explore/ctx100k-{arm}.tok.npy")
    mc = qlm.BlockModel(out)
    got = np.concatenate([mc.run(s)["logp"] for s in e.sel]) / -math.log(2)
    rec = {"path": out, "role": kind, "select_numpy": float(tok.mean()), "select_engine": float(got.mean()), "select_max_token_abs_diff": float(np.abs(got - tok).max())}
    X, y = mc.states(e.sel)
    rec["role_feature_max_abs_diff"] = float(np.abs(np.asarray(X)[:, -32:] - FEAT_SEL[kind]).max())
    ti = np.random.default_rng(7)
    ps = [s for s in e.sel[:300] if len(s) >= 4]
    cuts = [int(ti.integers(1, len(s))) for s in ps]
    rec["prefix_invariance_max_abs_diff"] = float(max(np.abs(np.asarray(mc.run(s)["states"])[:c] - np.asarray(mc.run(s[:c])["states"])).max() for s, c in zip(ps, cuts)))
    assert rec["select_max_token_abs_diff"] < 1e-8 and rec["prefix_invariance_max_abs_diff"] == 0.0, rec
    W = ckpt.load(out)[1]["w"]
    Xf, yf = mc.states([list(s) for s in e.fit])
    Zf = np.hstack([np.asarray(Xf), np.ones((len(yf), 1))]) @ W
    Zs = np.hstack([np.asarray(X), np.ones((len(y), 1))]) @ W
    yf, ys = np.asarray(yf), np.asarray(y)
    o = minimize_scalar(lambda lt: float(bits(Zf * math.exp(-lt), yf).mean()), bounds=(-1.0, 1.0), method="bounded", options={"xatol": 1e-6})
    T = math.exp(o.x)
    outT = out + "-T"
    if not os.path.exists(outT):
        ckpt.derive(out, outT, note=f"EXPLORATORY overnight 2026-12-02: {out} with its readout divided by the dev-fitted T* = {T:.6f} (v6/derive_ctx100k.py)", readout=W / T)
    ref = bits(Zs / T, ys)
    gotT = np.concatenate([qlm.BlockModel(outT).run(list(s))["logp"] for s in e.sel]) / -math.log(2)
    assert float(np.abs(gotT - ref).max()) < 1e-8
    rec.update({"T_star": T, "checkpoint_T": outT, "dev_T1": float(bits(Zf, yf).mean()), "dev_Tstar": float(bits(Zf / T, yf).mean()), "select_Tstar": float(ref.mean())})
    res["checkpoints"][arm] = rec
    save()
    print(arm, json.dumps(rec), flush=True)
