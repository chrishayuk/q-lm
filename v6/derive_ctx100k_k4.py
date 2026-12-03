"""EXPLORATORY (2026-12-03): the engine checkpoint of the 100k arm H1@3+K4@3 of v6/ctx10k.py (CTXCELL=100k: the BCh
attention runs/day100k/BCh-p.npy, readout split the first 15k training sentences, the 100k HMM data/ts/hmm-100000-50.npz),
as two native role blocks in the engine's `config.roles` list format (qlm-block::role, engine branch
engine/role-attended):
  H1 (prefix h1, kind occurrence): u = the HMM forward posterior after the current word; arrays h1_pi, h1_a, h1_e.
  K4 (prefix k4, kind attended): u = Σ_slot weight · T[token at slot] over the attention read's own route, T = k4_table,
      the (V + 2) x K average forward posterior AFTER each token over the readout split's occurrences (v6/ctx10k.py's
      avg_after; zero rows for unseen tokens and START).
Both: g = (u P - mu) · scl, the same P (K x 32, the SVD of the centred log A E) and each block's own mu, scl from the
readout split (v6/ctx10k.py / v6/gen_model.py: mean, and base inputs' mean column RMS over the block's mean column RMS).
State x = [e(cur); r; g_H1; g_K4], readout runs/explore/ctx100k-H1@3+K4@3-W.npy (no learning here).
The numpy keys of comp(..., avg_after) are the positions j < t - 1 of the sentence, which are exactly the native
route's candidates under this checkpoint's attention section (softmax over all earlier words; no self, no START
candidate), so no START slot occurs; the engine refuses an attended table whose START row is not zero anyway.
Verification (as v6/derive_ctx100k.py): select per-token parity against runs/explore/ctx100k-H1@3+K4@3.tok.npy, role
feature parity (both blocks) against the numpy features, exact prefix invariance. Index: docs/tables/ctx100k-ckpts.json.
DERIVE_RO=30000 builds the converged 30k-readout fit as ckpt/ctx100k-ro30000-H1@3+K4@3 (its own readout-split constants).
Further checks (added 2026-12-03): CLI score fast and --session against numpy; route interventions against a numpy
recomputation of both read pathways; corrupted copies refused.
DERIVE_COOP=FR (with DERIVE_RO=30000; 2026-12-03) builds COOP-ATTN-001's FR (runs/explore/coop100k-FR-{p,W}.npy: the
cooperative attention step + readout refit) as ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR: the attention arrays m, bb, qb
are FR's; the role normalisers (mu, scl) stay at the BASE attention's readout-split constants, as v6/coop_attn.py froze
them; the reference per-token select bits are recomputed in numpy (FR's attention, FR's readout) and must equal
coop-attn-100k.json's FR select mean.
Usage: [DERIVE_RO=30000 [DERIVE_COOP=FR]] QLM_ENGINE=<engine checkout with config.roles> [QLM_REPR=<its pyrepr build>] python3 v6/derive_ctx100k_k4.py
Prototype status: experiment harness; native checkpoint and parity of qlm-block::role (occurrence + attended blocks)
with v6/ctx10k.py arm K4 and v6/gen_model.py; uses qlm-block::fit::attention, qlm-block::model, qlm-block::role."""
import json, math, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARM = "H1@3+K4@3"
NRO = int(os.environ.get("DERIVE_RO", "15000"))  # (2026-12-03) 30000: the converged 30k-readout fit (ctx10k CTXRO=30000)
RTAG = "" if NRO == 15000 else f"ro{NRO}-"
COOP = os.environ.get("DERIVE_COOP", "")
assert not COOP or NRO == 30000, "COOP-ATTN-001's arms are on the 30k readout"
CTAG = f"-coop{COOP}" if COOP else ""
W_PATH = f"runs/explore/coop100k-{COOP}-W.npy" if COOP else f"runs/explore/ctx100k-{RTAG}{ARM}-W.npy"
sys.argv = ["lcurve.py", "--tag", f"derive-ctx100k-k4{RTAG and '-' + RTAG[:-1]}", "--d", "64", "--rep", "100000", "--att", "15000", "--ro", str(NRO), "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v5"))
import hmm as hmmmod  # noqa: E402
import ckpt, native  # noqa: E402
import qexp  # noqa: E402

attend_np, split = G["attend"], G["split"]  # numpy attention weights per (position, key) pair: the K4 reference
MAN = native.install(G, splits=("ro", "fit", "sel"))
qlm, e, DATA, V = (G[k] for k in ("qlm", "e", "DATA", "V"))
states = G["states"]
QBIN = os.environ.get("QLM_BIN", os.path.join(os.path.expanduser(os.environ.get("QLM_ENGINE", "~/chris-source/qlm")), "target", "release", "qlm"))
OUT = "docs/tables/ctx100k-ckpts.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
save = lambda: (json.dump(res, open(OUT + ".tmp", "w"), indent=1), os.replace(OUT + ".tmp", OUT))
K0 = "ckpt/day-100k-BC-pen"

# --- the feature map (v6/ctx10k.py, v6/gen_model.py), constants from the readout split ---
H = hmmmod.HMM.load("data/ts/hmm-100000-50.npz", qexp.core.wid)
K = H.E.shape[0]
assert H.E.shape[1] == V + 1 and list(qexp.core.vocab) == ckpt.load(K0, verify=False)[2], "HMM ids must be the block's ids"
L = np.log(np.maximum(H.A @ H.E, 1e-300))
L -= L.mean(0, keepdims=True)
U_, S_, _ = np.linalg.svd(L, full_matrices=False)
P = U_[:, :32] * S_[:32]
p = np.load("runs/day100k/BCh-p.npy")  # the base attention: the role normalisers' constants
pa = np.load(f"runs/explore/coop100k-{COOP}-p.npy") if COOP else p  # the attention of the model being derived


def comp(seqs, d_, avg_after=None, pp=None):
    """v6/ctx10k.py comp: the current word's occurrence role, and the read role (avg_after given: K4's u)."""
    post_l, cur_role = [], []
    for s in seqs:
        post = np.asarray(H.forward(s)[0])
        post_l.append(post)
        cur_role.extend([post[t - 1] if t > 0 else np.zeros(K) for t in range(len(s))])
    post_f = np.vstack(post_l)
    toks = np.concatenate([np.asarray(s) for s in seqs])
    if avg_after is not None:
        post_f = avg_after[toks]
    keys, off = [], 0
    for s in seqs:
        for t in range(len(s)):
            keys.extend(range(off, off + max(t - 1, 0)))  # the positions j < t - 1 of the sentence
        off += len(s)
    al, _ = attend_np(d_, *split(p if pp is None else pp))
    keys = np.asarray(keys, dtype=np.int64)
    assert len(keys) == len(al) == len(d_["pos"]), "one attention weight per (position, key) pair"
    rr = np.stack([np.bincount(d_["pos"], al * post_f[keys, c], minlength=d_["n"]) for c in range(K)], 1) if len(al) else np.zeros((d_["n"], K))
    return np.asarray(cur_role), rr


t0 = time.time()
RO = e.train[:NRO]
XB_ro = states(DATA["ro"], p)
base_rms = float(np.sqrt((XB_ro ** 2).mean(0)).mean())
tok_ro = np.concatenate([np.asarray(s) for s in RO])
post_ro = np.vstack([np.asarray(H.forward(s)[0]) for s in RO])
avg_after = np.zeros((V + 2, K))  # row V + 1 (START) and unseen tokens stay zero
ca = np.bincount(tok_ro, minlength=V + 2).astype(float)
np.add.at(avg_after, tok_ro, post_ro)
avg_after[ca > 0] /= ca[ca > 0, None]
assert not avg_after[V + 1].any(), "START never occurs as a token: its row is zero"
cr_ro, _ = comp(RO, DATA["ro"])
_, k4_ro = comp(RO, DATA["ro"], avg_after)


def norm(Z):
    mu = Z.mean(0)
    return mu, base_rms / max(float(np.sqrt(((Z - mu) ** 2).mean(0)).mean()), 1e-12)


NORM = {"H1": norm(cr_ro @ P), "K4": norm(k4_ro @ P)}
cr_sel, _ = comp(e.sel, DATA["sel"])
_, k4_sel = comp(e.sel, DATA["sel"], avg_after, pa)
FEAT_SEL = np.hstack([(U @ P - NORM[b][0]) * NORM[b][1] for b, U in (("H1", cr_sel), ("K4", k4_sel))])
e.log(f"[derive-ctx100k-k4] features in {time.time() - t0:.0f}s; K {K}; base_rms {base_rms:.6f}; scl H1 {NORM['H1'][1]:.6f}, K4 {NORM['K4'][1]:.6f}")


def derive(W):
    out = f"ckpt/ctx100k-{RTAG}{ARM}{CTAG}"
    if os.path.exists(out):
        return out
    man, arrays, vocab = ckpt.load(K0)
    assert W.shape == (arrays["w"].shape[0] + 64, V + 1), W.shape
    hmm_rec = {"hmm": ckpt.recorded("data/ts/hmm-100000-50.npz"), "hmm_sha256": native._sha("data/ts/hmm-100000-50.npz")}
    if COOP:
        M_, bb_, qb_ = split(pa)
        arrays = dict(arrays, m=np.ascontiguousarray(M_), bb=np.ascontiguousarray(bb_), qb=np.ascontiguousarray(qb_))
    arrays = dict(arrays, w=W,
                  h1_pi=H.pi, h1_a=H.A, h1_e=H.E, h1_p=P, h1_mu=NORM["H1"][0], h1_scl=np.array([NORM["H1"][1]]),
                  k4_table=avg_after, k4_p=P, k4_mu=NORM["K4"][0], k4_scl=np.array([NORM["K4"][1]]))
    roles = [dict(kind="occurrence", dim=32, states=int(K), prefix="h1", source=f"v6/ctx10k.py CTXCELL=100k arm {ARM} block H1", **hmm_rec),
             dict(kind="attended", dim=32, states=int(K), prefix="k4", source=f"v6/ctx10k.py CTXCELL=100k arm {ARM} block K4",
                  table=f"mean HMM forward posterior after each token over the first {NRO} training sentences (avg_after)", **hmm_rec)]
    config = dict(man["config"], roles=roles)
    prov = {"producer": "v6/derive_ctx100k_k4.py", "derived_from": man["checkpoint_id"], "note": f"EXPLORATORY 2026-12-03: ctx10k arm {ARM} "
            f"(occurrence + attended role blocks; readout {W_PATH}" + (f"; attention runs/explore/coop100k-{COOP}-p.npy (COOP-ATTN-001), role constants at BCh" if COOP else "") + ")", "research_revision": ckpt.research_revision(os.path.join(HERE, ".."))}
    ckpt.save(out, arrays, vocab, config, man["data"], prov)
    return out


out = derive(np.load(W_PATH))
if COOP:  # the reference: numpy state [e; r; H1; K4] at FR's attention through FR's readout
    Wr = np.load(W_PATH)
    Xn = np.hstack([G["EMB"][DATA["sel"]["cur"]], attend_np(DATA["sel"], *split(pa))[1], FEAT_SEL])
    Z = Xn @ Wr[:-1] + Wr[-1]
    Z -= Z.max(1, keepdims=True)
    tok = -(Z[np.arange(len(Z)), DATA["sel"]["y"]] - np.log(np.exp(Z).sum(1))) / math.log(2)
    rec_sel = json.load(open("docs/tables/explore/coop-attn-100k.json"))["arms"][COOP]["select_bits"]
    assert abs(float(tok.mean()) - rec_sel) < 1e-9, (float(tok.mean()), rec_sel)
else:
    tok = np.load(f"runs/explore/ctx100k-{RTAG}{ARM}.tok.npy")
mc = qlm.BlockModel(out)
got = np.concatenate([mc.run(s)["logp"] for s in e.sel]) / -math.log(2)
rec = {"path": out, "roles": ["occurrence (h1)", "attended (k4)"], "format": "config.roles", "select_numpy": float(tok.mean()),
       "select_engine": float(got.mean()), "select_max_token_abs_diff": float(np.abs(got - tok).max())}
X, y = mc.states(e.sel)
X = np.asarray(X)
rec["role_feature_max_abs_diff"] = {"H1": float(np.abs(X[:, -64:-32] - FEAT_SEL[:, :32]).max()), "K4": float(np.abs(X[:, -32:] - FEAT_SEL[:, 32:]).max())}
ti = np.random.default_rng(7)
ps = [s for s in e.sel[:300] if len(s) >= 4]
cuts = [int(ti.integers(1, len(s))) for s in ps]
rec["prefix_invariance_max_abs_diff"] = float(max(np.abs(np.asarray(mc.run(s)["states"])[:c] - np.asarray(mc.run(s[:c])["states"])).max() for s, c in zip(ps, cuts)))
rec["engine"] = {"module": qlm.__file__, "module_sha256": native._sha(qlm.__file__), "binary": QBIN,
                 "binary_sha256": native._sha(QBIN) if os.path.exists(QBIN) else None, "native_manifest": MAN}
assert rec["select_max_token_abs_diff"] < 1e-8 and rec["prefix_invariance_max_abs_diff"] == 0.0, rec
assert max(rec["role_feature_max_abs_diff"].values()) < 1e-9, rec
# (2026-12-03) further checks: incremental sessions, the two intervention paths, checkpoint validation
import subprocess, tempfile  # noqa: E402
with tempfile.TemporaryDirectory() as td:
    fsel = os.path.join(td, "sel.txt")
    open(fsel, "w").write("\n".join(" ".join(e.vocab[w] for w in s if w != len(e.vocab)) for s in e.sel) + "\n")
    cli = {}
    for mode in ("fast", "session"):
        tf = os.path.join(td, f"{mode}.tok")
        subprocess.run([QBIN, "block", "score", out, fsel, "--tokens", tf] + (["--session"] if mode == "session" else []), check=True, capture_output=True)
        cli[mode] = np.loadtxt(tf)
    rec["cli_score"] = {m: {"tokens": int(len(v)), "max_abs_diff_vs_numpy": float(np.abs(v - tok).max())} for m, v in cli.items()}
    rec["cli_session_vs_fast_max_abs_diff"] = float(np.abs(cli["session"] - cli["fast"]).max())
    # validation: corrupted copies must be refused at load (ckpt.save recomputes hashes, so a refusal is the role check)
    man0, arr0, voc0 = ckpt.load(out)
    refusals = {}
    for what, mod in (("attended table START row non-zero", lambda a: dict(a, k4_table=np.vstack([a["k4_table"][:-1], np.full((1, a["k4_table"].shape[1]), 0.1)]))),
                      ("attended table missing", lambda a: {k: v for k, v in a.items() if k != "k4_table"}),
                      ("non-finite k4_mu", lambda a: dict(a, k4_mu=np.r_[np.nan, a["k4_mu"][1:]])),
                      ("stray array under a block prefix", lambda a: dict(a, k4_a=a["h1_a"]))):
        bad_dir = os.path.join(td, "bad")
        ckpt.save(bad_dir, mod(dict(arr0)), voc0, man0["config"], man0["data"], {"producer": "validation check"})
        try:
            qlm.BlockModel(bad_dir)
            refusals[what] = "LOADED (not refused)"
        except Exception as ex:  # noqa: BLE001
            refusals[what] = f"refused: {str(ex)[:160]}"
        subprocess.run(["rm", "-rf", bad_dir], check=True)
    rec["validation_refusals"] = refusals
assert rec["cli_session_vs_fast_max_abs_diff"] == 0.0 and max(v["max_abs_diff_vs_numpy"] for v in rec["cli_score"].values()) < 1e-8, rec
assert all(v.startswith("refused") for v in rec["validation_refusals"].values()), rec["validation_refusals"]
# interventions: a route intervention (new weights over earlier words) recomputed by the engine's intervention path
# must equal an independent numpy recomputation of both read pathways (r and the attended K4) through the readout
EMB_, Wd = G["EMB"], np.load(W_PATH)
rs, worst, n_iv = np.random.default_rng(11), 0.0, 0
for si in rs.choice(len(e.sel), 60, replace=False):
    s = list(e.sel[si])
    if len(s) < 4:
        continue
    t = int(rs.integers(2, len(s)))
    nodes = list(range(t - 1))
    w = rs.dirichlet(np.ones(len(nodes)))
    rp = mc.replay(s, [("route", t, [(int(j), float(x)) for j, x in zip(nodes, w)])])
    x0 = np.asarray(mc.run(s)["states"])[t]
    toks_ = np.asarray(s)[nodes]
    k4 = ((w @ avg_after[toks_]) @ P - NORM["K4"][0]) * NORM["K4"][1]
    x = np.concatenate([x0[:EMB_.shape[1]], w @ EMB_[toks_], x0[-64:-32], k4])
    z = x @ Wd[:-1] + Wd[-1]
    ref = z[s[t]] - (z.max() + np.log(np.exp(z - z.max()).sum()))
    worst = max(worst, abs(float(np.asarray(rp["logp"])[t]) - ref))
    n_iv += 1
rec["route_intervention_vs_numpy"] = {"interventions": n_iv, "max_abs_diff_nats": worst}
assert n_iv > 0 and worst < 1e-9, rec["route_intervention_vs_numpy"]
res.setdefault("checkpoints", {})[RTAG + ARM + CTAG] = rec
save()
if COOP:
    np.save(f"runs/explore/ctx100k-{RTAG}{ARM}{CTAG}.tok.npy", tok)
print(RTAG + ARM + CTAG, json.dumps(rec), flush=True)
