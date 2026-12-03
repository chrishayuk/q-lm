"""EXPLORATORY (overnight 2026-12-02): engine checkpoints of the 10k contextual-role models of v6/ctx10k.py, and
their verification through the native engine (engine branch engine/ctx-roles: the block's optional role block).

Mechanism (as fitted by v6/ctx10k.py; documented there): the 10k penalised BC block (attention
runs/explore/t10-BC-p.npy) with state x = [e(cur); r; g] and the penalised log-linear readout W (97 x V1, bias last).
g = (u P - mu) * scl is the role block:
  occurrence (H1, H1@10, H1@30)  u = the HMM forward posterior after the current word given the sentence prefix
                                 (data/ts/hmm-10000-50.npz, EM-trained; restarted at each sentence; zero at START)
  static (K2, K2@10)             u = the current word's average posterior over its readout-split occurrences as the
                                 current word (zero for START and unseen words)
P = U[:, :32] S[:32] of the SVD of L = log max(A E, 1e-300), L centred over states; mu and scl from the readout split
(train 0-9,999): mu the column means of u P, scl = (mean column RMS of the [e; r] states) / (mean column RMS of u P - mu).
"@m" arms differ only in the readout penalty on the role rows (fitting), not in the feature map.
Token ids: the HMM's emission columns are indexed by the qexp/core ids, which are the checkpoints' vocab.txt line
numbers (END = V), so the arrays are stored as they are (asserted below).

Checkpoints (ckpt/ is git-ignored; immutable): ckpt/ctx10k-K0 (no role block: the base readout
runs/explore/t10-BC-W.npy) and ckpt/ctx10k-{arm} for every arm whose runs/explore/ctx10k-{arm}-W.npy exists
(rerun to add arms that finish later; existing checkpoints are reused, never rewritten). Each role checkpoint is the
K0 checkpoint with config.role {kind, dim, states} and arrays role_pi, role_a, role_e, role_p, role_mu, role_scl
(and role_table for static), and the 97-row readout.

Verification (select split; reading only, no choice is made from it):
  select parity       engine per-token select bits against runs/explore/ctx10k-{arm}.tok.npy (K0: t10-BC.tok.npy)
  feature parity      engine role columns (BlockModel.states) against this script's numpy features
  prefix invariance   engine states of 300 truncated select sentences against the full sentences' (exact)
  incremental         `qlm block score --session` (one token appended at a time) against `qlm block score`
  regression          old checkpoints: the bab53ad build (QLM_BASE_BIN, QLM_BASE_REPR) and this build give
                      byte-identical per-token scores, states and generations
  generation          a few `qlm block generate` samples per checkpoint
Usage: QLM_REPR=<engine module dir> QLM_BIN=<qlm binary> [QLM_BASE_BIN=.. QLM_BASE_REPR=..] python3 -u v6/derive_ctx.py
Output: docs/tables/ctx10k-ckpts.json.
Prototype status: experiment harness; role-block checkpoints and parity of qlm-block::role with v6/ctx10k.py; uses
qlm-block::fit::attention, qlm-block::model, qlm-cli::block (CLI `qlm block`), qlm-block::readout::linear."""
import hashlib, json, math, os, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "derive-ctx", "--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v5"))
import hmm as hmmmod  # noqa: E402
import ckpt, native  # noqa: E402
import qexp  # noqa: E402

MAN = native.install(G, splits=("ro", "sel"))
qlm, e, DATA, V = (G[k] for k in ("qlm", "e", "DATA", "V"))
states = G["states"]
QBIN = os.environ.get("QLM_BIN", os.path.join(os.path.expanduser(os.environ.get("QLM_ENGINE", "~/chris-source/qlm")), "target", "release", "qlm"))
OUT = "docs/tables/ctx10k-ckpts.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
res["note"] = __doc__.split("\n")[0]
res["engine"] = {"module": qlm.__file__, "binary": QBIN, "module_sha256": native._sha(qlm.__file__), "binary_sha256": native._sha(QBIN),
                 "native_manifest": MAN}
save = lambda: (json.dump(res, open(OUT + ".tmp", "w"), indent=1), os.replace(OUT + ".tmp", OUT))
SRC, K0 = "ckpt/fblock-F1-10k", "ckpt/ctx10k-K0"
q1 = 17

# --- the feature map (v6/ctx10k.py), constants from the readout split ---
H = hmmmod.HMM.load("data/ts/hmm-10000-50.npz", qexp.core.wid)
K = H.E.shape[0]
assert H.E.shape[1] == V + 1 and list(qexp.core.vocab) == ckpt.load(SRC, verify=False)[2], "HMM ids must be the block's ids"
L = np.log(np.maximum(H.A @ H.E, 1e-300))
L -= L.mean(0, keepdims=True)
U_, S_, _ = np.linalg.svd(L, full_matrices=False)
P = U_[:, :32] * S_[:32]
p = np.load("runs/explore/t10-BC-p.npy")
W_base = np.load("runs/explore/t10-BC-W.npy")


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
cur_ro, R_ro = cur_roles(e.train[:10000])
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
M, bb, qb = p[:q1 * q1].reshape(q1, q1), p[q1 * q1:q1 * q1 + 4], p[q1 * q1 + 4:].reshape(4, q1)
if not os.path.exists(K0):
    ckpt.derive(SRC, K0, note="EXPLORATORY overnight 2026-12-02: ctx10k K0, the 10k penalised BC base (runs/explore/t10-BC-{p,W}.npy; v6/derive_ctx.py)",
                attention={"selection": "all", "weighting": "softmax", "temp": 1.0}, readout=W_base, replace={"m": M, "bb": bb}, add={"qb": qb})


def derive_role(arm, kind, W):
    out = f"ckpt/ctx10k-{arm}"
    if os.path.exists(out):
        return out
    man, arrays, vocab = ckpt.load(K0)
    assert W.shape == (arrays["w"].shape[0] + 32, V + 1), W.shape
    mu, scl = NORM[kind]
    arrays = dict(arrays, w=W, role_pi=H.pi, role_a=H.A, role_e=H.E, role_p=P, role_mu=mu, role_scl=np.array([scl]))
    if kind == "static":
        arrays["role_table"] = avg
    config = dict(man["config"], role={"kind": kind, "dim": 32, "states": int(K), "hmm": ckpt.recorded("data/ts/hmm-10000-50.npz"),
                                       "hmm_sha256": native._sha("data/ts/hmm-10000-50.npz"), "source": "v6/ctx10k.py arm " + arm})
    prov = {"producer": "v6/derive_ctx.py", "derived_from": man["checkpoint_id"], "note": f"EXPLORATORY overnight 2026-12-02: ctx10k arm {arm} "
            f"({kind} role block; readout runs/explore/ctx10k-{arm}-W.npy)", "research_revision": ckpt.research_revision(os.path.join(HERE, ".."))}
    ckpt.save(out, arrays, vocab, config, man["data"], prov)
    return out


ARMS = [("K0", None)] + [(a, "static" if a.startswith("K2") else "occurrence") for a in ("H1", "H1@10", "H1@30", "K2", "K2@10")
                         if os.path.exists(f"runs/explore/ctx10k-{a}-W.npy") and os.path.exists(f"runs/explore/ctx10k-{a}.tok.npy")]
res.setdefault("checkpoints", {})
sel_text = "runs/explore/derive-ctx-select.txt"
with open(sel_text, "w") as f:
    for s in e.sel:
        f.write(" ".join(e.vocab[w] for w in s[:-1]) + "\n")
ys = DATA["sel"]["y"]
ti = np.random.default_rng(7)
pseqs = [s for s in e.sel[:300] if len(s) >= 4]
cuts = [int(ti.integers(1, len(s))) for s in pseqs]


def cli(*a, timeout=1800):
    return subprocess.run(["perl", "-e", f"alarm {timeout}; exec @ARGV", *a], capture_output=True, text=True, check=True).stdout


def score_tokens(binary, ck, session):
    path = f"runs/explore/derive-ctx-{os.path.basename(ck)}-{'s' if session else 'f'}-{os.getpid()}.tok"
    cli(binary, "block", "score", ck, sel_text, "--tokens", path, *(["--session"] if session else []))
    out = np.loadtxt(path)
    os.remove(path)
    return out


for arm, kind in ARMS:
    out = K0 if arm == "K0" else derive_role(arm, kind, np.load(f"runs/explore/ctx10k-{arm}-W.npy"))
    tok = np.load("runs/explore/t10-BC.tok.npy" if arm == "K0" else f"runs/explore/ctx10k-{arm}.tok.npy")
    mc = qlm.BlockModel(out)
    t1 = time.time()
    got = np.concatenate([mc.run(s)["logp"] for s in e.sel]) / -math.log(2)
    rec = {"path": out, "checkpoint_id": mc.id, "role": kind, "width": int(mc.width), "select_numpy": float(tok.mean()), "select_engine": float(got.mean()),
           "select_max_token_abs_diff": float(np.abs(got - tok).max())}
    X, y = mc.states(e.sel)
    assert np.array_equal(np.asarray(y), ys)
    if kind:
        rec["role_feature_max_abs_diff"] = float(np.abs(np.asarray(X)[:, 64:96] - FEAT_SEL[kind]).max())
    full = [np.asarray(mc.run(s)["states"]) for s in pseqs]
    trunc = [np.asarray(mc.run(s[:c])["states"]) for s, c in zip(pseqs, cuts)]
    rec["prefix_invariance_max_abs_diff"] = float(max(np.abs(f[:c] - t).max() for f, t, c in zip(full, trunc, cuts)))
    rec["prefix_invariance_sentences"] = len(pseqs)
    fa, se = score_tokens(QBIN, out, False), score_tokens(QBIN, out, True)
    rec["cli_tokens"] = int(len(fa))
    rec["incremental_vs_full_max_abs_diff"] = float(np.abs(fa - se).max())
    if len(fa) == len(got):
        rec["cli_vs_python_binding_max_abs_diff"] = float(np.abs(fa - got).max())
    rec["generate_seed1"] = cli(QBIN, "block", "generate", out, "--samples", "3", "--seed", "1", "--max", "30").strip().split("\n")
    rec["seconds"] = time.time() - t1
    res["checkpoints"][arm] = rec
    save()
    e.log(f"[derive-ctx] {out}: engine select {got.mean():.6f}; numpy {tok.mean():.6f}; max token diff {rec['select_max_token_abs_diff']:.1e}; "
          f"features {rec.get('role_feature_max_abs_diff', 0):.1e}; prefix {rec['prefix_invariance_max_abs_diff']:.1e}; "
          f"incremental {rec['incremental_vs_full_max_abs_diff']:.1e}")
    assert rec["select_max_token_abs_diff"] < 1e-8 and rec["prefix_invariance_max_abs_diff"] == 0.0 and rec["incremental_vs_full_max_abs_diff"] == 0.0, rec

# --- old-checkpoint regression against the bab53ad build ---
BB, BR = os.environ.get("QLM_BASE_BIN"), os.environ.get("QLM_BASE_REPR")
if BB and BR:
    probe = ("import sys, numpy as np; sys.path.insert(0, sys.argv[1]); import qlm; m = qlm.BlockModel(sys.argv[2]); "
             "seqs = [[int(x) for x in l.split()] for l in open(sys.argv[3])]; "
             "np.save(sys.argv[4], np.concatenate([m.run(s)['logp'] for s in seqs])); X, _ = m.states(seqs); np.save(sys.argv[5], np.asarray(X))")
    ids_path = "runs/explore/derive-ctx-select-ids.txt"
    with open(ids_path, "w") as f:
        f.write("\n".join(" ".join(map(str, s)) for s in e.sel[:500]) + "\n")
    reg = {"base_binary": BB, "base_binary_sha256": native._sha(BB), "base_module": BR, "sentences_python": 500, "checkpoints": {}}
    for ck in ("ckpt/fblock-F1-10k", "ckpt/day-100k-BC-pen", "ckpt/explore-10k-BC-pen", "ckpt/fblock-F3-10k-m2"):
        r = {}
        tb, tn = score_tokens(BB, ck, False), score_tokens(QBIN, ck, False)
        r["cli_score_identical"] = bool(np.array_equal(tb, tn))
        r["cli_session_identical"] = bool(np.array_equal(score_tokens(BB, ck, False), score_tokens(QBIN, ck, True)))
        g = lambda b: cli(b, "block", "generate", ck, "--samples", "5", "--seed", "3", "--max", "40", "--prompt", "once upon a time")
        r["cli_generate_identical"] = g(BB) == g(QBIN)
        r["cli_inspect_identical_lines"] = cli(BB, "block", "inspect", ck) == cli(QBIN, "block", "inspect", ck)
        outs = []
        for mod in (BR, os.path.dirname(qlm.__file__)):
            a, b = (f"runs/explore/derive-ctx-reg-{x}-{os.getpid()}.npy" for x in ("lp", "X"))
            cli(sys.executable, "-I", "-c", probe, mod, ck, ids_path, a, b)
            outs.append((np.load(a), np.load(b)))
            os.remove(a), os.remove(b)
        r["python_logp_identical"] = bool(np.array_equal(outs[0][0], outs[1][0]))
        r["python_states_identical"] = bool(np.array_equal(outs[0][1], outs[1][1]))
        reg["checkpoints"][ck] = r
        e.log(f"[derive-ctx] regression {ck}: {r}")
    os.remove(ids_path)
    res["regression_vs_bab53ad"] = reg
os.remove(sel_text)
save()
print("DONE", sorted(res["checkpoints"]))
