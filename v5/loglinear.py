"""QLM-BLOCK-001 S4a (docs/qlm-block-001-plan.md, revision 1): signed component-level decoding.

    P(y) ∝ exp(Σ_j w_{j,b} log P_j(y))

Components P_j are the scored model's own (built by v2/composite.py through v2/generate.py,
whose full distributions match the scorer to 4e-16). One signed weight per component and
position bucket b, fitted by damped Newton on the fit split (development 0 to 999); the
components stay fixed. Scored on the select split (1000 to 2999) against the same model's
mixture.

    python3 -I -u v5/loglinear.py DIR N [composite.py options]
Prototype status: mechanism prototype; signed component-level log-linear decoder, damped Newton per bucket ->
qlm-wgraph::decoder (qlm.Decoder); parity: reference for v5/test_decode_parity.py.
"""
import math, os, sys, time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
_a = sys.argv[1:]


def _take(flag, default):
    if flag in _a:
        i = _a.index(flag)
        v = _a[i + 1]
        del _a[i:i + 2]
        return v
    return default


NONNEG = "--nonneg" in _a  # positive-only log-linear decoding (every weight >= 0)
if NONNEG:
    _a.remove("--nonneg")
DENSE = "--dense" in _a  # the dense Python reference path (materialises positions x features x vocabulary)
if DENSE:
    _a.remove("--dense")
S3_ARG = _take("--s3", "")             # S3.0 rules: comma-separated, or random:N:SEED (the S3-random control)
S3_SMOOTH = _take("--s3-smooth", "const")
S3_ADD = "--s3-additive" in _a          # the S3-additive control: each rule's parts as separate features
if S3_ADD:
    _a.remove("--s3-additive")
EMBED = _take("--embed", "")
E2C_PATH = _take("--e2c", "")           # QLM-EMBED-001 E2c: embedding .npz for the embedding-native block
E2C_CTL = _take("--e2c-ctl", "")        # random | nohist | noread
E2C_FIT = int(_take("--e2c-fit", "40000"))           # QLM-EMBED-001: the embedding .npz for the emb arms
BLOCK = _take("--block", "")            # S2-joint: identity, class, dist4 or randmass
GEN = int(_take("--generate", "0"))     # after fitting, sample this many sequences
GEN_TOPP = [float(x) for x in _take("--gen-top-p", "1.0,0.9").split(",")]
GEN_OUT = _take("--gen-out", "")
WEIGHTS = _take("--weights", "")       # score (and generate) with saved weights: no fit positions, no fit
MIXT = _take("--mixture-temp", "")
TOKDUMP = _take("--tokdump", "")       # STRUCTURE-001: save per-token bits (select split, corpus order, END included) to this .npy
NODIAG = "--no-diag" in _a             # skip the entropy, calibration and mixture diagnostics (scores unchanged)
if NODIAG:
    _a.remove("--no-diag")     # the control: the EM mixture tempered, p^(1/T); "match:H" fits T to mean entropy H
sys.argv = [os.path.join(here, "..", "v2", "generate.py")] + _a
src = open(os.path.join(here, "..", "v2", "generate.py")).read()
cut = src.index("if CHECK:\n    # Parity")
G = {"__name__": "loglinear", "__file__": os.path.join(here, "..", "v2", "generate.py")}
exec(compile(src[:cut], "generate.py", "exec"), G)
dev, wid, END, V = G["g"]["dev"], G["wid"], G["END"], G["V"]
models, classes = G["models"], G["classes"]
assert not any(getattr(m, "story", False) for m in models), "S4a here is sentence-level: no story components"
bucket = G["bucket"]
NB = 7


block = None
if BLOCK:
    sys.path.insert(0, here)
    import s2joint
    s2joint.EMBED = EMBED or None
    _b0 = G["g"]["Model"](None, G["g"]["enc"])
    block = s2joint.Block(G["g"]["enc"], V, BLOCK, classes[0].hard, _b0.p_uni, wid)
    block.check_native([[wid[w] for w in s] for s in dev[1000:1200]])
s3obj, S3_RULES = None, []
if S3_ARG:
    import hmm as _hmm, s3 as _s3
    _s3.SMOOTH = S3_SMOOTH
    assert BLOCK == "multi", "S3 reads S2-multi's node state"
    if S3_ARG.startswith("random:"):
        _n, _seed = map(int, S3_ARG.split(":")[1:])
        S3_RULES = list(np.random.default_rng(_seed).choice(_s3.CANDIDATES, _n, replace=False))
    else:
        S3_RULES = S3_ARG.split(",")
    if S3_ADD:
        S3_RULES = list(dict.fromkeys(p_ for r in S3_RULES for p_ in _s3.RULES[r][1]))
    _H = _hmm.HMM.load(f"data-ts/hmm-{len(G['g']['enc'])}-50.npz", wid)
    s3obj = _s3.S3(G["g"]["enc"], V, classes[0].hard, _H, S3_RULES, block.s2.C1, block.s2.N1, block.U)
    print(f"S3 rules: {', '.join(S3_RULES)}")


def comps_at(sent):
    cs = [G["kn_dist"](sent)] + [G["class_dist"](cm, sent) for cm in classes] + [m.full_dist(sent) if hasattr(m, "full_dist") else G["key_dist"](m, sent) for m in models]
    L = np.log(np.maximum(np.stack(cs), 1e-300))
    if block is not None:  # the block's state features: log P(y | a) and the reads' evidence
        L = np.vstack([L] + [f[None, :] for f in block.features(list(sent))])
    if s3obj is not None:
        st = s3obj.state(list(sent), block.merged_reads(list(sent)))
        L = np.vstack([L] + [s3obj.dense(r, st)[None, :] for r in S3_RULES])
    if e2cobj is not None:
        L = np.vstack([L] + [f[None, :] for f in e2cobj.dense(list(sent))])
    return L.astype(np.float32)  # J x (V + 1)


e2cobj = None
if E2C_PATH:
    assert BLOCK == "multi", "E2c reads S2-multi's reads"
    sys.path.insert(0, os.path.join(here, "..", "v6"))
    import e2c as _e2c
    e2cobj = _e2c.E2C(G["g"]["enc"], V, np.load(E2C_PATH)["matrix"], block, block.s2.C1, block.s2.N1, block.U, fit_sents=E2C_FIT, ctl=E2C_CTL)
RUN = G["g"]["RUN"]  # the run directory (composite.py --run); a null writer without --run
if S3_RULES:
    RUN.event("S3 rules", rules=S3_RULES, additive=S3_ADD)
RUN.status(stage="signed decoder: building fit-split positions")
t0 = time.time()
if not DENSE:
    # The native decoder (qlm.Decoder): structured, exact features (v5/descriptors.py), fitted by
    # the engine's parallel Newton with the same rule. Parity with the dense path:
    # v5/test_decode_parity.py.
    sys.path.insert(0, here)
    import descriptors, qlm
    dec = qlm.Decoder(V + 1)
    bld = descriptors.Builder(G, dec, block, s3obj, S3_RULES, e2cobj)
    for i in range(0, 0 if (WEIGHTS or MIXT) else 1000):
        ids = [wid[w] for w in dev[i]] + [END]
        for t, y in enumerate(ids):
            dec.add_position(y, bucket(t), bld.features(ids[:t]))
        if i % 50 == 49:
            el = time.time() - t0
            RUN.status(stage="signed decoder: building fit-split positions", sentences=i + 1, of=1000,
                       positions=dec.positions, feature_mb=round(dec.bytes / 1e6, 1), eta_seconds=round(el / (i + 1) * (999 - i)))
            if RUN.cancelled():
                RUN.finish("cancelled")
                raise SystemExit("cancelled from outside")
    J = len(bld.features([]))
    print(f"fit split: {dec.positions} positions, {J} features, {dec.bytes / 1e9:.2f} GB of structured features (native); {time.time() - t0:.0f}s")
    RUN.event("fit positions", positions=dec.positions, features=J, feature_gb=round(dec.bytes / 1e9, 3), seconds=round(time.time() - t0))
    W = np.load(WEIGHTS) if WEIGHTS else np.zeros((NB, J))
    if WEIGHTS:
        assert W.shape == (NB, J), f"saved weights {W.shape} do not match this configuration ({NB}, {J})"
        print(f"weights loaded: {WEIGHTS}")
    for b in range(0 if (WEIGHTS or MIXT) else NB):
        RUN.status(stage=f"signed decoder: Newton fit, bucket {b} of {NB - 1}")
        tb = time.time()
        w, log = dec.fit_bucket(b, [1.0 / J] * J, nonneg=NONNEG)
        W[b] = w
        RUN.event("bucket fitted", bucket=b, newton_steps=len(log), seconds=round(time.time() - tb, 1),
                  fit_bits=round(-log[-1]["ll_per_position"] / math.log(2), 4) if log else None, negative_weights=int((w and sum(x < 0 for x in w)) or 0))
        last = log[-1] if log else {"ll_per_position": float("nan"), "grad_norm": float("nan")}
        print(f"  bucket {b}: {len(log)} Newton steps, fit {-last['ll_per_position'] / math.log(2):.4f} bits; gradient norm {last['grad_norm']:.1e}; KKT residual {last.get('kkt', float('nan')):.1e}; "
              f"negative weights {int((W[b] < 0).sum())} of {J} (most negative {W[b].min():+.3f}, largest {W[b].max():+.3f})")

    def dist_at(prefix, b):
        return np.asarray(dec.distribution(bld.features(prefix), list(W[b])))

    J0 = 1 + len(classes) + len(models)  # the mixture's own components (the block's features are not mixture components)
    Wmix = G["W"]

    def mix_raw(prefix, b):  # the EM mixture, exactly as generate.py samples it
        cs = [G["kn_dist"](prefix)] + [G["class_dist"](cm, prefix) for cm in classes] + [m.full_dist(prefix) if hasattr(m, "full_dist") else G["key_dist"](m, prefix) for m in models]
        p = sum(w_ * c for w_, c in zip(Wmix[b], cs))
        return p / p.sum()

    def temper(p, T):
        lp = np.log(np.maximum(p, 1e-300)) / T
        q = np.exp(lp - lp.max())
        return q / q.sum()

    if MIXT:
        if MIXT.startswith("match:"):
            target = float(MIXT.split(":")[1])
            RUN.status(stage=f"mixture control: fitting the temperature to entropy {target}")
            cache = [mix_raw(([wid[w] for w in dev[i]] + [END])[:t], bucket(t)).astype(np.float32)
                     for i in range(1000, 1300) for t in range(len(dev[i]) + 1)]
            H = lambda T: float(np.mean([-(q * np.log2(np.maximum(q, 1e-300))).sum() for q in (temper(p.astype(np.float64), T) for p in cache)]))
            lo, hi = 0.2, 1.0  # entropy rises with T: too sharp (below target) means raise T
            for _ in range(30):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if H(mid) < target else (lo, mid)
            T_MIX = (lo + hi) / 2
            h_fit = H(T_MIX)
            assert abs(h_fit - target) < 0.005, f"temperature search failed: T {T_MIX:.4f} gives entropy {h_fit:.4f}, target {target}"
            del cache
            print(f"mixture control: temperature {T_MIX:.4f} gives mean entropy {target} on development 1000-1299")
        else:
            T_MIX = float(MIXT)
        RUN.event("mixture temperature", temperature=round(T_MIX, 4))
        dist_at = lambda prefix, b: temper(mix_raw(prefix, b), T_MIX)  # noqa: E731

    rel = np.zeros((10, 3))  # reliability: per top-1-confidence bin, count, sum of confidence, top-1 correct
    tot_ll, n, by = 0.0, 0, {}
    ent_dec, ent_mix, n_mix, ent_dec_s = 0.0, 0.0, 0, 0.0  # ent_dec_s: the decoder on the mixture's sample positions
    te = time.time()
    tok_bits = []
    for i in range(1000, 3000):
        if i % 100 == 99:
            RUN.status(stage="signed decoder: scoring the select split", sentences=i - 999, of=2000,
                       bits_so_far=round(tot_ll / max(n, 1), 4), eta_seconds=round((time.time() - te) / (i - 999) * (2999 - i)))
            if RUN.cancelled():
                RUN.finish("cancelled")
                raise SystemExit("cancelled from outside")
        ids = [wid[w] for w in dev[i]] + [END]
        for t, y in enumerate(ids):
            pv = dist_at(ids[:t], bucket(t))
            lp = math.log(max(pv[y], 1e-300))
            tok_bits.append(-lp / math.log(2))
            if NODIAG:
                tot_ll += -lp / math.log(2)
                k = "0-1" if t < 2 else "2-4" if t <= 4 else "5+"
                e = by.setdefault(k, [0.0, 0])
                e[0] += -lp / math.log(2)
                e[1] += 1
                n += 1
                continue
            h_dec = float(-(pv * np.log2(np.maximum(pv, 1e-300))).sum())
            top = int(np.argmax(pv))
            cb = min(int(pv[top] * 10), 9)
            rel[cb] += (1, pv[top], top == y)
            ent_dec += h_dec
            if i < 1300:
                ent_dec_s += h_dec  # the mixture's entropy on a sample (300 sentences): each component's own distribution, mixed
                fs = bld.features(ids[:t])
                pm = sum(Wmix[bucket(t)][j] * np.asarray(dec.distribution(fs, [1.0 if k == j else 0.0 for k in range(J)])) for j in range(J0))
                ent_mix += float(-(pm * np.log2(np.maximum(pm, 1e-300))).sum())
                n_mix += 1
            tot_ll += -lp / math.log(2)
            k = "0-1" if t < 2 else "2-4" if t <= 4 else "5+"
            e = by.setdefault(k, [0.0, 0])
            e[0] += -lp / math.log(2)
            e[1] += 1
            n += 1
    if TOKDUMP:
        np.save(TOKDUMP, np.array(tok_bits))
        assert abs(np.mean(tok_bits) - tot_ll / n) < 1e-9
        print(f"per-token bits saved: {TOKDUMP} ({len(tok_bits)} tokens, mean {np.mean(tok_bits):.6f})")
    RUN.event("select split scored", tokens=n, bits=round(tot_ll / n, 4), entropy_bits=round(ent_dec / n, 4), **{f"bits {k}": round(v[0] / v[1], 4) for k, v in by.items()})
    print(f"output entropy (mean bits), on the same {n_mix} positions (development 1000-1299): decoder {ent_dec_s / max(n_mix, 1):.4f}, "
          f"the components' mixture {ent_mix / max(n_mix, 1):.4f}; decoder over all {n} positions {ent_dec / n:.4f}")
    ece = float(np.sum(np.abs(rel[:, 1] - rel[:, 2])) / n)
    print(f"calibration (top-1, select split): expected calibration error {ece:.4f}; bins: "
          + "; ".join(f"{k / 10:.1f}-{(k + 1) / 10:.1f}: n {int(r[0])} conf {r[1] / r[0]:.3f} acc {r[2] / r[0]:.3f}" for k, r in enumerate(rel) if r[0]))
    RUN.event("calibration", ece=round(ece, 4), bins=[[int(r[0]), round(r[1] / max(r[0], 1), 4), round(r[2] / max(r[0], 1), 4)] for r in rel])
    RUN.event("entropy", positions=n_mix, decoder=round(ent_dec_s / max(n_mix, 1), 4), mixture=round(ent_mix / max(n_mix, 1), 4))
    print(f"select split, {n} tokens: signed log-linear (native) {tot_ll / n:.4f}; "
          + "; ".join(f"{k}: {v[0] / v[1]:.4f}" for k, v in sorted(by.items())) + f"; {time.time() - t0:.0f}s")
else:
    def dist_at(prefix, b):
        Lp = comps_at(prefix).astype(np.float64)
        sc = W[b] @ Lp
        p = np.exp(sc - sc.max())
        return p / p.sum()

    fit_rows = range(0, 1000)
    L, Y, B = [], [], []
    for i in fit_rows:
        ids = [wid[w] for w in dev[i]] + [END]
        for t, y in enumerate(ids):
            L.append(comps_at(ids[:t]))
            Y.append(y)
            B.append(bucket(t))
    L, Y, B = np.stack(L), np.array(Y), np.array(B)
    J = L.shape[1]
    print(f"fit split: {len(Y)} positions, {J} components, {L.nbytes / 1e9:.1f} GB of log-probabilities; {time.time() - t0:.0f}s")


    def stats(w, idx):
        """Log-likelihood, gradient and Hessian over positions idx for weights w (J)."""
        ll, g, H = 0.0, np.zeros(J), np.zeros((J, J))
        for c in range(0, len(idx), 256):
            ix = idx[c:c + 256]
            Lc = L[ix].astype(np.float64)  # n x J x V
            s = np.einsum("njv,j->nv", Lc, w)
            m = s.max(1, keepdims=True)
            p = np.exp(s - m)
            z = p.sum(1, keepdims=True)
            p /= z
            logz = (m + np.log(z)).ravel()
            ly = Lc[np.arange(len(ix)), :, Y[ix]]  # n x J
            ll += float((ly @ w - logz).sum())
            e = np.einsum("nv,njv->nj", p, Lc)
            g += (ly - e).sum(0)
            H -= np.einsum("nv,njv,nkv->jk", p, Lc, Lc, optimize=True) - e.T @ e
        return ll, g, H


    W = np.zeros((NB, J))
    for b in range(NB):
        idx = np.flatnonzero(B == b)
        w = np.full(J, 1.0 / J)  # start at the geometric mean of the components
        ll, g, H = stats(w, idx)
        for it in range(25):
            step = np.linalg.solve(H - 1e-6 * np.eye(J), -g)
            a = 1.0
            while True:  # backtracking: Newton on a concave log-likelihood, damped for safety
                ll2, g2, H2 = stats(w + a * step, idx)
                if ll2 >= ll - 1e-9 or a < 1e-4:
                    break
                a /= 2
            done = ll2 - ll < 1e-7 * len(idx)
            w, ll, g, H = w + a * step, ll2, g2, H2
            if done:
                break
        W[b] = w
        print(f"  bucket {b}: {len(idx)} positions, {it + 1} Newton steps, fit {-ll / len(idx) / math.log(2):.4f} bits; "
              f"negative weights {int((w < 0).sum())} of {J} (most negative {w.min():+.3f}, largest {w.max():+.3f})")
    del L

    # Score the select split: signed log-linear against the model's own mixture (same components).
    Wmix = G["W"]
    tot_ll, tot_mix, n, by = 0.0, 0.0, 0, {}
    for i in range(1000, 3000):
        ids = [wid[w] for w in dev[i]] + [END]
        for t, y in enumerate(ids):
            Lp = comps_at(ids[:t]).astype(np.float64)
            b = bucket(t)
            s = W[b] @ Lp
            m = s.max()
            lp = s[y] - (m + math.log(np.exp(s - m).sum()))
            mix = float(Wmix[b] @ np.exp(Lp[:, y]))
            tot_ll += -lp / math.log(2)
            tot_mix += -math.log2(mix)
            k = "0-1" if t < 2 else "2-4" if t <= 4 else "5+"
            e = by.setdefault(k, [0.0, 0.0, 0])
            e[0] += -lp / math.log(2)
            e[1] += -math.log2(mix)
            e[2] += 1
            n += 1
    print(f"select split, {n} tokens: mixture {tot_mix / n:.4f}, signed log-linear {tot_ll / n:.4f} ({tot_ll / n - tot_mix / n:+.4f}); "
          + "; ".join(f"{k}: {v[1] / v[2]:.4f} -> {v[0] / v[2]:.4f}" for k, v in sorted(by.items())) + f"; {time.time() - t0:.0f}s")


# Fitted weights, per run (concurrent arms must not overwrite each other): next to the outputs.
# Without --gen-out: OUT_DIR, or runs/loglinear in the repository (never the current folder).
_outdir = os.environ.get("OUT_DIR") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "loglinear")
if not GEN_OUT:
    os.makedirs(_outdir, exist_ok=True)
_uniq = time.strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"  # repeated runs of one configuration never overwrite
_wpath = f"{GEN_OUT}-weights-{_uniq}.npy" if GEN_OUT else os.path.join(_outdir, f"loglinear-{'dense' if DENSE else 'native'}-{BLOCK or ('hmm' if any(hasattr(m, 'full_dist') for m in models) else 's0')}-{G['g']['a'].n}-weights-{_uniq}.npy")
np.save(_wpath, W)
print(f"weights saved: {_wpath}")
if GEN:
    import json as _json
    rng = np.random.default_rng(1)
    inv = {i: w for w, i in wid.items()}
    for tp in GEN_TOPP:
        rng = np.random.default_rng(1)
        with open(f"{GEN_OUT}-topp{tp}.txt", "w") as f, open(f"{GEN_OUT}-topp{tp}.meta.jsonl", "w") as mf:
            f.write(f"# {'EM mixture, temperature ' + format(T_MIX, '.4f') if MIXT else 'signed log-linear decoder'}{' + block ' + BLOCK if BLOCK else ''}{' + S3 ' + ','.join(S3_RULES) + (' (additive)' if S3_ADD else '') if S3_RULES else ''}{' + E2c ' + E2C_PATH + (' ' + E2C_CTL if E2C_CTL else '') if E2C_PATH else ''}; seed 1; top-p {tp}\n")
            tg = time.time()
            for k in range(GEN):
                if k % 50 == 49:
                    RUN.status(stage=f"generating (top-p {tp})", sequences=k, of=GEN, eta_seconds=round((time.time() - tg) / k * (GEN - k)))
                    if RUN.cancelled():
                        RUN.finish("cancelled")
                        raise SystemExit("cancelled from outside")
                sent = []
                while len(sent) < 40:
                    p = dist_at(sent, bucket(len(sent)))  # the same function the select split is scored with
                    if tp < 1.0:
                        order = np.argsort(-p)
                        keep = order[: np.searchsorted(np.cumsum(p[order]), tp) + 1]
                        q = np.zeros_like(p)
                        q[keep] = p[keep]
                        p = q / q.sum()
                    w = int(rng.choice(len(p), p=p))
                    if w == END:
                        break
                    sent.append(w)
                f.write(f"\n## story {k + 1}\n\n" + " ".join(inv[x] for x in sent) + "\n")
                mf.write(_json.dumps({"story": k + 1, "sentence": 1, "tokens": len(sent), "stopped": "end" if len(sent) < 40 else "cap"}) + "\n")
        print(f"generated {GEN} sequences at top-p {tp}: {GEN_OUT}-topp{tp}.txt")
        RUN.event("generated", top_p=tp, sequences=GEN, file=f"{GEN_OUT}-topp{tp}.txt")
RUN.status(stage="done")
RUN.finish("completed", weights=_wpath)
