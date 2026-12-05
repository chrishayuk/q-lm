"""EXPLORATORY (2026-12-05, QLM-GEN-002). Two diagnostics beyond the value-path audit (v6/gen002_audit.py). FR and
FR-story are frozen (ids asserted); dev stories only (data/ts/dev.txt with .story ids); confirm5 is not read.

  E  Is binding information present in FR's first-pass contextual representations (what a second pass could read)?
     For the binding minimal pairs of gen002_audit ("N1 had a A1 O and N2 had a A2 O , and Nq played with the"), the
     first-pass state at the position after each attribute (current node = the attribute) holds its read r. A
     second pass reading those states could bind only if r after A1 leans to N1 and r after A2 to N2 relative to each
     other: score = (r_A1 - r_A2) . (V[N1] - V[N2]) > 0. Reported: the fraction > 0, and the same for the H1
     occurrence posterior projected onto the names' average roles (the role-based contextual value).
  F  Induction-style copying (what followed an earlier occurrence of the current word), on dev stories, against the
     engine's story-level probabilities (FR-story, story memory on) and the sentence model (FR):
       eligible  the current word occurred earlier in the story with a recorded continuation
       p_ind(y)  the share of those earlier continuations equal to y (counted, no parameters)
       mix       p = (1 - lam) p_model(y) + lam p_ind(y) on eligible positions; lam chosen on dev lines 0-999 from a
                 grid, reported on dev lines 1000-2999 (bits per token over ALL tokens, and on eligible ones)
     Within-sentence-only and whole-story histories are both reported; content vs function current words separately.
Usage: QLM_REPR=<engine build> python3 v6/gen002_ctx.py. Output: docs/tables/explore/gen002-ctx.json.
Prototype status: experiment harness (diagnostics)."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import storygen as sg  # noqa: E402
import gen002_audit as au  # noqa: E402

OUT = os.path.join(ROOT, "docs/tables/explore/gen002-ctx.json")
LN2 = np.log(2)


def diag_e(fr):
    out = {"read": [], "role": []}
    ro = fr.M.m.roles()[0]
    for oi, o in enumerate(au.OBJS):
        for a1, a2 in au.ATTRS:
            for i, n1 in enumerate(au.NAMES):
                n2 = au.NAMES[(i + 1 + oi) % len(au.NAMES)]
                toks = sg.tokenize(f"{n1} had a {a1} {o} and {n2} had a {a2} {o} , and {n1} played with the")
                seq = fr.M.ids(toks) + [fr.END]
                x, _, _ = fr.run(seq)
                j1, j2 = toks.index(a1), toks.index(a2)
                r1, r2 = x[j1 + 1, fr.R], x[j2 + 1, fr.R]
                dv = fr.V[fr.M.index[n1]] - fr.V[fr.M.index[n2]]
                out["read"].append(float((r1 - r2) @ dv))
                post = np.asarray(fr.M.m.role_inputs(seq)[0])
                h1, h2 = post[j1 + 1], post[j2 + 1]
                # names' own occurrence posteriors in this sentence
                pn1, pn2 = post[toks.index(n1) + 1], post[toks.index(n2) + 1]
                out["role"].append(float((h1 - h2) @ (pn1 - pn2)))
    r = {k: {"items": len(v), "frac_binding_direction": float((np.asarray(v) > 0).mean()), "mean": float(np.mean(v))}
         for k, v in out.items()}
    return r


def dev_stories(M, lo, hi):
    lines = open(os.path.join(ROOT, "data/ts/dev.txt")).read().splitlines()[lo:hi]
    sid = [int(x) for x in open(os.path.join(ROOT, "data/ts/dev.txt.story"))][lo:hi]
    out, cur, last = [], [], None
    for l, s in zip(lines, sid):
        if s != last and cur:
            out.append(cur)
            cur = []
        last = s
        if l.split():
            cur.append(M.ids(l.split()) + [M.END])
    if cur:
        out.append(cur)
    return out


def induction_rows(M, stories, logp_story, logp_sent):
    """Per token: (logp story model, logp sentence model, p_ind story-history, eligible story, p_ind sentence-history,
    eligible sentence, current word is content)."""
    rows = []
    for st, lps, lpz in zip(stories, logp_story, logp_sent):
        cont = {}  # word -> list of continuations (whole story)
        k = 0
        for sent in st:
            scont = {}
            prev = M.END  # sentence start: the current node is START; no continuation statistics for it
            for t, y in enumerate(sent):
                cur = sent[t - 1] if t > 0 else None
                if cur is not None:
                    c = cont.get(cur, [])
                    sc = scont.get(cur, [])
                    pi = (c.count(y) / len(c)) if c else 0.0
                    ps = (sc.count(y) / len(sc)) if sc else 0.0
                    rows.append((lps[k], lpz[k], pi, bool(c), ps, bool(sc), bool(cur < len(M.vocab) and M.vocab[cur].isalpha())))
                else:
                    rows.append((lps[k], lpz[k], 0.0, False, 0.0, False, False))
                if cur is not None:
                    cont.setdefault(cur, []).append(y)
                    scont.setdefault(cur, []).append(y)
                k += 1
            del prev
    return np.asarray(rows, dtype=float)


def mix_bits(lp, pind, elig, lam):
    p = np.exp(lp)
    q = np.where(elig > 0, (1 - lam) * p + lam * pind, p)
    return -np.log(np.maximum(q, 1e-300)) / LN2


def diag_f(frs, fr):
    res = {}
    grid = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
    parts = {}
    for name, (lo, hi) in {"fit": (0, 1000), "report": (1000, 3000)}.items():
        st = dev_stories(frs.M, lo, hi)
        maxt = max(sum(len(s) for s in x) for x in st) + 1
        lps = [np.asarray(a) for a in frs.M.m.score_stories(st, maxt)]
        lpz = [np.concatenate([np.asarray(fr.M.m.run(s)["logp"]) for s in x]) for x in st]
        parts[name] = induction_rows(frs.M, st, lps, lpz)
    for model, col in (("FR-story", 0), ("FR", 1)):
        for hist, (pc, ec) in (("story", (2, 3)), ("sentence", (4, 5))):
            for subset in ("all", "content_current", "function_current"):
                def sel(a):
                    m = np.ones(len(a), bool)
                    if subset == "content_current":
                        m = a[:, 6] > 0
                    if subset == "function_current":
                        m = a[:, 6] == 0
                    return m
                f, r = parts["fit"], parts["report"]
                ef = f[:, ec] * sel(f)
                best = min(grid, key=lambda l: mix_bits(f[:, col], f[:, pc], ef, l).mean())
                er = r[:, ec] * sel(r)
                b0, b1 = mix_bits(r[:, col], r[:, pc], er, 0.0), mix_bits(r[:, col], r[:, pc], er, best)
                el = er > 0
                res[f"{model} | {hist} history | {subset}"] = {
                    "lam": best, "tokens": int(len(r)), "eligible_frac": float(el.mean()),
                    "bits_all_base": float(b0.mean()), "bits_all_mix": float(b1.mean()), "delta_all": float(b1.mean() - b0.mean()),
                    "bits_eligible_base": float(b0[el].mean()) if el.any() else None,
                    "bits_eligible_mix": float(b1[el].mean()) if el.any() else None,
                    "p_ind_top_correct_frac_eligible": float((r[el, pc] >= 0.5).mean()) if el.any() else None}
                print(f"{model} | {hist} | {subset}", res[f"{model} | {hist} history | {subset}"], flush=True)
    return res


def main():
    fr = au.FR()
    frs = type("S", (), {})()
    frs.M = sg.Model(sg.FRS)
    res = {"checkpoints": {sg.FR: fr.M.m.id, sg.FRS: frs.M.m.id}, "engine_module": sg.qlm.__file__}
    res["E_binding_in_first_pass"] = diag_e(fr)
    print("E", res["E_binding_in_first_pass"], flush=True)
    res["F_induction"] = diag_f(frs, fr)
    json.dump(res, open(OUT, "w"), indent=1)
    print("written", OUT)


if __name__ == "__main__":
    main()
