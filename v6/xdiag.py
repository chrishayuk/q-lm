"""Shared diagnostics for the exploratory 1k experiments (overnight 2026-12-01): token populations and a
story-bootstrap interval for subgroup differences. All populations are defined from the training sentences
of the cell and the select split, identically for every arm.
Prototype status: shared utility; token populations and story-bootstrap intervals; no qlm engine use."""
import numpy as np


def populations(e, n_train, ys):
    V1 = len(e.vocab) + 1
    counts = np.bincount([w for s in e.train[:n_train] for w in s], minlength=V1)
    bigrams = {(s[t - 1], s[t]) for s in e.train[:n_train] for t in range(1, len(s))}
    cur = np.array([(s[t - 1] if t > 0 else -1) for s in e.sel for t in range(len(s))])
    novel = np.array([c >= 0 and counts[c] > 0 and counts[t_] > 0 and (c, t_) not in bigrams for c, t_ in zip(cur, ys)])
    re = e.groups["retrieval-eligible"]
    return {"unseen": counts == 0, "common": np.bincount([w for s in e.train[:1000] for w in s], minlength=V1) > 0,
            "novel_bigram": novel, "retrieval_eligible": re, "not_eligible": ~re}


def sub_contrast(e, a, b, m):
    """Mean of a - b over the tokens in mask m, with a 95% story-bootstrap interval (e's fixed resamples)."""
    d = (a - b) * m
    ssum = np.bincount(e.sidx, d, minlength=e.nst)
    scnt = np.bincount(e.sidx, m.astype(float), minlength=e.nst)
    bs = ssum[e.BOOT].sum(1) / np.maximum(scnt[e.BOOT].sum(1), 1)
    return {"diff": float(d.sum() / max(m.sum(), 1)), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "tokens": int(m.sum())}


def report(e, tok, tok_ref, pops, ys):
    """Overall contrast plus subgroup contrasts against a reference arm."""
    out = {"overall": e.contrast(tok, tok_ref)}
    for k in ("retrieval_eligible", "not_eligible", "novel_bigram"):
        out[k] = sub_contrast(e, tok, tok_ref, pops[k])
    out["common_set"] = sub_contrast(e, tok, tok_ref, pops["common"][np.asarray(ys)])
    return out


def line(r):
    f = lambda k: f"{r[k]['diff']:+.4f} [{r[k]['ci95'][0]:+.4f}, {r[k]['ci95'][1]:+.4f}]"
    return f"overall {f('overall')}; retrieval {f('retrieval_eligible')}; not-eligible {f('not_eligible')}; novel bigrams {f('novel_bigram')}; common {f('common_set')}"
