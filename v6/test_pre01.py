"""EVAL-QUAL (2026-12-08): regression tests for the PRE-01 / ARCH-S scoring protocol (v3).
    python3 v6/test_pre01.py            (fast: tokenisation and boundaries, engine backend only)
    PARITY=1 python3 v6/test_pre01.py   (also native engine vs numpy reference on the same state, story memory off)
The engine spec is runs/pre/dv3ro-nostory.json (cr1-em's base with the five story coefficients at 0), whose numpy
reference is hist.GenModel on the same state file."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pre01 as P
import lamdev as LD

ROOT = os.path.dirname(HERE)
SPEC = os.path.join(ROOT, "runs/pre/dv3ro-nostory.json")
CTX = ["lily went to the park .", '" can i play on the swing ? " she asked .', "mom said yes .",
       '" thank you ! "', "lily ran to the swing"]  # dialogue opening, closing quote, no terminal at the end


def ends(xs, END):
    return [i for i, x in enumerate(xs) if x == END]


def test_boundaries(be):
    pre = P.prefix(be, CTX)
    # exactly one END per context sentence, each right after that sentence's own tokens
    at, want = 0, []
    for s in CTX:
        at += len(P.line(be, s)); want.append(at); at += 1
    assert ends(pre, be.END) == want, (ends(pre, be.END), want)
    # a dialogue line is one sequence: the backend's splitter would put an END inside it, the protocol does not
    assert be.END in be.encode(CTX[1]) and be.END not in P.line(be, CTX[1])
    # the opening quote of sentence 2 is the first token after the first END (v2's joined string put END after it)
    q = be.encode('"')[0]
    assert pre[want[0] + 1] == q
    joined = P.prefix(be, " ".join(CTX))  # v2 string path: the misplaced boundary this test documents
    assert joined != pre


def test_v2_equivalent_without_dialogue(be):
    ctx = ["tom had a red ball .", "he threw it high !", "where did it go ?"]
    assert P.prefix(be, ctx) == P.prefix(be, " ".join(ctx)) + ([] if P.prefix(be, " ".join(ctx))[-1] == be.END else [be.END])


def test_v1_regression(be):
    os.environ["PRE01_PROTO"] = "v1"
    try:
        v1 = P.prefix(be, "tom had a red ball .")
    finally:
        del os.environ["PRE01_PROTO"]
    assert v1[-1] != be.END  # v1: the candidate continued the context's last sentence
    assert P.prefix(be, "tom had a red ball .")[-1] == be.END


def test_candidate_and_prior(be):
    it = P.items(3, 1)[0]
    for c in it["cand"]:
        assert be.END not in P.line(be, c), c
    nc = P.neutral(it)
    assert len(nc) == 2 and all(len(x) == 3 for x in nc) and nc == P.neutral(it)  # fixed per item
    assert all(s not in it["ctx"] for x in nc for s in x)


def test_parity(be, n=3, tol=1e-9):
    """Native engine vs numpy reference (hist.GenModel), per candidate token. Exact everywhere except the first token
    of a sentence k >= 1, where the engine checkpoint's sentence-opening operator (config.story_opening, weight 1.0)
    acts and the nostory spec cannot yet zero it (diagnosed by qlm-f0, 2026-12-08; engine requirement 2). So the first
    candidate token is excluded until with_story_params exposes opening=; every other token must agree exactly."""
    import gmscore as GM
    sc = GM.Scorer(os.path.join(ROOT, "runs/explore/bnd005-dv3-ro100k.npz"))
    worst = 0.0
    for it in P.items(n, 1):
        for c in it["cand"]:
            for ctx in (it["ctx"], []):
                s = be.session(4096)
                for x in P.prefix(be, ctx):
                    s.push_unscored(x)
                ids, eng = P.line(be, c), []
                for x in ids:
                    eng.append(float(np.asarray(s.next_log_probs())[x])); s.push_unscored(x)
                sc.set_ctx(ctx)
                Z = sc.gm.logits(GM.ids(c), all_positions=True)
                Z = Z - Z.max(1, keepdims=True); lp = Z - np.log(np.exp(Z).sum(1, keepdims=True))
                ref = [float(lp[t, x]) for t, x in enumerate(GM.ids(c))]
                assert len(ref) == len(eng), (c, len(ref), len(eng))
                first = 1 if ctx else 0  # the opening operator acts at the first token of sentence k >= 1
                worst = max([worst] + [abs(a - b) for a, b in zip(eng[first:], ref[first:])])
    print(f"  parity: engine vs numpy, worst |diff| per token {worst:.1e} (first token of a sentence k>=1 excluded)")
    assert worst < tol, worst


if __name__ == "__main__":
    be = LD.load(SPEC)
    tests = [test_boundaries, test_v2_equivalent_without_dialogue, test_v1_regression, test_candidate_and_prior]
    if os.environ.get("PARITY"):
        tests.append(test_parity)
    for t in tests:
        t(be); print("ok", t.__name__, flush=True)
