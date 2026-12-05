"""EXPLORATORY (2026-12-05, QLM-GEN-002: contextual representation and persistence). The value-path audit of FR and
the oracle diagnostics that separate addressing, representation and readout. FR is frozen (asserted by id); no fitting.

FR's state at position t (current node seq[t-1]) is x_t = [e(cur) 64; r 64; g_H1 32; g_K4 32] and the next-word
logits are [x_t, 1] W (W: 193 x V1). The read r = sum_j w_tj V[seq[j]] and the attended role g_K4 = proj(sum_j w_tj
T[seq[j]]) are the only route-dependent parts; V (the value table) and T (the K4 table) are indexed by TOKEN only.
Everything below is computed in numpy from the engine's own states, readout, value table and role tables; the
decomposition is checked against the engine (logits = [x, 1] W; r and g_K4 recomputed from the engine's routes), and
the forced-route intervention against `qlm block explain FR PREFIX --attend J` (qlm PR #33).

  A  identical tokens: forced reads of two occurrences of one word give identical states (max |diff|), while the
     model's own contextual information at those occurrences (the H1 occurrence posterior after the word, and the
     first-pass read at the word) differs.
  B  readout copy capacity: for frequent content words w, the read pathway's own logits for a read of w alone
     (W_r^T V[w] + W_K4^T g(T[w])): rank of w itself; whether the value identifies w (nearest-neighbour cosine);
     an ORACLE VALUE aligned with the readout's column for w (W_r[:, w] minus the mean column, scaled to |V[w]|).
  C  copy events on dev sentences (data/ts/dev.txt lines 0-999; confirm5 not read): positions whose target y is a
     content word that occurred earlier in the sentence at a read candidate. log2 p(y) under: the engine's route;
     ORACLE ADDRESSING (route forced onto y's latest earlier occurrence); a control route forced onto a random
     other earlier word; and ORACLE ADDRESSING + ORACLE VALUE (the read replaced by the aligned value for y).
  D  binding minimal pairs (controlled contextual identity; templates in this file, development only):
     "N1 had a A1 O and N2 had a A2 O , and Nq played with the" for every ordered name pair and attribute pair; the
     binding sensitivity is [log p(A1) - log p(A2)] under Nq = N1 minus the same under Nq = N2 (0: no binding).
     Natural route, and oracle addressing onto the attribute bound to Nq.
Usage: QLM_REPR=<engine build> python3 v6/gen002_audit.py. Output: docs/tables/explore/gen002-audit.json.
Prototype status: experiment harness (diagnostics)."""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import storygen as sg  # noqa: E402

OUT = os.path.join(ROOT, "docs/tables/explore/gen002-audit.json")


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(-1, keepdims=True)


class FR:
    def __init__(self):
        self.M = sg.Model(sg.FR)
        m = self.M.m
        self.W = np.asarray(m.readout())
        self.V = np.asarray(m.value_table())
        roles = m.roles()
        assert [r["kind"] for r in roles] == ["occurrence", "attended"], roles
        k4 = roles[1]
        self.K = k4["states"] if "states" in k4 else np.asarray(k4["p"]).shape[0]
        self.T = np.asarray(k4["table"]).reshape(-1, np.asarray(k4["p"]).shape[0])
        self.P = np.asarray(k4["p"]).reshape(self.T.shape[1], -1)
        self.mu, self.scl = np.asarray(k4["mu"]), float(k4["scl"])
        self.d = self.V.shape[1]
        self.R = slice(self.d, 2 * self.d)  # the read
        self.G = slice(2 * self.d + 32, 2 * self.d + 64)  # g_K4
        self.vocab, self.END = self.M.vocab, self.M.END

    def g(self, u):
        return (u @ self.P - self.mu) * self.scl

    def run(self, seq):
        o = self.M.m.run(list(seq))
        return np.asarray(o["states"]), np.asarray(o["logits"]), o["routes"]

    def logits(self, x):
        return np.hstack([x, np.ones((len(x), 1))]) @ self.W if x.ndim == 2 else np.append(x, 1.0) @ self.W

    def forced(self, x, seq, j, value=None):
        """State x with the route replaced by weight 1 on node j (optionally with another read vector)."""
        x = x.copy()
        x[self.R] = self.V[seq[j]] if value is None else value
        x[self.G] = self.g(self.T[seq[j]])
        return x


def check(fr):
    seq = fr.M.ids(sg.tokenize("the dog wanted to play with the cat , so the dog ran to the")) + [fr.END]
    x, z, routes = fr.run(seq)
    zl = fr.logits(x)
    par_logits = float(np.abs(zl - z).max())
    par_read = 0.0
    for t, rt in enumerate(routes):
        r = sum((w * fr.V[seq[j]] for j, w in rt), np.zeros(fr.d))
        u = sum((w * fr.T[seq[j]] for j, w in rt), np.zeros(fr.T.shape[1]))
        par_read = max(par_read, float(np.abs(r - x[t, fr.R]).max()))
        if rt:
            par_read = max(par_read, float(np.abs(fr.g(u) - x[t, fr.G]).max()))
    # the forced route against the CLI's --attend (2-decimal percentages)
    cli = {}
    t = len(seq) - 1
    for j in (1, 3):  # dog, to
        out = subprocess.check_output([os.environ["QLM_ATTEND_BIN"], "block", "explain", os.path.join(ROOT, sg.FR),
                                       " ".join(sg.tokenize("the dog wanted to play with the cat , so the dog ran to the")),
                                       "--attend", str(j + 1), "--top", "3"], text=True)
        sec = out.split("\nnext word", 1)[1].splitlines()[2:5]
        rows = [(l.split()[0], float(l.split()[1].rstrip("%")) / 100) for l in sec]
        p = softmax(fr.logits(fr.forced(x[t], seq, j)))
        cli[fr.vocab[seq[j]]] = max(abs(p[fr.M.index[w]] - q) for w, q in rows)
    return {"logits_vs_engine": par_logits, "read_and_k4_vs_engine_routes": par_read, "forced_vs_cli_attend_max_abs_p": cli}


def audit_a(fr):
    text = "tom had a red ball and lucy had a blue ball , and tom played with the"
    toks = sg.tokenize(text)
    seq = fr.M.ids(toks) + [fr.END]
    x, z, routes = fr.run(seq)
    t = len(toks)
    ri = fr.M.m.role_inputs(seq)
    post = np.asarray(ri[0])[1:len(toks)]  # H1 posterior after node j (block 0 at position j + 1)
    first = x[1:len(toks), fr.R]  # the first-pass read at position j + 1 (current node j)
    out = []
    for w in sorted(set(toks[:t - 1])):
        js = [j for j in range(t - 1) if toks[j] == w]
        if len(js) < 2:
            continue
        a, b = js[0], js[1]
        pa, pb = softmax(fr.logits(fr.forced(x[t], seq, a))), softmax(fr.logits(fr.forced(x[t], seq, b)))
        cos = float(first[a] @ first[b] / np.linalg.norm(first[a]) / np.linalg.norm(first[b]))
        out.append({"word": w, "nodes": [a, b], "forced_distribution_max_abs_diff": float(np.abs(pa - pb).max()),
                    "h1_posterior_tv": float(0.5 * np.abs(post[a] - post[b]).sum()),
                    "first_pass_read_cosine": cos})
    # for scale: different words' posteriors
    red, blue = toks.index("red"), toks.index("blue")
    ref = {"h1_posterior_tv_red_vs_blue": float(0.5 * np.abs(post[red] - post[blue]).sum()),
           "first_pass_read_cosine_red_vs_blue": float(first[red] @ first[blue] / np.linalg.norm(first[red]) / np.linalg.norm(first[blue]))}
    return {"prefix": text, "repeated": out, "reference": ref}


def content_ids(fr, n):
    counts = np.zeros(len(fr.vocab) + 1)
    for l in open(os.path.join(ROOT, "data/ts/dev.txt")).read().splitlines()[:5000]:
        for t in fr.M.ids(l.split()):
            counts[t] += 1
    order = np.argsort(-counts)
    stop = set("the a an and to was he she it they his her of in on with for that is at as but so had said one day".split())
    return [int(i) for i in order if i < len(fr.vocab) and fr.vocab[i].isalpha() and fr.vocab[i] not in stop and counts[i] >= 3][:n]


def oracle_value(fr, y, norm):
    col = fr.W[fr.R, y] - fr.W[fr.R, :fr.END].mean(1)
    return col / np.linalg.norm(col) * norm


def audit_b(fr, words):
    Wr, Wg = fr.W[fr.R], fr.W[fr.G]
    Vn = fr.V / np.maximum(np.linalg.norm(fr.V, axis=1, keepdims=True), 1e-12)
    ranks, oranks, nn_self, nn_cos, cos_col, top_same = [], [], [], [], [], []
    ex = {}
    for w in words:
        z = fr.V[w] @ Wr + fr.g(fr.T[w]) @ Wg
        z[fr.END] = -np.inf
        ranks.append(int((z > z[w]).sum()) + 1)
        zo = oracle_value(fr, w, np.linalg.norm(fr.V[w])) @ Wr + fr.g(fr.T[w]) @ Wg
        zo[fr.END] = -np.inf
        oranks.append(int((zo > zo[w]).sum()) + 1)
        c = Vn[: fr.END] @ Vn[w]
        c2 = c.copy()
        c2[w] = -np.inf
        nn_self.append(bool(np.argmax(c) == w))
        nn_cos.append(float(c2.max()))
        col = Wr[:, w]
        cos_col.append(float(fr.V[w] @ col / np.linalg.norm(fr.V[w]) / np.linalg.norm(col)))
        top = int(np.argmax(z))
        top_same.append(float(c[top]))
        if fr.vocab[w] in ("red", "blue", "green", "dog", "cat", "ball", "lily", "tom", "park", "tree", "box", "mom"):
            ex[fr.vocab[w]] = {"rank_of_itself": ranks[-1], "top3": [fr.vocab[i] for i in np.argsort(-z)[:3]],
                              "oracle_value_rank": oranks[-1], "nearest_other_cosine": nn_cos[-1]}
    r, o = np.asarray(ranks), np.asarray(oranks)
    return {"words": len(words), "read_pathway_rank_of_itself": {"median": float(np.median(r)), "top1": float((r == 1).mean()),
                                                                 "top10": float((r <= 10).mean())},
            "value_identifies_word_nearest_neighbour": float(np.mean(nn_self)), "nearest_other_value_cosine_median": float(np.median(nn_cos)),
            "cos_value_vs_readout_column_median": float(np.median(cos_col)),
            "top_prediction_value_cosine_to_read_word_median": float(np.median(top_same)),
            "oracle_value_rank_of_itself": {"median": float(np.median(o)), "top1": float((o == 1).mean()), "top10": float((o <= 10).mean())},
            "examples": ex}


def audit_c(fr, content, n_lines=1000):
    content = set(content)
    lines = open(os.path.join(ROOT, "data/ts/dev.txt")).read().splitlines()[:n_lines]
    rng = np.random.default_rng(0)
    rows = []
    rnorm = []
    for l in lines:
        toks = l.split()
        if len(toks) < 4:
            continue
        seq = fr.M.ids(toks) + [fr.END]
        x, z, routes = fr.run(seq)
        rnorm.extend(np.linalg.norm(x[:, fr.R], axis=1)[1:].tolist())
        for t in range(2, len(toks)):
            y = seq[t]
            if y not in content:
                continue
            js = [j for j in range(t - 1) if seq[j] == y]  # read candidates: nodes 0 .. t-2
            if not js:
                continue
            j = js[-1]
            others = [k for k in range(t - 1) if seq[k] != y]
            lp = lambda zz: float((zz[y] - np.logaddexp.reduce(zz)) / np.log(2))
            nat = lp(z[t])
            orc = lp(fr.logits(fr.forced(x[t], seq, j)))
            ctl = lp(fr.logits(fr.forced(x[t], seq, int(rng.choice(others))))) if others else np.nan
            ov = lp(fr.logits(fr.forced(x[t], seq, j, oracle_value(fr, y, np.linalg.norm(fr.V[y])))))
            w_nat = sum(w for k, w in routes[t] if seq[k] == y)
            rows.append((nat, orc, ctl, ov, w_nat))
    a = np.asarray(rows)
    m = lambda c: float(np.nanmean(-a[:, c]))
    return {"events": len(a), "bits_engine_route": m(0), "bits_oracle_addressing": m(1), "bits_control_route_other_word": m(2),
            "bits_oracle_addressing_and_value": m(3), "engine_route_weight_on_y_mean": float(a[:, 4].mean()),
            "frac_improved_by_oracle_addressing": float((a[:, 1] > a[:, 0]).mean()),
            "read_norm_median": float(np.median(rnorm))}


NAMES = ["tom", "lucy", "ben", "lily", "sam", "mia"]
ATTRS = [("red", "blue"), ("big", "small"), ("green", "yellow"), ("old", "new")]
OBJS = ["ball", "hat", "box", "car"]


def audit_d(fr):
    sens_nat, sens_orc, correct_nat, n = [], [], [], 0
    for oi, o in enumerate(OBJS):
        for a1, a2 in ATTRS:
            for i, n1 in enumerate(NAMES):
                n2 = NAMES[(i + 1 + oi) % len(NAMES)]
                d = {}
                for q in (n1, n2):
                    text = f"{n1} had a {a1} {o} and {n2} had a {a2} {o} , and {q} played with the"
                    toks = sg.tokenize(text)
                    seq = fr.M.ids(toks) + [fr.END]
                    x, z, _ = fr.run(seq)
                    t = len(toks)
                    i1, i2 = fr.M.index[a1], fr.M.index[a2]
                    jb = toks.index(a1) if q == n1 else len(toks) - 1 - toks[::-1].index(a2)
                    zo = fr.logits(fr.forced(x[t], seq, jb))
                    d[q] = (z[t][i1] - z[t][i2], zo[i1] - zo[i2])
                    correct_nat.append((z[t][i1] > z[t][i2]) == (q == n1))
                sens_nat.append(d[n1][0] - d[n2][0])
                sens_orc.append(d[n1][1] - d[n2][1])
                n += 1
    s, so = np.asarray(sens_nat), np.asarray(sens_orc)
    return {"pairs": n, "binding_sensitivity_nats_engine_route": {"mean": float(s.mean()), "sd": float(s.std())},
            "binding_sensitivity_nats_oracle_addressing": {"mean": float(so.mean()), "sd": float(so.std())},
            "attribute_choice_correct_engine_route": float(np.mean(correct_nat))}


def main():
    fr = FR()
    res = {"checkpoint": sg.FR, "checkpoint_id": fr.M.m.id, "engine_module": sg.qlm.__file__}
    res["parity"] = check(fr)
    print("parity", res["parity"], flush=True)
    res["A_identical_tokens"] = audit_a(fr)
    print("A", json.dumps(res["A_identical_tokens"], indent=0), flush=True)
    words = content_ids(fr, 2000)
    res["B_readout_copy_capacity"] = audit_b(fr, words)
    print("B", json.dumps(res["B_readout_copy_capacity"], indent=0), flush=True)
    res["C_copy_events_dev"] = audit_c(fr, words)
    print("C", res["C_copy_events_dev"], flush=True)
    res["D_binding_pairs"] = audit_d(fr)
    print("D", res["D_binding_pairs"], flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("written", OUT)


if __name__ == "__main__":
    main()
