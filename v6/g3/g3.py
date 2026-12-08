"""G3: the research gate for graph-native capability addressing (stocktake 08, step 3.1).

Every arm runs through the engine (qlm.capabilities: Invocable, CountedKeys, BindTable, operands, state_features,
invoke_step) over a typed working graph: Quantity nodes for the numbers, a Goal node; the frozen MID-CURRICULUM-001
library (33 scalar capabilities, unchanged). Training: MidCorpus v0.2 learner/language.jsonl only. Test: the freshly
authored, frozen data/g3/fresh-dev-v1.jsonl (sha256 checked). No gold at inference; a refusal counts as a failure.

Arms (address → bind → execute → write; the same binding table and capabilities everywhere):
  LEX    INTEG-003's lexical classifier: counted keys over the words alone; one step.
  STATIC static semantic addressing: cosine of the mean pre-trained input embedding to each capability's training
         centroid (the reference checkpoint's own embeddings); one step.
  GRAPH  addressing from contextual graph state: counted keys over the words and the typed state's features; one step.
  CHAIN  addressing after executable transformations: GRAPH, then re-address over the graph with the written Result
         node required, while observed quantities remain unconsumed (at most 3 steps); the answer is the last result.
  NOWRITE CHAIN with graph writes disabled (no Result node: the chain cannot re-address a result).
  SHUF   GRAPH with shuffled representations: test words mapped through a fixed random permutation of the vocabulary.
Gate: a graph-state arm (GRAPH or CHAIN) beats LEX and both controls (STATIC, SHUF) with 95% bootstrap intervals
not overlapping. Otherwise H1 is not supported (the result stops that hypothesis only).

    python v6/g3/g3.py [--test data/g3/fresh-dev-v1.jsonl] [--out docs/tables/explore/g3.json]
"""
import argparse, collections, hashlib, json, math, os, random, sys
import numpy as np
import qlm
from qlm import capabilities as C, graph as G, block as B

HERE = os.path.dirname(os.path.abspath(__file__)); ARCH = os.path.dirname(os.path.dirname(HERE))
MC = os.path.expanduser("~/chris-source/training-corpus/midtrain")
sys.path.insert(0, MC)
from midcorpus.registry import load as reg_load

LIB = os.path.join(ARCH, "runs/integ/lib-c001.json")
CKPT = os.path.join(ARCH, "safekeep/2026-12-08/q-lm-ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xLR")
BOUNDS = dict(top_caps=3, max_operands=8, max_bindings=512, result_bits=4096, work_bits=8192)


def toks(text):
    return text.lower().split()


def numbers(text):
    t = toks(text)
    return [(int(w), i, t[i - 1] if i else "<s>") for i, w in enumerate(t) if w.lstrip("-").isdigit()]


def words(text):
    return [w for w in toks(text) if not w.lstrip("-").isdigit()]


def as_int(v):
    return int(v) if isinstance(v, bool) else v


class Item:
    """A problem on a fresh typed working graph."""
    def __init__(self, text):
        self.g = G.Graph.typed(max_nodes=8192, max_edges=8192)
        self.nums = numbers(text); self.extra = {}
        for v, i, prev in self.nums:
            n = self.g.add_node("quantity", mode="observed", op="record")
            self.g.set_attr(n, "value", v); self.extra[n] = ["prev:" + prev]
        self.goal = self.g.add_node("goal", mode="observed", op="question")

    def ops(self):
        return C.operands(self.g, self.extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=os.path.join(ARCH, "data/g3/fresh-dev-v1.jsonl"))
    ap.add_argument("--out", default=os.path.join(ARCH, "docs/tables/explore/g3-fresh-dev-v1.json"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    man = open(os.path.join(os.path.dirname(a.test), "MANIFEST.sha256")).read().split()[0]
    got = hashlib.sha256(open(a.test, "rb").read()).hexdigest()
    assert man == got, f"test set changed: {got} != frozen {man}"
    reg = reg_load(); byk = {t.key: n for n, t in reg.items()}
    lib = json.load(open(LIB))["capabilities"]
    names = sorted(n for n, c in lib.items() if c["operation"]["interface"]["memory"] == "none")
    caps = [C.Invocable(json.dumps(lib[n]["operation"]), name=n, domain="any", work=1 << 16, store_bits=1 << 16) for n in names]
    ix = {n: i for i, n in enumerate(names)}
    train = []
    for r in map(json.loads, open(os.path.join(MC, "data/v0.2/learner/language.jsonl"))):
        n = byk.get(r["task"])
        if n in ix:
            train.append((n, r))
    # counted tables (the model graph's addressing and binding data)
    lexk, grk = C.CountedKeys(len(names), 1.0), C.CountedKeys(len(names), 1.0)
    bind = C.BindTable(0.5); vocab = set()
    for n, r in train:
        it = Item(r["text"]); w = ["w:" + x for x in words(r["text"])]; vocab.update(words(r["text"]))
        lexk.count(ix[n], w); grk.count(ix[n], w + C.state_features(it.g))
        pos = {p: k for k, (_, p, _) in enumerate(it.nums)}
        ops = it.ops(); k_ar = caps[ix[n]].arity
        for m in r["mentions"]:
            if m["end"] - m["start"] == 1 and m["start"] in pos and m["input"] < k_ar:
                bind.count(ix[n], k_ar, m["input"], ops[pos[m["start"]]][1])
    # static semantic: the reference checkpoint's input embeddings
    model = B.BlockModel(CKPT); wid = {w: i for i, w in enumerate(open(os.path.join(CKPT, "vocab.txt")).read().split("\n"))}
    def emb(text):
        v = [np.asarray(B.embedding(model, wid[x])) for x in words(text) if x in wid]
        if not v:
            return None
        m = np.mean(v, 0); return m / (np.linalg.norm(m) + 1e-12)
    cent = np.zeros((len(names), len(np.asarray(B.embedding(model, 0)))))
    for n, r in train:
        e = emb(r["text"])
        if e is not None:
            cent[ix[n]] += e
    cent /= np.linalg.norm(cent, axis=1, keepdims=True) + 1e-12
    # temperature of the static scorer: the best on the training set (a single scalar; no test data)
    def static_lp(text, tau):
        e = emb(text)
        s = np.zeros(len(names)) if e is None else tau * (cent @ e)
        return list(s - (s.max() + np.log(np.exp(s - s.max()).sum())))
    tau = max([1, 3, 10, 30, 100], key=lambda t: sum(np.argmax(static_lp(r["text"], t)) == ix[n] for n, r in train[::7]))
    vlist = sorted(vocab); perm = list(vlist); random.Random(a.seed).shuffle(perm); shuf = dict(zip(vlist, perm))

    def run(text, arm):
        it = Item(text); w = ["w:" + x for x in words(text)]
        if arm == "LEX":
            lp = lexk.log_posterior(w)
        elif arm == "STATIC":
            lp = static_lp(text, tau)
        elif arm == "SHUF":
            lp = grk.log_posterior(["w:" + shuf.get(x, x) for x in words(text)] + C.state_features(it.g))
        else:
            lp = grk.log_posterior(w + C.state_features(it.g))
        write = arm != "NOWRITE"
        out = C.invoke_step(it.g, it.goal, caps, lp, bind, it.ops(), write=write, **BOUNDS)
        if not out:
            return None, []
        best, chain = out[0], [names[out[0]["cap"]]]
        if arm in ("CHAIN", "NOWRITE"):
            used = set(best["operands"])
            for _ in range(2):
                qs = [n for n, f in it.ops() if "kind:quantity" in f]
                if not set(qs) - used or best["node"] is None:
                    break  # every observed quantity consumed, or no written result to re-address
                lp = grk.log_posterior(w + C.state_features(it.g))
                # operands: the observed quantities and the chosen result (other candidates stay on the graph as
                # alternatives, linked from the goal by their probability, but are not re-read)
                ops = [(n, f) for n, f in it.ops() if "kind:quantity" in f or n == best["node"]]
                nxt = C.invoke_step(it.g, it.goal, caps, lp, bind, ops, require=best["node"], write=write, **BOUNDS)
                if not nxt:
                    break
                best = nxt[0]; used |= set(best["operands"]); chain.append(names[best["cap"]])
        return best["value"], chain

    arms = ["LEX", "STATIC", "GRAPH", "CHAIN", "NOWRITE", "SHUF"]
    test = [json.loads(l) for l in open(a.test)]
    hits = {arm: collections.defaultdict(list) for arm in arms}; addr = {arm: collections.defaultdict(list) for arm in arms}
    examples = []
    for r in test:
        gold = as_int(r["answer"])
        for arm in arms:
            v, chain = run(r["text"], arm)
            ok = v is not None and as_int(v) == gold
            hits[arm][r["family"]].append(ok); hits[arm]["all"].append(ok)
            addr[arm][r["family"]].append(chain == r["capabilities"]); addr[arm]["all"].append(chain == r["capabilities"])
            if arm == "CHAIN" and len(examples) < 12 and r["family"] == "composition":
                examples.append({"text": r["text"], "gold": r["capabilities"], "chain": chain, "value": v, "answer": gold})
    rng = np.random.default_rng(a.seed)
    def ci(x):
        x = np.asarray(x, float); bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        return round(x.mean(), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)
    fams = sorted({r["family"] for r in test}) + ["all"]
    res = {"test": a.test, "test_sha256": got, "train_rows": len(train), "capabilities": len(names), "static_tau": tau,
           "bounds": BOUNDS, "engine": qlm.ENGINE_REVISION,
           "accuracy": {arm: {f: ci(hits[arm][f]) + (len(hits[arm][f]),) for f in fams} for arm in arms},
           "chain_exact": {arm: {f: round(float(np.mean(addr[arm][f])), 4) for f in fams} for arm in arms},
           "examples": examples}
    lo = {arm: res["accuracy"][arm]["all"][1] for arm in arms}; hi = {arm: res["accuracy"][arm]["all"][2] for arm in arms}
    res["gate"] = {arm: all(lo[arm] > hi[c] for c in ("LEX", "STATIC", "SHUF")) for arm in ("GRAPH", "CHAIN")}
    res["gate_pass"] = any(res["gate"].values())
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
    print(f"train {len(train)} rows; test {len(test)} items ({got[:12]}); static tau {tau}")
    print("arm      " + " ".join(f"{f:>22s}" for f in fams))
    for arm in arms:
        print(f"{arm:8s} " + " ".join(f"{res['accuracy'][arm][f][0]:.3f} [{res['accuracy'][arm][f][1]:.3f},{res['accuracy'][arm][f][2]:.3f}]".rjust(22) for f in fams))
    print("gate", res["gate"], "PASS" if res["gate_pass"] else "FAIL")


if __name__ == "__main__":
    main()
