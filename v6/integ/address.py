"""INTEG-003: extending the pre-trained model with capabilities it cannot express, through addressing and binding.

Problems: MidCorpus v0.2 language renderings of tasks the frozen library holds (scalar, no memory). Training: the corpus's
learner/language.jsonl (1,022 renderings of 33 capabilities); test: heldout/language.jsonl (seen and held-out wordings).
Reading: the pre-trained reader's quantity records (numop.parse) give the numbers and their positions.
Addressing (learned, counted): P(capability | words), multinomial naive Bayes over the rendering's words (add-one).
Binding (learned, counted): P(input slot | capability, rank of the number among the read numbers, word before it).
Execution: the frozen acquired capability in the engine (bridge). The answer is the executed value of the best
(capability, binding) under P(cap) * P(binding | cap), over the top 3 capabilities.
Arms: A = the pre-trained operation read alone (frozen nr7-em selector, supplied ALU); D = address + bind + execute;
C = gold capability + learned binding; B = gold capability + gold binding (the corpus's mentions) + acquired execution."""
import collections, itertools, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numop
import numpy as np
from integ_bridge import Library
MC = os.path.expanduser("~/chris-source/training-corpus/midtrain")
sys.path.insert(0, MC)
from midcorpus.registry import load as reg_load

REG = reg_load(); BYK = {t.key: n for n, t in REG.items()}


def rows(path, lib):
    out = []
    for r in map(json.loads, open(os.path.join(MC, "data/v0.2", path))):
        n = BYK.get(r["task"])
        if n in lib and lib[n]["interface"]["memory"] == "none":
            out.append((n, r))
    return out


def numbers(text):
    """The pre-trained reader's quantities: (value, token position in the whitespace text, previous word)."""
    toks = text.split(); out = []
    for i, t in enumerate(toks):
        v = numop.numval(t) if t not in ("a", "an") else None
        if v is not None and (t[0].isdigit() or t[0] == "-" or t in numop.NUMERAL) and float(v).is_integer():
            out.append((int(v), i, toks[i - 1] if i else "<s>"))
        elif t.lstrip("-").isdigit():
            out.append((int(t), i, toks[i - 1] if i else "<s>"))
    return out


def words(text):
    return [w for w in text.split() if not w.lstrip("-").isdigit()]


class Model:
    def __init__(self, train, lib):
        self.lib = lib
        self.prior = collections.Counter(); self.wc = collections.defaultdict(collections.Counter); self.vocab = set()
        self.bind = collections.defaultdict(collections.Counter)
        for n, r in train:
            self.prior[n] += 1
            for w in words(r["text"]):
                self.wc[n][w] += 1; self.vocab.add(w)
            nums = numbers(r["text"]); pos = {p: k for k, (_, p, _) in enumerate(nums)}
            for m in r["mentions"]:
                if m["end"] - m["start"] == 1 and m["start"] in pos:
                    k = pos[m["start"]]
                    self.bind[(n, k, nums[k][2])][m["input"]] += 1
                    self.bind[(n, k, None)][m["input"]] += 1
        self.tot = {n: sum(c.values()) for n, c in self.wc.items()}

    def address(self, text):
        ws = words(text); V = len(self.vocab) + 1; s = {}
        for n in self.prior:
            s[n] = math.log(self.prior[n]) + sum(math.log((self.wc[n][w] + 1) / (self.tot[n] + V)) for w in ws)
        m = max(s.values()); z = sum(math.exp(v - m) for v in s.values())
        return sorted(((math.exp(v - m) / z, n) for n, v in s.items()), reverse=True)

    def p_slot(self, n, k, prev, j, arity):
        c = self.bind.get((n, k, prev)) or self.bind.get((n, k, None)) or {}
        return (c.get(j, 0) + 0.5) / (sum(c.values()) + 0.5 * arity)

    def bindings(self, n, nums):
        k = len(self.lib[n]["interface"]["inputs"])
        out = []
        for perm in itertools.permutations(range(len(nums)), k):
            lp = sum(math.log(self.p_slot(n, i, nums[i][2], j, k)) for j, i in enumerate(perm))
            out.append((lp, [nums[i][0] for i in perm]))
        return sorted(out, reverse=True)[:6]


def ans_of(r):
    a = r["answer"]
    return int(a) if isinstance(a, bool) else a


def main():
    L = Library()
    lib = {k: json.loads(v) for k, v in L.caps.items()}
    train, test = rows("learner/language.jsonl", lib), rows("heldout/language.jsonl", lib)
    M = Model(train, lib)
    theta, W = numop.load_model(os.path.join(os.path.dirname(os.path.dirname(HERE)), "runs/explore/arch045x-arch045-numC.npz"))
    res = collections.defaultdict(lambda: collections.Counter()); shown = 0
    for n, r in test:
        wd = r["wording"]; gold = ans_of(r); st = res[wd]; st["n"] += 1
        nums = numbers(r["text"])
        # A: the pre-trained operation read alone
        dist, cands, _ = numop.Doc(r["text"]).dist(theta, W, 20, 2)
        st["A"] += bool(dist) and isinstance(gold, int) and abs(max(dist, key=dist.get) - gold) < 1e-6
        # address
        ranked = M.address(r["text"]); st["addr@1"] += ranked[0][1] == n
        def best(caps):
            sc = collections.Counter(); tr = {}
            for pc, c in caps:
                for lb, args in M.bindings(c, nums):
                    v, mode, steps = L.call(c, tuple(args))
                    if v is not None:
                        sc[v] += pc * math.exp(lb)
                        tr.setdefault(v, f"{c}({', '.join(map(str, args))}) = {v}  [acquired, {steps} engine steps]")
            if not sc:
                return None, None
            v = max(sc, key=sc.get); return v, tr[v]
        v, tr = best(ranked[:3]); st["D"] += v == gold
        st["D_genuine"] += v == gold and tr.split("(")[0] == n  # the value from the gold capability, not by coincidence
        vc, _ = best([(1.0, n)]); st["C"] += vc == gold
        args = [None] * len(lib[n]["interface"]["inputs"]); toks = r["text"].split()
        for m in r["mentions"]:
            if m["end"] - m["start"] == 1 and m["input"] < len(args):
                t = toks[m["start"]]; args[m["input"]] = int(numop.numval(t)) if numop.numval(t) is not None else None
        vb = L.call(n, tuple(args))[0] if None not in args else None
        st["B"] += vb == gold
        st["A_or_D_only_D"] += (v == gold) and not (bool(dist) and isinstance(gold, int) and abs(max(dist, key=dist.get) - gold) < 1e-6)
        if v == gold and shown < 10 and wd == "held_out" and tr.split("(")[0] not in ("arithmetic.add", "arithmetic.subtract", "arithmetic.multiply", "arithmetic.monus") and (hash(r["id"]) % 7 == 0):
            print(f"  [{wd}] {r['text']}\n     -> {tr}", flush=True); shown += 1
    for wd, st in res.items():
        k = st["n"]
        print(f"{wd:9s} n {k}: A pre-trained alone {st['A']/k:.3f} | D address+bind+acquired {st['D']/k:.3f} "
              f"(genuine {st['D_genuine']/k:.3f}; address@1 {st['addr@1']/k:.3f}) | C gold capability {st['C']/k:.3f} | B gold capability+binding {st['B']/k:.3f} "
              f"| solved by D, not by A {st['A_or_D_only_D']/k:.3f}", flush=True)
    print("bridge", L.stats)


if __name__ == "__main__":
    main()
