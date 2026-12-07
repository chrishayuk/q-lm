"""ARCH-050: sequential state transitions over quantity state (the consolidation-window hypothesis).

Instead of ranking complete expressions at the question (ARCH-039, v6/numop.py), the model READS the problem in order and
keeps a state of registers, each (value, entity, unit). Every quantity mention is an EVENT, and the model chooses a
transition for it:
    new      : open a register (value, the sentence's subject, the mention's unit)
    op on i  : register i := R_i op v   (op in + - * /, or the reversed forms v - R_i, v / R_i)
The question then READS the state: one register, or a combination of two (sum, difference, product, ratio), which
covers "how many more", "in all" and "each".
Every decision is scored by a log-linear model over LOCAL features: the transition with the words of the mention's own
sentence (and their corpus classes), with the words right next to the number, and with whether the register's entity and
unit match the mention's; the read with the question's words and with the register's entity / unit / recency.
The transitions are latent: theta maximises the marginal likelihood of the final answer over all transition sequences
(exact enumeration while small, a beam otherwise), by gradient ascent with L2. The sequence chosen is the TRACE.
Parsing, numeral reading and the ALU are the supplied primitives (as in numop); everything that selects is learned.
    python3 v6/seqstate.py train CORPUS.jsonl[,CORPUS2...] OUT.npz [EPOCHS]
    python3 v6/seqstate.py eval MODEL.npz SRC [SRC...]      (SRC: corpus jsonl | svamp-train | gsm8k-train)"""
import math
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numop  # noqa: E402

NB = 1 << 20
TOPS = ("+", "-", "r-", "*", "/", "r/")  # transitions applied to a register (r-: v - R, r/: v / R)
ROPS = ("+", "-", "*", "/")  # combinations at the read
MAXV = 1e9


def _h(*k):
    return zlib.crc32(repr(k).encode()) % NB


def _ap(op, r, v):
    if op == "+":
        return r + v
    if op == "-":
        return r - v
    if op == "r-":
        return v - r
    if op == "*":
        return r * v
    if op == "/":
        return r / v if v else None
    return v / r if r else None


def _words(ws, units):
    return [w for w in set(ws) if w.isalpha() and w not in numop.FUNC and w not in units]


class Problem:
    """A parsed problem: events (quantity mentions in order) with their local feature bases, and the question."""

    def __init__(self, text):
        self.recs, self.sents, self.qi = numop.parse(text)
        d = numop.Doc(text)
        self.qent, self.qu, self.units, self.subj = d.qent, d.qu, d.units, d.subj
        self.qwords = _words(self.sents[self.qi] if self.sents else [], self.units)
        self.ev = []
        for r in self.recs:
            s = self.sents[r["s"]]
            j = r["j"]
            near = [s[k] for k in (j - 2, j - 1, j + 1, j + 2) if 0 <= k < len(s)]
            self.ev.append({"v": r["v"], "s": r["s"], "ent": self.subj[r["s"]] if r["s"] < len(self.subj) else "",
                            "unit": r["unit"], "word": r["word"], "inq": r["s"] == self.qi,
                            "sw": _words(s, self.units), "near": [w for w in near if w.isalpha()]})
        self._cache = {}

    def tfeats(self, e, op, reg):
        """Features of applying transition op of event e to register reg (None for op 'new')."""
        ev = self.ev[e]
        k = (e, op)
        if k not in self._cache:
            f = [_h("t", op)]
            for w in ev["sw"]:
                f.append(_h("tw", op, w)); f.append(_h("tc", op, numop.wclass(w)))
            for w in ev["near"]:
                f.append(_h("tn", op, w))
            f.append(_h("tq", op, ev["inq"])); f.append(_h("tword", op, ev["word"]))
            self._cache[k] = f
        f = list(self._cache[k])
        if reg is not None:
            f += [_h("tent", op, reg[1] == ev["ent"] and ev["ent"] != ""), _h("tunit", op, reg[2] == ev["unit"] and ev["unit"] != ""),
                  _h("tsame", op, reg[3] == ev["s"]),
                  _h("tov", op, min(len(reg[5] & set(ev["sw"])), 3))]
            f += [_h("tovw", op, w) for w in reg[5] & set(ev["sw"])][:6]
        return f

    def rfeats(self, form, regs, idx):
        """Features of the read: form 'read' of register idx, or a combination op over the pair idx."""
        f = [_h("r", form)]
        for w in self.qwords:
            f.append(_h("rw", form, w)); f.append(_h("rc", form, numop.wclass(w)))
        for i in idx:
            R = regs[i]
            f += [_h("rent", form, R[1] == self.qent and self.qent != ""), _h("runit", form, R[2] == self.qu and self.qu != ""),
                  _h("rlast", form, R[3] == max(x[3] for x in regs)), _h("rtouched", form, min(R[4], 3)),
                  _h("rov", form, min(len(R[5] & set(self.qwords)), 3))]
            f += [_h("rovw", form, w) for w in sorted(R[5] & set(self.qwords))][:6]
        v = self._val(form, regs, idx)
        if v is not None:
            f += [_h("rint", form, abs(v - round(v)) < 1e-9), _h("rneg", form, v < 0)]
        return f

    @staticmethod
    def _val(form, regs, idx):
        if form == "read":
            return regs[idx[0]][0]
        a, b = regs[idx[0]][0], regs[idx[1]][0]
        return _ap(form, a, b) if form in ("+", "-", "*") else (a / b if b else None)

    def paths(self, theta, beam, allowed=None):
        """All (or the beam of) transition sequences: [(score, regs, feature lists, trace)]."""
        st = [(0.0, (), [], [])]  # regs: (value, entity, unit, last event index, number of updates)
        for e, ev in enumerate(self.ev):
            nxt = []
            for sc, regs, fs, tr in st:
                f = self.tfeats(e, "new", None)
                nxt.append((sc + theta[f].sum(), regs + ((ev["v"], ev["ent"], ev["unit"], e, 0, frozenset(ev["sw"])),), fs + [f], tr + [("new", e)]))
                for i, R in enumerate(regs):
                    for op in TOPS:
                        v = _ap(op, R[0], ev["v"])
                        if v is None or not math.isfinite(v) or abs(v) > MAXV:
                            continue
                        if allowed is not None and round(v, 6) not in allowed:
                            continue
                        f = self.tfeats(e, op, R)
                        nr = regs[:i] + ((v, R[1], R[2], e, R[4] + 1, R[5] | frozenset(ev["sw"])),) + regs[i + 1:]
                        nxt.append((sc + theta[f].sum(), nr, fs + [f], tr + [(op, e, i, v)]))
            if len(nxt) > beam:
                nxt.sort(key=lambda x: -x[0])
                nxt = nxt[:beam]
            st = nxt
        out = []
        for sc, regs, fs, tr in st:
            for i in range(len(regs)):
                f = self.rfeats("read", regs, (i,))
                out.append((sc + theta[f].sum(), regs[i][0], fs + [f], tr + [("read", i)]))
            for i in range(len(regs)):
                for j in range(len(regs)):
                    if i == j:
                        continue
                    for op in ROPS:
                        if op in ("+", "*") and j < i:
                            continue
                        v = self._val(op, regs, (i, j))
                        if v is None or not math.isfinite(v) or abs(v) > MAXV:
                            continue
                        f = self.rfeats(op, regs, (i, j))
                        out.append((sc + theta[f].sum(), v, fs + [f], tr + [("comb", op, i, j)]))
        return out


def dist(prob, theta, beam=64):
    ps = prob.paths(theta, beam)
    if not ps:
        return {}, [], None
    s = np.array([p[0] for p in ps]); p = np.exp(s - s.max()); p /= p.sum()
    out = {}
    for (sc, v, fs, tr), q in zip(ps, p):
        out[round(v, 6)] = out.get(round(v, 6), 0.0) + q
    return out, ps, p


def trace_str(prob, tr):
    regs, out = [], []
    for t in tr:
        if t[0] == "new":
            ev = prob.ev[t[1]]; regs.append([ev["v"], ev["ent"] or "?", ev["unit"] or "?"])
            out.append(f"R{len(regs) - 1}={ev['v']:g}({regs[-1][1]},{regs[-1][2]})")
        elif t[0] in TOPS:
            op, e, i = t[:3]; v = prob.ev[e]["v"]; old = regs[i][0]; regs[i][0] = _ap(op, old, v)
            out.append(f"R{i}={old:g}{op}{v:g}={regs[i][0]:g}" if not op.startswith("r") else f"R{i}={v:g}{op[1]}{old:g}={regs[i][0]:g}")
        elif t[0] == "read":
            out.append(f"answer R{t[1]}={regs[t[1]][0]:g}")
        else:
            _, op, i, j = t
            out.append(f"answer R{i}{op}R{j}")
    return "; ".join(out)


STEP = __import__("re").compile(r"<<[^=<>]*=([^<>]+)>>")


def step_values(steps):
    """Intermediate results of a worked solution (<<expr=value>> annotations), or None."""
    out = set()
    for x in STEP.findall(steps or ""):
        try:
            out.add(round(float(x.replace(",", "").strip()), 6))
        except ValueError:
            return None
    return out or None


def _consistent(tr, val, gold, gv):
    """A path agrees with the worked solution: every computed value is one of its intermediate results."""
    if abs(val - gold) > 1e-6:
        return False
    if gv is None:
        return True
    return all(round(t[3], 6) in gv for t in tr if t[0] in TOPS) and (tr[-1][0] == "read" or round(val, 6) in gv)


def train(paths, out, epochs=6, lr=0.5, l2=1e-4, beam=64, max_ev=7, steps=False):
    import json
    items = []
    for p in paths.split(","):
        if p.endswith(".jsonl"):
            items += [(d["text"], float(d["answer"]), d.get("steps") if steps else None) for d in map(json.loads, open(p))]
        else:
            items += [(t, a, None) for t, a in numop.load_items(p)]
    theta = np.zeros(NB)
    rng = np.random.default_rng(0)
    probs = [(Problem(t), a, step_values(st)) for t, a, st in items]
    probs = [x for x in probs if 0 < len(x[0].ev) <= max_ev]
    for ep in range(epochs):
        ll = hit = 0
        for k in rng.permutation(len(probs)):
            pr, a, gv = probs[k]
            ps = pr.paths(theta, beam)
            if gv is not None:  # step-supervised: the gold-consistent paths searched separately (no search error)
                seen = {tuple(x[3]) for x in ps}
                ps = ps + [x for x in pr.paths(theta, beam, allowed=gv) if tuple(x[3]) not in seen]
            if not ps:
                continue
            s = np.array([x[0] for x in ps]); p = np.exp(s - s.max()); p /= p.sum()
            good = np.array([_consistent(x[3], x[1], a, gv) for x in ps])
            if not good.any():
                continue
            hit += 1
            pg = p * good; zg = pg.sum(); ll += math.log(zg)
            g = {}
            for x, w in zip(ps, pg / zg - p):  # d log P(gold) / d theta = E_gold[phi] - E[phi]
                if abs(w) < 1e-12:
                    continue
                for f in x[2]:
                    for i in f:
                        g[i] = g.get(i, 0.0) + w
            ids = np.fromiter(g.keys(), int); theta[ids] += lr * np.fromiter(g.values(), float)
            theta *= (1 - lr * l2) if (k % 50 == 0) else 1.0
        print(f"epoch {ep}: gold reachable {hit}/{len(probs)}  mean log P(gold) {ll / max(hit, 1):.3f}", flush=True)
    np.savez_compressed(out, theta=theta.astype(np.float32))
    return theta


def evaluate(model, src, beam=64, lim=None, show=0):
    theta = np.load(model)["theta"].astype(np.float64)
    items = numop.load_items(src)[:lim]
    top1 = reach = 0
    for n, (text, a) in enumerate(items):
        pr = Problem(text)
        d, ps, p = dist(pr, theta, beam)
        if d:
            top1 += int(abs(max(d, key=d.get) - a) < 1e-6)
            reach += int(any(abs(v - a) < 1e-6 for v in d))
            if n < show:
                b = int(np.argmax(p)); print(" ", a, "|", trace_str(pr, ps[b][3]))
    print(f"{src}: n {len(items)} top1 {top1 / len(items):.3f} reachable {reach / len(items):.3f}", flush=True)
    return top1 / len(items)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 6, steps=os.environ.get("STEPS") == "1")
    else:
        lim = int(os.environ.get("LIM", "0")) or None
        for s in sys.argv[3:]:
            evaluate(sys.argv[2], s, lim=lim, show=int(os.environ.get("SHOW", "0")))
