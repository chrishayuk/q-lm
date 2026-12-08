"""COMPOSE-REACH (2026-12-08 night; first of the agreed COMPOSE experiments): with a program WITHHELD, can the engine's
cycle (qlm.capabilities.run_cycle, R11c) compose the remaining acquired capabilities into a chain that computes it, and
at what depth and cost? Everything runs through the engine's cycle. The research layer supplies only the evaluation
ORACLE (a goal test that compares a step's value with the withheld program's answer). The oracle is evaluation-only:
it measures what is REACHABLE under the bounds, the ceiling for the learned selection and stopping (COMPOSE-SELECT /
HALT), and never enters a model.

Per withheld program P (each library capability whose own execution halts on scalar inputs):
  library    every other such capability (P is never available); with --lofo, every capability outside P's family
  constants  0, 1, 2 (caller-declared constant nodes)
  address    uniform (all zero); BindTable empty (uniform): no learned selection here
  runs       domain-correct argument sets, by the library's declared input types: bool in {0, 1}, int in 0..--maxarg
             (--runs sets); an all-Boolean program is checked on its WHOLE domain (no fresh inputs remain)
  depth      max_steps d = 1..--depth, each a separate bounded cycle (beam, expansions, work and rejected nodes bounded)
  EXPLAINS   a chain TEMPLATE that reads at least one input (constant templates are excluded) and is (operations and operand references: input k, constant c, step s output o) accepted on
             EVERY sampled run: functional equivalence on the sample, not a per-run coincidence
  FRESH      the explaining templates re-checked on --fresh new argument sets from a wider range (--maxarg .. 2x):
             a template counts as generalising if it is accepted on every fresh run too
Reported per program: the minimal depth with an explaining template, the number of explaining templates there, whether
one generalises to fresh inputs, and the cost (expansions, work, rejected, seconds) by depth. Under the bounds the
reach is a LOWER bound on existence (a uniform beam keeps an arbitrary subset of partial chains): the cost is reported
so the bound can be judged.
    python3 v6/compose_reach.py [--depth 3] [--runs 6] [--fresh 4] [--beam 64] [--lofo]   -> $GP_OUT/compose-reach.json"""
import argparse, json, os, time
import numpy as np
from qlm import capabilities as C
from qlm import graph as G

ap = argparse.ArgumentParser()
ap.add_argument("--depth", type=int, default=3); ap.add_argument("--runs", type=int, default=6)
ap.add_argument("--fresh", type=int, default=4); ap.add_argument("--maxarg", type=int, default=12)
ap.add_argument("--beam", type=int, default=1 << 20); ap.add_argument("--expansions", type=int, default=2_000_000)
ap.add_argument("--lofo", action="store_true"); ap.add_argument("--only", default=None, help="comma-separated programs")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lib", default=os.path.expanduser("~/chris-source/qlm/crates/qlm-synth/tests/fixtures/curriculum001-library.json"))
A = ap.parse_args()
TB = dict(result_bits=4096, work_bits=8192, store_bits=1 << 16, trace_bits=1 << 26)
CONSTS = (0, 1, 2)
REGION = dict(max_nodes=4096, max_edges=8192, max_dense_values=0)


def answer(op, args):
    t = C.trace_call(json.dumps(op), list(args), 1 << 16, **TB)
    return int(t["results"][0]) if t["status"] == "halted" else None


def cycle(caps, args, want, depth):
    # room for the frontier: every Continue derivation commits its Result node
    g = G.Graph.typed(max_nodes=1 << 22, max_edges=1 << 23, max_dense_values=0)
    ins = []
    for v in args:
        n = g.add_node("quantity", mode="observed", op="record"); g.set_attr(n, "value", int(v)); ins.append(n)
    cs = [C.add_constant(g, c) for c in CONSTS]
    # accept only chains of exactly this depth: the driver stops after the first depth with any accept, and with small
    # values a shallower coincidental match would end the search before depth d is explored
    # at the final depth a mismatch is rejected (its nodes are not stored: max_rejected_nodes 0), so the graph holds only
    # the frontier and the accepted chains
    def oracle(info):
        if info["depth"] < depth:
            return "continue"
        return "accept" if info["step_values"] and info["step_values"][0] == want else "reject"
    t0 = time.time()
    out = C.run_cycle(g, ins, cs, goal_test=oracle, max_steps=depth, beam=A.beam, max_branches=1,
                      max_rejected_nodes=0, max_expansions=[A.expansions, 0, 0], max_work=[1 << 40, 0, 0],
                      kind_log_prior=[0.0, 0.0, 0.0], region=REGION,
                      invoke=dict(caps=caps, address=lambda p: [0.0] * len(caps), bind=C.BindTable(0.5), top_caps=len(caps),
                                  max_operands=len(args) + len(CONSTS) + 8, max_bindings=4096, bindings="with_repetition",
                                  result_bits=4096, work_bits=8192))
    # a template that reads no input is constant: it can match a sample but explains nothing (counted apart)
    acc = {c["template_id"]: c["template"] for c in out["chains"] if c["verdict"] == "accept"
           and any("input" in r for s in c["template"] for r in s["operands"])}
    cost = {"status": out["status"], "expansions": out["expansions_by_kind"]["invoke"], "work": out["work_by_kind"]["invoke"],
            "rejected": len(out["rejected"]), "seconds": time.time() - t0}
    return acc, cost


if __name__ == "__main__":
    lib = json.load(open(A.lib))["capabilities"]; rng = np.random.default_rng(A.seed)
    progs, runs, fresh = [], {}, {}
    for name, cap in sorted(lib.items()):
        types = cap.get("types") or ["int"] * len(cap["operation"]["interface"]["inputs"]); rs, fs = [], []

        def draw(lo, hi):  # domain-correct: the library's declared input types (bool -> {0, 1}, int -> lo..hi)
            a = [int(rng.integers(0, 2)) if t == "bool" else int(rng.integers(lo, hi + 1)) for t in types]
            ints = [i for i, t in enumerate(types) if t != "bool"]
            if len(ints) >= 2 and rng.random() < 1 / 3:  # ties: equal arguments are a boundary random draws rarely hit
                i, j = rng.choice(ints, 2, replace=False); a[int(j)] = a[int(i)]
            return a

        def sample(lo, hi, n, have):
            """n distinct argument sets whose outputs are not all the same (so a constant cannot explain them)."""
            out = []
            for _ in range(n * 30):
                a = draw(lo, hi)
                if a in [r[0] for r in out] or a in have:
                    continue
                y = answer(cap["operation"], a)
                if y is None:
                    continue
                if len(out) == n - 1 and len({r[1] for r in out} | {y}) == 1:
                    continue  # the last slot waits for a different output
                out.append((a, y))
                if len(out) == n:
                    break
            return out
        try:
            if all(t == "bool" for t in types):  # the whole domain: every run, nothing left to be fresh
                import itertools
                rs = [(list(a), answer(cap["operation"], list(a))) for a in itertools.product((0, 1), repeat=len(types))]
                rs = [r for r in rs if r[1] is not None]
            else:
                rs = sample(0, A.maxarg, A.runs, [])
                fs = sample(A.maxarg + 1, 2 * A.maxarg, A.fresh, [r[0] for r in rs])
        except Exception as e:  # noqa: BLE001  (memory-reading programs need memory inputs: out of scope here)
            print(f"skip {name}: {type(e).__name__}", flush=True); continue
        if len(rs) >= min(A.runs, 2 ** len(types)):
            progs.append(name); runs[name] = rs; fresh[name] = fs
    inv = {n: C.Invocable(json.dumps(lib[n]["operation"]), name=n, domain="non_negative_integers", work=1 << 16, store_bits=1 << 16)
           for n in progs}
    ids = {inv[n].id: n for n in progs}
    targets = A.only.split(",") if A.only else progs
    print(f"{len(progs)} programs with halting scalar runs; targets {len(targets)}; depth 1..{A.depth}, beam {A.beam}, "
          f"{'LOFO' if A.lofo else 'LOPO'}", flush=True)
    res = {}
    for P in targets:
        fam = P.split(".")[0]
        names = [n for n in progs if n != P and (not A.lofo or n.split(".")[0] != fam)]
        caps = [inv[n] for n in names]; rec = {"library": len(caps), "by_depth": {}}
        for d in range(1, A.depth + 1):
            common, cost, tmpl = None, [], {}
            for a, y in runs[P]:
                acc, c = cycle(caps, a, y, d); cost.append(c)
                common = set(acc) if common is None else common & set(acc)
                tmpl.update(acc)
                if not common:
                    break
            gen = set(common or [])
            for a, y in fresh[P]:  # one cycle per fresh argument set; keep the templates accepted on every one
                if not gen:
                    break
                acc, c = cycle(caps, a, y, d); gen &= set(acc)
            rec["by_depth"][d] = {"explaining": len(common or []), "generalising": len(gen),
                                  "example": [ids.get(s["op"], s["op"][:8]) + str(s["operands"]) for s in tmpl[sorted(gen or common)[0]]] if common else None,
                                  "outputs": sorted({y for _, y in runs[P]}),
                                  "cost": {k: float(np.sum([c[k] for c in cost])) for k in ("expansions", "work", "rejected", "seconds")},
                                  "status": [c["status"] for c in cost]}
            if gen:
                rec["min_depth"] = d; break
        res[P] = rec
        best = rec.get("min_depth")
        bd = rec["by_depth"][best] if best else None
        print(f"{P:24s} lib {len(caps):2d} | " + (f"REACHED depth {best} ({bd['explaining']} templates; e.g. {bd['example']})" if best else "not reached") +
              " | cost " + " ".join(f"d{d}:{v['cost']['expansions']:.0f}x/{v['cost']['seconds']:.1f}s" for d, v in rec["by_depth"].items()), flush=True)
    reached = [P for P in res if res[P].get("min_depth")]
    hist = {d: sum(1 for P in res if res[P].get("min_depth") == d) for d in range(1, A.depth + 1)}
    print(f"reached {len(reached)}/{len(res)} withheld programs; by minimal depth {hist}", flush=True)
    os.makedirs(os.environ.get("GP_OUT", "runs/graphpre"), exist_ok=True)
    json.dump({"args": vars(A), "programs": res, "reached": reached, "by_min_depth": hist},
              open(os.path.join(os.environ.get("GP_OUT", "runs/graphpre"), f"compose-reach{'-lofo' if A.lofo else ''}.json"), "w"), indent=1)
