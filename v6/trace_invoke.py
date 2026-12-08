"""TRACE-INVOKE (2026-12-08 evening): from an UNSEEN program's observed execution, can the cycle select an acquired
capability whose exact execution produces the program's result? Everything runs through the engine's cycle
(qlm.capabilities.invoke_step: address -> filter -> bind -> execute exactly -> write a Result node). The research layer
supplies only the address scores, from the engine's counted table (CountedKeys, class A: estimated by counting).

Per run of a held-out program P (leave one program out over the traceable library):
  working graph  one Quantity node per input argument, and a goal node
  library        every other traceable capability (P itself is never available)
  target         P's result on this run
  address        CountedKeys.log_posterior(features of P's observed trace), counted on the TRAINING programs' runs,
                 with the label "capability c, executed by the cycle, reproduces the run's result"
  binding        BindTable counted the same way, on C.operands features (rank) plus index-free value relations
Features of the observed trace (value-free, index-free): the operations, operand relations (d == a, d == b, a == b),
repetition, length bucket; and the inputs' relations (equal, ordered, zero), with no values.
Arms:
  ORACLE   any candidate the cycle can produce (all capabilities, all bindings) equals the result: the ceiling
  TRACE    address from the trace features (k = all observed steps) and input relations
  PREFIX2  the same with only the first two observed steps
  INPUTS   address from input relations only (no trace): does observing the execution add anything?
  UNIFORM  address all zero (the binding table still applies): the selection-free control
Scored: the cycle's top candidate (capability and binding) EXPLAINS the held-out program, i.e. reproduces its result on
every sampled run with that binding (functional equivalence on the sample; a per-run value match is mostly coincidence
with small and Boolean values). Training labels are the same explanations, for the training programs. Statistics paired per program over the programs the
ORACLE can reach (mean ± s.e.m., Wilcoxon), never per step.
    python3 v6/trace_invoke.py [--runs 16] [--maxarg 12] [--seed 0]   -> $GP_OUT/trace-invoke.json"""
import argparse, json, os
import numpy as np
from scipy.stats import wilcoxon
from qlm import capabilities as C
from qlm import graph as G

ap = argparse.ArgumentParser(); ap.add_argument("--runs", type=int, default=16); ap.add_argument("--maxarg", type=int, default=12)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lib", default=os.path.expanduser("~/chris-source/qlm/crates/qlm-synth/tests/fixtures/curriculum001-library.json"))
A = ap.parse_args()
TB = dict(result_bits=4096, work_bits=8192, store_bits=1 << 16, trace_bits=1 << 26)
IB = dict(max_operands=8, max_bindings=256, result_bits=4096, work_bits=8192)


def parse(instr):
    p = instr.split()
    return (p[0], p[1], p[2], p[3], p[4]) if p[0] == "APPLY" else (p[0], None, None, None, None)


def trace_feats(instr, k=None):
    ins = [i for i in instr if i[0] != "HALT"][:k]; f = []
    for t, i in enumerate(ins):
        f.append("op:" + (i[1] or i[0]))
        if i[0] == "APPLY":
            f += [r for r, c in (("rel:d=a", i[2] == i[3]), ("rel:d=b", i[2] == i[4]), ("rel:a=b", i[3] == i[4])) if c]
        if t and ins[t - 1] == i:
            f.append("rep:same")
        if t and ins[t - 1][2] == i[2]:
            f.append("rep:dest")
        if t:
            f.append(f"seq:{ins[t - 1][1] or ins[t - 1][0]}>{i[1] or i[0]}")
    f.append(f"len:{min(len(ins), 8)}")
    return f


def input_feats(args):
    f = [f"n:{len(args)}"]
    for a in range(len(args)):
        f.append(f"in{a}:zero" if args[a] == 0 else f"in{a}:pos")
        for b in range(a + 1, len(args)):
            f.append(f"in{a}{b}:" + ("eq" if args[a] == args[b] else "lt" if args[a] < args[b] else "gt"))
    return f


def operand_extra(g, args):
    """Index-free value relations of each input node, as binding features."""
    nodes = g.nodes_of("quantity"); ex = {}
    for n, v in zip(nodes, args):
        ex[n] = (["v:zero"] if v == 0 else []) + (["v:max"] if v == max(args) else []) + (["v:min"] if v == min(args) else [])
    return ex


def problem(args):
    g = G.Graph.typed(max_nodes=512, max_edges=1024, max_dense_values=0)
    for v in args:
        n = g.add_node("quantity", mode="observed", op="record"); g.set_attr(n, "value", int(v))
    return g, g.add_node("goal", mode="observed", op="question")


def all_candidates(caps, args, bind):
    g, goal = problem(args)
    return C.invoke_step(g, goal, caps, [0.0] * len(caps), bind, C.operands(g, operand_extra(g, args)),
                         top_caps=len(caps), write=False, **IB), g


if __name__ == "__main__":
    lib = json.load(open(A.lib))["capabilities"]; rng = np.random.default_rng(A.seed)
    runs = {}
    for name, cap in sorted(lib.items()):
        op = cap["operation"]; k = len(op["interface"]["inputs"]); rs = []; seen = set()
        for _ in range(A.runs * 4):
            args = tuple(int(x) for x in rng.integers(0, A.maxarg + 1, k))
            if args in seen:
                continue
            seen.add(args)
            try:
                t = C.trace_call(json.dumps(op), list(args), 1 << 16, **TB)
            except Exception:
                break
            if t["status"] == "halted":
                rs.append({"args": list(args), "result": int(t["results"][0]), "instr": [parse(r["instr"]) for r in t["records"]]})
            if len(rs) == A.runs:
                break
        if rs:
            runs[name] = rs
    names = sorted(runs)
    allcaps = [C.Invocable(json.dumps(lib[n]["operation"]), name=n, domain="non_negative_integers", work=1 << 16, store_bits=1 << 16)
               for n in names]
    empty_bind = C.BindTable(0.5)
    # per run: which library capabilities (and which bindings) reproduce the result (the cycle executes them all)
    reach = {}
    for n in names:
        for ri, r in enumerate(runs[n]):
            cands, g = all_candidates(allcaps, r["args"], empty_bind)
            qn = g.nodes_of("quantity"); slot = {node: i for i, node in enumerate(qn)}
            reach[(n, ri)] = [(c["cap"], tuple(slot[o] for o in c["operands"])) for c in cands
                              if c["value"] == r["result"] and names[c["cap"]] != n]
    # EXPLAINS: a (capability, binding by input position) reproducing the result on EVERY run of the program
    # (functional equivalence on the sample), not by coincidence on one run
    explains = {n: set.intersection(*[set(reach[(n, i)]) for i in range(len(runs[n]))]) if runs[n] else set() for n in names}
    print(f"{len(names)} programs, {sum(len(v) for v in runs.values())} runs; ORACLE (one invocation, any other capability) "
          f"reaches {np.mean([bool(v) for v in reach.values()]):.3f} of runs", flush=True)
    out = {"programs": names, "oracle_by_program": {n: float(bool(explains[n])) for n in names},
           "coincidental_reach": {n: float(np.mean([bool(reach[(n, i)]) for i in range(len(runs[n]))])) for n in names},
           "explains": {n: sorted([f"{names[c]}{list(b)}" for c, b in explains[n]]) for n in names}}
    print("explained programs: " + "; ".join(f"{n} <- {', '.join(out['explains'][n][:3])}" for n in names if explains[n]), flush=True)
    arms = ("TRACE", "PREFIX2", "INPUTS", "UNIFORM")
    per = {a: {} for a in arms}
    for held in names:
        lib_idx = [i for i, n in enumerate(names) if n != held]; caps = [allcaps[i] for i in lib_idx]; pos = {c: j for j, c in enumerate(lib_idx)}
        keys = {a: C.CountedKeys(len(caps), 0.5) for a in ("TRACE", "PREFIX2", "INPUTS")}; bind = C.BindTable(0.5)
        for n in names:
            if n == held:
                continue
            for ri, r in enumerate(runs[n]):
                g, _ = problem(r["args"]); ops = dict(C.operands(g, operand_extra(g, r["args"]))); qn = g.nodes_of("quantity")
                for c, operands in explains[n]:
                    if c not in pos:
                        continue
                    j = pos[c]
                    keys["TRACE"].count(j, trace_feats(r["instr"]) + input_feats(r["args"]))
                    keys["PREFIX2"].count(j, trace_feats(r["instr"], 2) + input_feats(r["args"]))
                    keys["INPUTS"].count(j, input_feats(r["args"]))
                    for slot, idx in enumerate(operands):
                        bind.count(j, len(operands), slot, ops[qn[idx]])
        acc = {a: [] for a in arms}
        for ri, r in enumerate(runs[held]):
            for a in arms:
                if a == "UNIFORM":
                    addr = [0.0] * len(caps)
                else:
                    f = {"TRACE": trace_feats(r["instr"]) + input_feats(r["args"]), "PREFIX2": trace_feats(r["instr"], 2) + input_feats(r["args"]),
                         "INPUTS": input_feats(r["args"])}[a]
                    addr = list(keys[a].log_posterior(f))
                g, goal = problem(r["args"])
                c = C.invoke_step(g, goal, caps, addr, bind, C.operands(g, operand_extra(g, r["args"])), top_caps=4, **IB)
                qn = g.nodes_of("quantity"); slot = {node: i for i, node in enumerate(qn)}
                acc[a].append(bool(c) and (lib_idx[c[0]["cap"]], tuple(slot.get(o, -1) for o in c[0]["operands"])) in explains[held])
        for a in arms:
            per[a][held] = float(np.mean(acc[a]))
        print(f"{held:24s} oracle {out['oracle_by_program'][held]:.2f} " + " ".join(f"{a} {per[a][held]:.2f}" for a in arms), flush=True)
    reachable = [n for n in names if out["oracle_by_program"][n] > 0]
    out["per_program"] = per; out["reachable"] = reachable
    print(f"reachable programs: {len(reachable)} / {len(names)}; mean over them: oracle "
          f"{np.mean([out['oracle_by_program'][n] for n in reachable]):.3f} " +
          " ".join(f"{a} {np.mean([per[a][n] for n in reachable]):.3f}" for a in arms), flush=True)
    out["paired"] = {}
    for a, b in (("TRACE", "UNIFORM"), ("TRACE", "INPUTS"), ("PREFIX2", "INPUTS"), ("INPUTS", "UNIFORM")):
        d = np.array([per[a][n] - per[b][n] for n in reachable]); nz = d[d != 0]
        p = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else None
        out["paired"][f"{a}-{b}"] = {"mean": float(d.mean()), "sem": float(d.std(ddof=1) / np.sqrt(len(d))), "w": int((d > 0).sum()),
                                     "t": int((d == 0).sum()), "l": int((d < 0).sum()), "p": p}
        print(f"  {a} - {b}: {d.mean():+.3f} ± {d.std(ddof=1) / np.sqrt(len(d)):.3f} over {len(d)} programs "
              f"(w/t/l {(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}, Wilcoxon p {p})", flush=True)
    os.makedirs(os.environ.get("GP_OUT", "runs/graphpre"), exist_ok=True)
    json.dump(out, open(os.path.join(os.environ.get("GP_OUT", "runs/graphpre"), "trace-invoke.json"), "w"), indent=1)
