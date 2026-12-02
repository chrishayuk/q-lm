"""QLM-CONTEXT-001 (docs/qlm-context-001-protocol.md), stage 1: frozen read-budget and
prefix-window diagnostics on the qualified F1 checkpoints. Nothing is trained: representations,
addressing and readout are the checkpoint's; only the routing rule's budget or window changes.

    <qlm venv python> -E -P -u v6/context001.py SIZE      # 1k | 10k | 100k
Prototype status: experiment harness; CONTEXT-001 stage 1: read budget and prefix window (qlm-block::route,
attention); uses qlm-block::model.
"""
import json, sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
import qexp  # noqa: E402

SIZE = sys.argv[1]
e = qexp.Exp(SIZE, f"context001-{SIZE}")
base = qexp.qlm.BlockModel(f"ckpt/fblock-F1-{SIZE}")
e.log(f"=== CONTEXT-001 stage 1 (frozen) {SIZE}; {base.id}; engine {qexp.qlm.__file__}")
ARMS = {f"top{k}": dict(top=k) for k in (1, 4, 8, 16)} | {"top-all": dict(top=-1)} | {f"window{w}": dict(window=w) for w in (4, 8, 16)}
out = {"size": SIZE, "checkpoint": base.id, "arms": {}}
tok = {}
for name, kw in ARMS.items():
    m = base.with_reads(**kw)
    tok[name], reads = e.score(m)
    fitb = e.bits(m, e.fit)
    out["arms"][name] = {"setting": kw, "reads": m.reads(), "select": e.breakdown(tok[name]), "dev_fit_bits": fitb, "read_stats": reads}
    e.log(f"{name:9s} select {tok[name].mean():.4f}  dev0-999 {fitb:.4f}  reads/pos {reads['reads']:.2f} mass {reads['mass']:.3f}  "
          f"by pos {json.dumps({g: round(v['reads'], 2) for g, v in reads['by_group'].items()})}")
assert abs(tok["top4"].mean() - out["arms"]["top4"]["select"]["bits"]) < 1e-12
out["contrasts"] = {f"{k} - top4": e.contrast(tok[k], tok["top4"]) for k in ARMS if k != "top4"}
for k, c in out["contrasts"].items():
    e.log(f"{k:16s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] counts {c['counts']}  "
          f"pos 0-1 {c['by_group']['pos 0-1']:+.3f} 2-4 {c['by_group']['pos 2-4']:+.3f} 5-9 {c['by_group']['pos 5-9']:+.3f} 10+ {c['by_group']['pos 10+']:+.3f}")
json.dump(out, open(f"docs/tables/context001-{SIZE}.json", "w"), indent=1)
e.log(f"written docs/tables/context001-{SIZE}.json")
