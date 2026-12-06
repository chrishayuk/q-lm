"""Tables for ground004.py outputs: mean over held-out authors (and seeds), with the lowest and highest author for two-operation answers.
    python3 mid/ground004_tables.py FILE.json [FILE.json ...]"""
import json, sys
import numpy as np

rows = []
for f in sys.argv[1:]:
    rows += json.load(open(f))["rows"]
keys = sorted({(r["rep"], r["kind"], r["lam_b"]) for r in rows}, key=lambda k: (k[1], k[0], k[2]))
mean = lambda rs, k: float(np.mean([r[k] for r in rs if r[k] is not None]))
print("| representation | learner | lam_b | one: answer / expression | two: answer / expression | two-op answer by author (low to high) | second operation | binding, operations given | fit s | parameters |")
print("|---|---|---|---|---|---|---|---|---|---|")
for rep, kind, lb in keys:
    rs = [r for r in rows if (r["rep"], r["kind"], r["lam_b"]) == (rep, kind, lb)]
    held = sorted({r["held"] for r in rs})
    by = sorted(mean([r for r in rs if r["held"] == h], "double") for h in held)
    spread = " ".join(f"{x:.3f}" for x in by) if len(by) > 1 else ""
    print(f"| {rep} | {kind} | {lb:g} | {mean(rs, 'single'):.3f} / {mean(rs, 'expr_single'):.3f} | {mean(rs, 'double'):.3f} / {mean(rs, 'expr_double'):.3f} | {spread} | {mean(rs, 'op2_double'):.3f} | "
          f"{mean(rs, 'bind_given_ops'):.3f} | {mean(rs, 'fit_secs'):.0f} | {int(np.mean([r['params'] for r in rs]))} |")
