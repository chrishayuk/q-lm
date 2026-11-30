"""Launch gate for ATTENTION-SCALE-001: ATTENTION-LEARN-003 must have completed, admissible results."""
import json, sys
r = json.load(open("docs/tables/attnlearn3-10k.json"))
ok = True
for arm in ("B", "BC"):
    a = r["arms"].get(arm, {})
    ch = a.get("chosen_round")
    adm = ch is not None and all(o in ("early stopping", "convergence") for rd in a["rounds"][:ch] for o in rd["outcomes"])
    print(f"{arm}: chosen round {ch}, admissible {adm}")
    ok &= adm
ok &= all(k in r.get("contrasts", {}) for k in ("B - P", "CP - B", "BC - B"))
print("gate", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
