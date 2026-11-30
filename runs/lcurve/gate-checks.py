"""LEARNING-CURVE-001 checks 2 and 3 (protocol section 2): W = 0 at 10k, d 32 must reproduce U (5.3371)
and the full BC trajectory (5.2574) within 0.005, admissibly. Exit 0 only if both pass."""
import json, sys
r = json.load(open("docs/tables/lcurve/check-10k-d32.json"))["arms"]
ok = True
for arm, ref in (("U", 5.3371), ("BC", 5.2574)):
    a = r.get(arm, {})
    got = a.get("select", {}).get("bits")
    good = a.get("complete") is True and a.get("admissible") is True and got is not None and abs(got - ref) <= 0.005
    print(f"check {arm}: {got} vs {ref} (|diff| {abs(got - ref) if got else None}); complete {a.get('complete')}, admissible {a.get('admissible')}: {'PASS' if good else 'FAIL'}")
    ok &= good
print("GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
