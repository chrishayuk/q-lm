"""GROUND-REPR-001 diagnostic arms: one 64-column block of a checkpoint's state at a time. ground004.py itself is unchanged (its hash is
part of the round 2 freeze); this adds `<checkpoint>:roles` (columns 128-191, the role block) beside ground004's `<checkpoint>:read`
(columns 64-127, the attention's weighted read). Columns 0-63 are the token's input embedding (the `emb` arm).
    same command line and environment as ground004.py"""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ground004 as R

for c in ("ctx0", "fr", "h2xl"):
    name = c + ":roles"
    R.BASE[name] = R.BASE[c]
    R.REPS[name] = ((name,), ("match",))
    R.REPS[name + "+words"] = ((name,), ("words", "match"))
_base = R.base


def base(name):
    if name.endswith(":roles") and name not in R._bases:
        b = R.V.Base(R.CKPT[R.BASE[name][0]])
        full = b.states
        b.states = lambda toks, full=full: full(toks)[:, 128:192]
        R._bases[name] = b
    return _base(name)


R.base = base
R.main()
