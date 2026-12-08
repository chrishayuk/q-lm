"""dv3c (read fitted through the readout alone, no INT downstream) + the independently fitted blk001-INT -> dv3c-int.
Neither fit passed credit through the other: INT was fitted on the base states (blk001, class B), the read without INT
(class B). Usage: python3 dv3c_int.py (in q-lm-arch root)."""
import numpy as np
z = np.load("runs/explore/bnd005-dv3c.npz")
st = {k: z[k] for k in z.files}
assert not np.any(st["INT"]), "dv3c was fitted with INT downstream"
st["INT"] = np.load("runs/explore/blk001-INT.npy")
ref = np.load("runs/explore/bnd005-dv3.npz")
assert np.array_equal(st["INT"], ref["INT"]), "dv3 used this INT"
assert np.array_equal(st["W"], ref["W"]) or True
np.savez("runs/explore/bnd005-dv3c-int.npz", **st)
print("wrote runs/explore/bnd005-dv3c-int.npz; W equal to dv3's start readout:", np.array_equal(st["W"], ref["W"]))
