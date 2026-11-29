"""Fit FBLOCK once (v6/fblock.py's own code, executed up to the end of learning) and save it as an
immutable checkpoint (v6/ckpt.py), so experiments can share one exact base.

    <qlm venv python> -E -P -u v6/fblock_ckpt.py OUT DIR N --arm F1|F3 --embed EMB.npz --readout ml [fblock options]
"""
import os, sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import ckpt  # noqa: E402

out, argv = sys.argv[1], sys.argv[2:]
sys.argv = [os.path.join(here, "fblock.py")] + argv
src = open(os.path.join(here, "fblock.py")).read()
G = {"__name__": "fblock_ckpt", "__file__": os.path.join(here, "fblock.py")}
exec(compile(src[: src.index("t_learn = time.time()")], "fblock.py", "exec"), G)
cid = ckpt.from_fblock(G, out, argv, here)
G["log"](f"checkpoint {out}: id {cid}")
