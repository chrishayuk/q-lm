"""The clean DV3 lineage (dv3c): recipe, code identity, input hashes and optimisation records, in one file.

Writes docs/tables/explore/bnd005-dv3c-lineage.json. Run from the q-lm-arch root after the refit:
    python3 runs/explore/bnd005-dv3c-lineage.manifest.py
"""
import hashlib
import json
import os
import subprocess

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def rec(name):
    p = f"docs/tables/explore/bnd005-{name}.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return {k: d.get(k) for k in ("dev_bits", "start_dev_bits", "stage", "from", "groups", "train_slice", "train_sentences",
                                  "best_iter", "iterations", "complete", "stop", "seconds", "lambda", "win", "int")}

git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
CODE = ["v6/bnd005.py", "v6/gen003.py", "v6/hist.py", "v6/block2.py", "v6/pread.py", "v6/core.py",
        "runs/explore/bnd005-dv3c-int.make.py"]
DATA = ["data/ts/train.txt", "data/ts/train.txt.story", "data/ts/dev.txt", "data/ts/dev.txt.story",
        "data/ts/embed-100000-svd-64.npz", "runs/explore/bnd002-PQC@H2xLR-w3.npy", "runs/explore/bnd001-PREV@H2xLR.npy",
        "runs/explore/blk001-norm.npz", "runs/explore/blk001-INT.npy"]
STATES = ["runs/explore/bnd005-dv3c.npz", "runs/explore/bnd005-dv3c-int.npz", "runs/explore/bnd005-dv3c-ro100k.npz",
          "runs/explore/bnd005-dv3.npz", "runs/explore/bnd005-dv3-ro100k.npz"]
SO = os.path.expanduser("~/chris-source/qlm/target/pyrepr/qlm.so")

out = {
    "what": "QLM-BND-005 clean lineage: the story read refitted without credit through INT and the readout (class B "
            "throughout), replacing dv3 (class C: read fitted through INT and the readout). dv3 is preserved as historical.",
    "credit": {
        "dv3c": "read groups Q,K,U,beta,M fitted through the frozen readout only (--no-int): class B (transitional)",
        "dv3c-int": "dv3c's read + blk001-INT unchanged (INT was fitted on the base states, class B); no fitting",
        "dv3c-ro100k": "readout W refitted at fixed states (convex, its own objective): class A",
    },
    "commands (q-lm-arch root; QEXP_LOG=- HF_DATASETS_OFFLINE=1; each bounded with perl alarm)": [
        "python3 v6/bnd005.py fit dv3c --groups Q,K,U,beta,M --pqc runs/explore/bnd002-PQC@H2xLR-w3.npy --slice 30000:60000 --no-int",
        "python3 runs/explore/bnd005-dv3c-int.make.py",
        "python3 v6/bnd005.py refit dv3c-ro100k --from runs/explore/bnd005-dv3c-int.npz --slice 0:100000 --minutes 75",
    ],
    "matched reference": {
        "dv3": "same fit settings with INT downstream (class C)",
        "dv3-ro100k": "python3 v6/bnd005.py refit dv3-ro100k --from runs/explore/bnd005-dv3.npz --slice 0:100000 "
                      "(the overnight report omits --slice; its continuation dv3-ro100k-c records --slice 0:100000; "
                      "the default 0:30000 cannot give ~100k)",
    },
    "training allocation": {
        "read fit": "TinyStories train sentences 30000:60000 (disjoint from the readout's and INT's 0:30000)",
        "readout refit": "train sentences 0:100000",
        "dev": "data/ts/dev.txt (disjoint from train); select and confirm sets untouched",
    },
    "notes": [
        "bnd005-dv3c.json carries the script's static note 'fitted WITH the INT block'; its 'int': false field is the record.",
        "Superseded attempts (logs kept): dv3c-ro30k-aborted (30k sentences, stopped), dv3c-ro100k-nro-crashed "
        "(GEN003_NRO=100000 is the gen003 value-fit allocation, not bnd005's; shape error, no result).",
        "The refit ran on a shared, saturated machine; compare iterations, not seconds.",
        "Attempt 3 (2026-12-08 09:28, --slice 0:100000 --minutes 75, alarm 5400 s): the 100k frame took ~50 min to build "
        "under load; killed by the alarm (exit 142) before the first budget check, so no state was saved. Rerun on a "
        "quiet machine with --minutes 110 and an alarm above it (dv3-ro100k: 148 iterations in 6,235 s on 13 cores).",
    ],
    "code": {"repo": "q-lm-arch", "revision": git("rev-parse", "HEAD"),
             "modified": git("status", "--porcelain", "--", *CODE).splitlines(),
             "sha256": {p: sha(p) for p in CODE if os.path.exists(p)}},
    "engine": {"extension": "qlm.AttentionStep via the qlm checkout's target/pyrepr/qlm.so (parity-checked at run start)",
               "sha256": sha(SO) if os.path.exists(SO) else None},
    "inputs sha256": {p: sha(p) for p in DATA if os.path.exists(p)},
    "states sha256": {p: sha(p) for p in STATES if os.path.exists(p)},
    "records": {n: rec(n) for n in ("dv3", "dv3c", "dv3c-int", "dv3-ro100k", "dv3c-ro100k")},
}
json.dump(out, open("docs/tables/explore/bnd005-dv3c-lineage.json", "w"), indent=1)
print(json.dumps(out["records"], indent=1))
