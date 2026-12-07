"""INTEG-002 combined model: the frozen pre-trained model (cand-cr1-em, unchanged files) with every quantity derivation
of its operation read executed by the frozen mid-trained capability library through the engine bridge
(v6/integ/integ_bridge.py). The pre-trained selector and gate are unchanged; only the executor is swapped (numop.apply,
which the read calls for every derivation). A call the acquired capability refuses yields no candidate (no native
fallback). Every executed call is logged per session for traces.
    loader: v6/integ/backend.py:load   spec: {"integ": true, "base_spec": ".../cr1-em.json"}"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numop  # noqa: E402
from integ_bridge import Library  # noqa: E402

LIB = None
TRACE = []


def acquired_apply(op, a, b):
    return LIB.apply(op, a, b, TRACE)


def load(spec_path):
    global LIB
    import lamdev as LD
    spec = json.load(open(spec_path))
    LIB = Library()
    numop.apply = acquired_apply  # the read's executor becomes the acquired library
    be = LD.load(spec["base_spec"])
    be.checkpoint_id = "integ(acquired:lib-c001)+" + be.checkpoint_id
    be.library = LIB
    return be
