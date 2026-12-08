"""Execution with every call LABELLED by how its value was obtained (MID exec-limits-001): a thin wrapper over the engine's
labelled execution (qlm-program `modes`, bound as qlm.capabilities.ModeExecutor). Serving, refusal, memoisation, step
accounting and the audit are the engine's; this module only translates the harness's capabilities and tables.

Modes (the engine's EXECUTION_MODES, one vocabulary with the working graph's provenance):
  supplied           an engine primitive (ADD, SUB): never learned, always exact.
  acquired           the learner's own program ran and halted inside a step contract. `beyond_own_contract` counts the calls
                     that needed more than the capability's OWN contract (possible only when the caller passes a wider one).
  verified           a native ALU primitive substituted for an acquired program whose equality with it is machine-checked: the
                     proof is registered for THIS capability identity and the arguments lie in the theorem's domain.
  unverified-native  a native ALU primitive substituted with no proof (at most agreement on some grid).
A value is never substituted silently: the caller passes `order`, the modes to try in turn. The default, ("supplied",
"acquired"), substitutes nothing; a call no named mode can serve is REFUSED (None) and counted.

A native stand-in is an ALU primitive (NATIVE_OPS). A name with no ALU primitive (absdiff, max2, tri) cannot be served
natively: it is served by its acquired program or refused. NATIVE and SUPPLIED are value tables for measurement columns
(e.g. exec_limits001's `native`); the engine never calls them, and only their KEYS matter when passed as `native=`.
The independent Python implementation this replaced is mid/exec_modes_reference.py, used only to qualify the engine
(mid/test_exec_modes_parity.py).

    ex = Executor(lib, order=("supplied", "verified", "acquired"), native=NATIVE, proofs=PROOFS)
    v = ex.call("mul", 12, 30);  ex.report()
    QLM_ENGINE=<dir holding the qlm package> QLM_SYNTH=<engine binary> python3 mid/exec_modes.py        # self-test
"""
import collections, os, sys

if os.environ.get("QLM_ENGINE"):
    sys.path.insert(0, os.path.expanduser(os.environ["QLM_ENGINE"]))
try:
    from qlm.capabilities import EXECUTION_MODES, ModeExecutor, step_allowance
except ImportError:                                   # the standalone extension module (qlm.so)
    try:
        from qlm import EXECUTION_MODES, ModeExecutor, step_allowance
    except ImportError as e:
        import qlm
        raise ImportError(f"the engine imported ({qlm.__file__}) has no labelled execution (qlm.capabilities.ModeExecutor): "
                          "build the engine from engine/modes or later, or set QLM_ENGINE before any import of qlm") from e

MODES = tuple(EXECUTION_MODES)
assert MODES == ("supplied", "acquired", "verified", "unverified-native"), MODES
SUPPLIED_OPS = {"add": "ADD", "sub": "SUB"}                               # the engine primitives the harness declares as given
NATIVE_OPS = {"mul": "MUL", "rem": "MOD"}                                 # names whose native stand-in is an ALU primitive (MOD: Euclidean)
SUPPLIED = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y}
NATIVE = {"mul": lambda x, y: x * y, "absdiff": lambda x, y: abs(x - y), "max2": lambda x, y: max(x, y),
          "rem": lambda x, y: x % abs(y) if y else None, "tri": lambda n: n * (n + 1) // 2}
# capability identity -> (native name, domain of the theorem as one bound per argument, where it is proved). Only identities listed
# here can be `verified`. a4e11056...: the multiplication acquired for GROUND-001 (address001.build, seed 100).
PROOFS = {"a4e11056b50f2499cc61a6799bdedde124a686729e5bdede15a84c0f9a18a9b6":
          ("mul", [dict(min=0, max=None), dict(min=None, max=None)],
           "docs/mid/tables/exec001/GroundMul.lean: Acq.ground_mul_answer (n natural, k any integer, fuel 2n + 2)")}
# The harness's bounds (the engine takes every bound from its caller): ALU number limits, the store of each acquired call, the steps
# of one call (each acquired call is also bounded by its step contract), the audit's contract and the steps of one audit.
RESULT_BITS, WORK_BITS, STORE_BITS = 1 << 12, 1 << 13, 1 << 20
WORK_PER_CALL = 1 << 40
AUDIT_CONTRACT = dict(base=64, per_unit=64, max=1 << 26)
AUDIT_WORK = 1 << 46


def contract(steps, args):
    """The allowance a step contract gives a call on `args` (the engine's rule)."""
    return step_allowance(steps, list(args))


def _first(values):
    return values[0] if values is not None else None


class Executor:
    def __init__(self, capabilities, order=("supplied", "acquired"), native=None, proofs=None, steps=None, execute=None, memory=()):
        """capabilities: name -> capability as address001.build returns it (`id`, `op`, `store`); steps: a contract replacing each
        capability's own (None: its own); native (the names that may be substituted; a str value names the ALU primitive, any
        other value is ignored), proofs: used only if `order` names `unverified-native` or `verified`."""
        assert order and all(m in MODES for m in order), order
        assert "verified" not in order or proofs is not None, "verified needs a proof registry"
        assert not ({"verified", "unverified-native"} & set(order)) or native, "substitution needs the native operations"
        if execute is not None:
            raise ValueError("the engine executes; an independent executor is exec_modes_reference.ReferenceExecutor")
        if memory:
            raise NotImplementedError("memory for read-only operations is not bound through the engine's labelled execution")
        self.caps, self.order, self.steps, self.native = capabilities, tuple(order), steps, dict(native or {})
        store = {}
        for c in capabilities.values():
            store.update(c["store"])
        substitutes = bool({"verified", "unverified-native"} & set(order))
        names = list(dict.fromkeys([*SUPPLIED_OPS, *capabilities, *NATIVE, *self.native]))
        callables = [dict(name=n, supplied=SUPPLIED_OPS.get(n), acquired=capabilities[n]["id"] if n in capabilities else None,
                          native=self._native_op(n) if substitutes and n in self.native else None) for n in names]
        registry = []
        for cid, (nat, domain, source) in (proofs or {}).items():
            if callable(domain):
                raise ValueError(f"proof {cid[:12]}: state its domain as bounds (one dict(min=, max=) per argument)")
            registry.append(dict(id=cid, native=self._native_op(nat) or NATIVE_OPS.get(nat), domain=domain, source=source))
        self.engine = ModeExecutor(store, callables, list(self.order), proofs=registry, contract=steps,
                                   result_bits=RESULT_BITS, work_bits=WORK_BITS, store_bits=STORE_BITS)

    def _native_op(self, name):
        v = self.native.get(name)
        return v if isinstance(v, str) else NATIVE_OPS.get(name)

    def call(self, name, *args):
        return _first(self.engine.call(name, list(args), WORK_PER_CALL)[1])

    def _counts(self, which):
        return collections.Counter({m: n for m, n in self.engine.report()[which].items() if n})

    @property
    def calls(self):
        return self._counts("calls")

    @property
    def distinct(self):
        return self._counts("distinct")

    @property
    def memo(self):
        """(name, args) -> (mode, value, beyond own contract), for every distinct call so far, in order of first call."""
        return {(n, tuple(a)): (m, _first(v), b) for n, a, m, v, b in self.engine.served()}

    def report(self):
        r = self.engine.report()
        calls, distinct = ({m: c for m, c in r[k].items() if c} for k in ("calls", "distinct"))
        n = sum(calls.values())
        return dict(order=list(self.order), contract=self.steps or "own", calls=calls, distinct=distinct,
                    share={m: round(c / n, 4) for m, c in calls.items()} if n else {}, acquired_steps_executed=r["acquired_steps"],
                    acquired_max_steps=r["acquired_max_steps"], distinct_beyond_own_contract=r["distinct_beyond_own_contract"])

    def audit(self, limit=200):
        """Re-runs substituted calls (the first `limit` of them) by the acquired program under a wide allowance: (checked, disagreeing
        calls as (name, args, substituted value, the program's value))."""
        checked, bad = self.engine.audit(limit, AUDIT_CONTRACT, AUDIT_WORK)
        if not bad:
            return checked, []
        served, wide = self.engine.served(), Executor(self.caps, steps=AUDIT_CONTRACT)
        return checked, [(served[i][0], tuple(served[i][1]), _first(served[i][3]), wide.call(served[i][0], *served[i][1])) for i in bad]


def selftest():
    import threading
    import address001 as A
    lib = {c["name"]: c for c in A.build(100, ["mul", "max2", "absdiff", "rem"], dict(libraries=[]), threading.Lock())}
    ex = Executor(lib)
    assert ex.call("add", 3, 4) == 7 and ex.call("mul", 6, 7) == 42 and ex.call("rem", 17, 5) == 2 and ex.call("max2", 3, 9) == 9
    assert ex.call("mul", 9000, 2) is None, "outside the contract and no substitution named: refused"
    assert ex.call("tri", 4) is None, "no such capability, not substituted"
    r = ex.report()
    assert r["calls"] == {"supplied": 1, "acquired": 3, "refused": 2}, r
    nat = Executor(lib, order=("supplied", "acquired", "unverified-native"), native=NATIVE)
    assert nat.call("mul", 9000, 2) == 18000 and nat.call("mul", 6, 7) == 42 and nat.report()["calls"] == {"unverified-native": 1, "acquired": 1}
    assert nat.audit() == (1, []), "the acquired program agrees under a wide allowance"
    wide = Executor(lib, steps=dict(base=6, per_unit=4, max=1 << 20))
    assert wide.call("mul", 9000, 2) == 18000 and wide.report()["distinct_beyond_own_contract"] == 1
    fake = {lib["mul"]["id"]: ("mul", [dict(min=0, max=None), dict(min=None, max=None)], "selftest")}
    ver = Executor(lib, order=("supplied", "verified", "acquired"), native=NATIVE, proofs=fake)
    assert ver.call("mul", 6, 7) == 42 and ver.call("max2", 6, 7) == 7 and ver.report()["calls"] == {"verified": 1, "acquired": 1}
    assert contract(dict(base=6, per_unit=4, max=16384), (3, -4)) == 34
    for bad in (dict(order=("supplied", "unverified-native")), dict(order=("verified",), native=NATIVE), dict(order=("native",))):
        try:
            Executor(lib, **bad)
            raise SystemExit(f"accepted {bad}")
        except AssertionError:
            pass
    print("exec_modes self-test ok (engine)", r)


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    selftest()
