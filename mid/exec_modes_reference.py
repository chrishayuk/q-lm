"""REFERENCE implementation of labelled execution, kept only to qualify the engine (parity: mid/test_exec_modes_parity.py,
and the fixture mid/export_rust_modes.py writes for the engine's own parity test). Experiments use mid/exec_modes.py, which
wraps the engine (qlm.capabilities.ModeExecutor); nothing on an experiment path imports this module.

Execution with every call LABELLED by how its value was obtained (MID exec-limits-001).

Modes:
  supplied           an engine primitive (ADD, SUB): never learned, always exact.
  acquired           the learner's own program ran and halted inside a step contract. `beyond_own_contract` counts the calls
                     that needed more than the capability's OWN contract (possible only when the caller passes a wider one).
  verified           a native operation substituted for an acquired program whose equality with it is machine-checked: the
                     proof is registered for THIS capability identity and the arguments lie in the theorem's domain.
  unverified-native  a native operation substituted with no proof (at most agreement on some grid).
A value is never substituted silently: the caller passes `order`, the modes to try in turn. The default, ("supplied",
"acquired"), substitutes nothing; a call no named mode can serve is REFUSED (None) and counted.

    ex = ReferenceExecutor(lib, order=("supplied", "verified", "acquired"), native=NATIVE, proofs=PROOFS)
    v = ex.call("mul", 12, 30);  ex.report()
    QLM_SYNTH=<engine binary> python3 mid/exec_modes_reference.py        # self-test
"""
import collections, sys

MODES = ("supplied", "acquired", "verified", "unverified-native")
SUPPLIED = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y}                # the engine's ADD and SUB
NATIVE = {"mul": lambda x, y: x * y, "absdiff": lambda x, y: abs(x - y), "max2": lambda x, y: max(x, y),
          "rem": lambda x, y: x % abs(y) if y else None,          # Euclidean, as the engine's MOD (until 2026-12-06: refused x < 0 and y < 0)
          "tri": lambda n: n * (n + 1) // 2}
# capability identity -> (native name, domain of the theorem, where it is proved). Only identities listed here can be `verified`.
# a4e11056...: the multiplication acquired for GROUND-001 (address001.build, seed 100); docs/mid/tables/exec001/GroundMul.lean.
PROOFS = {"a4e11056b50f2499cc61a6799bdedde124a686729e5bdede15a84c0f9a18a9b6":
          ("mul", lambda x, y: x >= 0, "docs/mid/tables/exec001/GroundMul.lean: Acq.ground_mul_answer (n natural, k any integer, fuel 2n + 2)")}


def contract(steps, args):
    return min(steps["base"] + steps["per_unit"] * sum(map(abs, args)), steps["max"])


class ReferenceExecutor:
    def __init__(self, capabilities, order=("supplied", "acquired"), native=None, proofs=None, steps=None, execute=None, memory=()):
        """capabilities: name -> capability as address001.build returns it; steps: a contract replacing each capability's own
        (None: its own); native, proofs: used only if `order` names `unverified-native` or `verified`."""
        assert order and all(m in MODES for m in order), order
        assert "verified" not in order or proofs is not None, "verified needs a proof registry"
        assert not ({"verified", "unverified-native"} & set(order)) or native, "substitution needs the native operations"
        if execute is None:
            import merge001
            execute = merge001.execute
        self.caps, self.order, self.native, self.proofs, self.steps, self.execute, self.memory = capabilities, tuple(order), native or {}, proofs or {}, steps, execute, list(memory)
        self.memo, self.calls, self.distinct = {}, collections.Counter(), collections.Counter()
        self.acquired_steps, self.max_steps, self.beyond = 0, 0, 0

    def _acquired(self, name, args):
        c = self.caps.get(name)
        if c is None:
            return None
        i, work = c["op"]["interface"], [0]
        own = contract(i["steps"], args)
        allow = own if self.steps is None else contract(self.steps, args)
        v = self.execute(dict(c["op"], out=i["output"]), list(zip(i["inputs"], args)), self.memory if i["memory"] == "read_only" else [], allow, work)
        self.acquired_steps += min(work[0], allow)
        if v is None:
            return None
        self.max_steps = max(self.max_steps, work[0])
        return v, work[0] >= own                      # a halt at step s needs an allowance above s

    def _one(self, name, args):
        for mode in self.order:
            if mode == "supplied" and name in SUPPLIED:
                return mode, SUPPLIED[name](*args), False
            if mode == "acquired":
                r = self._acquired(name, args)
                if r is not None:
                    return mode, r[0], r[1]
            if mode == "verified" and name in self.caps and self.caps[name]["id"] in self.proofs:
                nat, domain, _ = self.proofs[self.caps[name]["id"]]
                if domain(*args):
                    return mode, self.native[nat](*args), False
            if mode == "unverified-native" and name in self.native:
                v = self.native[name](*args)
                if v is not None:
                    return mode, v, False
        return "refused", None, False

    def call(self, name, *args):
        key = (name, args)
        if key not in self.memo:
            self.memo[key] = self._one(name, args)
            self.distinct[self.memo[key][0]] += 1
            self.beyond += self.memo[key][2]
        mode, v, _ = self.memo[key]
        self.calls[mode] += 1
        return v

    def report(self):
        n = sum(self.calls.values())
        return dict(order=list(self.order), contract=self.steps or "own", calls=dict(self.calls), distinct=dict(self.distinct),
                    share={m: round(c / n, 4) for m, c in self.calls.items()} if n else {}, acquired_steps_executed=self.acquired_steps,
                    acquired_max_steps=self.max_steps, distinct_beyond_own_contract=self.beyond)

    def audit(self, limit=200):
        """Re-runs substituted calls (the first `limit` of them) by the acquired program under a wide allowance: (checked, disagreeing calls)."""
        wide, bad, n = ReferenceExecutor(self.caps, steps=dict(base=64, per_unit=64, max=1 << 26), execute=self.execute, memory=self.memory), [], 0
        for (name, args), (mode, v, _) in self.memo.items():
            if mode in ("verified", "unverified-native") and n < limit:
                n += 1
                w = wide.call(name, *args)
                if w != v:
                    bad.append((name, args, v, w))
        return n, bad


def selftest():
    import threading
    import address001 as A
    lib = {c["name"]: c for c in A.build(100, ["mul", "max2", "absdiff", "rem"], dict(libraries=[]), threading.Lock())}
    ex = ReferenceExecutor(lib)
    assert ex.call("add", 3, 4) == 7 and ex.call("mul", 6, 7) == 42 and ex.call("rem", 17, 5) == 2 and ex.call("max2", 3, 9) == 9
    assert ex.call("mul", 9000, 2) is None, "outside the contract and no substitution named: refused"
    assert ex.call("tri", 4) is None, "no such capability, not substituted"
    r = ex.report()
    assert r["calls"] == {"supplied": 1, "acquired": 3, "refused": 2}, r
    nat = ReferenceExecutor(lib, order=("supplied", "acquired", "unverified-native"), native=NATIVE)
    assert nat.call("mul", 9000, 2) == 18000 and nat.call("mul", 6, 7) == 42 and nat.report()["calls"] == {"unverified-native": 1, "acquired": 1}
    assert nat.audit() == (1, []), "the acquired program agrees under a wide allowance"
    wide = ReferenceExecutor(lib, steps=dict(base=6, per_unit=4, max=1 << 20))
    assert wide.call("mul", 9000, 2) == 18000 and wide.report()["distinct_beyond_own_contract"] == 1
    fake = {lib["mul"]["id"]: ("mul", lambda x, y: x >= 0, "selftest")}
    ver = ReferenceExecutor(lib, order=("supplied", "verified", "acquired"), native=NATIVE, proofs=fake)
    assert ver.call("mul", 6, 7) == 42 and ver.call("max2", 6, 7) == 7 and ver.report()["calls"] == {"verified": 1, "acquired": 1}
    for bad in (dict(order=("supplied", "unverified-native")), dict(order=("verified",), native=NATIVE), dict(order=("native",))):
        try:
            ReferenceExecutor(lib, **bad)
            raise SystemExit(f"accepted {bad}")
        except AssertionError:
            pass
    print("exec_modes_reference self-test ok", r)


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    selftest()
