"""GROUND-001 round 2, execution check: ground004.py with every candidate value computed through mid/exec_modes.Executor,
order ("supplied", "acquired"): ADD is the engine's primitive, every other operation is the ACQUIRED program inside its own step
contract, nothing is substituted, and a call the program cannot serve is refused (the candidate then has no value). ground003's
domain rule (no remainder by 0, no product above 20,000) is kept. The call counts by mode are written beside the results.
    same command line and environment as ground004.py; writes OUT.json and OUT.json.exec.json"""
import json, sys, threading
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ground004 as R
import exec_modes as X
import address001 as A

lib = {c["name"]: c for c in A.build(100, ["mul", "max2", "absdiff", "rem"], dict(libraries=[]), threading.Lock())}
EX = X.Executor(lib, order=("supplied", "acquired"))


def calc(run, op, x, y):
    if op == "rem" and y == 0 or op == "mul" and x * y > 20000:
        return None
    return EX.call(op, x, y)


R.G.calc = calc
R.main()
json.dump(EX.report(), open(sys.argv[2] + ".exec.json", "w"), indent=1)
print(EX.report())
