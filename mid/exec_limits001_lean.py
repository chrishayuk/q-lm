"""MID exec-limits-001: writes the multiplication capability that GROUND-001 uses (address001.build, seed 100) as a Lean definition
under gen_lean.py's generic semantics, with executions guarded against the Python executor, followed by the proof that it multiplies.

The semantics has no failing transition, and this program has one (a cell that is None). Convention, applied by this script: a
TRAP node is appended (a LOAD from the empty memory, which has no value, so the run is `none`), every None cell points to it, and
HALT becomes index k + 1. For a program that reads no memory this is the engine's meaning exactly.
    QLM_SYNTH=<engine binary> python3 mid/exec_limits001_lean.py OUT.lean && lean OUT.lean
"""
import random, sys, threading
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import address001 as A
M = A.M
HEADER = open(__file__.rsplit("/", 1)[0] + "/gen_lean.py").read().split("HEADER = '''", 1)[1].split("'''", 1)[0]
OPS = {"ADD": ".add", "SUB": ".sub", "LOAD": ".load"}
PROOF = '''
/-- From ANY registers with R1 = n (a natural number), R3 = 0, R4 = 1 and at least 2n + 2 actions, the program halts with
R0 = R0 + n * R2. The failing cell (node 1, R1 < 0) is never taken. -/
theorem ground_mul_correct (n : Nat) :
    ∀ (R : Nat → Int) (fuel : Nat), R 1 = n → R 3 = 0 → R 4 = 1 → 2 * n + 2 ≤ fuel →
      (run NAME [] fuel 0 R).map (· 0) = some (R 0 + n * R 2) := by
  induction n with
  | zero =>
    intro R fuel h1 h3 h4 hf
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 2 := ⟨fuel - 2, by omega⟩
    simp [run, NAME, eval, upd, h1, h3, h4]
  | succ m ih =>
    intro R fuel h1 h3 h4 hf
    obtain ⟨g, rfl⟩ : ∃ g, fuel = g + 2 := ⟨fuel - 2, by omega⟩
    by_cases h0 : m = 0
    · subst h0
      obtain ⟨g', rfl⟩ : ∃ g', g = g' + 1 := ⟨g - 1, by omega⟩
      simp [run, NAME, eval, upd, h1, h3, h4]
    · have hnn : ¬ ((m : Int) < 0) := by omega
      have hstep : run NAME [] (g + 2) 0 R =
          run NAME [] g 0 (upd (upd R 1 (m : Int)) 0 (R 0 + R 2)) := by
        simp [run, NAME, eval, upd, h1, h3, h4, hnn, h0]
      rw [hstep, ih _ g (by simp [upd]) (by simp [upd, h3]) (by simp [upd, h4]) (by omega)]
      simp [upd]
      push_cast
      rw [Int.add_mul, Int.one_mul]
      omega

/-- From the capability's start state (inputs R1 = n, R2 = k), its answer is n * k, for every natural n and every integer k. -/
theorem ground_mul_answer (n : Nat) (k : Int) :
    answer NAME 3 [] (2 * n + 2) [(1, (n : Int)), (2, k)] = some ((n : Int) * k) := by
  unfold answer
  rw [ground_mul_correct n _ _ (by simp [init]) (by simp [init]) (by simp [init]) (Nat.le_refl _)]
  simp [init]

#print axioms ground_mul_answer
end Acq
'''


def main():
    cap = A.build(100, ["mul"], dict(libraries=[]), threading.Lock())[0]
    op, k = cap["op"], len(cap["op"]["nodes"])
    assert op["frame"]["data"] == 3 and not op["operations"] and op["interface"]["memory"] == "none", op["frame"]
    cell = lambda t: k if t is None else k + 1 if t == k else t
    name = "g001_mul_" + cap["id"][:12]
    nodes = [f"⟨{OPS[o]}, {d}, {a}, {b}, {p}, {q}, {cell(c[0])}, {cell(c[1])}, {cell(c[2])}⟩" for o, d, a, b, p, q, c in op["nodes"]]
    nodes.append(f"⟨.load, 0, 3, 3, 3, 3, {k}, {k}, {k}⟩")
    parts = [HEADER, f"\n/-- capability {cap['id']} (address001.build seed 100, `mul`): {op['nodes']}; node {k} is the trap. -/\ndef {name} : List Node :=\n  [" + ",\n   ".join(nodes) + "]\n"]
    r = random.Random("exec001:guard")
    for j in range(60):
        x, y = (r.randint(-3, -1), r.randint(0, 9)) if j % 10 == 9 else (r.randint(0, 40), r.randint(-9, 60))
        budget = 2 * abs(x) + 8
        v = M.execute(dict(op, out=0), [(1, x), (2, y)], [], budget, [0])
        want = "none" if v is None else f"some {'(%d)' % v if v < 0 else v}"
        f = lambda z: f"({z})" if z < 0 else str(z)
        parts.append(f"#guard answer {name} 3 [] {budget} [(1, {f(x)}), (2, {f(y)})] == {want}\n")
    parts.append(PROOF.replace("NAME", name))
    open(sys.argv[1], "w").write("".join(parts))
    print(name, cap["id"])


main()
