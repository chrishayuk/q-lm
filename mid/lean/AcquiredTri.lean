import Acquired
/-!
# The acquired triangular-number program, proved correct over its GENERATED definition

`Acq.p_c007_tri_0_none` is the program MID-COMPUTE-007 acquired from input/output examples alone
for n(n+1)/2 (seed 0, plain search, operations ADD and SUB), emitted by `mid/gen_lean.py`:

    n0: R2 := 1 + R2;   then R1 vs 0:  <: n1;  =: HALT;  >: n1
    n1: R0 := R0 + R2;  then R1 vs R2: <: n1;  =: HALT;  >: n0

Register frame (D = 3): R0 the answer, R1 = n, R2 a counter, R3 the constant 0, R4 the constant 1.
`tri_answer`: from the task's start state (input R1 = n) with 2n + 3 actions of fuel, the program
halts and twice its answer is n(n+1); that is, the answer is the n-th triangular number, for every
natural n. Stated as 2·answer to stay in integer arithmetic without division.
-/
namespace Acq

/-- Loop invariant: entering n0 with R2 = j ≥ 0 and R1 = j + d + 1, the program halts with
2·R0 = 2·R0_initial + 2(d+1)j + (d+1)(d+2), i.e. it adds (j+1) + ... + (j+d+1). -/
theorem tri_loop (d : Nat) :
    ∀ (R : Nat → Int) (fuel : Nat), R 1 = R 2 + d + 1 → 0 ≤ R 2 → R 3 = 0 → R 4 = 1 →
      2 * d + 3 ≤ fuel →
      (run p_c007_tri_0_none [] fuel 0 R).map (fun S => 2 * S 0) =
        some (2 * R 0 + 2 * ((d : Int) + 1) * R 2 + ((d : Int) + 1) * ((d : Int) + 2)) := by
  induction d with
  | zero =>
    intro R fuel h1 h2 h3 h4 hf
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 3 := ⟨fuel - 3, by omega⟩
    have h1z : R 1 = 1 + R 2 := by omega
    have a1 : ¬ (1 + R 2 < 0) := by omega
    have a2 : ¬ (1 + R 2 = 0) := by omega
    simp [run, p_c007_tri_0_none, eval, upd, h1z, h3, h4, a1, a2]
    grind
  | succ m ih =>
    intro R fuel h1 h2 h3 h4 hf
    obtain ⟨g, rfl⟩ : ∃ g, fuel = g + 2 := ⟨fuel - 2, by omega⟩
    have hstep : run p_c007_tri_0_none [] (g + 2) 0 R =
        run p_c007_tri_0_none [] g 0 (upd (upd R 2 (1 + R 2)) 0 (R 0 + (1 + R 2))) := by
      have h1s : R 1 = R 2 + (m : Int) + 2 := by omega
      have a1 : ¬ (R 2 + (m : Int) + 2 < 0) := by omega
      have a2 : ¬ (R 2 + (m : Int) + 2 = 0) := by omega
      have a3 : ¬ (R 2 + (m : Int) + 2 < 1 + R 2) := by omega
      have a4 : ¬ (R 2 + (m : Int) + 2 = 1 + R 2) := by omega
      simp [run, p_c007_tri_0_none, eval, upd, h1s, h3, h4, a1, a2, a3, a4]
    rw [hstep, ih _ g (by simp [upd, h1]; omega) (by simp [upd]; omega) (by simp [upd, h3])
      (by simp [upd, h4]) (by omega)]
    simp [upd]
    push_cast
    grind

/-- From the task's start state (input R1 = n, everything else as `init` sets it), twice the
acquired program's answer is n(n+1), with 2n + 3 actions of fuel. -/
theorem tri_answer (n : Nat) :
    (answer p_c007_tri_0_none 3 [] (2 * n + 3) [(1, (n : Int))]).map (2 * ·) =
      some ((n : Int) * ((n : Int) + 1)) := by
  unfold answer
  cases n with
  | zero => simp [run, p_c007_tri_0_none, eval, upd, init]
  | succ m =>
    rw [Option.map_map]
    have h := tri_loop m (init 3 [(1, ((m + 1 : Nat) : Int))]) (2 * (m + 1) + 3)
      (by simp [init]) (by simp [init]) (by simp [init]) (by simp [init]) (by omega)
    simp only [Function.comp_def]
    rw [h]
    simp [init]
    push_cast
    grind

end Acq
