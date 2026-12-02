import Acquired
/-!
# The acquired multiplication program, proved correct over its GENERATED definition

`Acq.p_c004_mul_by_add_0` is emitted by `mid/gen_lean.py` from the raw program that MID-COMPUTE-004
acquired from input/output examples alone, and it runs under the generic semantics `Acq.run`,
written once for every k-node program. No transcription by hand stands between the learner's output
and this theorem. (`MulByAdd.lean` is the earlier, hand-transcribed proof of the same program.)

Register frame (D = 3): R0 the answer, R1 = n, R2 = k, R3 the constant 0, R4 the constant 1.
Statement: from ANY register file with R1 = n (a natural number), R3 = 0 and R4 = 1, and fuel of
at least 2n + 2 actions (the halt is an action), the program halts and R0 = R0_initial + n * R2.
In particular, from the task's start state (`Acq.init 3 [(1, n), (2, k)]`, R0 = 0) the answer is
n * k, for every natural n and every integer k.
-/
namespace Acq

theorem mul_correct (n : Nat) :
    ∀ (R : Nat → Int) (fuel : Nat), R 1 = n → R 3 = 0 → R 4 = 1 → 2 * n + 2 ≤ fuel →
      (run p_c004_mul_by_add_0 [] fuel 0 R).map (· 0) = some (R 0 + n * R 2) := by
  induction n with
  | zero =>
    intro R fuel h1 h3 h4 hf
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 2 := ⟨fuel - 2, by omega⟩
    simp [run, p_c004_mul_by_add_0, eval, upd, h1, h3, h4]
  | succ m ih =>
    intro R fuel h1 h3 h4 hf
    obtain ⟨g, rfl⟩ : ∃ g, fuel = g + 2 := ⟨fuel - 2, by omega⟩
    by_cases h0 : m = 0
    · subst h0
      obtain ⟨g', rfl⟩ : ∃ g', g = g' + 1 := ⟨g - 1, by omega⟩
      simp [run, p_c004_mul_by_add_0, eval, upd, h1, h3, h4]
    · have hnn : ¬ ((m : Int) < 0) := by omega
      have hstep : run p_c004_mul_by_add_0 [] (g + 2) 0 R =
          run p_c004_mul_by_add_0 [] g 0 (upd (upd R 1 (m : Int)) 0 (R 0 + R 2)) := by
        simp [run, p_c004_mul_by_add_0, eval, upd, h1, h3, h4, hnn, h0]
      rw [hstep, ih _ g (by simp [upd]) (by simp [upd, h3]) (by simp [upd, h4]) (by omega)]
      simp [upd]
      push_cast
      rw [Int.add_mul, Int.one_mul]
      omega

/-- From the task's start state (inputs R1 = n, R2 = k; everything else as `init` sets it), the
acquired program's answer is n * k, with 2n + 2 actions of fuel. -/
theorem mul_answer (n : Nat) (k : Int) :
    answer p_c004_mul_by_add_0 3 [] (2 * n + 2) [(1, (n : Int)), (2, k)] = some ((n : Int) * k) := by
  unfold answer
  rw [mul_correct n _ _ (by simp [init]) (by simp [init]) (by simp [init]) (Nat.le_refl _)]
  simp [init]

end Acq
