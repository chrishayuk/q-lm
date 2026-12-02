import Acquired
/-!
# The acquired list-sum program, proved over its GENERATED definition

`Acq.p_c004_sum_0`, acquired by MID-COMPUTE-004 from input/output examples alone (operations ADD,
SUB, LOAD; seed 0), emitted by `mid/gen_lean.py`:

    n0: R0 := R0 + R1;   then R2 vs 0:  <: HALT;  =: n1;  >: n2
    n1: R1 := M[R2];     then R2 vs 1:  <: n2;    =: n2;  >: n0
    n2: R2 := R2 - 1;    then R2 vs 0:  <: n0;    =: n0;  >: n1

It traverses the list backwards, and its last two elements take a different path through the
graph from the rest (a 3-action cycle while the index is >= 2, then an 8-action ending). Register
frame (D = 3): R2 = list length (input), answer R0, R1 scratch; memory M is the list.
`sum_answer`: for EVERY non-empty list M of integers, with 3|M| + 4 actions of fuel, the answer
is `M.sum`. (The task's lists are non-empty; for an empty list the program's first LOAD is out of
range and it fails, which the theorem does not cover.)
-/
namespace Acq

theorem take_succ_sum (M : List Int) (j : Nat) (h : j < M.length) :
    (M.take (j + 1)).sum = (M.take j).sum + M[j] := by
  rw [List.take_add_one, List.sum_append]
  simp [List.getElem?_eq_getElem h]

/-- Entering n2 with R2 = j + 2 ≤ |M|, the program halts with R0 = R0_initial + sum of M[0..j+2). -/
theorem sum_loop (M : List Int) (j : Nat) :
    ∀ (R : Nat → Int) (fuel : Nat), R 2 = ((j + 2 : Nat) : Int) → j + 2 ≤ M.length → R 3 = 0 →
      R 4 = 1 → 3 * (j + 2) + 2 ≤ fuel →
      (run p_c004_sum_0 M fuel 2 R).map (· 0) = some (R 0 + (M.take (j + 2)).sum) := by
  induction j with
  | zero =>
    intro R fuel h2 hl h3 h4 hf
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 8 := ⟨fuel - 8, by omega⟩
    have l0 : 0 < M.length := by omega
    have l1 : 1 < M.length := by omega
    have i0 : (0 : Int) < (M.length : Int) := by omega
    have i1 : (1 : Int) < (M.length : Int) := by omega
    simp [run, p_c004_sum_0, eval, upd, h2, h3, h4, l0, l1, i1]
    rw [take_succ_sum M 1 l1, take_succ_sum M 0 l0]
    simp
    omega
  | succ j ih =>
    intro R fuel h2 hl h3 h4 hf
    obtain ⟨g, rfl⟩ : ∃ g, fuel = g + 3 := ⟨fuel - 3, by omega⟩
    have hj : j + 2 < M.length := by omega
    have hstep : run p_c004_sum_0 M (g + 3) 2 R =
        run p_c004_sum_0 M g 2 (upd (upd (upd R 2 ((j + 2 : Nat) : Int)) 1 M[j + 2]) 0 (R 0 + M[j + 2])) := by
      have c1 : ¬ ((j : Int) + 2 < 0) := by omega
      have c2 : ¬ ((j : Int) + 2 = 0) := by omega
      have c3 : ¬ ((j : Int) + 2 < 1) := by omega
      have c4 : ¬ ((j : Int) + 2 = 1) := by omega
      have c5 : (0 : Int) ≤ (j : Int) + 2 := by omega
      have c6 : (j : Int) + 2 < (M.length : Int) := by omega
      have e1 : (j : Int) + 1 + 2 - 1 = (j : Int) + 2 := by omega
      have e2 : ((j : Int) + 2).toNat = j + 2 := by omega
      simp [run, p_c004_sum_0, eval, upd, h2, h3, h4, c1, c2, c3, c4, c5, c6, e1, e2, List.getElem?_eq_getElem hj]
    rw [hstep, ih _ g (by simp [upd]) (by omega) (by simp [upd, h3]) (by simp [upd, h4]) (by omega)]
    simp only [upd]
    simp
    rw [show j + 1 + 2 = (j + 2) + 1 by omega, take_succ_sum M (j + 2) hj]
    omega

/-- From the task's start state (R2 = |M| ≥ 1, memory M), the answer is `M.sum`. -/
theorem sum_answer (M : List Int) (hne : M ≠ []) :
    answer p_c004_sum_0 3 M (3 * M.length + 4) [(2, (M.length : Int))] = some M.sum := by
  unfold answer
  have hl : 0 < M.length := List.length_pos_iff.mpr hne
  by_cases h1 : M.length = 1
  · obtain ⟨x, rfl⟩ : ∃ x, M = [x] := by
      match M, h1 with
      | [x], _ => exact ⟨x, rfl⟩
    simp [run, p_c004_sum_0, eval, upd, init]
  · obtain ⟨j, hj⟩ : ∃ j, M.length = j + 2 := ⟨M.length - 2, by omega⟩
    have h0 : run p_c004_sum_0 M (3 * M.length + 4) 0 (init 3 [(2, (M.length : Int))]) =
        run p_c004_sum_0 M (3 * M.length + 3) 2 (upd (init 3 [(2, (M.length : Int))]) 0 0) := by
      have c1 : ¬ ((M.length : Int) < 0) := by omega
      have c2 : ¬ ((M.length : Int) = 0) := by omega
      rw [show 3 * M.length + 4 = (3 * M.length + 3) + 1 by omega,
        run_step (n := ⟨.add, 0, 0, 1, 2, 3, 3, 1, 2⟩) (v := 0) rfl (by simp [eval, init])]
      simp [upd, init, c1, hne]
    rw [h0, sum_loop M j _ _ (by simp [upd, init, hj]) (by omega) (by simp [upd, init])
      (by simp [upd, init]) (by omega)]
    simp [upd, ← hj, List.take_of_length_le]

end Acq
