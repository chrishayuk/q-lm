import Acquired
/-!
# The acquired list-maximum program (a data-dependent branch), proved over its GENERATED definition

`Acq.p_c004_max_0` is the program MID-COMPUTE-004 acquired from input/output examples alone
(operations ADD, SUB, LOAD; seed 0), emitted by `mid/gen_lean.py`:

    n0: R0 := 0 + R1;     then n1
    n1: R2 := R2 - 1;     then R2 vs 0:  <: HALT;  =: n2;  >: n2
    n2: R1 := M[R2];      then R0 vs R1: <: n0;    =: n0;  >: n1

It walks the list backwards and copies on <=. Register frame (D = 3): R2 = list length L (input),
R0 the answer, R1 scratch, R3 the constant 0, R4 the constant 1; the list is the memory M.
`max_answer`: for EVERY list M of integers, from the task's start state with 3L + 3 actions of
fuel, the program halts with answer `M.foldl max 0`, i.e. max(0, max M). For the task's lists
(values 1..99) that is the list maximum. For an all-negative list it is 0, not the maximum: the
acquired program inherits its starting value 0 from R1, and the theorem says so.
-/
namespace Acq

/-- One action of the generic semantics (used to unfold exactly one step). -/
theorem run_step {P : List Node} {M : List Int} {f pc : Nat} {R : Nat → Int} {n : Node} {v : Int}
    (hn : P[pc]? = some n) (hv : eval M n R = some v) :
    run P M (f + 1) pc R =
      run P M f (if upd R n.dst v n.p < upd R n.dst v n.q then n.lt
        else if upd R n.dst v n.p = upd R n.dst v n.q then n.eq else n.gt) (upd R n.dst v) := by
  simp [run, hn, hv]

theorem foldl_max_shift (l : List Int) : ∀ a x : Int, l.foldl max (max a x) = max (l.foldl max a) x := by
  induction l with
  | nil => intro a x; rfl
  | cons y l ih =>
    intro a x
    simp only [List.foldl_cons]
    rw [show max (max a x) y = max (max a y) x by omega, ih]

theorem take_succ_max (M : List Int) (j : Nat) (x : Int) (hx : M[j]? = some x) (m : Int) :
    (M.take (j + 1)).foldl max m = max ((M.take j).foldl max m) x := by
  rw [List.take_add_one, hx, List.foldl_append]
  rfl

/-- Entering n1 with R2 = i ≤ |M| and R0 = m, the program halts with R0 = max of m and M[0..i). -/
theorem max_loop (M : List Int) (i : Nat) :
    ∀ (R : Nat → Int) (fuel : Nat), R 2 = i → i ≤ M.length → R 3 = 0 → R 4 = 1 →
      3 * i + 2 ≤ fuel →
      (run p_c004_max_0 M fuel 1 R).map (· 0) = some ((M.take i).foldl max (R 0)) := by
  induction i with
  | zero =>
    intro R fuel h2 hl h3 h4 hf
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 2 := ⟨fuel - 2, by omega⟩
    simp [run, p_c004_max_0, eval, upd, h2, h3, h4]
  | succ j ih =>
    intro R fuel h2 hl h3 h4 hf
    obtain ⟨x, hx⟩ : ∃ x, M[j]? = some x := ⟨M[j], by simp⟩
    have hjl : (j : Int) < (M.length : Int) := by omega
    rw [take_succ_max M j x hx]
    by_cases hc : R 0 ≤ x
    · -- copy branch: n1, n2, n0, back at n1 with R0 = x
      obtain ⟨g, rfl⟩ : ∃ g, fuel = g + 3 := ⟨fuel - 3, by omega⟩
      have hstep : run p_c004_max_0 M (g + 3) 1 R =
          run p_c004_max_0 M g 1 (upd (upd (upd R 2 (j : Int)) 1 x) 0 x) := by
        have c1 : ¬ ((j : Int) < 0) := by omega
        have c2 : (if R 0 < x then 0 else if R 0 = x then 0 else 1) = 0 := by
          split <;> (try split) <;> omega
        simp [run, p_c004_max_0, eval, upd, h2, h3, h4, c1, hjl, hx]
        simp [c2, h3, h4]
      rw [hstep, ih _ g (by simp [upd]) (by omega) (by simp [upd, h3]) (by simp [upd, h4]) (by omega)]
      simp only [upd, ite_true]
      rw [← foldl_max_shift, show max (R 0) x = x by omega]
    · -- keep branch: n1, n2, back at n1 with R0 unchanged
      obtain ⟨g, rfl⟩ : ∃ g, fuel = g + 2 := ⟨fuel - 2, by omega⟩
      have hstep : run p_c004_max_0 M (g + 2) 1 R =
          run p_c004_max_0 M g 1 (upd (upd R 2 (j : Int)) 1 x) := by
        have c1 : ¬ ((j : Int) < 0) := by omega
        have c3 : ¬ (R 0 < x) := by omega
        have c4 : ¬ (R 0 = x) := by omega
        simp [run, p_c004_max_0, eval, upd, h2, h3, h4, c1, hjl, hx, c3, c4]
      rw [hstep, ih _ g (by simp [upd]) (by omega) (by simp [upd, h3]) (by simp [upd, h4]) (by omega)]
      simp only [upd]
      rw [← foldl_max_shift, show max (R 0) x = R 0 by omega]
      simp

/-- From the task's start state (R2 = |M|, memory M), the answer is `M.foldl max 0`. -/
theorem max_answer (M : List Int) :
    answer p_c004_max_0 3 M (3 * M.length + 3) [(2, (M.length : Int))] = some (M.foldl max 0) := by
  unfold answer
  have h0 : run p_c004_max_0 M (3 * M.length + 3) 0 (init 3 [(2, (M.length : Int))]) =
      run p_c004_max_0 M (3 * M.length + 2) 1 (upd (init 3 [(2, (M.length : Int))]) 0 0) := by
    rw [show 3 * M.length + 3 = (3 * M.length + 2) + 1 by omega,
      run_step (n := ⟨.add, 0, 3, 1, 3, 4, 1, 0, 2⟩) (v := 0) rfl (by simp [eval, init])]
    simp [upd, init]
  rw [h0, max_loop M M.length _ _ (by simp [upd, init]) (Nat.le_refl _) (by simp [upd, init])
    (by simp [upd, init]) (Nat.le_refl _)]
  simp [upd, List.take_of_length_le]

end Acq
