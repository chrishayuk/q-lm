/-!
# MID-COMPUTE-004: formal verification of an acquired program

The program below is the multiplication program acquired from input/output examples alone
(`docs/mid/compute-004.md`, task `mul_by_add`, seed 0), transcribed node for node:

    n0: R1 := R1 - 1;      then R1 < 0: HALT;  R1 = 0: n1;  R1 > 0: n1
    n1: R0 := R0 + R2;     then R1 < 0: n0;    R1 = 0: HALT; R1 > 0: n0

`exec fuel pc r0 r1 r2` runs it from node `pc` with at most `fuel` instructions and returns the
answer register R0 at HALT (or `none` if the fuel runs out). The theorem states that, from R0 = r0,
R1 = n and R2 = k, it halts with R0 = r0 + n * k for every natural n, every integer k and every
fuel of at least 2n + 1: in particular, from the task's start (R0 = 0) it computes n * k exactly.
This is a proof for all inputs, not a test on samples.
-/

def exec : Nat → Nat → Int → Int → Int → Option Int
  | 0, _, _, _, _ => none
  | fuel + 1, 0, r0, r1, r2 =>
      if r1 - 1 < 0 then some r0 else exec fuel 1 r0 (r1 - 1) r2
  | fuel + 1, 1, r0, r1, r2 =>
      if r1 < 0 then exec fuel 0 (r0 + r2) r1 r2
      else if r1 = 0 then some (r0 + r2)
      else exec fuel 0 (r0 + r2) r1 r2
  | _ + 1, _ + 2, _, _, _ => none

theorem mul_by_add_correct (n : Nat) :
    ∀ (k r0 : Int) (fuel : Nat), 2 * n + 1 ≤ fuel →
      exec fuel 0 r0 (n : Int) k = some (r0 + (n : Int) * k) := by
  induction n with
  | zero =>
    intro k r0 fuel h
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
    simp [exec]
  | succ m ih =>
    intro k r0 fuel h
    obtain ⟨g, rfl⟩ : ∃ g, fuel = g + 2 := ⟨fuel - 2, by omega⟩
    have h1 : ¬ ((((m + 1 : Nat) : Int)) - 1 < 0) := by omega
    have h2 : (((m + 1 : Nat) : Int)) - 1 = (m : Int) := by omega
    have h3 : ¬ ((m : Int) < 0) := by omega
    show exec (g + 1 + 1) 0 r0 ((m + 1 : Nat) : Int) k = _
    rw [exec, if_neg h1, h2, exec, if_neg h3]
    by_cases hm : m = 0
    · subst hm
      simp
    · have hm' : ¬ ((m : Int) = 0) := by omega
      rw [if_neg hm', ih k (r0 + k) g (by omega)]
      congr 1
      push_cast
      rw [Int.add_mul, Int.one_mul]
      omega

/-- From the task's start state (R0 = 0) the acquired program computes n * k. -/
theorem mul_by_add_computes_product (n : Nat) (k : Int) :
    exec (2 * n + 1) 0 0 (n : Int) k = some ((n : Int) * k) := by
  rw [mul_by_add_correct n k 0 (2 * n + 1) (Nat.le_refl _)]
  simp
