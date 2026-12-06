import Acquired
/-!
# QUOT and MOD are Euclidean (standard of 2026-12-06)

For integers `a` and `b ≠ 0`: `a = b * q + r` with `0 ≤ r < |b|`; undefined for `b = 0`. This is the engine's contract
(`qlm-alu`: `QUOT`, `MOD`), and `Acq.eval` now has the same domain (before: `0 ≤ a` and `0 < b` only, on which the two agree,
so every theorem proved under the old definition is a statement about the same values).
Lean's `/` and `%` on `Int` are `Int.ediv` and `Int.emod`.
-/
namespace Acq

/-- The four sign cases. -/
example : ((7 : Int) / 3, (7 : Int) % 3) = (2, 1) := by decide
example : ((-7 : Int) / 3, (-7 : Int) % 3) = (-3, 2) := by decide
example : ((7 : Int) / (-3), (7 : Int) % (-3)) = (-2, 1) := by decide
example : ((-7 : Int) / (-3), (-7 : Int) % (-3)) = (3, 2) := by decide

/-- The defining identity and the bounds of the remainder, for every non-zero divisor. -/
theorem euclidean (a b : Int) (h : b ≠ 0) : a = b * (a / b) + a % b ∧ 0 ≤ a % b ∧ a % b < (b.natAbs : Int) :=
  ⟨(Int.mul_ediv_add_emod a b).symm, Int.emod_nonneg a h, Int.emod_lt a h⟩

/-- Quotient and remainder are the only pair with that identity and those bounds. -/
theorem euclidean_unique (a b q r : Int) (h : b ≠ 0) (e : a = b * q + r) (h0 : 0 ≤ r) (h1 : r < (b.natAbs : Int)) :
    q = a / b ∧ r = a % b := by
  have hr : a % b = r := by
    subst e
    rw [Int.add_comm, Int.add_mul_emod_self_left]
    rcases Int.lt_or_gt_of_ne h with hb | hb
    · rw [← Int.emod_neg, Int.emod_eq_of_lt h0 (by omega)]
    · exact Int.emod_eq_of_lt h0 (by omega)
  have hq : b * q = b * (a / b) := by
    have := Int.mul_ediv_add_emod a b
    omega
  exact ⟨Int.eq_of_mul_eq_mul_left h hq, hr.symm⟩

/-- `eval` gives exactly these, and nothing for a zero divisor. -/
theorem eval_quot (M : List Int) (n : Node) (R : Nat → Int) (hop : n.op = .quot) :
    eval M n R = if R n.b ≠ 0 then some (R n.a / R n.b) else none := by
  simp [eval, hop]

theorem eval_mod (M : List Int) (n : Node) (R : Nat → Int) (hop : n.op = .mod) :
    eval M n R = if R n.b ≠ 0 then some (R n.a % R n.b) else none := by
  simp [eval, hop]

end Acq
