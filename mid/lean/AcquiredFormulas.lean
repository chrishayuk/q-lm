import Acquired
/-!
# The three acquired formula programs, proved over their GENERATED definitions

Programs acquired by MID-COMPUTE-004 from input/output examples alone (seed 0), emitted by
`mid/gen_lean.py`. Inputs R1 = a, R2 = b; answer R0; R3, R4 the constants 0 and 1.

- `double_diff` (2a − b): `n0: R2 := R2 − R1; n1: R0 := R1 − R2; HALT`. For all integers a, b.
- `inc_sum` (a + b + 1): `n0: R0 := 1 + R2; if R1 < 1 HALT, else n1: R0 := R0 + R1; HALT`.
  For all naturals a and integers b. (For negative a it returns b + 1; the task draws a >= 0.)
-/
namespace Acq

theorem double_diff_answer (a b : Int) :
    answer p_c004_double_diff_0 3 [] 3 [(1, a), (2, b)] = some (2 * a - b) := by
  simp [answer, run, p_c004_double_diff_0, eval, upd, init]
  omega

theorem inc_sum_answer (a : Nat) (b : Int) :
    answer p_c004_inc_sum_0 3 [] 3 [(1, (a : Int)), (2, b)] = some ((a : Int) + b + 1) := by
  cases a with
  | zero => simp [answer, run, p_c004_inc_sum_0, eval, upd, init]; omega
  | succ m =>
    have c : ¬ ((m : Int) + 1 < 1) := by omega
    simp [answer, run, p_c004_inc_sum_0, eval, upd, init, c]
    omega

end Acq
