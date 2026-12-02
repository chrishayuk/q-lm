import Acquired
/-!
# The three acquired formula programs, proved over their GENERATED definitions

Programs acquired by MID-COMPUTE-004 from input/output examples alone (seed 0), emitted by
`mid/gen_lean.py`. Inputs R1 = a, R2 = b; answer R0; R3, R4 the constants 0 and 1.

- `double_diff` (2a − b): `n0: R2 := R2 − R1; n1: R0 := R1 − R2; HALT`. For all integers a, b.
- `inc_sum` (a + b + 1): `n0: R0 := 1 + R2; if R1 < 1 HALT, else n1: R0 := R0 + R1; HALT`.
  For all naturals a and integers b. (For negative a it returns b + 1; the task draws a >= 0.)
- `expr` (3a + b + 1), the 4-node program (MUL was available; it uses none). For all naturals a, b.
  For a > 0 it takes 10 instructions through all four nodes, with intermediates such as −2a − b
  and 2a + b + 1. The proof steps through the path explicitly (`golt`/`goeq`/`gogt`: each step
  names the written value and the table cell taken, and each choice is proved, not assumed).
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

theorem run_halt {P : List Node} {M : List Int} {f pc : Nat} {R : Nat → Int}
    (h : P[pc]? = none) : run P M (f + 1) pc R = some R := by
  simp [run, h]

-- one action whose written value is `v`, taking the <, = or > cell
macro "golt" v:term : tactic => `(tactic| (
  rw [run_step (v := $v) rfl (by simp [eval, upd, init] <;> omega)]
  rw [if_pos (by simp [upd, init] <;> omega)]))
macro "goeq" v:term : tactic => `(tactic| (
  rw [run_step (v := $v) rfl (by simp [eval, upd, init] <;> omega)]
  rw [if_neg (by simp [upd, init] <;> omega), if_pos (by simp [upd, init] <;> omega)]))
macro "gogt" v:term : tactic => `(tactic| (
  rw [run_step (v := $v) rfl (by simp [eval, upd, init] <;> omega)]
  rw [if_neg (by simp [upd, init] <;> omega), if_neg (by simp [upd, init] <;> omega)]))

set_option maxHeartbeats 2000000 in
theorem expr_answer (a b : Nat) :
    answer p_c004_expr_0 3 [] 12 [(1, (a : Int)), (2, (b : Int))] =
      some (3 * (a : Int) + (b : Int) + 1) := by
  unfold answer
  cases a with
  | zero =>
    goeq (0 : Int)                       -- n0: R0 := R0 - R1 = 0; R1 = 0 -> n1
    goeq ((b : Int))                     -- n1: R1 := R2 - R1 = b; R0 = 0 -> n3
    gogt ((b : Int) + 1)                 -- n3: R0 := R1 + 1; > 0 -> n2
    goeq (1 : Int)                       -- n2: R2 := R0 - R2 = 1; = 1 -> HALT
    rw [run_halt rfl]
    simp [upd]
  | succ m =>
    gogt (-((m : Int) + 1))                                  -- n0 -> n2
    golt (-((m : Int) + 1) - (b : Int))                      -- n2 -> n1
    golt (-((m : Int) + 1) - (b : Int) - ((m : Int) + 1))    -- n1 -> n3
    golt (-((m : Int) + 1) - (b : Int) - ((m : Int) + 1) + 1) -- n3 -> n1
    golt ((m : Int) + 1)                                     -- n1 -> n3
    gogt ((m : Int) + 2)                                     -- n3 -> n2
    gogt (2 * (m : Int) + (b : Int) + 3)                     -- n2 -> n2
    golt (-((m : Int) + 1) - (b : Int))                      -- n2 -> n1
    gogt (-2 * ((m : Int) + 1) - (b : Int))                  -- n1 -> n0
    golt (3 * ((m : Int) + 1) + (b : Int) + 1)               -- n0 -> HALT
    rw [run_halt rfl]
    simp [upd] <;> omega
end Acq
