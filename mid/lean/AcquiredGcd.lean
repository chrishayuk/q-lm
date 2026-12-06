import Acquired
/-!
# The acquired GCD program, proved correct over its GENERATED definition

`Acq.p_c004_gcd_0` is the program MID-COMPUTE-004 acquired from input/output examples alone
(operations ADD, SUB, MOD; seed 0), emitted by `mid/gen_lean.py`:

    n0: R0 := 0 + R2;        then n1
    n1: R1 := R1 mod R2;     then n2
    n2: R2 := R2 - R1;       then R0 vs R2:  <: HALT;  =: HALT;  >: n0

It is not Euclid's algorithm: (a, b) becomes (a mod b, b - a mod b), and it halts when a mod b = 0.
Register frame (D = 3): R1 = a, R2 = b, answer R0, R3 the constant 0, R4 the constant 1.
`gcd_answer`: for all naturals a and b > 0, from the task's start state with 3b + 1 actions of
fuel, the program halts with answer gcd(a, b). (The task draws a, b >= 1.)
-/
namespace Acq

theorem gcd_loop (b : Nat) (a : Nat) (R : Nat → Int) (fuel : Nat)
    (hb : 0 < b) (h1 : R 1 = a) (h2 : R 2 = b) (h3 : R 3 = 0) (h4 : R 4 = 1)
    (hf : 3 * b + 1 ≤ fuel) :
    (run p_c004_gcd_0 [] fuel 0 R).map (· 0) = some (Nat.gcd a b : Int) := by
  obtain ⟨g, rfl⟩ : ∃ g, fuel = g + 3 := ⟨fuel - 3, by omega⟩
  have hr : ((a : Int) % (b : Int)) = ((a % b : Nat) : Int) := by
    rw [Int.natCast_emod]
  have hlt : a % b < b := Nat.mod_lt a hb
  have hstep : run p_c004_gcd_0 [] (g + 3) 0 R =
      run p_c004_gcd_0 [] g (if (b : Int) < (b : Int) - (a : Int) % (b : Int) then 3
          else if (b : Int) = (b : Int) - (a : Int) % (b : Int) then 3 else 0)
        (upd (upd (upd R 0 (b : Int)) 1 ((a : Int) % (b : Int))) 2 ((b : Int) - (a : Int) % (b : Int))) := by
    have hb0 : b ≠ 0 := by omega
    simp [run, p_c004_gcd_0, eval, upd, h1, h2, h3, h4, hb0]
  rw [hstep, hr]
  by_cases hz : a % b = 0
  · obtain ⟨g', rfl⟩ : ∃ g', g = g' + 1 := ⟨g - 1, by omega⟩
    simp [hz, run, p_c004_gcd_0, upd]
    rw [Nat.gcd_eq_right (Nat.dvd_of_mod_eq_zero hz)]
  · have c1 : ¬ ((b : Int) < (b : Int) - ((a % b : Nat) : Int)) := by omega
    have c2 : ¬ ((b : Int) = (b : Int) - ((a % b : Nat) : Int)) := by omega
    simp only [c1, c2, ↓reduceIte]
    have ih := gcd_loop (b - a % b) (a % b)
      (upd (upd (upd R 0 (b : Int)) 1 ((a % b : Nat) : Int)) 2 ((b : Int) - ((a % b : Nat) : Int))) g
      (by omega) (by simp [upd]) (by simp [upd]; omega) (by simp [upd, h3]) (by simp [upd, h4])
      (by omega)
    rw [ih]
    congr 2
    rw [Nat.gcd_sub_self_right (Nat.le_of_lt hlt), Nat.gcd_comm a b, Nat.gcd_rec b a]
termination_by b
decreasing_by omega

/-- From the task's start state (inputs R1 = a, R2 = b > 0), the answer is gcd(a, b). -/
theorem gcd_answer (a b : Nat) (hb : 0 < b) :
    answer p_c004_gcd_0 3 [] (3 * b + 1) [(1, (a : Int)), (2, (b : Int))] = some (Nat.gcd a b : Int) := by
  unfold answer
  exact gcd_loop b a _ _ hb (by simp [init]) (by simp [init]) (by simp [init]) (by simp [init])
    (Nat.le_refl _)

end Acq
