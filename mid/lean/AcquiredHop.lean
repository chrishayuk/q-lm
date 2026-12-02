import Acquired
/-!
# The acquired pointer-chasing program, proved over its GENERATED definition

`Acq.p_c004_hop_0`, acquired by MID-COMPUTE-004 from input/output examples alone (operations ADD,
SUB, LOAD; seed 0), emitted by `mid/gen_lean.py`:

    n0: R0 := R1 - 0;    then R2 vs 0:  <: n1;  =: n2;  >: n2
    n1: R1 := M[R0];     then n0
    n2: R2 := R2 - 1;    then R2 vs 0:  <: HALT;  =: n1;  >: n1

Register frame (D = 3): R1 = start node s, R2 = number of hops k, answer R0; memory M is the
successor table. `hops M k v` follows the table k times from v (the specification).
`hop_answer`: for every table M whose entries are valid indices of M, every start s in range and
every natural k, with 3k + 3 actions of fuel, the answer is `hops M k s`.
-/
namespace Acq

/-- The specification: follow the successor table `k` times from `v`. -/
def hops (M : List Int) : Nat → Int → Int
  | 0, v => v
  | k + 1, v => hops M k (M.getD v.toNat 0)

theorem hop_loop (M : List Int) (hM : ∀ x ∈ M, 0 ≤ x ∧ x < M.length) (k : Nat) :
    ∀ (R : Nat → Int) (fuel : Nat) (v : Int), R 1 = v → 0 ≤ v → v < M.length → R 2 = k →
      R 3 = 0 → R 4 = 1 → 3 * k + 3 ≤ fuel →
      (run p_c004_hop_0 M fuel 0 R).map (· 0) = some (hops M k v) := by
  induction k with
  | zero =>
    intro R fuel v h1 hv0 hvl h2 h3 h4 hf
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 3 := ⟨fuel - 3, by omega⟩
    simp [run, p_c004_hop_0, eval, upd, h1, h2, h3, h4, hops]
  | succ i ih =>
    intro R fuel v h1 hv0 hvl h2 h3 h4 hf
    obtain ⟨g, rfl⟩ : ∃ g, fuel = g + 3 := ⟨fuel - 3, by omega⟩
    have hvn : v.toNat < M.length := by omega
    have hxm : M[v.toNat] ∈ M := List.getElem_mem hvn
    have hstep : run p_c004_hop_0 M (g + 3) 0 R =
        run p_c004_hop_0 M g 0 (upd (upd (upd R 0 v) 2 (i : Int)) 1 M[v.toNat]) := by
      have c1 : ¬ ((i : Int) + 1 < 0) := by omega
      have c2 : ¬ ((i : Int) + 1 = 0) := by omega
      have c3 : ¬ ((i : Int) < 0) := by omega
      simp [run, p_c004_hop_0, eval, upd, h1, h2, h3, h4, c1, c2, c3, hv0, hvl]
    rw [hstep, ih _ g M[v.toNat] (by simp [upd]) (hM _ hxm).1 (hM _ hxm).2 (by simp [upd]) (by simp [upd, h3])
      (by simp [upd, h4]) (by omega)]
    simp [hops, List.getD_eq_getElem?_getD, hvn]

/-- From the task's start state (R1 = s, R2 = k, memory M), the answer is `hops M k s`. -/
theorem hop_answer (M : List Int) (hM : ∀ x ∈ M, 0 ≤ x ∧ x < M.length) (s : Int) (hs0 : 0 ≤ s)
    (hsl : s < M.length) (k : Nat) :
    answer p_c004_hop_0 3 M (3 * k + 3) [(1, s), (2, (k : Int))] = some (hops M k s) := by
  unfold answer
  exact hop_loop M hM k _ _ s (by simp [init]) hs0 hsl (by simp [init]) (by simp [init])
    (by simp [init]) (Nat.le_refl _)

end Acq
