import Mathlib

/-! Auxiliary sequences for Theorem `gns`, case `K = S - N ≥ 2`. -/

open Finset

namespace ATG.Mix.Seq

variable (N K : ℕ)

def D (r : ℕ) : ℚ := ((r : ℚ) - K) * ((N : ℚ) - r)
def P (r : ℕ) : ℚ := ∑ j ∈ Icc r N, (j : ℚ) * D N K j
def Tt (r : ℕ) : ℚ := P N K r / ((r : ℚ) * ((r : ℚ) - 1))
def wr (r : ℕ) : ℚ := Tt N K r - Tt N K (r + 1)
/-- Summed coordinate marginal of the main triples at `u ∈ [K, N]` (with `v = N + K - u`). -/
def Mp (u : ℕ) : ℚ := 2 * Tt N K (u + 1) + D N K (N + K - u) + 2 * Tt N K (N + K - u + 1)

variable {N K}

lemma P_succ {r : ℕ} (hr : r ≤ N) : P N K r = r * D N K r + P N K (r + 1) := by
  unfold P; rw [← Finset.insert_Icc_add_one_left_eq_Icc hr, sum_insert (by simp)]

lemma P_top : P N K (N + 1) = 0 := by
  unfold P; rw [Icc_eq_empty (by omega), sum_empty]

def Pc (N K r : ℕ) : ℚ := ((N : ℚ) - r) * ((N : ℚ) - r + 1) *
  (3 * (r : ℚ) ^ 2 + (2 * N - 4 * K - 3) * r + (N ^ 2 - 2 * K * N - N + 2 * K)) / 12

lemma P_closed : ∀ n r : ℕ, r + n = N + 1 → P N K r = Pc N K r := by
  intro n
  induction n with
  | zero => intro r hr; subst hr; rw [P_top]; unfold Pc; push_cast; ring
  | succ n ih =>
    intro r hr
    rw [P_succ (by omega), ih (r + 1) (by omega)]
    unfold D Pc; push_cast; ring

lemma D_nonneg {r : ℕ} (h1 : K ≤ r) (h2 : r ≤ N) : 0 ≤ D N K r := by
  unfold D
  have : (K : ℚ) ≤ r := by exact_mod_cast h1
  have : (r : ℚ) ≤ N := by exact_mod_cast h2
  apply mul_nonneg <;> linarith

lemma P_nonneg {r : ℕ} (h : K ≤ r) : 0 ≤ P N K r := by
  unfold P
  refine sum_nonneg (fun j hj => ?_)
  simp only [mem_Icc] at hj
  exact mul_nonneg (by positivity) (D_nonneg (by omega) hj.2)

lemma Tt_nonneg {r : ℕ} (hK : 2 ≤ K) (h : K ≤ r) : 0 ≤ Tt N K r := by
  unfold Tt
  have : (2 : ℚ) ≤ r := by exact_mod_cast (le_trans hK h)
  exact div_nonneg (P_nonneg h) (mul_nonneg (by linarith) (by linarith))

lemma Tt_top : Tt N K (N + 1) = 0 := by unfold Tt; rw [P_top, zero_div]

lemma key_rec {r : ℕ} (hK : 2 ≤ K) (h1 : K ≤ r) (h2 : r ≤ N) :
    ((r : ℚ) - 1) * wr N K r = D N K r + 2 * Tt N K (r + 1) := by
  have hr : (2 : ℚ) ≤ r := by exact_mod_cast (le_trans hK h1)
  have e1 : (r : ℚ) ≠ 0 := by linarith
  have e2 : (r : ℚ) - 1 ≠ 0 := by linarith
  have e3 : (r : ℚ) + 1 ≠ 0 := by linarith
  have e4 : (r : ℚ) + 1 - 1 = r := by ring
  unfold wr Tt
  rw [P_succ h2]
  push_cast
  rw [e4]
  set p := P N K (r + 1)
  set d := D N K r
  rw [div_sub_div _ _ (mul_ne_zero e1 e2) (mul_ne_zero e3 e1)]
  field_simp
  ring

lemma wr_nonneg {r : ℕ} (hK : 2 ≤ K) (h1 : K ≤ r) (h2 : r ≤ N) : 0 ≤ wr N K r := by
  have h := key_rec hK h1 h2
  have hr : (2 : ℚ) ≤ r := by exact_mod_cast (le_trans hK h1)
  have : 0 ≤ D N K r + 2 * Tt N K (r + 1) :=
    add_nonneg (D_nonneg h1 h2) (by have := Tt_nonneg (N := N) hK (show K ≤ r + 1 by omega); linarith)
  by_contra hneg
  push_neg at hneg
  have : ((r : ℚ) - 1) * wr N K r < 0 := mul_neg_of_pos_of_neg (by linarith) hneg
  linarith

lemma sum_wr : ∀ n a : ℕ, a + n = N + 1 → ∑ r ∈ Icc a N, wr N K r = Tt N K a := by
  intro n
  induction n with
  | zero => intro a ha; subst ha; rw [Icc_eq_empty (by omega), sum_empty, Tt_top]
  | succ n ih =>
    intro a ha
    rw [← Finset.insert_Icc_add_one_left_eq_Icc (by omega), sum_insert (by simp),
      ih (a + 1) (by omega)]
    unfold wr; ring

lemma Mp_symm {u : ℕ} (h : u ≤ N + K) (hu : K ≤ u) : Mp N K (N + K - u) = Mp N K u := by
  unfold Mp
  rw [show N + K - (N + K - u) = u by omega]
  have : D N K (N + K - u) = D N K u := by
    unfold D; rw [Nat.cast_sub h]; push_cast; ring
  rw [this]; ring

set_option maxHeartbeats 4000000 in
theorem alg (u v K : ℚ) (hu : 0 < u) (hv : 1 < v) :
    (2 * (((u + v - K) - (u + 1)) * ((u + v - K) - (u + 1) + 1) *
        (3 * (u + 1) ^ 2 + (2 * (u + v - K) - 4 * K - 3) * (u + 1) +
          ((u + v - K) ^ 2 - 2 * K * (u + v - K) - (u + v - K) + 2 * K)) / 12 / ((u + 1) * u)) +
      (v - K) * ((u + v - K) - v) +
      2 * (((u + v - K) - (v + 1)) * ((u + v - K) - (v + 1) + 1) *
        (3 * (v + 1) ^ 2 + (2 * (u + v - K) - 4 * K - 3) * (v + 1) +
          ((u + v - K) ^ 2 - 2 * K * (u + v - K) - (u + v - K) + 2 * K)) / 12 / ((v + 1) * v))) -
    (2 * (((u + v - K) - (u + 2)) * ((u + v - K) - (u + 2) + 1) *
        (3 * (u + 2) ^ 2 + (2 * (u + v - K) - 4 * K - 3) * (u + 2) +
          ((u + v - K) ^ 2 - 2 * K * (u + v - K) - (u + v - K) + 2 * K)) / 12 / ((u + 2) * (u + 1))) +
      (v - 1 - K) * ((u + v - K) - (v - 1)) +
      2 * (((u + v - K) - v) * ((u + v - K) - v + 1) *
        (3 * v ^ 2 + (2 * (u + v - K) - 4 * K - 3) * v +
          ((u + v - K) ^ 2 - 2 * K * (u + v - K) - (u + v - K) + 2 * K)) / 12 / (v * (v - 1)))) =
    (u + v - K) * ((u + v - K) - 1) * ((u + v - K) + 1) * ((u + v - K) - 2 * K) *
      ((u + v) - 2 * u - 1) * (u ^ 2 + u * v + v ^ 2 + 2 * u + v) /
      (3 * u * (u + 1) * (u + 2) * (v - 1) * v * (v + 1)) := by
  have h1 : u ≠ 0 := hu.ne'
  have h2 : u + 1 ≠ 0 := by linarith
  have h3 : u + 2 ≠ 0 := by linarith
  have h4 : v ≠ 0 := by linarith
  have h5 : v - 1 ≠ 0 := by linarith
  have h6 : v + 1 ≠ 0 := by linarith
  field_simp
  ring

set_option maxRecDepth 20000 in
set_option maxHeartbeats 4000000 in
lemma Mp_step {u : ℕ} (hK : 2 ≤ K) (hNK : 2 * K ≤ N) (hu : K ≤ u) (hS : 2 * (u + 1) ≤ N + K) :
    Mp N K (u + 1) ≤ Mp N K u := by
  have hv : N + K - u = (N + K - u - 1) + 1 := by omega
  set v := N + K - u with hvdef
  have hvq : (v : ℚ) = N + K - u := by rw [hvdef, Nat.cast_sub (by omega)]; push_cast; ring
  have hNKu : N + K - (u + 1) = v - 1 := by omega
  have hv1q : ((v - 1 : ℕ) : ℚ) = v - 1 := by rw [Nat.cast_sub (by omega)]; push_cast; ring
  have hu2 : (2 : ℚ) ≤ u := by exact_mod_cast (le_trans hK hu)
  have hvu : (u : ℚ) + 2 ≤ v := by
    have : u + 2 ≤ v := by omega
    exact_mod_cast this
  have key : Mp N K u - Mp N K (u + 1) =
      (N : ℚ) * (N - 1) * (N + 1) * (N - 2 * K) * ((N + K) - 2 * u - 1) *
        ((u : ℚ) ^ 2 + u * v + v ^ 2 + 2 * u + v) /
      (3 * u * (u + 1) * (u + 2) * (v - 1) * v * (v + 1)) := by
    unfold Mp Tt
    simp only [← hvdef]
    rw [hNKu, show v - 1 + 1 = v by omega,
      P_closed (N + 1 - (u + 1)) (u + 1) (by omega), P_closed (N + 1 - (u + 1 + 1)) (u + 1 + 1) (by omega),
      P_closed (N + 1 - (v + 1)) (v + 1) (by omega), P_closed (N + 1 - v) v (by omega)]
    unfold Pc D
    rw [hv1q]
    push_cast
    have : (u : ℚ) ≠ 0 := by linarith
    have : (u : ℚ) + 1 ≠ 0 := by linarith
    have : (u : ℚ) + 1 + 1 ≠ 0 := by linarith
    have : (v : ℚ) ≠ 0 := by linarith
    have : (v : ℚ) - 1 ≠ 0 := by linarith
    have : (v : ℚ) + 1 ≠ 0 := by linarith
    have hNq : (N : ℚ) = u + v - K := by rw [hvq]; ring
    rw [hNq]
    linear_combination alg (u : ℚ) (v : ℚ) (K : ℚ) (by linarith) (by linarith)
  have hnum : 0 ≤ (N : ℚ) * (N - 1) * (N + 1) * (N - 2 * K) * ((N + K) - 2 * u - 1) *
        ((u : ℚ) ^ 2 + u * v + v ^ 2 + 2 * u + v) := by
    have h1 : (4 : ℚ) ≤ N := by exact_mod_cast (show 4 ≤ N by omega)
    have h2 : (2 * K : ℚ) ≤ N := by exact_mod_cast hNK
    have h3 : (2 * (u + 1) : ℚ) ≤ N + K := by exact_mod_cast hS
    have h4 : (0 : ℚ) ≤ v := by positivity
    apply mul_nonneg; apply mul_nonneg; apply mul_nonneg; apply mul_nonneg; apply mul_nonneg
    all_goals nlinarith
  have hden : 0 < (3 * u * (u + 1) * (u + 2) * (v - 1) * v * ((v : ℚ) + 1)) := by
    have : (1 : ℚ) < v := by linarith
    have : (0 : ℚ) < u := by linarith
    positivity
  have := div_nonneg hnum hden.le
  linarith

/-- `Mp u ≤ 2 Tt K` for every `u ∈ [K, N]`. -/
theorem Mp_le {u : ℕ} (hK : 2 ≤ K) (hNK : 2 * K ≤ N) (hu : K ≤ u) (huN : u ≤ N) :
    Mp N K u ≤ 2 * Tt N K K := by
  have base : Mp N K K ≤ 2 * Tt N K K := by
    unfold Mp
    rw [show N + K - K = N by omega, Tt_top]
    have hD : D N K N = 0 := by unfold D; ring
    rw [hD]
    have hw := wr_nonneg (N := N) hK le_rfl (by omega)
    unfold wr at hw; linarith
  have low : ∀ n : ℕ, 2 * (K + n) ≤ N + K → Mp N K (K + n) ≤ 2 * Tt N K K := by
    intro n
    induction n with
    | zero => intro _; simpa using base
    | succ n ih =>
      intro h
      have := Mp_step (N := N) hK hNK (show K ≤ K + n by omega) (by omega)
      rw [show K + (n + 1) = K + n + 1 by ring]
      linarith [ih (by omega)]
  by_cases h : 2 * u ≤ N + K
  · have := low (u - K) (by omega); rwa [show K + (u - K) = u by omega] at this
  · have h' := low (N + K - u - K) (by omega)
    rw [show K + (N + K - u - K) = N + K - u by omega, Mp_symm (by omega) hu] at h'
    exact h'

end ATG.Mix.Seq
