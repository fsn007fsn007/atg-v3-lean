import Mathlib

/-! Simplicial decomposition of the interval-concave cone on `{0,…,M}` (Foldes–Major,
arXiv:1312.0561, Prop. 1), in the explicit Green's-function form used by ATG v3
(Theorem `thm:gen_pww`, step 2):
`M q x = (M - x) q 0 + x q M + ∑_{m=1}^{M-1} min x m · (M - max x m) · (2 q m - q (m-1) - q (m+1))`.
Dividing by `M`, `q = λ₀ e₀ + λ_M e_M + ∑ λ_m t_m` with `e₀ x = M - x`, `e_M x = x`,
`t_m x = min (x/m) ((M-x)/(M-m))`, `λ₀ = q 0 / M`, `λ_M = q M / M`,
`λ_m = (2 q m - q (m-1) - q (m+1)) · m (M-m) / M`; all `λ ≥ 0` for `q ≥ 0`, `Δ² q ≤ 0`. -/

open Finset

namespace ATG.Cone

lemma lower_sum (q : ℕ → ℝ) (x : ℕ) :
    ∑ m ∈ Icc 1 x, (m : ℝ) * (2 * q m - q (m - 1) - q (m + 1)) =
      q x - q 0 - (x : ℝ) * (q (x + 1) - q x) := by
  induction x with
  | zero => simp
  | succ x ih =>
    rw [← Finset.insert_Icc_right_eq_Icc_add_one (by omega), sum_insert (by simp), ih]
    simp only [Nat.add_sub_cancel]
    push_cast
    ring

lemma upper_sum (q : ℕ → ℝ) (M : ℕ) :
    ∀ n x : ℕ, x + 1 + n = M →
      ∑ m ∈ Icc (x + 1) (M - 1), ((M : ℝ) - m) * (2 * q m - q (m - 1) - q (m + 1)) =
        ((M : ℝ) - x) * (q (x + 1) - q x) - (q M - q x) := by
  intro n
  induction n with
  | zero =>
    intro x hx
    subst hx
    have : Icc (x + 1) (x + 1 + 0 - 1) = ∅ := by
      ext m; simp
    rw [this, sum_empty]; simp
  | succ n ih =>
    intro x hx
    have hM : x + 1 ≤ M - 1 := by omega
    rw [← Finset.insert_Icc_add_one_left_eq_Icc hM, sum_insert (by simp)]
    rw [show x + 1 + 1 = (x + 1) + 1 from rfl, ih (x + 1) (by omega)]
    simp only [Nat.add_sub_cancel]
    push_cast
    ring

theorem green_identity (q : ℕ → ℝ) (M x : ℕ) (hx : x ≤ M) :
    (M : ℝ) * q x = ((M : ℝ) - x) * q 0 + (x : ℝ) * q M +
      ∑ m ∈ Icc 1 (M - 1), ((min x m : ℕ) : ℝ) * ((M : ℝ) - (max x m : ℕ)) *
        (2 * q m - q (m - 1) - q (m + 1)) := by
  rcases eq_or_lt_of_le hx with rfl | hlt
  · have : ∀ m ∈ Icc 1 (x - 1), ((min x m : ℕ) : ℝ) * ((x : ℝ) - (max x m : ℕ)) *
        (2 * q m - q (m - 1) - q (m + 1)) = 0 := by
      intro m hm
      simp only [mem_Icc] at hm
      rw [max_eq_left (by omega)]; ring
    rw [sum_eq_zero this]; ring
  · have hsplit : Icc 1 (M - 1) = Icc 1 x ∪ Icc (x + 1) (M - 1) := by
      ext m; simp only [mem_union, mem_Icc]; omega
    have hdisj : Disjoint (Icc 1 x) (Icc (x + 1) (M - 1)) := by
      rw [disjoint_left]; intro m h1 h2; simp only [mem_Icc] at h1 h2; omega
    rw [hsplit, sum_union hdisj]
    have hA : ∑ m ∈ Icc 1 x, ((min x m : ℕ) : ℝ) * ((M : ℝ) - (max x m : ℕ)) *
        (2 * q m - q (m - 1) - q (m + 1)) =
        ((M : ℝ) - x) * ∑ m ∈ Icc 1 x, (m : ℝ) * (2 * q m - q (m - 1) - q (m + 1)) := by
      rw [mul_sum]; refine sum_congr rfl (fun m hm => ?_)
      simp only [mem_Icc] at hm
      rw [min_eq_right hm.2, max_eq_left hm.2]; ring
    have hB : ∑ m ∈ Icc (x + 1) (M - 1), ((min x m : ℕ) : ℝ) * ((M : ℝ) - (max x m : ℕ)) *
        (2 * q m - q (m - 1) - q (m + 1)) =
        (x : ℝ) * ∑ m ∈ Icc (x + 1) (M - 1), ((M : ℝ) - m) * (2 * q m - q (m - 1) - q (m + 1)) := by
      rw [mul_sum]; refine sum_congr rfl (fun m hm => ?_)
      simp only [mem_Icc] at hm
      rw [min_eq_left (by omega), max_eq_right (by omega)]; ring
    rw [hA, hB, lower_sum, upper_sum q M (M - x - 1) x (by omega)]
    ring

/-- Nonnegativity of all cone coefficients for a nonnegative interval-concave `q`. -/
theorem coeff_nonneg (q : ℕ → ℝ) (M : ℕ) 
    (hc : ∀ m, 1 ≤ m → m + 1 ≤ M → q (m - 1) + q (m + 1) ≤ 2 * q m) (x : ℕ) (hx : x ≤ M) :
    ∀ m ∈ Icc 1 (M - 1), 0 ≤ ((min x m : ℕ) : ℝ) * ((M : ℝ) - (max x m : ℕ)) *
        (2 * q m - q (m - 1) - q (m + 1)) := by
  intro m hm
  simp only [mem_Icc] at hm
  have h1 : ((max x m : ℕ) : ℝ) ≤ M := by exact_mod_cast max_le hx (by omega)
  have h2 := hc m hm.1 (by omega)
  have : (0 : ℝ) ≤ 2 * q m - q (m - 1) - q (m + 1) := by linarith
  have h3 : (0 : ℝ) ≤ (M : ℝ) - (max x m : ℕ) := by linarith
  positivity

end ATG.Cone
