import ATG.Cone

/-! Strict mean range for interval-concave sequences (used in `gen_pww`). -/

open Finset

namespace ATG.PwwMean

lemma sumA (M : ℝ) : ∀ n : ℕ, ∑ x ∈ range n, (3 * (x : ℝ) - M + 1) * (M - x) =
    -((n : ℝ) - 1) * n * (2 * n - 1) / 2 + (4 * M - 1) * ((n : ℝ) - 1) * n / 2 + n * (M - M ^ 2) := by
  intro n; induction n with
  | zero => simp
  | succ n ih => rw [sum_range_succ, ih]; push_cast; ring

lemma sumB (M : ℝ) : ∀ n : ℕ, ∑ x ∈ range n, (3 * (x : ℝ) - M + 1) * x =
    ((n : ℝ) - 1) * n * (2 * n - 1) / 2 - (M - 1) * ((n : ℝ) - 1) * n / 2 := by
  intro n; induction n with
  | zero => simp
  | succ n ih => rw [sum_range_succ, ih]; push_cast; ring

lemma sumC (M c : ℝ) : ∀ n : ℕ, ∑ x ∈ range n, (3 * (x : ℝ) - M + 1) * x * c =
    c * (((n : ℝ) - 1) * n * (2 * n - 1) / 2 - (M - 1) * ((n : ℝ) - 1) * n / 2) := by
  intro n; induction n with
  | zero => simp
  | succ n ih => rw [sum_range_succ, ih]; push_cast; ring

lemma sumD (M m : ℝ) : ∀ n : ℕ, ∑ k ∈ range n, (3 * (m + 1 + k) - M + 1) * m * (M - (m + 1 + k)) =
    m * (-((n : ℝ) - 1) * n * (2 * n - 1) / 2 +
      (3 * (M - m - 1) - (3 * m + 4 - M)) * ((n : ℝ) - 1) * n / 2 +
      n * (3 * m + 4 - M) * (M - m - 1)) := by
  intro n; induction n with
  | zero => simp
  | succ n ih => rw [sum_range_succ, ih]; push_cast; ring

/-- Green coefficient moment: `∑ₓ (3x - M + 1) min(x,m) (M - max(x,m)) = m(M-m)M(m+1)/2`. -/
lemma coeff_moment {M m : ℕ} (hm : m ≤ M) :
    ∑ x ∈ range (M + 1), (3 * (x : ℝ) - M + 1) * ((min x m : ℕ) : ℝ) * ((M : ℝ) - (max x m : ℕ)) =
      (m : ℝ) * (M - m) * M * (m + 1) / 2 := by
  rw [show range (M + 1) = range ((m + 1) + (M - m)) by congr 1; omega, sum_range_add]
  have h1 : ∑ x ∈ range (m + 1), (3 * (x : ℝ) - M + 1) * ((min x m : ℕ) : ℝ) * ((M : ℝ) - (max x m : ℕ)) =
      ∑ x ∈ range (m + 1), (3 * (x : ℝ) - M + 1) * x * ((M : ℝ) - m) := by
    refine sum_congr rfl (fun x hx => ?_)
    simp only [mem_range] at hx
    rw [Nat.min_eq_left (by omega), Nat.max_eq_right (by omega)]
  have h2 : ∑ k ∈ range (M - m), (3 * (((m + 1 + k : ℕ)) : ℝ) - M + 1) *
      ((min (m + 1 + k) m : ℕ) : ℝ) * ((M : ℝ) - (max (m + 1 + k) m : ℕ)) =
      ∑ k ∈ range (M - m), (3 * ((m : ℝ) + 1 + k) - M + 1) * m * (M - ((m : ℝ) + 1 + k)) := by
    refine sum_congr rfl (fun k _ => ?_)
    rw [Nat.min_eq_right (by omega), Nat.max_eq_left (by omega)]; push_cast; ring
  rw [h1, h2, sumC, sumD, Nat.cast_sub hm]
  push_cast
  ring

/-- Strict lower mean bound: if `q ≥ 0` is concave on `{0..M}` with `q M > 0`, then
`∑ₓ (3x - M + 1) q(x) > 0`. -/
theorem mean_lower (q : ℕ → ℝ) {M : ℕ} (hM : 1 ≤ M) (hq0 : 0 ≤ q 0)
    (hconc : ∀ m ∈ Icc 1 (M - 1), 0 ≤ 2 * q m - q (m - 1) - q (m + 1)) (hqM : 0 < q M) :
    0 < ∑ x ∈ range (M + 1), (3 * (x : ℝ) - M + 1) * q x := by
  have hMr : (0 : ℝ) < M := by exact_mod_cast hM
  have key : (M : ℝ) * ∑ x ∈ range (M + 1), (3 * (x : ℝ) - M + 1) * q x =
      q 0 * ∑ x ∈ range (M + 1), (3 * (x : ℝ) - M + 1) * ((M : ℝ) - x) +
      q M * ∑ x ∈ range (M + 1), (3 * (x : ℝ) - M + 1) * x +
      ∑ m ∈ Icc 1 (M - 1), (2 * q m - q (m - 1) - q (m + 1)) *
        ∑ x ∈ range (M + 1), (3 * (x : ℝ) - M + 1) * ((min x m : ℕ) : ℝ) * ((M : ℝ) - (max x m : ℕ)) := by
    rw [mul_sum]
    have : ∀ x ∈ range (M + 1), (M : ℝ) * ((3 * (x : ℝ) - M + 1) * q x) =
        q 0 * ((3 * (x : ℝ) - M + 1) * ((M : ℝ) - x)) + q M * ((3 * (x : ℝ) - M + 1) * x) +
        ∑ m ∈ Icc 1 (M - 1), (2 * q m - q (m - 1) - q (m + 1)) *
          ((3 * (x : ℝ) - M + 1) * ((min x m : ℕ) : ℝ) * ((M : ℝ) - (max x m : ℕ))) := by
      intro x hx
      simp only [mem_range] at hx
      have g := ATG.Cone.green_identity q M x (by omega)
      rw [show (M : ℝ) * ((3 * (x : ℝ) - M + 1) * q x) = (3 * (x : ℝ) - M + 1) * ((M : ℝ) * q x) by ring, g,
        mul_add, mul_add, mul_sum]
      congr 1
      · ring
      · exact sum_congr rfl (fun m _ => by ring)
    rw [sum_congr rfl this, sum_add_distrib, sum_add_distrib, sum_comm, ← mul_sum, ← mul_sum]
    congr 1
    exact sum_congr rfl (fun m _ => by rw [mul_sum])
  rw [sumA, sumB] at key
  have hc : 0 ≤ ∑ m ∈ Icc 1 (M - 1), (2 * q m - q (m - 1) - q (m + 1)) *
      ∑ x ∈ range (M + 1), (3 * (x : ℝ) - M + 1) * ((min x m : ℕ) : ℝ) * ((M : ℝ) - (max x m : ℕ)) := by
    refine sum_nonneg (fun m hm => ?_)
    have hm' := mem_Icc.1 hm
    rw [coeff_moment (by omega)]
    apply mul_nonneg (hconc m hm)
    have : (m : ℝ) ≤ M := by exact_mod_cast (show m ≤ M by omega)
    positivity
  push_cast at key hc
  have e : -(((M : ℝ) + 1) - 1) * ((M : ℝ) + 1) * (2 * ((M : ℝ) + 1) - 1) / 2 +
      (4 * (M : ℝ) - 1) * (((M : ℝ) + 1) - 1) * ((M : ℝ) + 1) / 2 + ((M : ℝ) + 1) * ((M : ℝ) - (M : ℝ) ^ 2) = 0 := by
    ring
  have f : (((M : ℝ) + 1) - 1) * ((M : ℝ) + 1) * (2 * ((M : ℝ) + 1) - 1) / 2 -
      ((M : ℝ) - 1) * (((M : ℝ) + 1) - 1) * ((M : ℝ) + 1) / 2 = (M : ℝ) * (M + 1) * (M + 2) / 2 := by ring
  rw [e, f] at key
  have : 0 < q M * ((M : ℝ) * (M + 1) * (M + 2) / 2) := by positivity
  have : 0 < (M : ℝ) * ∑ x ∈ range (M + 1), (3 * (x : ℝ) - M + 1) * q x := by
    rw [key]; nlinarith
  exact pos_of_mul_pos_right this hMr.le

end ATG.PwwMean
