import PaperLib.Combinatorics.Enumerative.Touchard

/-! Log-concavity of the empty-bins (occupancy) distribution.
For `n` balls in `k` bins, `P(X = x) = k! / kⁿ · S(n, k - x) / x!`; the positive constant does not
affect log-concavity, so we prove it for `f x = S(n, k - x) / x!`. -/

open Nat

namespace ATG.EmptyBins

/-- Unnormalised empty-bins mass: `S(n, k - x) / x!`. -/
noncomputable def f (n k x : ℕ) : ℝ := (Nat.stirlingSecond n (k - x) : ℝ) / (x ! : ℝ)

lemma inv_factorial_logConcave (x : ℕ) (hx : 1 ≤ x) :
    (1 / ((x - 1) ! : ℝ)) * (1 / ((x + 1) ! : ℝ)) ≤ (1 / (x ! : ℝ)) ^ 2 := by
  obtain ⟨y, rfl⟩ : ∃ y, x = y + 1 := ⟨x - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  have h1 : ((y + 1 + 1) ! : ℝ) = (y + 2) * (y + 1) * (y ! : ℝ) := by
    push_cast [Nat.factorial_succ]; ring
  have h2 : ((y + 1) ! : ℝ) = (y + 1) * (y ! : ℝ) := by
    push_cast [Nat.factorial_succ]; ring
  rw [h1, h2]
  have hy : (0 : ℝ) < y ! := by exact_mod_cast Nat.factorial_pos y
  have hy1 : (0 : ℝ) < (y : ℝ) + 1 := by positivity
  rw [one_div_mul_one_div, one_div_pow, one_div_le_one_div (by positivity) (by positivity)]
  nlinarith [mul_pos hy hy, mul_pos (mul_pos hy hy) hy1]

/-- **Empty-bins log-concavity.** For `n ≥ 1`, `x ↦ S(n, k - x)/x!` is log-concave on `ℕ`. -/
theorem logConcave {n k : ℕ} (hn : 1 ≤ n) (x : ℕ) (hx : 1 ≤ x) :
    f n k (x - 1) * f n k (x + 1) ≤ f n k x ^ 2 := by
  rcases lt_or_ge x k with h | h
  · obtain ⟨j, hj, rfl⟩ : ∃ j, 1 ≤ j ∧ k = x + j := ⟨k - x, by omega, by omega⟩
    have e1 : x + j - (x - 1) = j + 1 := by omega
    have e2 : x + j - (x + 1) = j - 1 := by omega
    have e3 : x + j - x = j := by omega
    simp only [f, e1, e2, e3]
    have hs := (isLogConcaveSeq_stirlingSecond n j hj).2
    have hs' : ((n.stirlingSecond (j - 1) : ℝ)) * (n.stirlingSecond (j + 1) : ℝ) ≤
        (n.stirlingSecond j : ℝ) ^ 2 := by exact_mod_cast hs
    have hb := inv_factorial_logConcave x hx
    rw [div_eq_mul_one_div (n.stirlingSecond (j + 1) : ℝ),
      div_eq_mul_one_div (n.stirlingSecond (j - 1) : ℝ),
      div_eq_mul_one_div (n.stirlingSecond j : ℝ)]
    calc (n.stirlingSecond (j + 1) : ℝ) * (1 / ((x - 1) ! : ℝ)) *
          ((n.stirlingSecond (j - 1) : ℝ) * (1 / ((x + 1) ! : ℝ)))
        = ((n.stirlingSecond (j - 1) : ℝ) * (n.stirlingSecond (j + 1) : ℝ)) *
          ((1 / ((x - 1) ! : ℝ)) * (1 / ((x + 1) ! : ℝ))) := by ring
      _ ≤ (n.stirlingSecond j : ℝ) ^ 2 * (1 / (x ! : ℝ)) ^ 2 :=
          mul_le_mul hs' hb (by positivity) (by positivity)
      _ = _ := by ring
  · have e : k - (x + 1) = 0 := by omega
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    have hz : f (m + 1) k (x + 1) = 0 := by
      simp [f, e, Nat.stirlingSecond_succ_zero]
    rw [hz, mul_zero]; positivity

end ATG.EmptyBins
