import Mathlib.Analysis.SpecialFunctions.Stirling

/-! Robbins' upper bound `n! ≤ √(2πn) (n/e)^n e^{1/(12n)}`, obtained by telescoping
Mathlib's sharp step bound `Stirling.log_stirlingSeq_sdiff_le` and passing to the limit. -/

open Real Filter Topology Nat Stirling

namespace ATG.Robbins

lemma telescope {n : ℕ} (hn : 1 ≤ n) (k : ℕ) :
    log (stirlingSeq n) - log (stirlingSeq (n + k)) ≤
      1 / (12 * (n : ℝ)) - 1 / (12 * ((n : ℝ) + k)) := by
  induction k with
  | zero => simp
  | succ k ih =>
    have h := log_stirlingSeq_sdiff_le (n + k)
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    have hm : (0 : ℝ) < (n : ℝ) + k := by positivity
    have e : (1 : ℝ) / (12 * ((n + k : ℕ) : ℝ) * (((n + k : ℕ) : ℝ) + 1)) =
        1 / (12 * ((n : ℝ) + k)) - 1 / (12 * ((n : ℝ) + k + 1)) := by
      push_cast; field_simp; ring
    rw [e] at h
    rw [show n + (k + 1) = n + k + 1 by ring]
    push_cast
    have e2 : (n : ℝ) + ((k : ℝ) + 1) = (n : ℝ) + k + 1 := by ring
    rw [e2]
    linarith

lemma log_sub_le {n : ℕ} (hn : 1 ≤ n) :
    log (stirlingSeq n) - log √π ≤ 1 / (12 * (n : ℝ)) := by
  have hp : √π ≠ 0 := (sqrt_pos.2 pi_pos).ne'
  have h1 : Tendsto (fun k : ℕ => stirlingSeq (n + k)) atTop (𝓝 √π) := by
    have := (tendsto_add_atTop_iff_nat n).2 tendsto_stirlingSeq_sqrt_pi
    simpa [add_comm] using this
  have ht : Tendsto (fun k : ℕ => log (stirlingSeq n) - log (stirlingSeq (n + k))) atTop
      (𝓝 (log (stirlingSeq n) - log √π)) :=
    tendsto_const_nhds.sub ((continuousAt_log hp).tendsto.comp h1)
  refine le_of_tendsto' ht (fun k => ?_)
  have h2 := telescope hn k
  have h3 : (0 : ℝ) ≤ 1 / (12 * ((n : ℝ) + k)) := by positivity
  linarith

theorem stirlingSeq_le {n : ℕ} (hn : 1 ≤ n) :
    stirlingSeq n ≤ √π * exp (1 / (12 * (n : ℝ))) := by
  have hs : 0 < stirlingSeq n := by
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    exact stirlingSeq'_pos m
  have hp : 0 < √π := sqrt_pos.2 pi_pos
  have h := log_sub_le hn
  rw [← exp_log hs, ← exp_log hp, ← exp_add]
  exact exp_le_exp.2 (by linarith)

/-- **Robbins (1955), upper bound.** -/
theorem factorial_le_robbins {n : ℕ} (hn : 1 ≤ n) :
    (n ! : ℝ) ≤ √(2 * π * n) * ((n : ℝ) / exp 1) ^ n * exp (1 / (12 * (n : ℝ))) := by
  have h := stirlingSeq_le hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hd : 0 < √(2 * (n : ℝ)) * ((n : ℝ) / exp 1) ^ n := by
    have : 0 < √(2 * (n : ℝ)) := sqrt_pos.2 (by positivity)
    positivity
  unfold stirlingSeq at h
  rw [div_le_iff₀ hd] at h
  have e : √(2 * π * n) = √π * √(2 * (n : ℝ)) := by
    rw [← sqrt_mul pi_pos.le]; ring_nf
  rw [e]
  calc (n ! : ℝ) ≤ √π * exp (1 / (12 * (n : ℝ))) * (√(2 * (n : ℝ)) * ((n : ℝ) / exp 1) ^ n) := h
    _ = _ := by ring

end ATG.Robbins
