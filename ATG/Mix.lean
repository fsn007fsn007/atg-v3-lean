import Mathlib

/-! # Discrete 3-complete mixability on `ℤ` (Wang–Wang 2011, Definition 2.3, index 3)

A mass function `p : ℤ → ℚ` is *3-completely mixable with sum `S`* if `3 p` is a nonnegative
combination of the count vectors of integer triples `(a,b,c)` with `a + b + c = S`.
For finitely supported `p` this is equivalent (Wang–Wang Lemma 2.5, PWW Theorem 3.2) to the
existence of identically distributed `X₁,X₂,X₃ ∼ p` with `X₁+X₂+X₃ = S` a.s. -/

open Finset

namespace ATG.Mix

abbrev Trip := ℤ × ℤ × ℤ

/-- Number of coordinates of `t` equal to `x`. -/
def cnt (x : ℤ) (t : Trip) : ℚ :=
  (if t.1 = x then 1 else 0) + (if t.2.1 = x then 1 else 0) + (if t.2.2 = x then 1 else 0)

lemma cnt_nonneg (x : ℤ) (t : Trip) : 0 ≤ cnt x t := by
  unfold cnt; split_ifs <;> norm_num

/-- Wang–Wang Definition 2.3 (index `3`). -/
def CM3 (S : ℤ) (p : ℤ → ℚ) : Prop :=
  ∃ (T : Finset Trip) (w : Trip → ℚ),
    (∀ t ∈ T, 0 ≤ w t) ∧ (∀ t ∈ T, t.1 + t.2.1 + t.2.2 = S) ∧
    ∀ x, 3 * p x = ∑ t ∈ T, w t * cnt x t

/-- Mixtures with a common sum stay 3-CM (Wang–Wang Prop. 2.1(3), PWW Thm. 3.2(a)). -/
theorem CM3.add {S : ℤ} {p q : ℤ → ℚ} {a b : ℚ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hp : CM3 S p) (hq : CM3 S q) : CM3 S (fun x => a * p x + b * q x) := by
  obtain ⟨T, w, hw, hs, he⟩ := hp
  obtain ⟨T', w', hw', hs', he'⟩ := hq
  refine ⟨T ∪ T', fun t => (if t ∈ T then a * w t else 0) + (if t ∈ T' then b * w' t else 0),
    ?_, ?_, ?_⟩
  · intro t _
    have h1 : 0 ≤ (if t ∈ T then a * w t else 0) := by
      split_ifs with h
      · exact mul_nonneg ha (hw t h)
      · rfl
    have h2 : 0 ≤ (if t ∈ T' then b * w' t else 0) := by
      split_ifs with h
      · exact mul_nonneg hb (hw' t h)
      · rfl
    linarith
  · intro t ht
    rcases mem_union.1 ht with h | h
    · exact hs t h
    · exact hs' t h
  · intro x
    simp only [add_mul, sum_add_distrib, ite_mul, zero_mul]
    rw [sum_ite_mem, sum_ite_mem, union_inter_cancel_left, union_inter_cancel_right]
    have e1 := he x
    have e2 := he' x
    calc 3 * (a * p x + b * q x) = a * (3 * p x) + b * (3 * q x) := by ring
      _ = _ := by
        rw [e1, e2, mul_sum, mul_sum]
        congr 1 <;> refine sum_congr rfl (fun t _ => by ring)

/-- Translation: if `p` is 3-CM with sum `S`, then `x ↦ p (x - j)` is 3-CM with sum `S + 3j`. -/
theorem CM3.shift {S : ℤ} {p : ℤ → ℚ} (j : ℤ) (hp : CM3 S p) :
    CM3 (S + 3 * j) (fun x => p (x - j)) := by
  obtain ⟨T, w, hw, hs, he⟩ := hp
  let f : Trip → Trip := fun t => (t.1 + j, t.2.1 + j, t.2.2 + j)
  have hf : Set.InjOn f T := by
    intro t _ s _ h
    simp only [f, Prod.mk.injEq] at h
    ext <;> omega
  refine ⟨T.image f, fun t => w (t.1 - j, t.2.1 - j, t.2.2 - j), ?_, ?_, ?_⟩
  · intro t ht
    obtain ⟨s, hsT, rfl⟩ := mem_image.1 ht
    simpa [f] using hw s hsT
  · intro t ht
    obtain ⟨s, hsT, rfl⟩ := mem_image.1 ht
    have := hs s hsT
    simp only [f]; omega
  · intro x
    rw [he (x - j), sum_image hf]
    refine sum_congr rfl (fun s _ => ?_)
    simp only [f, add_sub_cancel_right, cnt]
    have h1 : ∀ u : ℤ, (u + j = x ↔ u = x - j) := fun u => by omega
    simp only [h1]

/-- Reflection: if `p` is 3-CM with sum `S`, then `x ↦ p (b - x)` is 3-CM with sum `3b - S`. -/
theorem CM3.reflect {S : ℤ} {p : ℤ → ℚ} (b : ℤ) (hp : CM3 S p) :
    CM3 (3 * b - S) (fun x => p (b - x)) := by
  obtain ⟨T, w, hw, hs, he⟩ := hp
  let f : Trip → Trip := fun t => (b - t.1, b - t.2.1, b - t.2.2)
  have hf : Set.InjOn f T := by
    intro t _ s _ h
    simp only [f, Prod.mk.injEq] at h
    ext <;> omega
  refine ⟨T.image f, fun t => w (b - t.1, b - t.2.1, b - t.2.2), ?_, ?_, ?_⟩
  · intro t ht
    obtain ⟨s, hsT, rfl⟩ := mem_image.1 ht
    simpa [f] using hw s hsT
  · intro t ht
    obtain ⟨s, hsT, rfl⟩ := mem_image.1 ht
    have := hs s hsT
    simp only [f]; omega
  · intro x
    rw [he (b - x), sum_image hf]
    refine sum_congr rfl (fun s _ => ?_)
    simp only [f, sub_sub_cancel, cnt]
    have h1 : ∀ u : ℤ, (b - u = x ↔ u = b - x) := fun u => by omega
    simp only [h1]

end ATG.Mix
