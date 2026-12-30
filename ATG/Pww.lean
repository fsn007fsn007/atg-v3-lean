import ATG.GnsLarge
import ATG.PwwMean

/-! # Theorem `gen_pww` of ATG v3 (peeling induction). -/

open Finset

namespace ATG.Mix

/-- Hypotheses: `p ≥ 0` supported on `[a, a+M]`, interval-concave there, with `3·mean = S`
(stated homogeneously: `3 ∑ x p(x) = S ∑ p(x)`). -/
def Hyp (M : ℕ) (a S : ℤ) (p : ℤ → ℚ) : Prop :=
  (∀ x, 0 ≤ p x) ∧ (∀ x, x < a ∨ a + M < x → p x = 0) ∧
  (∀ k : ℕ, 1 ≤ k → k + 1 ≤ M → p (a + k - 1) + p (a + k + 1) ≤ 2 * p (a + k)) ∧
  3 * ∑ k ∈ range (M + 1), ((a : ℚ) + k) * p (a + k) = (S : ℚ) * ∑ k ∈ range (M + 1), p (a + k)

theorem CM3.zero (S : ℤ) : CM3 S (fun _ => 0) :=
  ⟨∅, fun _ => 0, by simp, by simp, by simp⟩

theorem CM3.single {S : ℤ} {p : ℤ → ℚ} (t : Trip) (c : ℚ) (hc : 0 ≤ c)
    (hs : t.1 + t.2.1 + t.2.2 = S) (h : ∀ x, 3 * p x = c * cnt x t) : CM3 S p :=
  ⟨{t}, fun _ => c, by simp [hc], by simp [hs], by simpa using h⟩

lemma trimL {M : ℕ} {a S : ℤ} {p : ℤ → ℚ} (h : Hyp (M + 1) a S p) (h0 : p a = 0) :
    Hyp M (a + 1) S p := by
  obtain ⟨hn, hsup, hc, hm⟩ := h
  refine ⟨hn, fun x hx => ?_, fun k h1 h2 => ?_, ?_⟩
  · rcases hx with hx | hx
    · rcases lt_or_eq_of_le (show x ≤ a by omega) with h' | h'
      · exact hsup x (Or.inl h')
      · rw [h']; exact h0
    · exact hsup x (Or.inr (by push_cast at hx ⊢; omega))
  · have := hc (k + 1) (by omega) (by omega)
    push_cast at this ⊢
    ring_nf at this ⊢; linarith
  · rw [sum_range_succ' (fun k : ℕ => ((a : ℚ) + k) * p (a + k)),
      sum_range_succ' (fun k : ℕ => p (a + k))] at hm
    simp only [Nat.cast_zero, add_zero, h0, mul_zero] at hm
    have e1 : ∑ k ∈ range (M + 1), ((a : ℚ) + ((k + 1 : ℕ) : ℚ)) * p (a + ((k + 1 : ℕ) : ℤ)) =
        ∑ k ∈ range (M + 1), (((a + 1 : ℤ) : ℚ) + k) * p (a + 1 + k) :=
      sum_congr rfl (fun k _ => by push_cast; ring_nf)
    have e2 : ∑ k ∈ range (M + 1), p (a + ((k + 1 : ℕ) : ℤ)) = ∑ k ∈ range (M + 1), p (a + 1 + k) :=
      sum_congr rfl (fun k _ => by push_cast; ring_nf)
    rw [e1, e2] at hm; simpa using hm

lemma trimR {M : ℕ} {a S : ℤ} {p : ℤ → ℚ} (h : Hyp (M + 1) a S p) (h0 : p (a + (M + 1 : ℕ)) = 0) :
    Hyp M a S p := by
  obtain ⟨hn, hsup, hc, hm⟩ := h
  refine ⟨hn, fun x hx => ?_, fun k h1 h2 => hc k h1 (by omega), ?_⟩
  · rcases hx with hx | hx
    · exact hsup x (Or.inl hx)
    · rcases lt_or_eq_of_le (show a + ((M + 1 : ℕ) : ℤ) ≤ x by push_cast at hx ⊢; omega) with h' | h'
      · exact hsup x (Or.inr h')
      · rw [← h']; exact h0
  · rw [sum_range_succ (fun k : ℕ => ((a : ℚ) + k) * p (a + k)),
      sum_range_succ (fun k : ℕ => p (a + k)), h0, mul_zero, add_zero, add_zero] at hm
    exact hm

/-- Strict mean range. -/
lemma mean_range {M : ℕ} {a S : ℤ} {p : ℤ → ℚ} (hM : 1 ≤ M) (h : Hyp M a S p)
    (h0 : 0 < p a) (hM' : 0 < p (a + M)) : (M : ℤ) ≤ S - 3 * a ∧ S - 3 * a ≤ 2 * M := by
  obtain ⟨hn, _, hc, hm⟩ := h
  set P0 := ∑ k ∈ range (M + 1), p (a + k) with hP0
  set P1 := ∑ k ∈ range (M + 1), (k : ℚ) * p (a + k) with hP1
  have hP0pos : 0 < P0 := by
    have := single_le_sum (f := fun k : ℕ => p (a + k)) (fun k _ => hn _) (mem_range.2 (show 0 < M + 1 by omega))
    simp only [Nat.cast_zero, add_zero] at this; linarith
  have hm' : 3 * ((a : ℚ) * P0 + P1) = S * P0 := by
    rw [← hm, hP0, hP1, mul_sum, ← sum_add_distrib]
    congr 1; exact sum_congr rfl (fun k _ => by ring)
  -- lower bound
  have hlow := ATG.PwwMean.mean_lower (fun k => ((p (a + k) : ℚ) : ℝ)) hM
    (by exact_mod_cast hn _)
    (fun m hm => by
      have hm2 := mem_Icc.1 hm
      have := hc m hm2.1 (by omega)
      have e1 : ((m - 1 : ℕ) : ℤ) = (m : ℤ) - 1 := by omega
      have : (p (a + m - 1) : ℝ) + p (a + m + 1) ≤ 2 * p (a + m) := by exact_mod_cast this
      rw [e1]; push_cast
      rw [← add_sub_assoc, ← add_assoc]; linarith)
    (by exact_mod_cast hM')
  have hlow' : (0 : ℚ) < ∑ k ∈ range (M + 1), (3 * (k : ℚ) - M + 1) * p (a + k) := by
    exact_mod_cast hlow
  have el : ∑ k ∈ range (M + 1), (3 * (k : ℚ) - M + 1) * p (a + k) = 3 * P1 - ((M : ℚ) - 1) * P0 := by
    rw [hP0, hP1, mul_sum, mul_sum, ← sum_sub_distrib]; exact sum_congr rfl (fun k _ => by ring)
  -- upper bound (reflection)
  have hup := ATG.PwwMean.mean_lower (fun k => ((p (a + M - k) : ℚ) : ℝ)) hM
    (by exact_mod_cast hn _)
    (fun m hm => by
      have hm2 := mem_Icc.1 hm
      have := hc (M - m) (by omega) (by omega)
      have e1 : ((M - m : ℕ) : ℤ) = (M : ℤ) - m := by omega
      have e2 : ((m - 1 : ℕ) : ℤ) = (m : ℤ) - 1 := by omega
      rw [e1] at this
      have q1 : a + (↑M - ↑m) - 1 = a + M - ((m + 1 : ℕ) : ℤ) := by push_cast; ring
      have q2 : a + (↑M - ↑m) + 1 = a + M - ((m - 1 : ℕ) : ℤ) := by rw [e2]; ring
      have q3 : a + ((M : ℤ) - m) = a + M - (m : ℤ) := by ring
      rw [q1, q2, q3] at this
      have : (p (a + M - ((m + 1 : ℕ) : ℤ)) : ℝ) + p (a + M - ((m - 1 : ℕ) : ℤ)) ≤ 2 * p (a + M - m) := by
        exact_mod_cast this
      linarith)
    (by rw [show a + (M : ℤ) - (M : ℤ) = a by ring]; exact_mod_cast h0)
  have hup' : (0 : ℚ) < ∑ k ∈ range (M + 1), (3 * (k : ℚ) - M + 1) * p (a + M - k) := by
    exact_mod_cast hup
  have eu : ∑ k ∈ range (M + 1), (3 * (k : ℚ) - M + 1) * p (a + M - k) =
      ∑ k ∈ range (M + 1), (3 * ((M - k : ℕ) : ℚ) - M + 1) * p (a + M - ((M - k : ℕ) : ℤ)) := by
    have := sum_range_reflect (fun k : ℕ => (3 * (k : ℚ) - M + 1) * p (a + M - k)) (M + 1)
    simp only [add_tsub_cancel_right] at this
    exact this.symm
  have eu2 : ∑ k ∈ range (M + 1), (3 * ((M - k : ℕ) : ℚ) - M + 1) * p (a + M - ((M - k : ℕ) : ℤ)) =
      ((2 * M + 1 : ℚ)) * P0 - 3 * P1 := by
    rw [hP0, hP1, mul_sum, mul_sum, ← sum_sub_distrib]
    refine sum_congr rfl (fun k hk => ?_)
    have hk' : k ≤ M := Nat.lt_succ_iff.1 (mem_range.1 hk)
    have e1 : a + M - ((M - k : ℕ) : ℤ) = a + k := by omega
    rw [e1, Nat.cast_sub (by omega)]; ring
  rw [el] at hlow'
  rw [eu, eu2] at hup'
  have L : ((M : ℚ) - 1) * P0 < (S - 3 * a) * P0 := by nlinarith
  have U : (S - 3 * a) * P0 < (2 * M + 1 : ℚ) * P0 := by nlinarith
  have L' := lt_of_mul_lt_mul_right L hP0pos.le
  have U' := lt_of_mul_lt_mul_right U hP0pos.le
  constructor
  · have : ((((M : ℤ) - 1 : ℤ)) : ℚ) < ((S - 3 * a : ℤ) : ℚ) := by push_cast; linarith
    have := (Int.cast_lt (R := ℚ)).1 this; omega
  · have : ((S - 3 * a : ℤ) : ℚ) < ((2 * M + 1 : ℤ) : ℚ) := by push_cast; linarith
    have := (Int.cast_lt (R := ℚ)).1 this; omega

lemma reflect_sum (F : ℕ → ℚ) (M : ℕ) :
    ∑ k ∈ range (M + 1), F (M - k) = ∑ k ∈ range (M + 1), F k := by
  have := sum_range_reflect F (M + 1)
  simpa using this

lemma zero_prop {M : ℕ} {a : ℤ} {r : ℤ → ℚ} (hn : ∀ x, 0 ≤ r x)
    (hc : ∀ k : ℕ, 1 ≤ k → k + 1 ≤ M → r (a + k - 1) + r (a + k + 1) ≤ 2 * r (a + k))
    {k0 : ℕ} (hk0 : k0 ≤ M) (hz : r (a + k0) = 0) : r a = 0 ∨ r (a + M) = 0 := by
  rcases eq_or_lt_of_le hk0 with h | h
  · right; rw [← h]; exact hz
  · left
    have : ∀ j : ℕ, j ≤ k0 → r (a + ((k0 - j : ℕ) : ℤ)) = 0 := by
      intro j
      induction j with
      | zero => intro _; simpa using hz
      | succ j ih =>
        intro hj
        have h1 := ih (by omega)
        have h2 := hc (k0 - j) (by omega) (by omega)
        rw [h1] at h2
        have h3 := hn (a + ((k0 - j : ℕ) : ℤ) - 1)
        have h4 := hn (a + ((k0 - j : ℕ) : ℤ) + 1)
        have h5 : r (a + ((k0 - j : ℕ) : ℤ) - 1) = 0 := by linarith
        rw [show a + ((k0 - (j + 1) : ℕ) : ℤ) = a + ((k0 - j : ℕ) : ℤ) - 1 by omega]
        exact h5
    simpa using this k0 le_rfl

lemma sum_succ_cast : ∀ M : ℕ, ∑ k ∈ range M, ((k : ℚ) + 1) = M * (M + 1) / 2 := by
  intro M; induction M with
  | zero => simp
  | succ n ih => rw [sum_range_succ, ih]; push_cast; ring

lemma hyp_reflect {M : ℕ} {a S : ℤ} {p : ℤ → ℚ} (h : Hyp M a S p) :
    Hyp M a (3 * (2 * a + M) - S) (fun x => p (2 * a + M - x)) := by
  obtain ⟨hn, hsup, hc, hm⟩ := h
  refine ⟨fun x => hn _, fun x hx => hsup _ (by omega), fun k h1 h2 => ?_, ?_⟩
  · have := hc (M - k) (by omega) (by omega)
    have e1 : 2 * a + M - (a + k - 1) = a + ((M - k : ℕ) : ℤ) + 1 := by omega
    have e2 : 2 * a + M - (a + k + 1) = a + ((M - k : ℕ) : ℤ) - 1 := by omega
    have e3 : 2 * a + M - (a + k) = a + ((M - k : ℕ) : ℤ) := by omega
    show p (2 * a + M - (a + k - 1)) + p (2 * a + M - (a + k + 1)) ≤ 2 * p (2 * a + M - (a + k))
    rw [e1, e2, e3]; linarith
  · have eP : ∑ k ∈ range (M + 1), p (2 * a + M - (a + k)) = ∑ k ∈ range (M + 1), p (a + k) := by
      rw [← reflect_sum (fun k : ℕ => p (2 * a + M - (a + k))) M]
      refine sum_congr rfl (fun k hk => ?_)
      have hk' : k ≤ M := Nat.lt_succ_iff.1 (mem_range.1 hk)
      congr 1; omega
    have eQ : ∑ k ∈ range (M + 1), ((a : ℚ) + k) * p (2 * a + M - (a + k)) =
        ((2 * a + M : ℤ) : ℚ) * ∑ k ∈ range (M + 1), p (a + k) -
          ∑ k ∈ range (M + 1), ((a : ℚ) + k) * p (a + k) := by
      rw [← reflect_sum (fun k : ℕ => ((a : ℚ) + k) * p (2 * a + M - (a + k))) M, mul_sum, ← sum_sub_distrib]
      refine sum_congr rfl (fun k hk => ?_)
      have hk' : k ≤ M := Nat.lt_succ_iff.1 (mem_range.1 hk)
      rw [show 2 * a + M - (a + ((M - k : ℕ) : ℤ)) = a + k by omega, Nat.cast_sub hk']
      push_cast; ring
    simp only
    rw [eP, eQ, mul_sub, hm]; push_cast; ring

lemma G_zero' (N s : ℕ) : G N s 0 = (3 * N + 3 - 2 * s : ℚ) / (3 * (N + 1)) := by simp [G]
lemma G_mid' (N s : ℕ) {y : ℤ} (h1 : 1 ≤ y) (h2 : y ≤ N) : G N s y = (2 * s : ℚ) / (3 * N * (N + 1)) := by
  simp [G, show y ≠ 0 by omega, h1, h2]
lemma G_out' (N s : ℕ) {y : ℤ} (h : y < 0 ∨ (N : ℤ) < y) : G N s y = 0 := by
  simp only [G]; rw [if_neg (by omega), if_neg (by omega)]

/-- One peeling step (non-reflected case). -/
lemma peel {M : ℕ} (hM : 2 ≤ M)
    (hred : ∀ a S p, Hyp M a S p → (p a = 0 ∨ p (a + M) = 0) → CM3 S p)
    {a S : ℤ} {p : ℤ → ℚ} (h : Hyp M a S p) (h0 : 0 < p a) (hM' : 0 < p (a + M))
    (h1 : (M : ℤ) ≤ S - 3 * a) (h2 : 2 * (S - 3 * a) ≤ 3 * M) : CM3 S p := by
  obtain ⟨hn, hsup, hc, hm⟩ := h
  set s : ℕ := (S - 3 * a).toNat with hsdef
  have hs : (s : ℤ) = S - 3 * a := by omega
  set g : ℤ → ℚ := fun x => G M s (x - a) with hgdef
  have hg : CM3 S g := by
    have := CM3.shift a (gns (N := M) (S := s) hM (by omega) (by omega))
    rwa [show (s : ℤ) + 3 * a = S by omega] at this
  have hMq : (2 : ℚ) ≤ M := by exact_mod_cast hM
  have hsq1 : (M : ℚ) ≤ s := by exact_mod_cast (show M ≤ s by omega)
  have hsq2 : 2 * (s : ℚ) ≤ 3 * M := by exact_mod_cast (show 2 * s ≤ 3 * M by omega)
  set α : ℚ := (3 * M + 3 - 2 * s : ℚ) / (3 * (M + 1)) with hα
  set β : ℚ := (2 * s : ℚ) / (3 * M * (M + 1)) with hβ
  have hαpos : 0 < α := by rw [hα]; apply div_pos <;> nlinarith
  have hβpos : 0 < β := by rw [hβ]; apply div_pos <;> nlinarith
  have hαβ : β ≤ α := by
    rw [hα, hβ, div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_nonneg (by positivity : (0:ℚ) ≤ 3 * ((M:ℚ) + 1) ^ 2) (by linarith : (0:ℚ) ≤ 3 * M - 2 * s)]
  have g0 : g a = α := by simp only [hgdef, sub_self]; exact G_zero' M s
  have gk : ∀ k : ℕ, 1 ≤ k → k ≤ M → g (a + k) = β := by
    intro k hk1 hk2; simp only [hgdef]
    rw [show a + (k : ℤ) - a = k by ring]; exact G_mid' M s (by exact_mod_cast hk1) (by exact_mod_cast hk2)
  have gout : ∀ x, x < a ∨ a + M < x → g x = 0 := by
    intro x hx; simp only [hgdef]; exact G_out' M s (by omega)
  have gpos : ∀ k : ℕ, k ≤ M → 0 < g (a + k) := by
    intro k hk
    rcases Nat.eq_zero_or_pos k with rfl | hk1
    · simpa [g0] using hαpos
    · rw [gk k hk1 hk]; exact hβpos
  obtain ⟨k0, hk0, hmin⟩ := exists_min_image (range (M + 1)) (fun k : ℕ => p (a + k) / g (a + k))
    ⟨0, by simp⟩
  have hk0' : k0 ≤ M := Nat.lt_succ_iff.1 (mem_range.1 hk0)
  set lam := p (a + k0) / g (a + k0) with hlam
  have hlam0 : 0 ≤ lam := div_nonneg (hn _) (gpos k0 hk0').le
  have hle : ∀ k : ℕ, k ≤ M → lam * g (a + k) ≤ p (a + k) := by
    intro k hk
    have := hmin k (mem_range.2 (by omega))
    rwa [le_div_iff₀ (gpos k hk)] at this
  set r : ℤ → ℚ := fun x => p x - lam * g x with hrdef
  have hr : Hyp M a S r := by
    refine ⟨fun x => ?_, fun x hx => ?_, fun k k1 k2 => ?_, ?_⟩
    · by_cases hx : a ≤ x ∧ x ≤ a + M
      · have := hle (x - a).toNat (by omega)
        rw [show a + ((x - a).toNat : ℤ) = x by omega] at this
        simp only [hrdef]; linarith
      · simp only [hrdef]; rw [hsup x (by omega), gout x (by omega)]; simp
    · simp only [hrdef]; rw [hsup x hx, gout x hx]; simp
    · have hp := hc k k1 k2
      have hgk := gk k k1 (by omega)
      have hgk1 : g (a + k + 1) = β := by
        have := gk (k + 1) (by omega) k2; push_cast at this; rwa [← add_assoc] at this
      have hgkm : β ≤ g (a + k - 1) := by
        rcases eq_or_lt_of_le k1 with e | e
        · subst e; simp only [Nat.cast_one, add_sub_cancel_right, g0]; exact hαβ
        · have := gk (k - 1) (by omega) (by omega)
          rw [Nat.cast_sub (by omega), Nat.cast_one, ← add_sub_assoc] at this; rw [this]
      simp only [hrdef]
      nlinarith
    · have eg0 : ∑ k ∈ range (M + 1), g (a + k) = α + M * β := by
        rw [sum_range_succ']
        simp only [Nat.cast_zero, add_zero, g0]
        rw [sum_congr rfl (fun k hk => gk (k + 1) (by omega) (by
          have := mem_range.1 hk; omega)), sum_const, card_range, nsmul_eq_mul]; ring
      have eg1 : ∑ k ∈ range (M + 1), ((a : ℚ) + k) * g (a + k) = a * α + β * (M * a + M * (M + 1) / 2) := by
        rw [sum_range_succ']
        simp only [Nat.cast_zero, add_zero, g0]
        rw [sum_congr rfl (fun k hk => by rw [gk (k + 1) (by omega) (by
          have := mem_range.1 hk; omega)])]
        rw [← sum_mul]
        have : ∑ k ∈ range M, ((a : ℚ) + ((k + 1 : ℕ) : ℚ)) = M * a + M * (M + 1) / 2 := by
          rw [← sum_succ_cast M]
          rw [show (M : ℚ) * a = ∑ k ∈ range M, (a : ℚ) by simp [mul_comm]]
          rw [← sum_add_distrib]; exact sum_congr rfl (fun k _ => by push_cast; ring)
        rw [this]; ring
      have hsQ : (s : ℚ) = S - 3 * a := by exact_mod_cast hs
      have gmean : 3 * (a * α + β * (M * a + M * (M + 1) / 2)) = S * (α + M * β) := by
        have hS' : (S : ℚ) = s + 3 * a := by linarith
        rw [hα, hβ, hS']; field_simp; ring
      have er0 : ∑ k ∈ range (M + 1), r (a + k) =
          ∑ k ∈ range (M + 1), p (a + k) - lam * ∑ k ∈ range (M + 1), g (a + k) := by
        rw [mul_sum, ← sum_sub_distrib]
      have er1 : ∑ k ∈ range (M + 1), ((a : ℚ) + k) * r (a + k) =
          ∑ k ∈ range (M + 1), ((a : ℚ) + k) * p (a + k) -
            lam * ∑ k ∈ range (M + 1), ((a : ℚ) + k) * g (a + k) := by
        rw [mul_sum, ← sum_sub_distrib]; exact sum_congr rfl (fun k _ => by simp only [hrdef]; ring)
      rw [er0, er1, eg0, eg1, mul_sub, hm]; linear_combination (-lam) * gmean
  have hz : r (a + k0) = 0 := by
    simp only [hrdef, hlam]; rw [div_mul_cancel₀ _ (gpos k0 hk0').ne']; ring
  have hrc := hred a S r hr (zero_prop hr.1 hr.2.2.1 hk0' hz)
  have := CM3.add (a := 1) (b := lam) (by norm_num) hlam0 hrc hg
  have e : (fun x => 1 * r x + lam * g x) = p := by funext x; simp only [hrdef]; ring
  rwa [e] at this

/-- Core induction for `gen_pww`. -/
theorem pww_main : ∀ (M : ℕ) (a S : ℤ) (p : ℤ → ℚ), Hyp M a S p → CM3 S p := by
  intro M
  induction M using Nat.strong_induction_on with
  | _ M ih =>
  intro a S p h
  have hred : ∀ a S p, Hyp M a S p → (p a = 0 ∨ p (a + M) = 0) → CM3 S p := by
    intro a S p h hz
    cases M with
    | zero =>
      have hz' : p a = 0 := by simpa using hz
      have : p = fun _ => 0 := by
        funext x
        by_cases hx : x = a
        · rw [hx]; exact hz'
        · exact h.2.1 x (by push_cast; omega)
      rw [this]; exact CM3.zero S
    | succ M =>
      rcases hz with hz | hz
      · exact ih M (by omega) (a + 1) S p (trimL h hz)
      · exact ih M (by omega) a S p (trimR h hz)
  by_cases hz : p a = 0 ∨ p (a + M) = 0
  · exact hred a S p h hz
  push_neg at hz
  have h0 : 0 < p a := lt_of_le_of_ne (h.1 a) (Ne.symm hz.1)
  have hM' : 0 < p (a + M) := lt_of_le_of_ne (h.1 _) (Ne.symm hz.2)
  obtain ⟨hn, hsup, hc, hm⟩ := h
  rcases Nat.lt_or_ge M 2 with hM2 | hM2
  · interval_cases M
    · -- M = 0: a point mass, S = 3a
      simp only [zero_add, range_one, sum_singleton, Nat.cast_zero, add_zero] at hm
      have hS : (S : ℚ) = 3 * a := by
        have := mul_right_cancel₀ h0.ne' (show (3 * a : ℚ) * p a = S * p a by linarith)
        linarith
      refine CM3.single (a, a, a) (p a) h0.le (by
        have : ((3 * a : ℤ) : ℚ) = S := by push_cast; linarith
        have := (Int.cast_inj (α := ℚ)).1 this; dsimp only; omega) (fun x => ?_)
      by_cases hx : x = a
      · subst hx; simp [cnt]; ring
      · rw [hsup x (by push_cast at *; omega)]; simp [cnt, Ne.symm hx]
    · -- M = 1: two points
      obtain ⟨hl, hu⟩ := mean_range (le_refl 1) ⟨hn, hsup, hc, hm⟩ h0 hM'
      simp only [Nat.cast_one] at hl hu hM'
      simp only [sum_range_succ, sum_range_zero, zero_add, Nat.cast_zero, add_zero, Nat.cast_one] at hm
      have hsup' : ∀ x, x ≠ a → x ≠ a + 1 → p x = 0 := fun x h1 h2 =>
        hsup x (by push_cast; omega)
      rcases (show S - 3 * a = 1 ∨ S - 3 * a = 2 by omega) with e | e
      · have hSq : (S : ℚ) = 3 * a + 1 := by
          have : ((S - 3 * a : ℤ) : ℚ) = 1 := by exact_mod_cast e
          push_cast at this; linarith
        rw [hSq] at hm
        refine CM3.single (a, a, a + 1) (3 * p (a + 1)) (by linarith) (by dsimp only; omega) (fun x => ?_)
        by_cases h1 : x = a
        · subst h1; simp [cnt]; linarith
        · by_cases h2 : x = a + 1
          · subst h2; simp [cnt]
          · rw [hsup' x h1 h2]; simp [cnt, Ne.symm h1, Ne.symm h2]
      · have hSq : (S : ℚ) = 3 * a + 2 := by
          have : ((S - 3 * a : ℤ) : ℚ) = 2 := by exact_mod_cast e
          push_cast at this; linarith
        rw [hSq] at hm
        refine CM3.single (a, a + 1, a + 1) (3 * p a) (by linarith) (by dsimp only; omega) (fun x => ?_)
        by_cases h1 : x = a
        · subst h1; simp [cnt]
        · by_cases h2 : x = a + 1
          · subst h2; simp [cnt]; linarith
          · rw [hsup' x h1 h2]; simp [cnt, Ne.symm h1, Ne.symm h2]
  · obtain ⟨hl, hu⟩ := mean_range (by omega) ⟨hn, hsup, hc, hm⟩ h0 hM'
    by_cases hS : 2 * (S - 3 * a) ≤ 3 * M
    · exact peel hM2 hred ⟨hn, hsup, hc, hm⟩ h0 hM' hl hS
    · have hR := hyp_reflect (M := M) (a := a) (S := S) ⟨hn, hsup, hc, hm⟩
      have hR' := peel hM2 hred hR
        (by show 0 < p (2 * a + M - a); rw [show 2 * a + (M : ℤ) - a = a + M by ring]; exact hM')
        (by show 0 < p (2 * a + M - (a + M)); rw [show 2 * a + (M : ℤ) - (a + M) = a by ring]; exact h0)
        (by omega) (by omega)
      have := CM3.reflect (2 * a + M) hR'
      rw [show 3 * (2 * a + (M : ℤ)) - (3 * (2 * a + M) - S) = S by ring] at this
      convert this using 1
      funext x; ring_nf

/-- **Theorem gen_pww (ATG v3).** Every interval-concave pmf `p` on `{0,…,N}` with
`3·mean(p) = S ∈ [N, 2N]` is 3-completely mixable with sum `S` (combinatorially, `CM3`).
(The hypothesis `S ∈ [N, 2N]` is not needed: the mean range is derived.) -/
theorem gen_pww (N : ℕ) (S : ℤ) (p : ℤ → ℚ) (hn : ∀ x, 0 ≤ p x)
    (hsup : ∀ x, x < 0 ∨ (N : ℤ) < x → p x = 0)
    (hconc : ∀ x : ℤ, 1 ≤ x → x + 1 ≤ N → p (x - 1) + p (x + 1) ≤ 2 * p x)
    (hmass : ∑ k ∈ range (N + 1), p k = 1)
    (hmean : 3 * ∑ k ∈ range (N + 1), (k : ℚ) * p k = S) : CM3 S p := by
  refine pww_main N 0 S p ⟨hn, fun x hx => hsup x (by simpa using hx), fun k h1 h2 => ?_, ?_⟩
  · have := hconc k (by exact_mod_cast h1) (by exact_mod_cast h2); simpa using this
  · simp only [zero_add, Int.cast_zero]; rw [hmass, hmean]; ring

end ATG.Mix
