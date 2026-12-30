import ATG.Mix

/-! # Theorem `gns` of ATG v3: the two-level core `G_{N,S}` is 3-completely mixable. -/

open Finset

namespace ATG.Mix

/-- The two-level distribution `G_{N,S}` on `{0,…,N}`. -/
def G (N S : ℕ) (x : ℤ) : ℚ :=
  if x = 0 then (3 * N + 3 - 2 * S : ℚ) / (3 * (N + 1))
  else if 1 ≤ x ∧ x ≤ N then (2 * S : ℚ) / (3 * N * (N + 1)) else 0

/-- Triples in the box `{0,…,N}³`. -/
def InBox (N : ℕ) (t : Trip) : Prop :=
  0 ≤ t.1 ∧ t.1 ≤ N ∧ 0 ≤ t.2.1 ∧ t.2.1 ≤ N ∧ 0 ≤ t.2.2 ∧ t.2.2 ≤ N

lemma sum_cnt_box {N : ℕ} {t : Trip} (h : InBox N t) :
    ∑ x ∈ Icc (0 : ℤ) N, cnt x t = 3 := by
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := h
  simp only [cnt, sum_add_distrib, sum_ite_eq, mem_Icc]
  rw [if_pos ⟨h1, h2⟩, if_pos ⟨h3, h4⟩, if_pos ⟨h5, h6⟩]; norm_num

lemma sum_mul_cnt_box {N : ℕ} {t : Trip} (h : InBox N t) :
    ∑ x ∈ Icc (0 : ℤ) N, (x : ℚ) * cnt x t = t.1 + t.2.1 + t.2.2 := by
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := h
  simp only [cnt, mul_add, mul_ite, mul_one, mul_zero, sum_add_distrib]
  have e : ∀ c : ℤ, 0 ≤ c → c ≤ N →
      ∑ x ∈ Icc (0 : ℤ) N, (if c = x then (x : ℚ) else 0) = c := by
    intro c hc1 hc2
    rw [sum_ite_eq]; simp [hc1, hc2]
  rw [e _ h1 h2, e _ h3 h4, e _ h5 h6]

lemma sum_Icc_one_cast (N : ℕ) : ∑ x ∈ Icc (1 : ℤ) N, (x : ℚ) = N * (N + 1) / 2 := by
  induction N with
  | zero => simp
  | succ n ih =>
    rw [show ((n + 1 : ℕ) : ℤ) = (n : ℤ) + 1 by push_cast; ring,
      ← Finset.insert_Icc_right_eq_Icc_add_one (by omega), sum_insert (by simp), ih]
    push_cast; ring

/-- **Flat-marginal reduction.** A nonnegative weighting of box triples with sum `S` whose summed
coordinate marginal is a positive constant `C` on `{1,…,N}` yields `G_{N,S}` as a 3-CM law. -/
theorem cm3_G_of_flat {N S : ℕ} (hN : 1 ≤ N) (hS : 1 ≤ S)
    (T : Finset Trip) (w : Trip → ℚ) (C : ℚ) (hC : 0 < C)
    (hw : ∀ t ∈ T, 0 ≤ w t) (hs : ∀ t ∈ T, t.1 + t.2.1 + t.2.2 = S)
    (hb : ∀ t ∈ T, InBox N t)
    (hflat : ∀ x : ℤ, 1 ≤ x → x ≤ N → ∑ t ∈ T, w t * cnt x t = C) :
    CM3 S (G N S) := by
  set M : ℤ → ℚ := fun x => ∑ t ∈ T, w t * cnt x t with hM
  set W : ℚ := ∑ t ∈ T, w t with hW
  have hN' : (0 : ℚ) < N := by exact_mod_cast hN
  have hS' : (0 : ℚ) < S := by exact_mod_cast hS
  -- total count and first moment of `M` over the box
  have htot : ∑ x ∈ Icc (0 : ℤ) N, M x = 3 * W := by
    simp only [hM, hW]; rw [sum_comm, mul_sum]
    refine sum_congr rfl (fun t ht => ?_)
    rw [← mul_sum, sum_cnt_box (hb t ht)]; ring
  have hmom : ∑ x ∈ Icc (0 : ℤ) N, (x : ℚ) * M x = S * W := by
    simp only [hM, hW, mul_sum]; rw [sum_comm]
    refine sum_congr rfl (fun t ht => ?_)
    have := sum_mul_cnt_box (hb t ht)
    calc ∑ x ∈ Icc (0 : ℤ) N, (x : ℚ) * (w t * cnt x t)
        = w t * ∑ x ∈ Icc (0 : ℤ) N, (x : ℚ) * cnt x t := by
          rw [mul_sum]; exact sum_congr rfl (fun x _ => by ring)
      _ = _ := by rw [this]; have h := hs t ht; rw [mul_comm]; congr 1; exact_mod_cast h
  have hsplit : Icc (0 : ℤ) N = insert (0 : ℤ) (Icc (1 : ℤ) N) := by
    ext x; simp only [mem_Icc, mem_insert]; omega
  have hflat' : ∀ x ∈ Icc (1 : ℤ) N, M x = C := fun x hx => by
    simp only [mem_Icc] at hx; exact hflat x hx.1 hx.2
  rw [hsplit, sum_insert (by simp), sum_congr rfl hflat', sum_const, Int.card_Icc] at htot
  rw [hsplit, sum_insert (by simp)] at hmom
  rw [sum_congr rfl (fun x hx => by rw [hflat' x hx]), ← sum_mul, sum_Icc_one_cast] at hmom
  simp only [Int.cast_zero, zero_mul, zero_add] at hmom
  have hcard : ((N : ℤ) + 1 - 1).toNat = N := by omega
  rw [hcard, nsmul_eq_mul] at htot
  -- scale
  set lam : ℚ := 2 * S / (N * (N + 1) * C) with hlam
  have hlam0 : 0 ≤ lam := by positivity
  refine ⟨T, fun t => lam * w t, fun t ht => mul_nonneg hlam0 (hw t ht),
    fun t ht => by exact_mod_cast hs t ht, fun x => ?_⟩
  have hsum : ∑ t ∈ T, lam * w t * cnt x t = lam * M x := by
    simp only [hM, mul_sum]; exact sum_congr rfl (fun t _ => by ring)
  rw [hsum]
  by_cases h0 : x = 0
  · subst h0
    simp only [G, if_true]
    have hM0 : M 0 = 3 * W - N * C := by linarith
    have hWv : W = C * (N * (N + 1) / 2) / S := by
      field_simp; linarith
    rw [hM0, hWv, hlam]; field_simp
  · by_cases hx : 1 ≤ x ∧ x ≤ N
    · simp only [G, if_neg h0, if_pos hx]
      have hMx : M x = C := hflat x hx.1 hx.2
      rw [hMx, hlam]; field_simp
    · simp only [G, if_neg h0, if_neg hx, mul_zero]
      have : M x = 0 := by
        simp only [hM]
        refine sum_eq_zero (fun t ht => ?_)
        obtain ⟨h1, h2, h3, h4, h5, h6⟩ := hb t ht
        have hx' : x < 0 ∨ (N : ℤ) < x := by omega
        simp only [cnt]
        rw [if_neg (by omega), if_neg (by omega), if_neg (by omega)]; ring
      rw [this, mul_zero]

end ATG.Mix

namespace ATG.Mix

/-- Case `K = 0` or `K = 1` (`S ∈ {N, N+1}`): weight `1` on `(0, u, S - u)`. -/
theorem gns_small {N S : ℕ} (hN : 2 ≤ N) (h1 : N ≤ S) (h2 : S ≤ N + 1) : CM3 S (G N S) := by
  set lo : ℤ := (S : ℤ) - N with hlo
  let T : Finset Trip := (Icc lo (N : ℤ)).image (fun u => ((0 : ℤ), u, (S : ℤ) - u))
  have hinj : Set.InjOn (fun u : ℤ => ((0 : ℤ), u, (S : ℤ) - u)) (Icc lo (N : ℤ) : Set ℤ) := by
    intro a _ b _ h; simp only [Prod.mk.injEq] at h; exact h.2.1
  refine cm3_G_of_flat (N := N) (S := S) (by omega) (by omega) T (fun _ => 1) 2 (by norm_num)
    (fun _ _ => by norm_num) ?_ ?_ ?_
  · intro t ht
    obtain ⟨u, _, rfl⟩ := mem_image.1 ht; simp
  · intro t ht
    obtain ⟨u, hu, rfl⟩ := mem_image.1 ht
    simp only [mem_Icc] at hu
    dsimp only [InBox]
    refine ⟨le_refl _, by omega, by omega, hu.2, by omega, by omega⟩
  · intro x hx1 hxN
    simp only [T, one_mul]
    rw [sum_image hinj]
    simp only [cnt, sum_add_distrib, sum_ite_eq', mem_Icc]
    rw [sum_eq_zero (fun u _ => by rw [if_neg (by omega)])]
    have e3 : ∑ u ∈ Icc lo (N : ℤ), (if (S : ℤ) - u = x then (1 : ℚ) else 0) =
        ∑ u ∈ Icc lo (N : ℤ), (if (S : ℤ) - x = u then (1 : ℚ) else 0) := by
      refine sum_congr rfl (fun u _ => ?_)
      congr 1; apply propext; constructor <;> intro h <;> omega
    rw [e3, sum_ite_eq]
    simp only [mem_Icc]
    rw [if_pos (by omega), if_pos (by omega)]; norm_num

end ATG.Mix
