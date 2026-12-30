import ATG.Gns
import ATG.GnsSeq

/-! Theorem `gns`, case `K = S - N ≥ 2`. -/

open Finset

namespace ATG.Mix

open Seq

variable {N K : ℕ}

/-- Main triples `(a, r - a, S - r)`, `r ∈ [K, N]`, `a ∈ [1, r - 1]`. -/
def mainIdx (N K : ℕ) : Finset (Σ _ : ℕ, ℕ) := (Icc K N).sigma (fun r => Icc 1 (r - 1))

def mainTrip (N K : ℕ) (p : Σ _ : ℕ, ℕ) : Trip :=
  ((p.2 : ℤ), (p.1 : ℤ) - p.2, ((N + K : ℕ) : ℤ) - p.1)

lemma mainTrip_injOn : Set.InjOn (mainTrip N K) (mainIdx N K : Set (Σ _ : ℕ, ℕ)) := by
  intro p _ q _ h
  simp only [mainTrip, Prod.mk.injEq] at h
  obtain ⟨h1, h2, _⟩ := h
  have e2 : p.2 = q.2 := by exact_mod_cast h1
  have e1 : p.1 = q.1 := by omega
  exact Sigma.ext e1 (heq_of_eq e2)

/-- Inner count: for `x ≥ 1`, `∑_{a=1}^{r-1} cnt x (a, r-a, S-r) = 2·[x+1 ≤ r] + (r-1)·[S - r = x]`. -/
lemma inner_count (x : ℤ) (hx : 1 ≤ x) (r : ℕ) (hr : 1 ≤ r) (S : ℤ) :
    ∑ a ∈ Icc 1 (r - 1), cnt x ((a : ℤ), (r : ℤ) - a, S - r) =
      (if x + 1 ≤ r then 2 else 0) + (if S - r = x then (r : ℚ) - 1 else 0) := by
  simp only [cnt, sum_add_distrib]
  have hA : ∑ a ∈ Icc 1 (r - 1), (if ((a : ℕ) : ℤ) = x then (1 : ℚ) else 0) =
      if x + 1 ≤ r then 1 else 0 := by
    rw [show (∑ a ∈ Icc 1 (r - 1), (if ((a : ℕ) : ℤ) = x then (1 : ℚ) else 0)) =
        ∑ a ∈ Icc 1 (r - 1), (if x.toNat = a then (1 : ℚ) else 0) from
      sum_congr rfl (fun a _ => by congr 1; apply propext; constructor <;> intro h <;> omega)]
    rw [sum_ite_eq]; simp only [mem_Icc]
    by_cases h : x + 1 ≤ r
    · rw [if_pos (by omega), if_pos h]
    · rw [if_neg (by omega), if_neg h]
  have hB : ∑ a ∈ Icc 1 (r - 1), (if (r : ℤ) - ((a : ℕ) : ℤ) = x then (1 : ℚ) else 0) =
      if x + 1 ≤ r then 1 else 0 := by
    rw [show (∑ a ∈ Icc 1 (r - 1), (if (r : ℤ) - ((a : ℕ) : ℤ) = x then (1 : ℚ) else 0)) =
        ∑ a ∈ Icc 1 (r - 1), (if ((r : ℤ) - x).toNat = a then (1 : ℚ) else 0) from
      sum_congr rfl (fun a ha => by
        simp only [mem_Icc] at ha
        congr 1; apply propext; constructor <;> intro h <;> omega)]
    rw [sum_ite_eq]; simp only [mem_Icc]
    by_cases h : x + 1 ≤ r
    · rw [if_pos (by omega), if_pos h]
    · rw [if_neg (by omega), if_neg h]
  have hC : ∑ a ∈ Icc 1 (r - 1), (if S - (r : ℤ) = x then (1 : ℚ) else 0) =
      ((r - 1 : ℕ) : ℚ) * (if S - (r : ℤ) = x then 1 else 0) := by
    split_ifs <;> simp
  rw [hA, hB, hC, Nat.cast_sub hr]
  push_cast
  split_ifs <;> ring

lemma Tt_K_pos (hK : 2 ≤ K) (hNK : 2 * K ≤ N) : 0 < Tt N K K := by
  have hP : 0 < P N K K := by
    rw [P_succ (by omega), P_succ (by omega)]
    have h0 : D N K K = 0 := by unfold D; ring
    have h1 : 0 < D N K (K + 1) := by
      unfold D; push_cast
      have : ((K : ℚ) + 1) < N := by exact_mod_cast (show K + 1 < N by omega)
      nlinarith
    have h2 := P_nonneg (N := N) (K := K) (r := K + 1 + 1) (by omega)
    rw [h0]; push_cast; nlinarith
  unfold Tt
  have : (2 : ℚ) ≤ K := by exact_mod_cast hK
  exact div_pos hP (by nlinarith)

/-- Summed marginal of the main family at `x ∈ [1, N]`. -/
lemma main_marginal (hK : 2 ≤ K) (hKN : K ≤ N) (x : ℤ) (hx1 : 1 ≤ x) (hxN : x ≤ N) :
    ∑ p ∈ mainIdx N K, wr N K p.1 * cnt x (mainTrip N K p) =
      2 * Tt N K (max K (x.toNat + 1)) +
        (if K ≤ ((N + K : ℕ) : ℤ) - x ∧ ((N + K : ℕ) : ℤ) - x ≤ N then
          (((N + K : ℕ) : ℚ) - x - 1) * wr N K (((N + K : ℕ) : ℤ) - x).toNat else 0) := by
  unfold mainIdx mainTrip
  rw [sum_sigma]
  have hin : ∀ r ∈ Icc K N, ∑ a ∈ Icc 1 (r - 1), wr N K r *
      cnt x (((a : ℕ) : ℤ), (r : ℤ) - (a : ℕ), ((N + K : ℕ) : ℤ) - r) =
      wr N K r * ((if x + 1 ≤ r then 2 else 0) +
        (if ((N + K : ℕ) : ℤ) - r = x then (r : ℚ) - 1 else 0)) := by
    intro r hr
    simp only [mem_Icc] at hr
    rw [← mul_sum, inner_count x hx1 r (by omega)]
  rw [sum_congr rfl hin]
  simp only [mul_add, sum_add_distrib, mul_ite, mul_zero]
  congr 1
  · have hf : ∑ r ∈ Icc K N, (if x + 1 ≤ (r : ℤ) then wr N K r * 2 else 0) =
        2 * ∑ r ∈ Icc (max K (x.toNat + 1)) N, wr N K r := by
      rw [← sum_filter, mul_sum]
      have : (Icc K N).filter (fun r : ℕ => x + 1 ≤ (r : ℤ)) = Icc (max K (x.toNat + 1)) N := by
        ext r; simp only [mem_filter, mem_Icc]; omega
      rw [this]; exact sum_congr rfl (fun r _ => by ring)
    rw [hf, sum_wr (N + 1 - max K (x.toNat + 1)) _ (by omega)]
  · rw [show (∑ r ∈ Icc K N, (if ((N + K : ℕ) : ℤ) - r = x then wr N K r * ((r : ℚ) - 1) else 0)) =
        ∑ r ∈ Icc K N, (if (((N + K : ℕ) : ℤ) - x).toNat = r then wr N K r * ((r : ℚ) - 1) else 0) from
      sum_congr rfl (fun r hr => by
        simp only [mem_Icc] at hr
        congr 1; apply propext; constructor <;> intro h <;> omega)]
    rw [sum_ite_eq]
    simp only [mem_Icc]
    by_cases h : K ≤ ((N + K : ℕ) : ℤ) - x ∧ ((N + K : ℕ) : ℤ) - x ≤ N
    · rw [if_pos (by omega), if_pos h]
      have : ((((N + K : ℕ) : ℤ) - x).toNat : ℚ) = ((N + K : ℕ) : ℚ) - x := by
        have h0 : (0 : ℤ) ≤ ((N + K : ℕ) : ℤ) - x := by omega
        have := Int.toNat_of_nonneg h0
        exact_mod_cast this
      rw [this]; ring
    · rw [if_neg (by omega), if_neg h]

def zTrip (N K u : ℕ) : Trip := (0, (u : ℤ), ((N + K : ℕ) : ℤ) - u)
def zw (N K u : ℕ) : ℚ := (2 * Tt N K K - Mp N K u) / 2

lemma z_count (x : ℤ) (hx : 1 ≤ x) :
    ∑ u ∈ Icc K N, zw N K u * cnt x (zTrip N K u) =
      (if K ≤ x ∧ x ≤ N then zw N K x.toNat else 0) +
      (if K ≤ ((N + K : ℕ) : ℤ) - x ∧ ((N + K : ℕ) : ℤ) - x ≤ N then
        zw N K (((N + K : ℕ) : ℤ) - x).toNat else 0) := by
  rw [show (∑ u ∈ Icc K N, zw N K u * cnt x (zTrip N K u)) =
      ∑ u ∈ Icc K N, ((if x.toNat = u ∧ 0 ≤ x then zw N K u else 0) +
        (if (((N + K : ℕ) : ℤ) - x).toNat = u ∧ 0 ≤ ((N + K : ℕ) : ℤ) - x then zw N K u else 0)) from
    sum_congr rfl (fun u _ => by
      unfold zTrip cnt; dsimp only
      have := hx
      split_ifs <;> first | (exfalso; omega) | ring)]
  rw [sum_add_distrib]
  congr 1
  · by_cases h : K ≤ x ∧ x ≤ N
    · rw [sum_eq_single x.toNat (fun b _ hb => by rw [if_neg (by omega)]) (fun hn => by
        exfalso; apply hn; simp only [mem_Icc]; omega)]
      rw [if_pos (by omega), if_pos h]
    · rw [if_neg h]
      exact sum_eq_zero (fun u hu => by simp only [mem_Icc] at hu; rw [if_neg (by omega)])
  · by_cases h : K ≤ ((N + K : ℕ) : ℤ) - x ∧ ((N + K : ℕ) : ℤ) - x ≤ N
    · rw [sum_eq_single (((N + K : ℕ) : ℤ) - x).toNat (fun b _ hb => by rw [if_neg (by omega)])
        (fun hn => by exfalso; apply hn; simp only [mem_Icc]; omega)]
      rw [if_pos (by omega), if_pos h]
    · rw [if_neg h]
      exact sum_eq_zero (fun u hu => by simp only [mem_Icc] at hu; rw [if_neg (by omega)])

/-- The total marginal is flat: `2 Tt K` on `[1, N]`. -/
lemma total_flat (hK : 2 ≤ K) (hNK : 2 * K ≤ N) (x : ℤ) (hx1 : 1 ≤ x) (hxN : x ≤ N) :
    ∑ p ∈ mainIdx N K, wr N K p.1 * cnt x (mainTrip N K p) +
      ∑ u ∈ Icc K N, zw N K u * cnt x (zTrip N K u) = 2 * Tt N K K := by
  rw [main_marginal hK (by omega) x hx1 hxN, z_count x hx1]
  by_cases hxK : K ≤ x
  · set n := x.toNat with hn
    have hxn : x = (n : ℤ) := by omega
    have hm : (((N + K : ℕ) : ℤ) - x).toNat = N + K - n := by omega
    have hmax : max K (n + 1) = n + 1 := by omega
    rw [if_pos (by omega), if_pos (by omega), if_pos (by omega), hm, hmax]
    have hc : (((N + K : ℕ) : ℚ) - x - 1) = ((N + K - n : ℕ) : ℚ) - 1 := by
      rw [hxn, Nat.cast_sub (by omega)]; push_cast; ring
    rw [hc, key_rec hK (by omega) (by omega)]
    have hsym := Mp_symm (N := N) (K := K) (u := n) (by omega) (by omega)
    unfold zw; rw [hsym]; unfold Mp; ring
  · have hmax : max K (x.toNat + 1) = K := by omega
    rw [hmax, if_neg (by omega), if_neg (by omega), if_neg (by omega)]; ring

lemma zw_nonneg (hK : 2 ≤ K) (hNK : 2 * K ≤ N) {u : ℕ} (h1 : K ≤ u) (h2 : u ≤ N) :
    0 ≤ zw N K u := by
  unfold zw; have := Mp_le (N := N) hK hNK h1 h2; linarith

/-- Theorem `gns`, case `K = S - N ≥ 2`. -/
theorem gns_large (hK : 2 ≤ K) (hNK : 2 * K ≤ N) : CM3 (N + K : ℕ) (G N (N + K)) := by
  classical
  let A := (mainIdx N K).image (mainTrip N K)
  let B := (Icc K N).image (zTrip N K)
  let W : Trip → ℚ := fun t => if t.1 = 0 then zw N K t.2.1.toNat else wr N K (t.1 + t.2.1).toNat
  have hAinj : Set.InjOn (mainTrip N K) (mainIdx N K : Set _) := mainTrip_injOn
  have hBinj : Set.InjOn (zTrip N K) (Icc K N : Set ℕ) := by
    intro a _ b _ h; simp only [zTrip, Prod.mk.injEq] at h; exact_mod_cast h.2.1
  have hmemA : ∀ p ∈ mainIdx N K, 1 ≤ p.2 ∧ p.2 + 1 ≤ p.1 ∧ K ≤ p.1 ∧ p.1 ≤ N := by
    intro p hp
    simp only [mainIdx, mem_sigma, mem_Icc] at hp
    omega
  have hWA : ∀ p ∈ mainIdx N K, W (mainTrip N K p) = wr N K p.1 := by
    intro p hp
    have := hmemA p hp
    simp only [W, mainTrip]
    rw [if_neg (by omega)]
    congr 1; omega
  have hWB : ∀ u ∈ Icc K N, W (zTrip N K u) = zw N K u := by
    intro u _; simp [W, zTrip]
  have hdisj : Disjoint A B := by
    rw [Finset.disjoint_left]
    intro t htA htB
    obtain ⟨p, hp, rfl⟩ := mem_image.1 htA
    obtain ⟨u, _, hu⟩ := mem_image.1 htB
    have := hmemA p hp
    simp only [zTrip, mainTrip, Prod.mk.injEq] at hu
    omega
  refine cm3_G_of_flat (N := N) (S := N + K) (by omega) (by omega) (A ∪ B) W (2 * Tt N K K)
    (by have := Tt_K_pos (N := N) hK hNK; linarith) ?_ ?_ ?_ ?_
  · intro t ht
    rcases mem_union.1 ht with h | h
    · obtain ⟨p, hp, rfl⟩ := mem_image.1 h
      rw [hWA p hp]; have := hmemA p hp; exact wr_nonneg hK (by omega) (by omega)
    · obtain ⟨u, hu, rfl⟩ := mem_image.1 h
      rw [hWB u hu]; simp only [mem_Icc] at hu; exact zw_nonneg hK hNK hu.1 hu.2
  · intro t ht
    rcases mem_union.1 ht with h | h
    · obtain ⟨p, hp, rfl⟩ := mem_image.1 h
      simp only [mainTrip]; push_cast; ring
    · obtain ⟨u, hu, rfl⟩ := mem_image.1 h
      simp only [zTrip]; push_cast; ring
  · intro t ht
    rcases mem_union.1 ht with h | h
    · obtain ⟨p, hp, rfl⟩ := mem_image.1 h
      have := hmemA p hp
      unfold InBox mainTrip; dsimp only; push_cast; omega
    · obtain ⟨u, hu, rfl⟩ := mem_image.1 h
      simp only [mem_Icc] at hu
      unfold InBox zTrip; dsimp only; push_cast
      exact ⟨trivial, by omega, by omega, by omega, by omega, by omega⟩
  · intro x hx1 hxN
    rw [sum_union hdisj, sum_image hAinj, sum_image hBinj]
    have e1 : ∑ p ∈ mainIdx N K, W (mainTrip N K p) * cnt x (mainTrip N K p) =
        ∑ p ∈ mainIdx N K, wr N K p.1 * cnt x (mainTrip N K p) :=
      sum_congr rfl (fun p hp => by rw [hWA p hp])
    have e2 : ∑ u ∈ Icc K N, W (zTrip N K u) * cnt x (zTrip N K u) =
        ∑ u ∈ Icc K N, zw N K u * cnt x (zTrip N K u) :=
      sum_congr rfl (fun u hu => by rw [hWB u hu])
    rw [e1, e2]
    exact total_flat hK hNK x hx1 hxN

/-- **Theorem gns (ATG v3).** For `N ≥ 2` and `N ≤ S ≤ 3N/2`, the pmf `G_{N,S}` on `{0,…,N}`
is (combinatorially) 3-completely mixable with sum `S`. -/
theorem gns {N S : ℕ} (hN : 2 ≤ N) (h1 : N ≤ S) (h2 : 2 * S ≤ 3 * N) : CM3 S (G N S) := by
  by_cases hK : S ≤ N + 1
  · exact gns_small hN h1 hK
  · obtain ⟨K, rfl⟩ : ∃ K, S = N + K := ⟨S - N, by omega⟩
    exact gns_large (by omega) (by omega)

end ATG.Mix
