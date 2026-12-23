import Tfhe.Machines
import SigabaNeoDSL.Vocab.Lemmas

/-!
# Exact Homomorphic Correctness of Bootstrapped CGGI TFHE (`Tfhe.Correct`)

Proves `Pr[SecretKeyFHE.EvalError] = 0 ≤ 1 / 2^κ` (`PrLeInv`) for all `κ : ℕ` and all Boolean
inputs `(μ₁, μ₂) : Bool × Bool` under the universal `NAND` gate by combining:
1. Deterministic worst-case CBD error bounds (`|e| ≤ η`) for every coin sequence `r`.
2. Exact modulus-switching margin (`4(n + 1) < N`, `tfheRingN_gt_four`).
3. Blind-rotation CMux loop invariant (`‖err_i‖_∞ ≤ 2 · i · W · N · η`).
4. Zero-noise constant-term sample extraction (`sampleExtract_phase`) and key switching
   (`|err_ks| ≤ N · W · η`), yielding total noise `< Δ = 2^(K-3)` (`tfhe_noise_margin`).
5. Exact threshold decoding (`decodeBit_correct`) and `SigabaNeo.DSL.PrLe.of_forall_inputs`.
-/

namespace Tfhe

open FHE SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices LatticeIR Cslib

private theorem neZero_pow2 (k : ℕ) : NeZero (2 ^ k) := ⟨by positivity⟩
local instance (κ : ℕ) : NeZero (tfheQ κ) := neZero_pow2 (tfheW κ)

/-- `encodeBit` typed directly in `ZMod (tfheQ κ)` to avoid `2 ^ tfheW κ` vs `tfheQ κ` mismatch. -/
private abbrev encodeBitQ (κ : ℕ) (μ : Bool) : ZMod (tfheQ κ) :=
  encodeBit (tfheW κ) μ

private theorem mem_decodeFixedNatList_lt (n w : ℕ) (bs : List Bool) {x : ℕ}
    (hx : x ∈ decodeFixedNatList n w bs) : x < 2 ^ w := by
  unfold decodeFixedNatList at hx
  simp only [List.mem_map, BitString.listRows, List.mem_range] at hx
  obtain ⟨row, ⟨i, _, rfl⟩, rfl⟩ := hx
  exact (BitString.binaryValue_lt_two_pow _).trans_le
    (Nat.pow_le_pow_right (by decide) (by unfold BitString.listRow; exact List.length_take_le _ _))

/-! ## 1. Elementary integer / ZMod / bit-decomposition helpers -/

/-- Exact integer scalar from `cbdCoeff η q bits` prior to reduction mod `q`. -/
def cbdInt (η : ℕ) (bits : List Bool) : ℤ :=
  ((bits.take η).count true : ℤ) - (((bits.drop η).take η).count true : ℤ)

theorem cbdInt_natAbs_le (η : ℕ) (bits : List Bool) : (cbdInt η bits).natAbs ≤ η := by
  unfold cbdInt
  have h1 : (bits.take η).count true ≤ η := (List.count_le_length).trans (List.length_take_le _ _)
  have h2 : ((bits.drop η).take η).count true ≤ η := (List.count_le_length).trans (List.length_take_le _ _)
  omega

private theorem zmod_natCast_toNat {q : ℕ} {z : ℤ} (hz : 0 ≤ z) :
    ((z.toNat : ℕ) : ZMod q) = (z : ZMod q) := by
  lift z to ℕ using hz; simp

theorem cbdCoeff_cast {η q : ℕ} [NeZero q] (bits : List Bool) :
    ((cbdCoeff η q bits : ℕ) : ZMod q) = (cbdInt η bits : ZMod q) := by
  have hqpos : (0 : ℤ) < (q : ℤ) := Nat.cast_pos.mpr (NeZero.pos q)
  have hnn : (0 : ℤ) ≤ cbdInt η bits % (q : ℤ) := Int.emod_nonneg _ hqpos.ne'
  change (((cbdInt η bits % (q : ℤ)).toNat : ℕ) : ZMod q) = _
  exact (zmod_natCast_toNat (q := q) hnn).trans (ZMod.intCast_mod _ q)

theorem sampleCbdList_getElem_cast {count η q : ℕ} [NeZero q] (bits : List Bool)
    (i : ℕ) (hi : i < count) :
    (((sampleCbdList count η q bits).getD i 0 : ℕ) : ZMod q) =
      (cbdInt η (BitString.listRow (2 * η) i bits) : ZMod q) := by
  have hlen : i < (sampleCbdList count η q bits).length := by simp [sampleCbdList, hi]
  rw [List.getD_eq_getElem _ _ hlen]
  simp only [sampleCbdList, List.getElem_map, BitString.listRows, List.getElem_range]
  exact cbdCoeff_cast _

/-- Coefficient-wise `ℤ`-to-`ZMod q` reduction of a negacyclic polynomial. -/
def redPolyInt {N : ℕ} (q : ℕ) (p : Negacyclic ℤ N) : Negacyclic (ZMod q) N :=
  Negacyclic.ofCoeffs fun i => (p.coeffs i : ZMod q)

@[simp] theorem redPolyInt_coeffs {N q : ℕ} (p : Negacyclic ℤ N) (i : Fin N) :
    (redPolyInt q p).coeffs i = (p.coeffs i : ZMod q) := rfl

theorem redPolyInt_add {N q : ℕ} (p r : Negacyclic ℤ N) :
    redPolyInt q (p + r) = redPolyInt q p + redPolyInt q r := by
  ext i; simp [redPolyInt, Negacyclic.coeffs_add]

theorem redPolyInt_zero {N q : ℕ} : redPolyInt q (0 : Negacyclic ℤ N) = 0 := by
  ext i; simp [redPolyInt]

theorem redPolyInt_mul {N q : ℕ} (p r : Negacyclic ℤ N) :
    redPolyInt q (p * r) = redPolyInt q p * redPolyInt q r := by
  ext i
  simp only [redPolyInt_coeffs, Negacyclic.coeffs_mul, Cslib.negacyclicMul, Matrix.mulVec,
    dotProduct, Cslib.rotMatrix, Matrix.of_apply, Int.cast_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs <;> simp

theorem redPolyInt_monomial {N q : ℕ} (e : ℕ) :
    redPolyInt q (monomialPoly (R := ℤ) (N := N) e) = monomialPoly (R := ZMod q) (N := N) e := by
  ext i
  simp only [redPolyInt_coeffs, monomialPoly]
  split_ifs <;> simp [Negacyclic.coeffs_ofCoeffs] <;> split_ifs <;> simp

theorem redPolyInt_sum {N q : ℕ} {ι : Type*} (s : Finset ι) (f : ι → Negacyclic ℤ N) :
    redPolyInt q (∑ x ∈ s, f x) = ∑ x ∈ s, redPolyInt q (f x) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [redPolyInt_zero]
  | insert a s ha ih => rw [Finset.sum_insert ha, redPolyInt_add, ih, Finset.sum_insert ha]

/-- `ℓ_∞` norm bound `‖p‖_∞ ≤ B` for an integer negacyclic polynomial. -/
def polyIntLe {N : ℕ} (p : Negacyclic ℤ N) (B : ℕ) : Prop :=
  ∀ i : Fin N, (p.coeffs i).natAbs ≤ B

theorem polyIntLe_add {N : ℕ} {p r : Negacyclic ℤ N} {Bp Br : ℕ}
    (hp : polyIntLe p Bp) (hr : polyIntLe r Br) : polyIntLe (p + r) (Bp + Br) := by
  intro i; rw [Negacyclic.coeffs_add]
  exact (Int.natAbs_add_le _ _).trans (Nat.add_le_add (hp i) (hr i))

theorem polyIntLe_zero {N : ℕ} : polyIntLe (0 : Negacyclic ℤ N) 0 := fun i => by simp

theorem polyIntLe_sum {N : ℕ} {ι : Type*} (s : Finset ι) (f : ι → Negacyclic ℤ N) (B : ℕ)
    (hf : ∀ x ∈ s, polyIntLe (f x) B) : polyIntLe (∑ x ∈ s, f x) (s.card * B) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using polyIntLe_zero
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.card_insert_of_notMem ha, Nat.add_mul, one_mul, add_comm (s.card * B) B]
    exact polyIntLe_add (hf a (Finset.mem_insert_self a s))
      (ih fun x hx => hf x (Finset.mem_insert_of_mem hx))

theorem polyIntLe_monomial_mul {N : ℕ} (e : ℕ) {p : Negacyclic ℤ N} {B : ℕ} (hp : polyIntLe p B) :
    polyIntLe (monomialPoly (R := ℤ) (N := N) e * p) B := by
  intro i
  rw [Negacyclic.coeffs_mul]
  simp only [Cslib.negacyclicMul, Matrix.mulVec, dotProduct, Cslib.rotMatrix, Matrix.of_apply, monomialPoly]
  have hN : 0 < N := Nat.pos_of_ne_zero (fun h => by have := i.isLt; omega)
  set r := e % (2 * N)
  have hrlt : r < 2 * N := Nat.mod_lt e (by omega)
  by_cases hr : r < N
  · simp only [hr, ↓reduceIte, Negacyclic.coeffs_ofCoeffs]
    let j₀ : Fin N := if h : r ≤ i.val then ⟨i.val - r, by omega⟩ else ⟨i.val + N - r, by have := i.isLt; omega⟩
    rw [Finset.sum_eq_single j₀]
    · by_cases hle : r ≤ i.val
      · simp only [j₀, hle, ↓reduceDIte, Fin.le_def]
        have h1 : i.val - r ≤ i.val := Nat.sub_le _ _
        have h2 : i.val - (i.val - r) = r := by omega
        simp only [h1, ↓reduceDIte, h2, ↓reduceIte, one_mul]
        exact hp ⟨i.val - r, by omega⟩
      · simp only [j₀, hle, ↓reduceDIte, Fin.le_def]
        have h1 : ¬ (i.val + N - r ≤ i.val) := by omega
        have h2 : N + i.val - (i.val + N - r) = r := by omega
        simp only [h1, ↓reduceDIte, h2, ↓reduceIte, neg_mul, one_mul, Int.natAbs_neg]
        exact hp ⟨i.val + N - r, by have := i.isLt; omega⟩
    · intro j _ hj
      by_cases hji : j ≤ i
      · have hne : i.val - j.val ≠ r := by
          intro heq; apply hj; apply Fin.ext
          have hjv : j.val ≤ i.val := Fin.le_def.mp hji
          have hri : r ≤ i.val := by omega
          simp [j₀, hri]; omega
        simp [hji, hne]
      · have hne : N + i.val - j.val ≠ r := by
          intro heq; apply hj; apply Fin.ext
          have hjv : i.val < j.val := Nat.lt_of_not_le (fun h => hji (Fin.le_def.mpr h))
          have hri : ¬ (r ≤ i.val) := by have := j.isLt; omega
          simp [j₀, hri]; omega
        simp [hji, hne]
    · intro h; exact absurd (Finset.mem_univ _) h
  · simp only [hr, ↓reduceIte, Negacyclic.coeffs_ofCoeffs]
    set r' := r - N
    have hr' : r' < N := by omega
    let j₀ : Fin N := if h : r' ≤ i.val then ⟨i.val - r', by omega⟩ else ⟨i.val + N - r', by have := i.isLt; omega⟩
    rw [Finset.sum_eq_single j₀]
    · by_cases hle : r' ≤ i.val
      · simp only [j₀, hle, ↓reduceDIte, Fin.le_def]
        have h1 : i.val - r' ≤ i.val := Nat.sub_le _ _
        have h2 : i.val - (i.val - r') = r' := by omega
        simp only [h1, ↓reduceDIte, h2, ↓reduceIte, neg_mul, one_mul, Int.natAbs_neg]
        exact hp ⟨i.val - r', by omega⟩
      · simp only [j₀, hle, ↓reduceDIte, Fin.le_def]
        have h1 : ¬ (i.val + N - r' ≤ i.val) := by omega
        have h2 : N + i.val - (i.val + N - r') = r' := by omega
        simp only [h1, ↓reduceDIte, h2, ↓reduceIte, neg_neg, one_mul]
        exact hp ⟨i.val + N - r', by have := i.isLt; omega⟩
    · intro j _ hj
      by_cases hji : j ≤ i
      · have hne : i.val - j.val ≠ r' := by
          intro heq; apply hj; apply Fin.ext
          have hjv : j.val ≤ i.val := Fin.le_def.mp hji
          have hri : r' ≤ i.val := by omega
          simp [j₀, hri]; omega
        simp [hji, hne]
      · have hne : N + i.val - j.val ≠ r' := by
          intro heq; apply hj; apply Fin.ext
          have hjv : i.val < j.val := Nat.lt_of_not_le (fun h => hji (Fin.le_def.mpr h))
          have hri : ¬ (r' ≤ i.val) := by have := j.isLt; omega
          simp [j₀, hri]; omega
        simp [hji, hne]
    · intro h; exact absurd (Finset.mem_univ _) h

theorem polyIntLe_binary_mul {N : ℕ} {d e : Negacyclic ℤ N} {B : ℕ}
    (hd : polyIntLe d 1) (he : polyIntLe e B) : polyIntLe (d * e) (N * B) := by
  intro i
  rw [Negacyclic.coeffs_mul]
  simp only [Cslib.negacyclicMul, Matrix.mulVec, dotProduct, Cslib.rotMatrix, Matrix.of_apply]
  have hsum : ∀ (s : Finset (Fin N)) (g : Fin N → ℤ),
      (∑ j ∈ s, g j).natAbs ≤ ∑ j ∈ s, (g j).natAbs := by
    intro s g; classical
    induction s using Finset.induction_on with
    | empty => simp
    | insert a s ha ih =>
      rw [Finset.sum_insert ha, Finset.sum_insert ha]
      exact (Int.natAbs_add_le _ _).trans (Nat.add_le_add_left ih _)
  refine (hsum Finset.univ _).trans ?_
  calc ∑ j : Fin N,
        ((if h : j ≤ i then d.coeffs ⟨i.val - j.val, by have := i.isLt; omega⟩
          else -d.coeffs ⟨N + i.val - j.val, by have := i.isLt; have := j.isLt; have : i.val < j.val := Nat.lt_of_not_le (fun hle => h (Fin.le_def.mpr hle)); omega⟩) *
         e.coeffs j).natAbs
      ≤ ∑ _j : Fin N, B := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [Int.natAbs_mul]
        have h1 : (if h : j ≤ i then d.coeffs ⟨i.val - j.val, by have := i.isLt; omega⟩
            else -d.coeffs ⟨N + i.val - j.val, by have := i.isLt; have := j.isLt; have : i.val < j.val := Nat.lt_of_not_le (fun hle => h (Fin.le_def.mpr hle)); omega⟩).natAbs ≤ 1 := by
          split_ifs
          · exact hd _
          · rw [Int.natAbs_neg]; exact hd _
        have h2 := he j
        calc _ ≤ 1 * B := Nat.mul_le_mul h1 h2
          _ = B := one_mul B
    _ = N * B := by simp

theorem monomialPoly_zero {R : Type*} [CommRing R] {N : ℕ} (hN : 0 < N) :
    monomialPoly (R := R) (N := N) 0 = 1 := by
  ext j
  simp only [monomialPoly, Nat.zero_mod, hN, ↓reduceIte, Negacyclic.coeffs_ofCoeffs,
    Negacyclic.coeffs_one]
  by_cases hj : j.val = 0
  · have : j = ⟨0, hN⟩ := Fin.ext hj; simp [hj, this]
  · have : j ≠ ⟨0, hN⟩ := fun h => hj (congrArg Fin.val h); simp [hj, this]

theorem monomialPoly_add {R : Type*} [CommRing R] {N : ℕ} (hN : 0 < N) (e1 e2 : ℕ) :
    monomialPoly (R := R) (N := N) (e1 + e2) =
      monomialPoly (R := R) (N := N) e1 * monomialPoly (R := R) (N := N) e2 := by
  -- Prove by induction on `e1` using `monomialPoly_one_mul`
  have h1 : ∀ e : ℕ, monomialPoly (R := R) (N := N) (e + 1) =
      monomialPoly (R := R) (N := N) 1 * monomialPoly (R := R) (N := N) e := by
    intro e
    ext j
    rw [Negacyclic.coeffs_mul]
    simp only [Cslib.negacyclicMul, Matrix.mulVec, dotProduct, Cslib.rotMatrix, Matrix.of_apply]
    set r := e % (2 * N) with hr_eq
    have hrlt : r < 2 * N := Nat.mod_lt e (by omega)
    have h1_lt : 1 % (2 * N) = 1 := Nat.mod_eq_of_lt (by omega)
    by_cases hN1 : N = 1
    · subst hN1
      have hj0 : j = ⟨0, by omega⟩ := Fin.ext (by have := j.isLt; omega)
      subst hj0
      simp only [Fin.sum_univ_one, Fin.le_refl, ↓reduceDIte, Nat.sub_self, monomialPoly]
      rcases (show e % 2 = 0 ∨ e % 2 = 1 by omega) with h | h <;>
        simp [Nat.add_mod, h]
    · have h1N : 1 < N := by omega
      have hm1 : ∀ k : Fin N, (monomialPoly (R := R) (N := N) 1).coeffs k = if k.val = 1 then 1 else 0 := fun k => by
        simp [monomialPoly, h1_lt, h1N]
      simp_rw [hm1]
      by_cases hj0 : j.val = 0
      · have hj' : j = ⟨0, hN⟩ := Fin.ext hj0; subst hj'
        let k0 : Fin N := ⟨N - 1, by omega⟩
        rw [Finset.sum_eq_single k0]
        · have hkle : ¬ (N - 1 ≤ 0) := by omega
          have hsub : N + 0 - (N - 1) = 1 := by omega
          simp only [Fin.le_def, k0, hkle, ↓reduceDIte, hsub, ↓reduceIte, neg_mul, one_mul,
            monomialPoly, ← hr_eq]
          by_cases hre : r + 1 < N
          · have hmod : (e + 1) % (2 * N) = r + 1 := by
              rw [Nat.add_mod, h1_lt, ← hr_eq]; exact Nat.mod_eq_of_lt (by omega)
            simp only [hmod, hre, ↓reduceIte, show r < N by omega, Negacyclic.coeffs_ofCoeffs]
            have h1' : ¬ (0 = r + 1) := by omega
            have h2' : ¬ (N - 1 = r) := by omega
            simp [h1', h2']
          · by_cases hrN : r = N - 1
            · have hmod : (e + 1) % (2 * N) = N := by
                rw [Nat.add_mod, h1_lt, ← hr_eq, hrN, show N - 1 + 1 = N by omega, Nat.mod_eq_of_lt (by omega)]
              have hrltN : N - 1 < N := by omega
              simp only [hmod, lt_irrefl, ↓reduceIte, hrN, hrltN, Nat.sub_self, Negacyclic.coeffs_ofCoeffs]
            · by_cases hr2 : r < 2 * N - 1
              · have hmod : (e + 1) % (2 * N) = r + 1 := by
                  rw [Nat.add_mod, h1_lt, ← hr_eq]; exact Nat.mod_eq_of_lt (by omega)
                have hnot : ¬ r + 1 < N := by omega
                have hnotr : ¬ r < N := by omega
                simp only [hmod, hnot, hnotr, ↓reduceIte, Negacyclic.coeffs_ofCoeffs]
                have h1' : ¬ (0 = r + 1 - N) := by omega
                have h2' : ¬ (N - 1 = r - N) := by omega
                simp [h1', h2']
              · have hr_top : r = 2 * N - 1 := by omega
                have hmod : (e + 1) % (2 * N) = 0 := by
                  rw [Nat.add_mod, h1_lt, ← hr_eq, hr_top, show 2 * N - 1 + 1 = 2 * N by omega, Nat.mod_self]
                have hnotr : ¬ 2 * N - 1 < N := by omega
                simp only [hmod, hN, ↓reduceIte, hr_top, hnotr, show 2 * N - 1 - N = N - 1 by omega,
                  Negacyclic.coeffs_ofCoeffs, neg_neg]
        · intro k _ hk
          by_cases hkj : k ≤ ⟨0, hN⟩
          · have : k.val = 0 := by have := Fin.le_def.mp hkj; dsimp at this; omega
            simp [hkj, this]
          · have hkle : ¬ k.val ≤ 0 := fun h => hkj (Fin.le_def.mpr h)
            have hne : N - k.val ≠ 1 := by
              intro h; apply hk; apply Fin.ext; dsimp [k0]; have := k.isLt; omega
            simp only [Fin.le_def, hkle, ↓reduceDIte, Nat.add_zero, hne, ↓reduceIte, neg_zero, zero_mul]
        · intro h; exact absurd (Finset.mem_univ _) h
      · let k0 : Fin N := ⟨j.val - 1, by have := j.isLt; omega⟩
        rw [Finset.sum_eq_single k0]
        · have hkle : j.val - 1 ≤ j.val := by omega
          have hsub : j.val - (j.val - 1) = 1 := by omega
          simp only [Fin.le_def, k0, hkle, ↓reduceDIte, hsub, ↓reduceIte, one_mul,
            monomialPoly, ← hr_eq]
          by_cases hre : r + 1 < N
          · have hmod : (e + 1) % (2 * N) = r + 1 := by
              rw [Nat.add_mod, h1_lt, ← hr_eq]; exact Nat.mod_eq_of_lt (by omega)
            simp only [hmod, hre, show r < N by omega, ↓reduceIte, Negacyclic.coeffs_ofCoeffs]
            have hiff : (j.val = r + 1) ↔ (j.val - 1 = r) := by omega
            by_cases h : j.val - 1 = r <;> simp only [hiff, h, ↓reduceIte, Bool.false_eq_true]
          · by_cases hrN : r = N - 1
            · have hmod : (e + 1) % (2 * N) = N := by
                rw [Nat.add_mod, h1_lt, ← hr_eq, hrN, show N - 1 + 1 = N by omega, Nat.mod_eq_of_lt (by omega)]
              have hrltN : N - 1 < N := by omega
              simp only [hmod, lt_irrefl, ↓reduceIte, hrN, hrltN, Nat.sub_self, Negacyclic.coeffs_ofCoeffs]
              have h1' : j.val ≠ 0 := hj0
              have h2' : j.val - 1 ≠ N - 1 := by have := j.isLt; omega
              simp only [h1', h2', ↓reduceIte]
            · by_cases hr2 : r < 2 * N - 1
              · have hmod : (e + 1) % (2 * N) = r + 1 := by
                  rw [Nat.add_mod, h1_lt, ← hr_eq]; exact Nat.mod_eq_of_lt (by omega)
                have hnot : ¬ r + 1 < N := by omega
                have hnotr : ¬ r < N := by omega
                simp only [hmod, hnot, hnotr, ↓reduceIte, Negacyclic.coeffs_ofCoeffs]
                have hiff : (j.val = r + 1 - N) ↔ (j.val - 1 = r - N) := by omega
                by_cases h : j.val - 1 = r - N <;> simp only [hiff, h, ↓reduceIte]
              · have hr_top : r = 2 * N - 1 := by omega
                have hmod : (e + 1) % (2 * N) = 0 := by
                  rw [Nat.add_mod, h1_lt, ← hr_eq, hr_top, show 2 * N - 1 + 1 = 2 * N by omega, Nat.mod_self]
                have hnotr : ¬ 2 * N - 1 < N := by omega
                simp only [hmod, hN, ↓reduceIte, hr_top, hnotr, show 2 * N - 1 - N = N - 1 by omega,
                  Negacyclic.coeffs_ofCoeffs]
                have h1' : j.val ≠ 0 := hj0
                have h2' : j.val - 1 ≠ N - 1 := by have := j.isLt; omega
                simp only [h1', h2', ↓reduceIte]
        · intro k _ hk
          by_cases hkj : k ≤ j
          · have : j.val - k.val ≠ 1 := by
              intro h; apply hk; apply Fin.ext; dsimp [k0]; have := Fin.le_def.mp hkj; omega
            simp [hkj, this]
          · have : N + j.val - k.val ≠ 1 := by have := k.isLt; omega
            simp [hkj, this]
        · intro h; exact absurd (Finset.mem_univ _) h
  induction e1 with
  | zero => rw [zero_add, monomialPoly_zero hN, one_mul]
  | succ e1 ih =>
    rw [show e1 + 1 + e2 = (e1 + e2) + 1 by omega, h1, ih, h1 e1, mul_assoc]

/-- Binary reconstruction: `∑_{k < W} 2^k · ((x / 2^k) % 2) = x % 2^W`. -/
theorem sum_binary_digits (W x : ℕ) :
    ∑ k : Fin W, 2 ^ k.val * ((x / 2 ^ k.val) % 2) = x % 2 ^ W := by
  induction W with
  | zero => simp [Nat.mod_one]
  | succ W ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [ih]
    have hdiv : x % 2 ^ (W + 1) = x % 2 ^ W + 2 ^ W * ((x / 2 ^ W) % 2) := by
      have h1 := Nat.div_add_mod x (2 ^ W)
      have h2 := Nat.div_add_mod (x / 2 ^ W) 2
      have h3 : x = 2 ^ (W + 1) * (x / 2 ^ W / 2) + (x % 2 ^ W + 2 ^ W * (x / 2 ^ W % 2)) := by
        calc x = 2 ^ W * (x / 2 ^ W) + x % 2 ^ W := h1.symm
          _ = 2 ^ W * (2 * (x / 2 ^ W / 2) + x / 2 ^ W % 2) + x % 2 ^ W := by rw [h2]
          _ = 2 ^ (W + 1) * (x / 2 ^ W / 2) + (x % 2 ^ W + 2 ^ W * (x / 2 ^ W % 2)) := by rw [pow_succ]; ring
      have hlt : x % 2 ^ W + 2 ^ W * (x / 2 ^ W % 2) < 2 ^ (W + 1) := by
        have ha : x % 2 ^ W < 2 ^ W := Nat.mod_lt x (by positivity)
        have hb : x / 2 ^ W % 2 ≤ 1 := by have := Nat.mod_lt (x / 2 ^ W) (by decide : 0 < 2); omega
        have hc : 2 ^ W * (x / 2 ^ W % 2) ≤ 2 ^ W := by simpa using Nat.mul_le_mul_left (2 ^ W) hb
        rw [pow_succ]; omega
      conv_lhs => rw [h3]
      rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hlt]
    omega

private theorem bitDecompPoly_getD_getD (N W : ℕ) (p : List ℕ) (k : Fin W) (j : Fin N) :
    ((bitDecompPoly N W p).getD k.val (List.replicate N 0)).getD j.val 0 = (p.getD j.val 0 / 2 ^ k.val) % 2 := by
  have h1 : (bitDecompPoly N W p).getD k.val (List.replicate N 0) =
      (List.range N).map (fun j => (p.getD j 0 / 2 ^ k.val) % 2) := by
    rw [List.getD_eq_getElem _ _ (by simp [bitDecompPoly, k.isLt])]
    simp [bitDecompPoly]
  rw [h1, List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_map, List.getElem_range]

/-- Polynomial binary reconstruction in `Negacyclic (ZMod (2^W)) N`. -/
theorem sum_bitDecompPoly {N W : ℕ} (p : List ℕ) :
    ∑ k : Fin W, (((2 ^ k.val : ℕ) : ZMod (2 ^ W)) •
      polyOfList N (2 ^ W) ((bitDecompPoly N W p).getD k.val (List.replicate N 0))) =
      polyOfList N (2 ^ W) p := by
  have : NeZero (2 ^ W) := neZero_pow2 W
  ext j
  rw [Negacyclic.coeffs_sum, Finset.sum_apply]
  simp only [Negacyclic.coeffs_smul, Pi.smul_apply, smul_eq_mul, polyOfList, Negacyclic.coeffs_ofCoeffs]
  have hterm : ∀ k : Fin W,
      ((2 ^ k.val : ℕ) : ZMod (2 ^ W)) *
        ((((bitDecompPoly N W p).getD k.val (List.replicate N 0)).getD j.val 0 : ℕ) : ZMod (2 ^ W)) =
      (((2 ^ k.val * ((p.getD j.val 0 / 2 ^ k.val) % 2) : ℕ)) : ZMod (2 ^ W)) := fun k => by
    rw [bitDecompPoly_getD_getD]
    push_cast; rfl
  simp_rw [hterm, ← Nat.cast_sum, sum_binary_digits]
  exact ZMod.natCast_mod _ _

theorem sum_bitDecompPoly_eq {N W Q : ℕ} [NeZero Q] (hQ : Q = 2 ^ W) (p : List ℕ) :
    ∑ k : Fin W, (((2 ^ k.val : ℕ) : ZMod Q) •
      polyOfList N Q ((bitDecompPoly N W p).getD k.val (List.replicate N 0))) =
      polyOfList N Q p := by
  subst hQ; exact sum_bitDecompPoly p

/-! ## 2. Exact `KeyGen`, `Enc`, `Eval`, and `Dec` specifications -/

private theorem chunkRows_getD_getD (rows cols : ℕ) (xs : List ℕ) (r c : ℕ)
    (hr : r < rows) (hc : c < cols) (hlen : rows * cols ≤ xs.length) :
    ((chunkRows rows cols xs).getD r []).getD c 0 = xs.getD (r * cols + c) 0 := by
  have h1 : r < (chunkRows rows cols xs).length := by simp [chunkRows, hr]
  rw [List.getD_eq_getElem _ _ h1]
  simp only [chunkRows, List.getElem_map, List.getElem_range]
  have hlen_in : r * cols + c < xs.length := by
    have : (r + 1) * cols ≤ rows * cols := Nat.mul_le_mul_right cols hr
    rw [Nat.succ_mul] at this; omega
  have hlen_sub : c < ((xs.drop (r * cols)).take cols).length := by
    simp only [List.length_take, List.length_drop]; omega
  rw [List.getD_eq_getElem _ _ hlen_sub, List.getElem_take, List.getElem_drop,
    List.getD_eq_getElem _ _ hlen_in]

private theorem flatten_chunkRows_eq {rows cols : ℕ} (xs : List ℕ) (hlen : xs.length = rows * cols) :
    (chunkRows rows cols xs).flatten = xs := by
  unfold chunkRows
  have haux : ∀ k, k ≤ rows →
      ((List.range k).map fun r => (xs.drop (r * cols)).take cols).flatten = xs.take (k * cols) := by
    intro k; induction k with
    | zero => intro _; simp
    | succ k ih =>
      intro hk
      rw [List.range_succ, List.map_append, List.flatten_append, ih (by omega)]
      simp only [List.map_singleton, List.flatten_singleton]
      apply List.ext_getElem
      · simp only [List.length_append, List.length_take, List.length_drop, hlen]
        have h1 : k * cols ≤ rows * cols := Nat.mul_le_mul_right cols (by omega)
        have h2 : (k + 1) * cols ≤ rows * cols := Nat.mul_le_mul_right cols hk
        rw [Nat.succ_mul] at h2 ⊢; omega
      · intro i hi _
        simp only [List.length_append, List.length_take, List.length_drop, hlen] at hi
        have h1 : k * cols ≤ rows * cols := Nat.mul_le_mul_right cols (by omega)
        have hlt_take : (xs.take (k * cols)).length = k * cols := by simp [hlen, h1]
        by_cases hik : i < k * cols
        · rw [List.getElem_append_left (by omega), List.getElem_take, List.getElem_take]
        · rw [List.getElem_append_right (by omega), List.getElem_take, List.getElem_drop,
            List.getElem_take]
          congr 1; simp only [hlt_take]; omega
  have h := haux rows le_rfl
  rw [h, ← hlen, List.take_length]

private theorem flatMap_polyOfList_eq {rows N q : ℕ} [NeZero q] (rs : List (List ℕ))
    (hlen : rs.length = rows) (hrow : ∀ r ∈ rs, r.length = N) (hlt : ∀ r ∈ rs, ∀ x ∈ r, x < q) :
    (List.finRange rows).flatMap (fun r => listOfPoly (polyOfList N q (rs.getD r.val []))) = rs.flatten := by
  have hlist : (List.finRange rows).map (fun r => listOfPoly (polyOfList N q (rs.getD r.val []))) = rs := by
    apply List.ext_getElem (by simp [hlen])
    intro i hi _
    have hir : i < rs.length := by simpa [hlen] using hi
    simp only [List.getElem_map, List.getElem_finRange, Fin.val_cast, List.getD_eq_getElem _ _ hir]
    exact listOfPoly_polyOfList _ (hrow _ (List.getElem_mem _)) (hlt _ (List.getElem_mem _))
  have hflat : rs.flatten = ((List.finRange rows).map fun r => listOfPoly (polyOfList N q (rs.getD r.val []))).flatten :=
    congrArg List.flatten hlist.symm
  rw [hflat, List.flatten_eq_flatMap, List.flatMap_map]; rfl

set_option maxHeartbeats 800000 in
theorem keyGenFn_spec (κ : ℕ) (r : List Bool) (hr : r.length = keyGenCoins κ) :
    ∃ (pk : TfhePK κ) (sk : TfheSK κ) (S : Fin (tfheRingN κ) → Bool) (evk : TfheEvk κ)
      (eBk : Fin (tfheN κ * (2 * tfheW κ)) → Negacyclic ℤ (tfheRingN κ))
      (eKsk : Fin (tfheRingN κ * tfheW κ) → ℤ)
      (ePk : Fin (tfhePkRows κ) → ℤ),
      keyGenFn [bits (unary κ)] r = [bits pk, bits sk, bits evk] ∧
      (∀ row, polyIntLe (eBk row) (tfheEta κ)) ∧
      (∀ idx, (eKsk idx).natAbs ≤ tfheEta κ) ∧
      (∀ idx, (ePk idx).natAbs ≤ tfheEta κ) ∧
      (∀ (i : Fin (tfheN κ)) (side : Fin 2) (k : Fin (tfheW κ)),
        let row : Fin (tfheN κ * (2 * tfheW κ)) :=
          ⟨i.val * (2 * tfheW κ) + side.val * tfheW κ + k.val, by
            have hi := i.isLt; have hs := side.isLt; have hk := k.isLt
            have : side.val * tfheW κ + k.val < 2 * tfheW κ := by
              rcases (show side.val = 0 ∨ side.val = 1 by omega) with h | h <;> rw [h] <;> omega
            calc i.val * (2 * tfheW κ) + side.val * tfheW κ + k.val
                < i.val * (2 * tfheW κ) + 2 * tfheW κ := by omega
              _ = (i.val + 1) * (2 * tfheW κ) := by ring
              _ ≤ tfheN κ * (2 * tfheW κ) := Nat.mul_le_mul_right _ hi⟩
        let SPoly : Negacyclic (ZMod (tfheQ κ)) (tfheRingN κ) :=
          Negacyclic.ofCoeffs fun j => if S j then 1 else 0
        evk.bkB row - SPoly * evk.bkA row =
          redPolyInt (tfheQ κ) (eBk row) +
            if sk.s i then
              if side.val = 0 then
                Negacyclic.ofCoeffs fun j => if j.val = 0 then ((2 ^ k.val : ℕ) : ZMod (tfheQ κ)) else 0
              else -(((2 ^ k.val : ℕ) : ZMod (tfheQ κ)) • SPoly)
            else 0) ∧
      (∀ (j : Fin (tfheRingN κ)) (k : Fin (tfheW κ)),
        let idx : Fin (tfheRingN κ * tfheW κ) :=
          ⟨j.val * tfheW κ + k.val, by
            have hj := j.isLt; have hk := k.isLt
            calc j.val * tfheW κ + k.val < (j.val + 1) * tfheW κ := by rw [Nat.succ_mul]; omega
              _ ≤ tfheRingN κ * tfheW κ := Nat.mul_le_mul_right _ hj⟩
        evk.kskB idx - Finset.univ.sum (fun i : Fin (tfheN κ) => evk.kskA idx i * (if sk.s i then 1 else 0)) =
          (eKsk idx : ZMod (tfheQ κ)) + if S j then ((2 ^ k.val : ℕ) : ZMod (tfheQ κ)) else 0) ∧
      (∀ (idx : Fin (tfhePkRows κ)),
        pk.b idx - Finset.univ.sum (fun i : Fin (tfheN κ) => pk.a idx i * (if sk.s i then 1 else 0)) =
          (ePk idx : ZMod (tfheQ κ))) := by
  have hQpos : 0 < tfheQ κ := by unfold tfheQ; positivity
  have hWpos : 0 < tfheW κ := by unfold tfheW; omega
  let sBits := kgSBits κ r
  let SBits := kgRLWEBits κ r
  let bkARows := kgBkARows κ r
  let bkERows := kgBkERows κ r
  let kskARows := kgKskARows κ r
  let kskEs := kgKskEs κ r
  let pkARows := kgPkARows κ r
  let pkEs := kgPkEs κ r
  let bkBRows := kgBkBRows κ sBits SBits bkARows bkERows
  let kskBs := kgKskBs κ sBits SBits kskARows kskEs
  let pkBs := kgPkBs κ sBits pkARows pkEs
  let sk : TfheSK κ := ⟨fun i => sBits.getD i.val false⟩
  let S : Fin (tfheRingN κ) → Bool := fun j => SBits.getD j.val false
  let pk : TfhePK κ :=
    { a := fun idx i => (((pkARows.getD idx.val []).getD i.val 0 : ℕ) : ZMod (tfheQ κ))
      b := fun idx => ((pkBs.getD idx.val 0 : ℕ) : ZMod (tfheQ κ)) }
  let evk : TfheEvk κ :=
    { bkA := fun row => polyOfList (tfheRingN κ) (tfheQ κ) (bkARows.getD row.val [])
      bkB := fun row => polyOfList (tfheRingN κ) (tfheQ κ) (bkBRows.getD row.val [])
      kskA := fun idx i => (((kskARows.getD idx.val []).getD i.val 0 : ℕ) : ZMod (tfheQ κ))
      kskB := fun idx => ((kskBs.getD idx.val 0 : ℕ) : ZMod (tfheQ κ)) }
  let eBkBits := (r.drop (tfheN κ + tfheRingN κ + tfheN κ * (2 * tfheW κ) * tfheRingN κ * tfheW κ)).take
      (tfheN κ * (2 * tfheW κ) * tfheRingN κ * (2 * tfheEta κ))
  let eKskBits := (r.drop (tfheN κ + tfheRingN κ +
      tfheN κ * (2 * tfheW κ) * tfheRingN κ * tfheW κ +
      tfheN κ * (2 * tfheW κ) * tfheRingN κ * (2 * tfheEta κ) +
      tfheRingN κ * tfheW κ * tfheN κ * tfheW κ)).take
      (tfheRingN κ * tfheW κ * (2 * tfheEta κ))
  let ePkBits := (r.drop (tfheN κ + tfheRingN κ +
      tfheN κ * (2 * tfheW κ) * tfheRingN κ * tfheW κ +
      tfheN κ * (2 * tfheW κ) * tfheRingN κ * (2 * tfheEta κ) +
      tfheRingN κ * tfheW κ * tfheN κ * tfheW κ +
      tfheRingN κ * tfheW κ * (2 * tfheEta κ) +
      tfhePkRows κ * tfheN κ * tfheW κ)).take
      (tfhePkRows κ * (2 * tfheEta κ))
  let eBk : Fin (tfheN κ * (2 * tfheW κ)) → Negacyclic ℤ (tfheRingN κ) := fun row =>
    Negacyclic.ofCoeffs fun j => cbdInt (tfheEta κ) (BitString.listRow (2 * tfheEta κ) (row.val * tfheRingN κ + j.val) eBkBits)
  let eKsk : Fin (tfheRingN κ * tfheW κ) → ℤ := fun idx =>
    cbdInt (tfheEta κ) (BitString.listRow (2 * tfheEta κ) idx.val eKskBits)
  let ePk : Fin (tfhePkRows κ) → ℤ := fun idx =>
    cbdInt (tfheEta κ) (BitString.listRow (2 * tfheEta κ) idx.val ePkBits)
  have hsLen : sBits.length = tfheN κ := by
    simp only [sBits, kgSBits, List.length_take, hr, keyGenCoins]; omega
  have hsk_bits : sBits = bits sk := by
    change sBits = List.ofFn sk.s
    exact List.ext_getElem (by simp [hsLen]) fun i hi _ => by
      rw [List.getElem_ofFn]; dsimp only [sk]; rw [List.getD_eq_getElem _ _ hi]
  refine ⟨pk, sk, S, evk, eBk, eKsk, ePk, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- Match `[bits pk, bits sk, bits evk]`
    have hκ : ([bits (unary κ)].getD 0 []).length = κ := by simp [bits_unary]
    unfold keyGenFn; rw [hκ]
    have hbkA_len : bkARows.length = tfheN κ * (2 * tfheW κ) := by simp [bkARows, kgBkARows, chunkRows]
    have hbkA_row : ∀ row ∈ bkARows, row.length = tfheRingN κ := by
      intro row hrow
      simp only [bkARows, kgBkARows, chunkRows, List.mem_map, List.mem_range] at hrow
      obtain ⟨idx, hidx, rfl⟩ := hrow
      simp only [List.length_take, List.length_drop, length_decodeFixedNatList]
      have : (idx + 1) * tfheRingN κ ≤ tfheN κ * (2 * tfheW κ) * tfheRingN κ :=
        Nat.mul_le_mul_right _ hidx
      rw [Nat.succ_mul] at this; omega
    have hbkA_lt : ∀ row ∈ bkARows, ∀ x ∈ row, x < tfheQ κ := by
      intro row hrow x hx
      simp only [bkARows, kgBkARows, chunkRows, List.mem_map, List.mem_range] at hrow
      obtain ⟨idx, _, rfl⟩ := hrow
      exact mem_decodeFixedNatList_lt _ _ _ (List.mem_of_mem_drop (List.mem_of_mem_take hx))
    have hbkB_len : bkBRows.length = tfheN κ * (2 * tfheW κ) := by simp [bkBRows, kgBkBRows]
    have hbkB_row : ∀ row ∈ bkBRows, row.length = tfheRingN κ := by
      intro row hrow
      simp only [bkBRows, kgBkBRows, List.mem_map, List.mem_range] at hrow
      obtain ⟨_, _, rfl⟩ := hrow; exact length_polyAddList _ _ _ _
    have hbkB_lt : ∀ row ∈ bkBRows, ∀ x ∈ row, x < tfheQ κ := by
      intro row hrow x hx
      simp only [bkBRows, kgBkBRows, List.mem_map, List.mem_range] at hrow
      obtain ⟨_, _, rfl⟩ := hrow; exact mem_polyAddList_lt hQpos _ _ hx
    have hkskA_len : kskARows.length = tfheRingN κ * tfheW κ := by simp [kskARows, kgKskARows, chunkRows]
    have hkskA_row : ∀ row ∈ kskARows, row.length = tfheN κ := by
      intro row hrow
      simp only [kskARows, kgKskARows, chunkRows, List.mem_map, List.mem_range] at hrow
      obtain ⟨idx, hidx, rfl⟩ := hrow
      simp only [List.length_take, List.length_drop, length_decodeFixedNatList]
      have : (idx + 1) * tfheN κ ≤ tfheRingN κ * tfheW κ * tfheN κ :=
        Nat.mul_le_mul_right _ hidx
      rw [Nat.succ_mul] at this; omega
    have hkskA_lt : ∀ row ∈ kskARows, ∀ x ∈ row, x < tfheQ κ := by
      intro row hrow x hx
      simp only [kskARows, kgKskARows, chunkRows, List.mem_map, List.mem_range] at hrow
      obtain ⟨idx, _, rfl⟩ := hrow
      exact mem_decodeFixedNatList_lt _ _ _ (List.mem_of_mem_drop (List.mem_of_mem_take hx))
    have hkskB_len : kskBs.length = tfheRingN κ * tfheW κ := by simp [kskBs, kgKskBs]
    have hkskB_lt : ∀ x ∈ kskBs, x < tfheQ κ := by
      intro x hx
      simp only [kskBs, kgKskBs, List.mem_map, List.mem_range] at hx
      obtain ⟨_, _, rfl⟩ := hx; exact Nat.mod_lt _ hQpos
    have h1 : (List.finRange (tfheN κ * (2 * tfheW κ))).flatMap (fun r => listOfPoly (evk.bkA r)) = bkARows.flatten :=
      flatMap_polyOfList_eq bkARows hbkA_len hbkA_row hbkA_lt
    have h2 : (List.finRange (tfheN κ * (2 * tfheW κ))).flatMap (fun r => listOfPoly (evk.bkB r)) = bkBRows.flatten :=
      flatMap_polyOfList_eq bkBRows hbkB_len hbkB_row hbkB_lt
    have h3 : (List.finRange (tfheRingN κ * tfheW κ)).flatMap
        (fun idx => List.ofFn fun i : Fin (tfheN κ) => (evk.kskA idx i).val) = kskARows.flatten := by
      have hm : (List.finRange (tfheRingN κ * tfheW κ)).map
          (fun idx => List.ofFn fun i : Fin (tfheN κ) => (evk.kskA idx i).val) = kskARows := by
        apply List.ext_getElem (by simp [hkskA_len])
        intro idx hidx _
        have hidx' : idx < kskARows.length := by simpa [hkskA_len] using hidx
        simp only [List.getElem_map, List.getElem_finRange]
        apply List.ext_getElem (by simp [hkskA_row _ (List.getElem_mem hidx')])
        intro i hi _
        have hi' : i < kskARows[idx].length := by simpa [hkskA_row _ (List.getElem_mem hidx')] using hi
        simp only [evk, List.getElem_ofFn, Fin.val_cast, List.getD_eq_getElem _ _ hidx',
          List.getD_eq_getElem _ _ hi', ZMod.val_natCast]
        exact Nat.mod_eq_of_lt (hkskA_lt _ (List.getElem_mem hidx') _ (List.getElem_mem hi'))
      rw [← hm, List.flatten_eq_flatMap, List.flatMap_map]; rfl
    have h4 : (List.ofFn fun idx : Fin (tfheRingN κ * tfheW κ) => (evk.kskB idx).val) = kskBs := by
      apply List.ext_getElem (by simp [hkskB_len])
      intro idx hidx _
      have hidx' : idx < kskBs.length := by simpa [hkskB_len] using hidx
      simp only [evk, List.getElem_ofFn, List.getD_eq_getElem _ _ hidx', ZMod.val_natCast]
      exact Nat.mod_eq_of_lt (hkskB_lt _ (List.getElem_mem hidx'))
    have hpkA_len : pkARows.length = tfhePkRows κ := by simp [pkARows, kgPkARows, chunkRows]
    have hpkA_row : ∀ row ∈ pkARows, row.length = tfheN κ := by
      intro row hrow
      simp only [pkARows, kgPkARows, chunkRows, List.mem_map, List.mem_range] at hrow
      obtain ⟨idx, hidx, rfl⟩ := hrow
      simp only [List.length_take, List.length_drop, length_decodeFixedNatList]
      have : (idx + 1) * tfheN κ ≤ tfhePkRows κ * tfheN κ := Nat.mul_le_mul_right _ hidx
      rw [Nat.succ_mul] at this; omega
    have hpkA_lt : ∀ row ∈ pkARows, ∀ x ∈ row, x < tfheQ κ := by
      intro row hrow x hx
      simp only [pkARows, kgPkARows, chunkRows, List.mem_map, List.mem_range] at hrow
      obtain ⟨idx, _, rfl⟩ := hrow
      exact mem_decodeFixedNatList_lt _ _ _ (List.mem_of_mem_drop (List.mem_of_mem_take hx))
    have hpkB_len : pkBs.length = tfhePkRows κ := by simp [pkBs, kgPkBs]
    have hpkB_lt : ∀ x ∈ pkBs, x < tfheQ κ := by
      intro x hx
      simp only [pkBs, kgPkBs, List.mem_map, List.mem_range] at hx
      obtain ⟨_, _, rfl⟩ := hx; exact Nat.mod_lt _ hQpos
    have hpk1 : (List.finRange (tfhePkRows κ)).flatMap
        (fun idx => List.ofFn fun i : Fin (tfheN κ) => (pk.a idx i).val) = pkARows.flatten := by
      have hm : (List.finRange (tfhePkRows κ)).map
          (fun idx => List.ofFn fun i : Fin (tfheN κ) => (pk.a idx i).val) = pkARows := by
        apply List.ext_getElem (by simp [hpkA_len])
        intro idx hidx _
        have hidx' : idx < pkARows.length := by simpa [hpkA_len] using hidx
        simp only [List.getElem_map, List.getElem_finRange]
        apply List.ext_getElem (by simp [hpkA_row _ (List.getElem_mem hidx')])
        intro i hi _
        have hi' : i < pkARows[idx].length := by simpa [hpkA_row _ (List.getElem_mem hidx')] using hi
        simp only [pk, List.getElem_ofFn, Fin.val_cast, List.getD_eq_getElem _ _ hidx',
          List.getD_eq_getElem _ _ hi', ZMod.val_natCast]
        exact Nat.mod_eq_of_lt (hpkA_lt _ (List.getElem_mem hidx') _ (List.getElem_mem hi'))
      rw [← hm, List.flatten_eq_flatMap, List.flatMap_map]; rfl
    have hpk2 : (List.ofFn fun idx : Fin (tfhePkRows κ) => (pk.b idx).val) = pkBs := by
      apply List.ext_getElem (by simp [hpkB_len])
      intro idx hidx _
      have hidx' : idx < pkBs.length := by simpa [hpkB_len] using hidx
      simp only [pk, List.getElem_ofFn, List.getD_eq_getElem _ _ hidx', ZMod.val_natCast]
      exact Nat.mod_eq_of_lt (hpkB_lt _ (List.getElem_mem hidx'))
    have hpk_bits : fixedNatList (tfheW κ) (pkARows.flatten ++ pkBs) = bits pk := by
      have hb : bits pk = fixedNatList (tfheW κ) (pkCoeffs pk) := by unfold HasBits.bits; rfl
      rw [hb]
      apply congrArg (fixedNatList (tfheW κ))
      unfold pkCoeffs
      rw [hpk1, hpk2]
    have hevk_bits : fixedNatList (tfheW κ)
        (bkARows.flatten ++ bkBRows.flatten ++ kskARows.flatten ++ kskBs) = bits evk := by
      have hb : bits evk = fixedNatList (tfheW κ) (evkCoeffs evk) := by unfold HasBits.bits; rfl
      rw [hb]
      apply congrArg (fixedNatList (tfheW κ))
      unfold evkCoeffs
      rw [h1, h2, h3, h4]
    dsimp only
    change [fixedNatList (tfheW κ) (pkARows.flatten ++ pkBs), sBits,
        fixedNatList (tfheW κ) (bkARows.flatten ++ bkBRows.flatten ++ kskARows.flatten ++ kskBs)] =
      [bits pk, bits sk, bits evk]
    rw [hpk_bits, hsk_bits, hevk_bits]
  · intro row j; exact cbdInt_natAbs_le _ _
  · intro idx; exact cbdInt_natAbs_le _ _
  · intro idx; exact cbdInt_natAbs_le _ _
  · -- BK phase identity
    intro i side k
    set row : Fin (tfheN κ * (2 * tfheW κ)) :=
      ⟨i.val * (2 * tfheW κ) + side.val * tfheW κ + k.val, by
        have hi := i.isLt; have hs := side.isLt; have hk := k.isLt
        have : side.val * tfheW κ + k.val < 2 * tfheW κ := by
          rcases (show side.val = 0 ∨ side.val = 1 by omega) with h | h <;> rw [h] <;> omega
        calc i.val * (2 * tfheW κ) + side.val * tfheW κ + k.val
            < i.val * (2 * tfheW κ) + 2 * tfheW κ := by omega
          _ = (i.val + 1) * (2 * tfheW κ) := by ring
          _ ≤ tfheN κ * (2 * tfheW κ) := Nat.mul_le_mul_right _ hi⟩
    set SPoly : Negacyclic (ZMod (tfheQ κ)) (tfheRingN κ) :=
      Negacyclic.ofCoeffs fun j => if S j then 1 else 0
    have hdiv1 : row.val / (2 * tfheW κ) = i.val := by
      dsimp only [row]
      have hlt : side.val * tfheW κ + k.val < 2 * tfheW κ := by
        have hs := side.isLt; have hk := k.isLt
        rcases (show side.val = 0 ∨ side.val = 1 by omega) with h | h <;> rw [h] <;> omega
      rw [add_assoc, mul_comm i.val, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hlt, add_zero]
    have hrem1 : row.val % (2 * tfheW κ) = side.val * tfheW κ + k.val := by
      dsimp only [row]
      have hlt : side.val * tfheW κ + k.val < 2 * tfheW κ := by
        have hs := side.isLt; have hk := k.isLt
        rcases (show side.val = 0 ∨ side.val = 1 by omega) with h | h <;> rw [h] <;> omega
      rw [add_assoc, mul_comm i.val, Nat.mul_add_mod, Nat.mod_eq_of_lt hlt]
    have hdiv2 : (row.val % (2 * tfheW κ)) / tfheW κ = side.val := by
      rw [hrem1, mul_comm side.val, Nat.mul_add_div hWpos, Nat.div_eq_of_lt k.isLt, add_zero]
    have hrem2 : (row.val % (2 * tfheW κ)) % tfheW κ = k.val := by
      rw [hrem1, mul_comm side.val, Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
    have hS_poly : polyOfList (tfheRingN κ) (tfheQ κ)
        ((List.range (tfheRingN κ)).map fun j => if SBits.getD j false then 1 else 0) = SPoly := by
      ext j
      simp only [polyOfList, SPoly, S, Negacyclic.coeffs_ofCoeffs]
      rw [List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_map, List.getElem_range]
      by_cases h : SBits.getD j.val false = true
      · simp only [h, ↓reduceIte, Nat.cast_one]
      · simp only [h, ↓reduceIte, Bool.false_eq_true, Nat.cast_zero]
    have heBk_poly : polyOfList (tfheRingN κ) (tfheQ κ) (bkERows.getD row.val []) =
        redPolyInt (tfheQ κ) (eBk row) := by
      have hbkERows_eq : bkERows = chunkRows (tfheN κ * (2 * tfheW κ)) (tfheRingN κ)
          (sampleCbdList (tfheN κ * (2 * tfheW κ) * tfheRingN κ) (tfheEta κ) (tfheQ κ) eBkBits) := rfl
      ext j
      simp only [polyOfList, redPolyInt_coeffs, eBk, Negacyclic.coeffs_ofCoeffs]
      have hlen : tfheN κ * (2 * tfheW κ) * tfheRingN κ ≤
          (sampleCbdList (tfheN κ * (2 * tfheW κ) * tfheRingN κ) (tfheEta κ) (tfheQ κ) eBkBits).length := by
        simp [sampleCbdList]
      rw [hbkERows_eq, chunkRows_getD_getD _ _ _ row.val j.val row.isLt j.isLt hlen]
      have hidx_lt : row.val * tfheRingN κ + j.val < tfheN κ * (2 * tfheW κ) * tfheRingN κ := by
        have := j.isLt
        calc row.val * tfheRingN κ + j.val < row.val * tfheRingN κ + tfheRingN κ := by omega
          _ = (row.val + 1) * tfheRingN κ := by ring
          _ ≤ tfheN κ * (2 * tfheW κ) * tfheRingN κ := Nat.mul_le_mul_right _ row.isLt
      exact sampleCbdList_getElem_cast eBkBits _ hidx_lt
    have hrow_lt : row.val < bkBRows.length := by simp [bkBRows, kgBkBRows, row.isLt]
    have hbkB_val : evk.bkB row =
        SPoly * evk.bkA row + redPolyInt (tfheQ κ) (eBk row) +
          if sk.s i then
            if side.val = 0 then
              Negacyclic.ofCoeffs fun j => if j.val = 0 then ((2 ^ k.val : ℕ) : ZMod (tfheQ κ)) else 0
            else -(((2 ^ k.val : ℕ) : ZMod (tfheQ κ)) • SPoly)
          else 0 := by
      change polyOfList (tfheRingN κ) (tfheQ κ) (bkBRows.getD row.val []) = _
      rw [List.getD_eq_getElem _ _ hrow_lt]
      simp only [bkBRows, kgBkBRows, List.getElem_map, List.getElem_range, hdiv1, hdiv2, hrem2]
      rw [polyOfList_polyAddList, polyOfList_polyAddList, polyOfList_polyMulList, hS_poly, heBk_poly]
      congr 1
      change polyOfList (tfheRingN κ) (tfheQ κ) _ = _
      cases hsi : sBits.getD i.val false
      · simp only [sk, hsi, Bool.false_eq_true, ↓reduceIte]
        ext j
        simp only [polyOfList, Negacyclic.coeffs_ofCoeffs, Negacyclic.coeffs_zero]
        rw [List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_replicate]
        simp only [Nat.cast_zero, Pi.zero_apply]
      · simp only [sk, hsi, ↓reduceIte]
        by_cases hsd : side.val = 0
        · simp only [hsd, ↓reduceIte]
          ext j
          simp only [polyOfList, Negacyclic.coeffs_ofCoeffs]
          rw [List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_map, List.getElem_range]
          by_cases hj : j.val = 0 <;> simp [hj, ZMod.natCast_mod]
        · simp only [hsd, ↓reduceIte]
          ext j
          simp only [polyOfList, SPoly, S, Negacyclic.coeffs_neg, Negacyclic.coeffs_smul,
            Pi.neg_apply, Pi.smul_apply, smul_eq_mul, Negacyclic.coeffs_ofCoeffs]
          rw [List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_map, List.getElem_range]
          by_cases hSj : SBits.getD j.val false = true
          · simp only [hSj, ↓reduceIte, mul_one, ZMod.natCast_mod]
            have hle : 2 ^ k.val % tfheQ κ ≤ tfheQ κ := le_of_lt (Nat.mod_lt _ hQpos)
            rw [Nat.cast_sub hle, ZMod.natCast_self, zero_sub, ZMod.natCast_mod]
          · simp only [hSj, Bool.false_eq_true, ↓reduceIte, Nat.cast_zero, mul_zero, neg_zero]
    dsimp only; rw [hbkB_val]; ring
  · -- KSK phase identity
    intro j k
    set idx : Fin (tfheRingN κ * tfheW κ) :=
      ⟨j.val * tfheW κ + k.val, by
        have hj := j.isLt; have hk := k.isLt
        calc j.val * tfheW κ + k.val < j.val * tfheW κ + tfheW κ := by omega
          _ = (j.val + 1) * tfheW κ := by ring
          _ ≤ tfheRingN κ * tfheW κ := Nat.mul_le_mul_right _ hj⟩
    have hdiv : idx.val / tfheW κ = j.val := by
      dsimp only [idx]
      rw [mul_comm j.val, Nat.mul_add_div hWpos, Nat.div_eq_of_lt k.isLt, add_zero]
    have hrem : idx.val % tfheW κ = k.val := by
      dsimp only [idx]
      rw [mul_comm j.val, Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
    have hidx_lt : idx.val < kskBs.length := by simp [kskBs, kgKskBs, idx.isLt]
    have hkskB_val : evk.kskB idx =
        Finset.univ.sum (fun i : Fin (tfheN κ) => evk.kskA idx i * (if sk.s i then 1 else 0)) +
          (eKsk idx : ZMod (tfheQ κ)) + if S j then ((2 ^ k.val : ℕ) : ZMod (tfheQ κ)) else 0 := by
      dsimp only [evk]
      rw [List.getD_eq_getElem _ _ hidx_lt]
      simp only [kskBs, kgKskBs, List.getElem_map, List.getElem_range, hdiv, hrem, ZMod.natCast_mod,
        Nat.cast_add]
      have hdot : ((lweDotList (tfheN κ) (tfheQ κ) (kskARows.getD idx.val []) sBits : ℕ) : ZMod (tfheQ κ)) =
          Finset.univ.sum (fun i : Fin (tfheN κ) =>
            (((kskARows.getD idx.val []).getD i.val 0 : ℕ) : ZMod (tfheQ κ)) * (if sk.s i then 1 else 0)) := by
        rw [hsk_bits]; exact lweDotList_eq_sum (kskARows.getD idx.val []) sk.s
      have hkskEs_eq : kskEs = sampleCbdList (tfheRingN κ * tfheW κ) (tfheEta κ) (tfheQ κ) eKskBits := rfl
      have he : ((kskEs.getD idx.val 0 : ℕ) : ZMod (tfheQ κ)) = (eKsk idx : ZMod (tfheQ κ)) := by
        rw [hkskEs_eq]; exact sampleCbdList_getElem_cast eKskBits idx.val idx.isLt
      rw [hdot, he]
      congr 1
      by_cases hSj : SBits.getD j.val false = true
      · simp only [S, hSj, ↓reduceIte, ZMod.natCast_mod]
      · simp only [S, hSj, Bool.false_eq_true, ↓reduceIte, Nat.cast_zero]
    dsimp only; rw [hkskB_val]; ring
  · -- PK phase identity
    intro idx
    have hidx_lt : idx.val < pkBs.length := by simp [pkBs, kgPkBs, idx.isLt]
    have hpkB_val : pk.b idx =
        Finset.univ.sum (fun i : Fin (tfheN κ) => pk.a idx i * (if sk.s i then 1 else 0)) +
          (ePk idx : ZMod (tfheQ κ)) := by
      dsimp only [pk]
      rw [List.getD_eq_getElem _ _ hidx_lt]
      simp only [pkBs, kgPkBs, List.getElem_map, List.getElem_range, ZMod.natCast_mod, Nat.cast_add]
      have hdot : ((lweDotList (tfheN κ) (tfheQ κ) (pkARows.getD idx.val []) sBits : ℕ) : ZMod (tfheQ κ)) =
          Finset.univ.sum (fun i : Fin (tfheN κ) =>
            (((pkARows.getD idx.val []).getD i.val 0 : ℕ) : ZMod (tfheQ κ)) * (if sk.s i then 1 else 0)) := by
        rw [hsk_bits]; exact lweDotList_eq_sum (pkARows.getD idx.val []) sk.s
      have hpkEs_eq : pkEs = sampleCbdList (tfhePkRows κ) (tfheEta κ) (tfheQ κ) ePkBits := rfl
      have he : ((pkEs.getD idx.val 0 : ℕ) : ZMod (tfheQ κ)) = (ePk idx : ZMod (tfheQ κ)) := by
        rw [hpkEs_eq]; exact sampleCbdList_getElem_cast ePkBits idx.val idx.isLt
      rw [hdot, he]
    rw [hpkB_val]; ring

private theorem length_flatMap_vec' {m n q : ℕ} [NeZero q]
    (f : Fin m → Fin n → ZMod q) :
    ((List.finRange m).flatMap fun r => List.ofFn fun c => (f r c).val).length = m * n := by
  rw [List.length_flatMap]
  have hmap : ((List.finRange m).map fun r => (List.ofFn fun c => (f r c).val).length) =
      List.replicate m n := by
    apply List.ext_getElem (by simp); intro i _ _; simp
  rw [hmap, List.sum_replicate, smul_eq_mul]

private theorem polySumList_getElem_cast {len q : ℕ} [NeZero q] (_hpos : 0 < q)
    (rows : List (List ℕ)) (i : ℕ) (hi : i < len) :
    (((polySumList len q rows).getD i 0 : ℕ) : ZMod q) =
      ((rows.map fun r => ((r.getD i 0 : ℕ) : ZMod q)).sum) := by
  have hfold : ∀ (rs : List (List ℕ)) (acc : List ℕ),
      acc.length = len →
      (((rs.foldl (polyAddList len q) acc).getD i 0 : ℕ) : ZMod q) =
        ((acc.getD i 0 : ℕ) : ZMod q) + (rs.map fun r => ((r.getD i 0 : ℕ) : ZMod q)).sum := by
    intro rs
    induction rs with
    | nil => intro acc _; simp
    | cons r rs ih =>
      intro acc hacc
      simp only [List.foldl_cons, List.map_cons, List.sum_cons]
      rw [ih (polyAddList len q acc r) (length_polyAddList len q acc r)]
      have hadd : (((polyAddList len q acc r).getD i 0 : ℕ) : ZMod q) =
          ((acc.getD i 0 : ℕ) : ZMod q) + ((r.getD i 0 : ℕ) : ZMod q) := by
        have hlt : i < (polyAddList len q acc r).length := by rw [length_polyAddList]; exact hi
        rw [List.getD_eq_getElem _ _ hlt]
        simp only [polyAddList, List.getElem_map, List.getElem_range, ZMod.natCast_mod, Nat.cast_add]
      rw [hadd]; ring
  unfold polySumList
  rw [hfold rows (List.replicate len 0) (List.length_replicate)]
  have hz : ((List.replicate len 0).getD i 0 : ℕ) = 0 := by
    rw [List.getD_eq_getElem _ _ (by simp [hi]), List.getElem_replicate]
  rw [hz, Nat.cast_zero, zero_add]

theorem encFn_spec (κ : ℕ) (pk : TfhePK κ) (sk : TfheSK κ)
    (ePk : Fin (tfhePkRows κ) → ℤ)
    (hePk : ∀ row, (ePk row).natAbs ≤ tfheEta κ)
    (hpk : ∀ row, pk.b row - Finset.univ.sum (fun i : Fin (tfheN κ) => pk.a row i * (if sk.s i then 1 else 0)) =
      (ePk row : ZMod (tfheQ κ)))
    (μ : Bool) (r : List Bool) :
    ∃ (ct : TfheCT κ) (e : ℤ),
      encFn [bits (unary κ), bits pk, bits μ] r = [bits ct] ∧
      e.natAbs ≤ tfhePkRows κ * tfheEta κ ∧
      ct.b - Finset.univ.sum (fun i : Fin (tfheN κ) => ct.a i * (if sk.s i then 1 else 0)) =
        encodeBitQ κ μ + (e : ZMod (tfheQ κ)) := by
  have hQpos : 0 < tfheQ κ := by unfold tfheQ; positivity
  let n := tfheN κ
  let W := tfheW κ
  let Q := tfheQ κ
  let Δ := tfheDelta κ
  let m := tfhePkRows κ
  let pkFlat := decodeFixedNatList (m * (n + 1)) W (bits pk)
  have hpkFlat_eq : pkFlat = pkCoeffs pk := by
    have hb : bits pk = fixedNatList W (pkCoeffs pk) := by unfold HasBits.bits; rfl
    have hlen : (pkCoeffs pk).length = m * (n + 1) := pkCoeffs_length pk
    dsimp only [pkFlat]; rw [hb, ← hlen]
    exact decodeFixedNatList_fixedNatList _ fun x hx => pkCoeffs_lt pk hx
  let pkA := chunkRows m n (pkFlat.take (m * n))
  let pkB := (pkFlat.drop (m * n)).take m
  have hpkA_getD : ∀ (row : Fin m) (i : Fin n),
      (pkA.getD row.val []).getD i.val 0 = (pk.a row i).val := by
    intro row i
    have htake : pkFlat.take (m * n) =
        (List.finRange m).flatMap (fun idx => List.ofFn fun c : Fin n => (pk.a idx c).val) := by
      rw [hpkFlat_eq]; unfold pkCoeffs
      exact List.take_left' (by rw [length_flatMap_vec'])
    have hlen : m * n ≤ (pkFlat.take (m * n)).length := by
      rw [htake, length_flatMap_vec']
    dsimp only [pkA]
    rw [chunkRows_getD_getD _ _ _ row.val i.val row.isLt i.isLt hlen, htake]
    have hsplit : ∀ (l : List (Fin m)) (rIdx : ℕ) (hrIdx : rIdx < l.length),
        (l.flatMap (fun idx => List.ofFn fun c : Fin n => (pk.a idx c).val)).getD (rIdx * n + i.val) 0 =
          (pk.a l[rIdx] i).val := by
      intro l
      induction l with
      | nil => intro _ hrIdx; simp at hrIdx
      | cons a as ih =>
        intro rIdx hrIdx
        cases rIdx with
        | zero =>
          simp only [List.flatMap_cons, Nat.zero_mul, zero_add, List.getElem_cons_zero]
          have hlt : i.val < (List.ofFn fun c : Fin n => (pk.a a c).val).length := by simp [i.isLt]
          rw [List.getD_eq_getElem _ _ (by simp [List.length_append]; omega),
            List.getElem_append_left hlt, List.getElem_ofFn]
        | succ rIdx =>
          simp only [List.flatMap_cons, Nat.succ_mul, List.getElem_cons_succ]
          have h1 : (List.ofFn fun c : Fin n => (pk.a a c).val).length = n := by simp
          rw [show rIdx * n + n + i.val = n + (rIdx * n + i.val) by ring]
          have hlt_as : rIdx * n + i.val <
              (as.flatMap (fun idx => List.ofFn fun c : Fin n => (pk.a idx c).val)).length := by
            have : (as.flatMap (fun idx => List.ofFn fun c : Fin n => (pk.a idx c).val)).length = as.length * n := by
              rw [List.length_flatMap]
              have hm' : (as.map fun idx => (List.ofFn fun c : Fin n => (pk.a idx c).val).length) =
                  List.replicate as.length n := by
                apply List.ext_getElem (by simp); intro k _ _; simp
              rw [hm', List.sum_replicate, smul_eq_mul]
            rw [this]
            have hr' : rIdx < as.length := by simpa using hrIdx
            have hi' := i.isLt
            calc rIdx * n + i.val < rIdx * n + n := by omega
              _ = (rIdx + 1) * n := by ring
              _ ≤ as.length * n := Nat.mul_le_mul_right _ hr'
          rw [List.getD_eq_getElem _ _ (by rw [List.length_append, h1]; exact Nat.add_lt_add_left hlt_as n),
            List.getElem_append_right (by rw [h1]; exact Nat.le_add_right _ _)]
          simp only [h1, Nat.add_sub_cancel_left]
          rw [← List.getD_eq_getElem _ _ hlt_as]
          exact ih rIdx (by simpa using hrIdx)
    simpa [List.getElem_finRange] using hsplit (List.finRange m) row.val (by simp [row.isLt])
  have hpkB_getD : ∀ (row : Fin m), pkB.getD row.val 0 = (pk.b row).val := by
    intro row
    have hdrop : pkFlat.drop (m * n) = List.ofFn fun idx : Fin m => (pk.b idx).val := by
      rw [hpkFlat_eq]; unfold pkCoeffs
      exact List.drop_left' (by rw [length_flatMap_vec'])
    have htake : pkB = List.ofFn fun idx : Fin m => (pk.b idx).val := by
      dsimp only [pkB]; rw [hdrop]; exact List.take_of_length_le (by simp)
    rw [htake, List.getD_eq_getElem _ _ (by simp [row.isLt]), List.getElem_ofFn]
  let rowsA := (List.range m).map fun row => if r.getD row false then pkA.getD row [] else []
  let rowsB := (List.range m).map fun row => if r.getD row false then [pkB.getD row 0] else []
  let aList := polySumList n Q rowsA
  let b0 := (polySumList 1 Q rowsB).getD 0 0
  let msgShift := if μ then Δ else Q - Δ
  let bNat := (b0 + msgShift) % Q
  let ct : TfheCT κ :=
    { a := fun i => ((aList.getD i.val 0 : ℕ) : ZMod Q)
      b := (bNat : ZMod Q) }
  let eInt : ℤ := Finset.univ.sum fun row : Fin m => if r.getD row.val false then ePk row else 0
  refine ⟨ct, eInt, ?_, ?_, ?_⟩
  · have hκ : ([bits (unary κ), bits pk, bits μ].getD 0 []).length = κ := by simp [bits_unary]
    have hμ : (bits μ).getD 0 false = μ := rfl
    unfold encFn; dsimp only
    rw [hκ]
    simp only [List.getD_cons_zero, List.getD_cons_succ, hμ]
    have hct_bits : bits ct = fixedNatList W ((List.ofFn fun i => (ct.a i).val) ++ [ct.b.val]) := by
      unfold HasBits.bits; rfl
    change [fixedNatList W (aList ++ [bNat])] = [bits ct]
    rw [hct_bits]
    have ha_len : aList.length = n := by
      dsimp only [aList, polySumList]
      have hfl : ∀ (rs : List (List ℕ)) (acc : List ℕ), acc.length = n → (rs.foldl (polyAddList n Q) acc).length = n := by
        intro rs; induction rs with
        | nil => intro acc h; exact h
        | cons x xs ih => intro acc _; exact ih _ (length_polyAddList _ _ _ _)
      exact hfl _ _ (List.length_replicate)
    have ha_lt : ∀ i : Fin n, aList.getD i.val 0 < Q := by
      intro i
      dsimp only [aList, polySumList]
      have hfl : ∀ (rs : List (List ℕ)) (acc : List ℕ), (∀ x ∈ acc, x < Q) →
          ∀ x ∈ rs.foldl (polyAddList n Q) acc, x < Q := by
        intro rs; induction rs with
        | nil => intro acc h; exact h
        | cons x xs ih => intro acc _; exact ih _ fun y hy => mem_polyAddList_lt hQpos _ _ hy
      have hmem : aList.getD i.val 0 ∈ aList := by
        rw [List.getD_eq_getElem _ _ (by rw [ha_len]; exact i.isLt)]; exact List.getElem_mem _
      exact hfl rowsA (List.replicate n 0) (fun x hx => by
        rw [List.mem_replicate] at hx; rw [hx.2]; exact hQpos) _ hmem
    have ha_eq : aList = List.ofFn fun i : Fin n => (ct.a i).val := by
      apply List.ext_getElem (by simp [ha_len])
      intro i hi _
      have hi' : i < n := by rw [← ha_len]; exact hi
      have hlt_i : aList[i] < Q := by
        rw [← List.getD_eq_getElem _ 0 hi]; exact ha_lt ⟨i, hi'⟩
      simp only [ct, List.getElem_ofFn, List.getD_eq_getElem _ _ hi, ZMod.val_natCast]
      exact (Nat.mod_eq_of_lt hlt_i).symm
    have hb_eq : bNat = ct.b.val := by
      simp only [ct, ZMod.val_natCast]
      exact (Nat.mod_eq_of_lt (Nat.mod_lt _ hQpos)).symm
    rw [ha_eq, hb_eq]
  · -- `|eInt| ≤ m * η`
    have hsum_abs : ∀ (s : Finset (Fin m)) (g : Fin m → ℤ),
        (∑ x ∈ s, g x).natAbs ≤ ∑ x ∈ s, (g x).natAbs := by
      intro s g; classical
      induction s using Finset.induction_on with
      | empty => simp
      | insert a s ha ih =>
        rw [Finset.sum_insert ha, Finset.sum_insert ha]
        exact (Int.natAbs_add_le _ _).trans (Nat.add_le_add_left ih _)
    refine (hsum_abs Finset.univ _).trans ?_
    calc ∑ row : Fin m, (if r.getD row.val false then ePk row else 0).natAbs
        ≤ ∑ _row : Fin m, tfheEta κ := Finset.sum_le_sum fun row _ => by
          split_ifs
          · exact hePk row
          · simp
      _ = m * tfheEta κ := by simp
  · -- Phase identity `ct.b - ⟨ct.a, s⟩ = encodeBitQ μ + eInt`
    have hctA_eq : ∀ i : Fin n, ct.a i =
        Finset.univ.sum fun row : Fin m => if r.getD row.val false then pk.a row i else 0 := by
      intro i
      change (((polySumList n Q rowsA).getD i.val 0 : ℕ) : ZMod Q) = _
      rw [polySumList_getElem_cast hQpos rowsA i.val i.isLt]
      dsimp only [rowsA]
      rw [List.map_map, ← List.sum_ofFn (f := fun row : Fin m => if r.getD row.val false then pk.a row i else 0)]
      congr 1
      apply List.ext_getElem (by simp)
      intro row hrow _
      have hrow' : row < m := by simpa using hrow
      simp only [List.getElem_map, List.getElem_range, List.getElem_ofFn, Function.comp_apply]
      split_ifs
      · rw [hpkA_getD ⟨row, hrow'⟩ i, ZMod.natCast_zmod_val]
      · simp
    have hb0_eq : (b0 : ZMod Q) =
        Finset.univ.sum fun row : Fin m => if r.getD row.val false then pk.b row else 0 := by
      change (((polySumList 1 Q rowsB).getD 0 0 : ℕ) : ZMod Q) = _
      rw [polySumList_getElem_cast hQpos rowsB 0 (by decide)]
      dsimp only [rowsB]
      rw [List.map_map, ← List.sum_ofFn (f := fun row : Fin m => if r.getD row.val false then pk.b row else 0)]
      congr 1
      apply List.ext_getElem (by simp)
      intro row hrow _
      have hrow' : row < m := by simpa using hrow
      simp only [List.getElem_map, List.getElem_range, List.getElem_ofFn, Function.comp_apply]
      split_ifs
      · simp only [List.getD_cons_zero]; rw [hpkB_getD ⟨row, hrow'⟩, ZMod.natCast_zmod_val]
      · simp
    have hshift_cast : (msgShift : ZMod Q) = encodeBitQ κ μ := by
      have hDle : Δ ≤ Q := by
        unfold Δ Q tfheDelta tfheQ; exact Nat.pow_le_pow_right (by decide) (by omega)
      cases μ
      · change ((Q - Δ : ℕ) : ZMod Q) = -((Δ : ℕ) : ZMod Q)
        rw [Nat.cast_sub hDle, ZMod.natCast_self, zero_sub]
      · rfl
    have hb_eq : ct.b = (b0 : ZMod Q) + encodeBitQ κ μ := by
      simp only [ct, bNat, ZMod.natCast_mod, Nat.cast_add, hshift_cast]
    rw [hb_eq, hb0_eq]
    simp_rw [hctA_eq]
    have hswap : (∑ i : Fin n, (∑ row : Fin m, if r.getD row.val false then pk.a row i else 0) *
        (if sk.s i then 1 else 0)) =
        ∑ row : Fin m, if r.getD row.val false then
          ∑ i : Fin n, pk.a row i * (if sk.s i then 1 else 0) else 0 := by
      simp_rw [Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun row _ => ?_
      cases r.getD row.val false <;> simp
    rw [hswap]
    have hcomb : (∑ row : Fin m, if r.getD row.val false then pk.b row else 0) -
        (∑ row : Fin m, if r.getD row.val false then
          ∑ i : Fin n, pk.a row i * (if sk.s i then 1 else 0) else 0) =
        (eInt : ZMod Q) := by
      rw [← Finset.sum_sub_distrib]
      dsimp only [eInt]
      rw [Int.cast_sum]
      refine Finset.sum_congr rfl fun row _ => ?_
      cases r.getD row.val false
      · simp
      · simpa using hpk row
    linear_combination hcomb

/-! ## 3. Modulus switching, blind rotation, sample extraction, key switching, and decoding -/

/-- Exact modulus-switching margin for homomorphic NAND: the rounded phase `p` lands strictly
inside `(0, N)` when `μ₁ && μ₂ = true` and strictly inside `(N, 2N)` when `μ₁ && μ₂ = false`. -/
private theorem nand_modSwitch_phase (κ : ℕ) (sk : TfheSK κ) (μ1 μ2 : Bool)
    (ct1 ct2 : TfheCT κ) (e1 e2 : ℤ)
    (he1 : e1.natAbs ≤ tfheBootNoiseBound κ) (he2 : e2.natAbs ≤ tfheBootNoiseBound κ)
    (h1 : ct1.b - Finset.univ.sum (fun i : Fin (tfheN κ) => ct1.a i * (if sk.s i then 1 else 0)) =
      encodeBitQ κ μ1 + (e1 : ZMod (tfheQ κ)))
    (h2 : ct2.b - Finset.univ.sum (fun i : Fin (tfheN κ) => ct2.a i * (if sk.s i then 1 else 0)) =
      encodeBitQ κ μ2 + (e2 : ZMod (tfheQ κ))) :
    let n := tfheN κ
    let N := tfheRingN κ
    let Q := tfheQ κ
    let Δ := tfheDelta κ
    let aIn : Fin n → ℕ := fun i => (2 * Q - (ct1.a i).val - (ct2.a i).val) % Q
    let bIn : ℕ := (5 * Δ + 2 * Q - ct1.b.val - ct2.b.val) % Q
    let aT : Fin n → ℕ := fun i => modSwitchNat Q N (aIn i)
    let bT : ℕ := modSwitchNat Q N bIn
    let p : ℕ := (bT + 2 * N * n - Finset.univ.sum (fun i : Fin n => if sk.s i then aT i else 0)) % (2 * N)
    (if !(μ1 && μ2) then N < p ∧ p < 2 * N else 0 < p ∧ p < N) := by
  intro n N Q Δ aIn bIn aT bT p
  have hWge : 16 ≤ tfheW κ := tfheW_ge κ
  have hQpos : 0 < Q := by unfold Q tfheQ; positivity
  have hNpos : 0 < N := by unfold N tfheRingN; positivity
  have hNgt : 4 * (n + 1) < N := tfheRingN_gt_four κ
  have hNle : N ≤ 8 * (κ + 2) := tfheRingN_le κ
  have hstep_pos : 0 < Q / (2 * N) := by
    have h2N_lt : 2 * N ≤ Q := by
      have h16 : 2 * (8 * (κ + 2)) = 16 * (κ + 2) := by ring
      have hQge : 2 ^ 16 * (κ + 1) ^ 6 ≤ Q := by
        unfold Q tfheQ tfheW
        rw [pow_add, mul_comm 6, pow_mul]
        exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (Nat.lt_size_self (κ + 1)).le 6)
      have h1' : κ + 1 ≤ (κ + 1) ^ 6 := Nat.le_self_pow (by decide) _
      omega
    exact Nat.div_pos h2N_lt (by omega)
  have h2N_dvd_Q : 2 * N ∣ Q := by
    unfold N Q tfheRingN tfheQ tfheW
    have hlog : Nat.size (4 * (κ + 2)) + 1 ≤ 16 + 6 * Nat.size (κ + 1) := by
      have hsz4 : 4 * (κ + 2) ≤ 8 * (κ + 1) := by omega
      have h1 : Nat.size (4 * (κ + 2)) ≤ Nat.size (8 * (κ + 1)) := Nat.size_le_size hsz4
      have h2 : 8 * (κ + 1) < 2 ^ (3 + Nat.size (κ + 1)) := by
        rw [pow_add]; have := Nat.lt_size_self (κ + 1); omega
      have h3 : Nat.size (8 * (κ + 1)) ≤ 3 + Nat.size (κ + 1) := Nat.size_le.mpr h2
      omega
    rw [show 2 * 2 ^ Nat.size (4 * (κ + 2)) = 2 ^ (Nat.size (4 * (κ + 2)) + 1) by rw [pow_succ, mul_comm]]
    exact Nat.pow_dvd_pow 2 hlog
  set step : ℕ := Q / (2 * N)
  have hQ_eq : Q = 2 * N * step := (Nat.mul_div_cancel' h2N_dvd_Q).symm
  have hN_div4 : 4 ∣ N := by
    unfold N tfheRingN
    have hsz : 2 ≤ Nat.size (4 * (κ + 2)) := by
      have h1 : 2 ^ 1 < 4 * (κ + 2) := by omega
      by_contra h; push Not at h
      have := Nat.lt_size_self (4 * (κ + 2))
      have : 2 ^ Nat.size (4 * (κ + 2)) ≤ 2 ^ 1 := Nat.pow_le_pow_right (by decide) (by omega)
      omega
    exact Nat.pow_dvd_pow 2 hsz
  have hQ_8D : Q = 8 * Δ := by
    unfold Q Δ tfheQ tfheDelta
    have : tfheW κ = (tfheW κ - 3) + 3 := by omega
    conv_lhs => rw [this, pow_add, mul_comm]
    norm_num
  have hD_eq : Δ = (N / 4) * step := by
    have h4 : N = 4 * (N / 4) := (Nat.mul_div_cancel' hN_div4).symm
    have h8 : 8 * Δ = 8 * ((N / 4) * step) := by
      calc 8 * Δ = Q := hQ_8D.symm
        _ = 2 * N * step := hQ_eq
        _ = 2 * (4 * (N / 4)) * step := by rw [← h4]
        _ = 8 * ((N / 4) * step) := by ring
    omega
  have hstep_gt : 2 * tfheBootNoiseBound κ < step := by
    have hQge : 2 ^ 16 * (κ + 1) ^ 6 ≤ Q := by
      unfold Q tfheQ tfheW
      rw [pow_add, mul_comm 6, pow_mul]
      exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (Nat.lt_size_self (κ + 1)).le 6)
    have h2Nle : 2 * N ≤ 32 * (κ + 1) := by omega
    have hmul : 2 * N * (2 * tfheBootNoiseBound κ) < Q := by
      by_cases h : κ = 0
      · subst κ; decide +kernel
      have hpow : 2 * (κ + 1) ^ 5 ≤ (κ + 1) ^ 6 := by
        rw [pow_succ (κ + 1) 5, mul_comm 2]
        exact Nat.mul_le_mul_left _ (by omega)
      calc
        _ ≤ 32 * (κ + 1) * (2 * tfheBootNoiseBound κ) := Nat.mul_le_mul_right _ h2Nle
        _ = 67584 * (κ + 1) ^ 5 := by unfold tfheBootNoiseBound; ring
        _ < 2 ^ 16 * (κ + 1) ^ 6 := by have := Nat.one_le_pow 6 (κ + 1) (Nat.succ_pos κ); omega
        _ ≤ Q := hQge
    rw [hQ_eq] at hmul
    exact Nat.lt_of_mul_lt_mul_left hmul
  -- Exact ZMod Q relation for `(aIn, bIn)`
  have haIn_cast : ∀ i : Fin n, (aIn i : ZMod Q) = -ct1.a i - ct2.a i := fun i => by
    have hle1 : (ct1.a i).val ≤ 2 * Q := by have := (ct1.a i).val_lt; omega
    have hle2 : (ct2.a i).val ≤ 2 * Q - (ct1.a i).val := by
      have := (ct1.a i).val_lt; have := (ct2.a i).val_lt; omega
    simp only [aIn, ZMod.natCast_mod]
    rw [Nat.cast_sub hle2, Nat.cast_sub hle1, Nat.cast_mul, ZMod.natCast_self, mul_zero,
      ZMod.natCast_zmod_val, ZMod.natCast_zmod_val, zero_sub]
  have hbIn_cast : (bIn : ZMod Q) = ((5 * Δ : ℕ) : ZMod Q) - ct1.b - ct2.b := by
    have hle1 : ct1.b.val ≤ 5 * Δ + 2 * Q := by have := ct1.b.val_lt; omega
    have hle2 : ct2.b.val ≤ 5 * Δ + 2 * Q - ct1.b.val := by
      have := ct1.b.val_lt; have := ct2.b.val_lt; omega
    simp only [bIn, ZMod.natCast_mod]
    rw [Nat.cast_sub hle2, Nat.cast_sub hle1, Nat.cast_add,
      show ((2 * Q : ℕ) : ZMod Q) = 0 by rw [Nat.cast_mul, ZMod.natCast_self, mul_zero],
      add_zero, ZMod.natCast_zmod_val, ZMod.natCast_zmod_val]
  have hphaseIn : (bIn : ZMod Q) - Finset.univ.sum (fun i : Fin n => (aIn i : ZMod Q) * (if sk.s i then 1 else 0)) =
      ((5 * Δ : ℕ) : ZMod Q) - encodeBitQ κ μ1 - encodeBitQ κ μ2 - ((e1 + e2 : ℤ) : ZMod Q) := by
    rw [hbIn_cast]
    have hsum : Finset.univ.sum (fun i : Fin n => (aIn i : ZMod Q) * (if sk.s i then 1 else 0)) =
        -(Finset.univ.sum fun i : Fin n => ct1.a i * (if sk.s i then 1 else 0)) -
         (Finset.univ.sum fun i : Fin n => ct2.a i * (if sk.s i then 1 else 0)) := by
      simp_rw [haIn_cast, sub_mul, neg_mul, Finset.sum_sub_distrib, Finset.sum_neg_distrib]
    rw [hsum, Int.cast_add]
    linear_combination -h1 - h2
  -- Relate `modSwitchNat Q N x * step` to `x` for `x < Q`
  have hms_eq : ∀ x < Q, modSwitchNat Q N x * step + x % step = x := fun x hx => by
    unfold modSwitchNat
    have hne : step ≠ 0 := hstep_pos.ne'
    simp only [show Q / (2 * N) = step from rfl, hne, ↓reduceIte]
    have hlt : x / step < 2 * N := by
      rw [Nat.div_lt_iff_lt_mul hstep_pos, ← hQ_eq]; exact hx
    rw [Nat.mod_eq_of_lt hlt, mul_comm, Nat.div_add_mod]
  have haT_lt : ∀ i : Fin n, aT i < 2 * N := fun i => by
    unfold aT modSwitchNat; simp only [show Q / (2 * N) = step from rfl, hstep_pos.ne', ↓reduceIte]
    exact Nat.mod_lt _ (by omega)
  have hsum_aT_le : Finset.univ.sum (fun i : Fin n => if sk.s i then aT i else 0) ≤ 2 * N * n := by
    calc Finset.univ.sum (fun i : Fin n => if sk.s i then aT i else 0)
        ≤ Finset.univ.sum (fun _ : Fin n => 2 * N) := Finset.sum_le_sum fun i _ => by
          split_ifs
          · exact le_of_lt (haT_lt i)
          · omega
      _ = 2 * N * n := by simp [mul_comm]
  -- Compute `(p : ZMod Q) * step` in `ZMod Q`
  have hp_cast : ((p * step : ℕ) : ZMod Q) =
      ((5 * Δ : ℕ) : ZMod Q) - encodeBitQ κ μ1 - encodeBitQ κ μ2 -
        ((e1 + e2 : ℤ) : ZMod Q) - ((bIn % step : ℕ) : ZMod Q) +
        Finset.univ.sum (fun i : Fin n => if sk.s i then ((aIn i % step : ℕ) : ZMod Q) else 0) := by
    have hp_mul : (p * step : ℕ) % Q =
        ((bT + 2 * N * n - Finset.univ.sum (fun i : Fin n => if sk.s i then aT i else 0)) * step) % Q := by
      dsimp only [p]
      rw [hQ_eq, Nat.mul_mod_mul_right, Nat.mul_mod_mul_right, Nat.mod_mod]
    have hstep_lhs : ((p * step : ℕ) : ZMod Q) =
        ((bT : ℕ) : ZMod Q) * (step : ZMod Q) -
          Finset.univ.sum (fun i : Fin n => if sk.s i then ((aT i : ℕ) : ZMod Q) * (step : ZMod Q) else 0) := by
      rw [← ZMod.natCast_mod, hp_mul, ZMod.natCast_mod]
      have hsub : Finset.univ.sum (fun i : Fin n => if sk.s i then aT i else 0) ≤ bT + 2 * N * n := by omega
      rw [Nat.cast_mul, Nat.cast_sub hsub, Nat.cast_add, Nat.cast_sum, sub_mul, add_mul,
        show ((2 * N * n : ℕ) : ZMod Q) * (step : ZMod Q) = ((n * Q : ℕ) : ZMod Q) by
          rw [hQ_eq]; push_cast; ring,
        Nat.cast_mul, ZMod.natCast_self, mul_zero, add_zero, Finset.sum_mul]
      congr 1; refine Finset.sum_congr rfl fun i _ => ?_
      split_ifs <;> simp
    have hbT_mul : ((bT : ℕ) : ZMod Q) * (step : ZMod Q) = (bIn : ZMod Q) - ((bIn % step : ℕ) : ZMod Q) := by
      have := congrArg (fun m : ℕ => (m : ZMod Q)) (hms_eq bIn (Nat.mod_lt _ hQpos))
      push_cast at this; linear_combination this
    have haT_mul : ∀ i : Fin n, ((aT i : ℕ) : ZMod Q) * (step : ZMod Q) =
        (aIn i : ZMod Q) - ((aIn i % step : ℕ) : ZMod Q) := fun i => by
      have := congrArg (fun m : ℕ => (m : ZMod Q)) (hms_eq (aIn i) (Nat.mod_lt _ hQpos))
      push_cast at this; linear_combination this
    rw [hstep_lhs, hbT_mul]
    have hsum_eq : Finset.univ.sum (fun i : Fin n => if sk.s i then ((aT i : ℕ) : ZMod Q) * (step : ZMod Q) else 0) =
        Finset.univ.sum (fun i : Fin n => (aIn i : ZMod Q) * (if sk.s i then 1 else 0)) -
        Finset.univ.sum (fun i : Fin n => if sk.s i then ((aIn i % step : ℕ) : ZMod Q) else 0) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      cases sk.s i
      · simp
      · simp [haT_mul i]
    rw [hsum_eq]; linear_combination hphaseIn
  -- Express RHS as `(target * step + drift : ℤ)` in `[0, Q)` and compare `ZMod.val`!
  let drift : ℤ := -(e1 + e2) - ((bIn % step : ℕ) : ℤ) +
    (Finset.univ.sum (fun i : Fin n => if sk.s i then aIn i % step else 0) : ℕ)
  have hdrift_lo : -((2 * step : ℕ) : ℤ) < drift := by
    have he_bd : e1 + e2 < (step : ℤ) := by omega
    have hb_bd : ((bIn % step : ℕ) : ℤ) < (step : ℤ) := by exact_mod_cast Nat.mod_lt bIn hstep_pos
    dsimp only [drift]; omega
  have hdrift_hi : drift < (((n + 1) * step : ℕ) : ℤ) := by
    have he_bd : -(e1 + e2) < (step : ℤ) := by omega
    have hsum_bd : Finset.univ.sum (fun i : Fin n => if sk.s i then aIn i % step else 0) ≤ n * step := by
      calc _ ≤ Finset.univ.sum (fun _ : Fin n => step) := Finset.sum_le_sum fun i _ => by
            split_ifs
            · exact le_of_lt (Nat.mod_lt _ hstep_pos)
            · omega
        _ = n * step := by simp
    dsimp only [drift]
    have hsumZ : ((Finset.univ.sum (fun i : Fin n => if sk.s i then aIn i % step else 0) : ℕ) : ℤ) ≤
        ((n * step : ℕ) : ℤ) := by exact_mod_cast hsum_bd
    have hmulZ : (((n + 1) * step : ℕ) : ℤ) = ((n * step : ℕ) : ℤ) + (step : ℤ) := by push_cast; ring
    omega
  -- Helper: if `(p * step : ZMod Q) = (val : ZMod Q)` with `0 ≤ val < Q`, then `p * step = val`.
  have hval_eq : ∀ (center : ℕ), center * step < Q →
      ((5 * Δ : ℕ) : ZMod Q) - encodeBitQ κ μ1 - encodeBitQ κ μ2 = ((center * step : ℕ) : ZMod Q) →
      (2 : ℕ) ≤ center → center + (n + 1) < 2 * N →
      (center - 2) * step < p * step ∧ p * step < (center + n + 1) * step := by
    intro center hcenter_lt hcenter_eq hlo hhi
    have hz_nn : (0 : ℤ) ≤ (center * step : ℕ) + drift := by
      have : (2 * step : ℕ) ≤ center * step := Nat.mul_le_mul_right step hlo
      omega
    have hz_lt : ((center * step : ℕ) + drift).toNat < Q := by
      have h1 : (center + (n + 1)) * step < Q := by
        rw [hQ_eq]; exact Nat.mul_lt_mul_of_pos_right hhi hstep_pos
      have : ((center * step : ℕ) : ℤ) + (((n + 1) * step : ℕ) : ℤ) = (((center + (n + 1)) * step : ℕ) : ℤ) := by
        push_cast; ring
      omega
    have hp_lt : p * step < Q := by
      rw [hQ_eq]; exact Nat.mul_lt_mul_of_pos_right (Nat.mod_lt _ (by omega)) hstep_pos
    have hmod_eq : ((p * step : ℕ) : ZMod Q) = ((((center * step : ℕ) + drift).toNat : ℕ) : ZMod Q) := by
      rw [zmod_natCast_toNat hz_nn, Int.cast_add, Int.cast_natCast, hp_cast, hcenter_eq]
      dsimp only [drift]
      simp only [Int.cast_add, Int.cast_sub, Int.cast_neg, Int.cast_natCast]
      rw [Nat.cast_sum]
      have hsum_cast : (∑ x : Fin n, ((if sk.s x = true then aIn x % step else 0 : ℕ) : ZMod Q)) =
          ∑ x : Fin n, if sk.s x = true then ((aIn x % step : ℕ) : ZMod Q) else 0 := by
        refine Finset.sum_congr rfl fun x _ => ?_; split_ifs <;> simp
      rw [hsum_cast]
      ring
    have hnat_eq : p * step = ((center * step : ℕ) + drift).toNat := by
      have h1 := congrArg ZMod.val hmod_eq
      rw [ZMod.val_natCast, ZMod.val_natCast, Nat.mod_eq_of_lt hp_lt, Nat.mod_eq_of_lt hz_lt] at h1
      exact h1
    rw [hnat_eq]
    have hmul_lo : (((center - 2) * step : ℕ) : ℤ) = (center * step : ℕ) - (2 * step : ℕ) := by
      have : (center - 2) * step + 2 * step = center * step := by rw [← Nat.add_mul, Nat.sub_add_cancel hlo]
      omega
    have hmul_hi : (((center + n + 1) * step : ℕ) : ℤ) = (center * step : ℕ) + ((n + 1) * step : ℕ) := by
      push_cast; ring
    exact ⟨by omega, by omega⟩
  -- Case split on `(μ1, μ2)`
  have h4N : N = 4 * (N / 4) := (Nat.mul_div_cancel' hN_div4).symm
  have hEncT : encodeBitQ κ true = (Δ : ZMod Q) := rfl
  have hEncF : encodeBitQ κ false = -(Δ : ZMod Q) := rfl
  cases μ1 <;> cases μ2
  · -- (false, false): NAND = true, center = 7 * (N / 4)
    simp only [Bool.false_and, Bool.not_false, ↓reduceIte]
    have hcent : ((5 * Δ : ℕ) : ZMod Q) - encodeBitQ κ false - encodeBitQ κ false =
        (((7 * (N / 4)) * step : ℕ) : ZMod Q) := by
      rw [hEncF, show 7 * (N / 4) * step = 7 * ((N / 4) * step) by ring, ← hD_eq]
      push_cast; ring
    obtain ⟨hlo, hhi⟩ := hval_eq (7 * (N / 4))
      (by rw [hQ_eq]; exact Nat.mul_lt_mul_of_pos_right (by omega) hstep_pos) hcent (by omega) (by omega)
    exact ⟨by have := Nat.lt_of_mul_lt_mul_right hlo; omega,
           by have := Nat.lt_of_mul_lt_mul_right hhi; omega⟩
  · -- (false, true): NAND = true, center = 5 * (N / 4)
    simp only [Bool.false_and, Bool.not_false, ↓reduceIte]
    have hcent : ((5 * Δ : ℕ) : ZMod Q) - encodeBitQ κ false - encodeBitQ κ true =
        (((5 * (N / 4)) * step : ℕ) : ZMod Q) := by
      rw [hEncF, hEncT, show 5 * (N / 4) * step = 5 * ((N / 4) * step) by ring, ← hD_eq]
      push_cast; ring
    obtain ⟨hlo, hhi⟩ := hval_eq (5 * (N / 4))
      (by rw [hQ_eq]; exact Nat.mul_lt_mul_of_pos_right (by omega) hstep_pos) hcent (by omega) (by omega)
    exact ⟨by have := Nat.lt_of_mul_lt_mul_right hlo; omega,
           by have := Nat.lt_of_mul_lt_mul_right hhi; omega⟩
  · -- (true, false): NAND = true, center = 5 * (N / 4)
    simp only [Bool.true_and, Bool.not_false, ↓reduceIte]
    have hcent : ((5 * Δ : ℕ) : ZMod Q) - encodeBitQ κ true - encodeBitQ κ false =
        (((5 * (N / 4)) * step : ℕ) : ZMod Q) := by
      rw [hEncT, hEncF, show 5 * (N / 4) * step = 5 * ((N / 4) * step) by ring, ← hD_eq]
      push_cast; ring
    obtain ⟨hlo, hhi⟩ := hval_eq (5 * (N / 4))
      (by rw [hQ_eq]; exact Nat.mul_lt_mul_of_pos_right (by omega) hstep_pos) hcent (by omega) (by omega)
    exact ⟨by have := Nat.lt_of_mul_lt_mul_right hlo; omega,
           by have := Nat.lt_of_mul_lt_mul_right hhi; omega⟩
  · -- (true, true): NAND = false, center = 3 * (N / 4)
    simp only [Bool.true_and, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    have hcent : ((5 * Δ : ℕ) : ZMod Q) - encodeBitQ κ true - encodeBitQ κ true =
        (((3 * (N / 4)) * step : ℕ) : ZMod Q) := by
      rw [hEncT, show 3 * (N / 4) * step = 3 * ((N / 4) * step) by ring, ← hD_eq]
      push_cast; ring
    obtain ⟨hlo, hhi⟩ := hval_eq (3 * (N / 4))
      (by rw [hQ_eq]; exact Nat.mul_lt_mul_of_pos_right (by omega) hstep_pos) hcent (by omega) (by omega)
    exact ⟨by have := Nat.lt_of_mul_lt_mul_right hlo; omega,
           by have := Nat.lt_of_mul_lt_mul_right hhi; omega⟩

set_option maxHeartbeats 600000 in
/-- Single CMux step invariant: multiplies phase by `X^{s_i · ã_i}` and adds noise bounded by
`2 * W * N * η`. -/
private theorem cmuxStepList_phase (κ : ℕ) (S : Fin (tfheRingN κ) → Bool)
    (si : Bool) (bkAi bkBi : List (List ℕ))
    (eBk : Fin 2 → Fin (tfheW κ) → Negacyclic ℤ (tfheRingN κ))
    (heBk : ∀ side k, polyIntLe (eBk side k) (tfheEta κ))
    (hbk : ∀ (side : Fin 2) (k : Fin (tfheW κ)),
      let SPoly : Negacyclic (ZMod (tfheQ κ)) (tfheRingN κ) :=
        Negacyclic.ofCoeffs fun j => if S j then 1 else 0
      polyOfList (tfheRingN κ) (tfheQ κ) (bkBi.getD (side.val * tfheW κ + k.val) []) -
        SPoly * polyOfList (tfheRingN κ) (tfheQ κ) (bkAi.getD (side.val * tfheW κ + k.val) []) =
        redPolyInt (tfheQ κ) (eBk side k) +
          if si then
            if side.val = 0 then
              Negacyclic.ofCoeffs fun j => if j.val = 0 then ((2 ^ k.val : ℕ) : ZMod (tfheQ κ)) else 0
            else -(((2 ^ k.val : ℕ) : ZMod (tfheQ κ)) • SPoly)
          else 0)
    (aTilde : ℕ) (acc : List ℕ × List ℕ) :
    let SPoly : Negacyclic (ZMod (tfheQ κ)) (tfheRingN κ) :=
      Negacyclic.ofCoeffs fun j => if S j then 1 else 0
    let res := cmuxStepList (tfheRingN κ) (tfheQ κ) (tfheW κ) bkAi bkBi aTilde acc
    ∃ err : Negacyclic ℤ (tfheRingN κ),
      polyIntLe err (2 * tfheW κ * tfheRingN κ * tfheEta κ) ∧
      polyOfList (tfheRingN κ) (tfheQ κ) res.2 - SPoly * polyOfList (tfheRingN κ) (tfheQ κ) res.1 =
        (if si then monomialPoly (N := tfheRingN κ) aTilde else 1) *
          (polyOfList (tfheRingN κ) (tfheQ κ) acc.2 - SPoly * polyOfList (tfheRingN κ) (tfheQ κ) acc.1) +
        redPolyInt (tfheQ κ) err := by
  intro SPoly res
  have hQpos : 0 < tfheQ κ := by unfold tfheQ; positivity
  have hNpos : 0 < tfheRingN κ := by unfold tfheRingN; positivity
  let N := tfheRingN κ
  let Q := tfheQ κ
  let W := tfheW κ
  set diffA := polySubList N Q (polyRotateList N Q aTilde acc.1) acc.1
  set diffB := polySubList N Q (polyRotateList N Q aTilde acc.2) acc.2
  have hdiffA : polyOfList N Q diffA = (monomialPoly (N := N) aTilde - 1) * polyOfList N Q acc.1 := by
    rw [polyOfList_polySubList, polyOfList_polyRotateList]; ring
  have hdiffB : polyOfList N Q diffB = (monomialPoly (N := N) aTilde - 1) * polyOfList N Q acc.2 := by
    rw [polyOfList_polySubList, polyOfList_polyRotateList]; ring
  -- Integer binary-digit polynomials for `diffA` and `diffB`
  let dAInt (k : Fin W) : Negacyclic ℤ N :=
    Negacyclic.ofCoeffs fun j => ((((bitDecompPoly N W diffA).getD k.val (List.replicate N 0)).getD j.val 0 : ℕ) : ℤ)
  let dBInt (k : Fin W) : Negacyclic ℤ N :=
    Negacyclic.ofCoeffs fun j => ((((bitDecompPoly N W diffB).getD k.val (List.replicate N 0)).getD j.val 0 : ℕ) : ℤ)
  have hdA_le : ∀ k : Fin W, polyIntLe (dAInt k) 1 := fun k j => by
    simp only [dAInt, Int.natAbs_natCast]
    rw [bitDecompPoly_getD_getD]
    omega
  have hdB_le : ∀ k : Fin W, polyIntLe (dBInt k) 1 := fun k j => by
    simp only [dBInt, Int.natAbs_natCast]
    rw [bitDecompPoly_getD_getD]
    omega
  have hdA_red : ∀ k : Fin W, redPolyInt Q (dAInt k) =
      polyOfList N Q ((bitDecompPoly N W diffA).getD k.val (List.replicate N 0)) := fun k => by
    ext j; simp only [dAInt, redPolyInt_coeffs, polyOfList, Negacyclic.coeffs_ofCoeffs, Int.cast_natCast]
  have hdB_red : ∀ k : Fin W, redPolyInt Q (dBInt k) =
      polyOfList N Q ((bitDecompPoly N W diffB).getD k.val (List.replicate N 0)) := fun k => by
    ext j; simp only [dBInt, redPolyInt_coeffs, polyOfList, Negacyclic.coeffs_ofCoeffs, Int.cast_natCast]
  let err : Negacyclic ℤ N :=
    (∑ k : Fin W, dAInt k * eBk ⟨1, by decide⟩ k) + (∑ k : Fin W, dBInt k * eBk ⟨0, by decide⟩ k)
  have herr_le : polyIntLe err (2 * W * N * tfheEta κ) := by
    have h1 := polyIntLe_sum Finset.univ (fun k : Fin W => dAInt k * eBk ⟨1, by decide⟩ k) (N * tfheEta κ)
      (fun k _ => polyIntLe_binary_mul (hdA_le k) (heBk ⟨1, by decide⟩ k))
    have h2 := polyIntLe_sum Finset.univ (fun k : Fin W => dBInt k * eBk ⟨0, by decide⟩ k) (N * tfheEta κ)
      (fun k _ => polyIntLe_binary_mul (hdB_le k) (heBk ⟨0, by decide⟩ k))
    have h3 := polyIntLe_add h1 h2
    simp only [Finset.card_univ, Fintype.card_fin] at h3
    intro j
    have h3j : (err.coeffs j).natAbs ≤ W * (N * tfheEta κ) + W * (N * tfheEta κ) := h3 j
    have heq : W * (N * tfheEta κ) + W * (N * tfheEta κ) = 2 * W * N * tfheEta κ := by ring
    omega
  -- Evaluate `externalProdList` phase using `externalProdList_eq_polySumList`
  have hext_eq := externalProdList_eq_polySumList N Q W bkAi bkBi diffA diffB
  have hpolySum_eq : ∀ (xs : List (List ℕ)),
      polyOfList N Q (polySumList N Q xs) =
        (xs.map (polyOfList N Q)).sum := by
    intro xs
    unfold polySumList
    have haux : ∀ (l : List (List ℕ)) (init : List ℕ),
        polyOfList N Q (l.foldl (polyAddList N Q) init) =
          polyOfList N Q init + (l.map (polyOfList N Q)).sum := by
      intro l; induction l with
      | nil => intro init; simp
      | cons x xs ih =>
        intro init
        simp only [List.foldl_cons, List.map_cons, List.sum_cons]
        rw [ih, polyOfList_polyAddList, add_assoc]
    rw [haux]
    have hz : polyOfList N Q (List.replicate N 0) = 0 := by
      ext j
      simp only [polyOfList, Negacyclic.coeffs_ofCoeffs, Negacyclic.coeffs_zero]
      rw [List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_replicate]
      simp only [Nat.cast_zero, Pi.zero_apply]
    rw [hz, zero_add]
  have hmap_range_sum : ∀ (m : ℕ) (f : ℕ → Negacyclic (ZMod Q) N),
      ((List.range m).map f).sum = ∑ k : Fin m, f k.val := fun m f => by
    rw [show List.range m = (List.finRange m).map Fin.val from
      List.ext_getElem (by simp) (by intro i _ _; simp), List.map_map]
    have hof : (List.finRange m).map (f ∘ Fin.val) = List.ofFn (fun k : Fin m => f k.val) :=
      (List.ofFn_eq_map (f := fun k : Fin m => f k.val)).symm
    rw [hof, List.sum_ofFn]
  have hzero_pad : ∀ (xs : List (List ℕ)) (idx : ℕ),
      polyOfList N Q (xs.getD idx (List.replicate N 0)) = polyOfList N Q (xs.getD idx []) := by
    intro xs idx
    by_cases h : idx < xs.length
    · rw [List.getD_eq_getElem _ _ h, List.getD_eq_getElem _ _ h]
    · simp only [List.getD_eq_default _ _ (Nat.le_of_not_lt h)]
      ext j
      simp only [polyOfList, Negacyclic.coeffs_ofCoeffs]
      rw [List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_replicate]; simp
  have hext_phase :
      polyOfList N Q (externalProdList N Q W bkAi bkBi diffA diffB).2 -
        SPoly * polyOfList N Q (externalProdList N Q W bkAi bkBi diffA diffB).1 =
      (if si then polyOfList N Q diffB - SPoly * polyOfList N Q diffA else 0) +
        redPolyInt Q err := by
    rw [hext_eq]
    dsimp only
    rw [hpolySum_eq, hpolySum_eq, List.map_append, List.map_append, List.sum_append, List.sum_append,
      List.map_map, List.map_map, List.map_map, List.map_map]
    simp only [Function.comp_def, polyOfList_polyMulList]
    simp_rw [hzero_pad bkAi, hzero_pad bkBi]
    rw [hmap_range_sum, hmap_range_sum, hmap_range_sum, hmap_range_sum]
    have hcomb :
        (∑ k : Fin W, polyOfList N Q ((bitDecompPoly N W diffA).getD k.val (List.replicate N 0)) *
            polyOfList N Q (bkBi.getD (W + k.val) []) +
         ∑ k : Fin W, polyOfList N Q ((bitDecompPoly N W diffB).getD k.val (List.replicate N 0)) *
            polyOfList N Q (bkBi.getD k.val [])) -
        SPoly *
        (∑ k : Fin W, polyOfList N Q ((bitDecompPoly N W diffA).getD k.val (List.replicate N 0)) *
            polyOfList N Q (bkAi.getD (W + k.val) []) +
         ∑ k : Fin W, polyOfList N Q ((bitDecompPoly N W diffB).getD k.val (List.replicate N 0)) *
            polyOfList N Q (bkAi.getD k.val [])) =
        (∑ k : Fin W, polyOfList N Q ((bitDecompPoly N W diffA).getD k.val (List.replicate N 0)) *
          (polyOfList N Q (bkBi.getD (W + k.val) []) - SPoly * polyOfList N Q (bkAi.getD (W + k.val) []))) +
        (∑ k : Fin W, polyOfList N Q ((bitDecompPoly N W diffB).getD k.val (List.replicate N 0)) *
          (polyOfList N Q (bkBi.getD k.val []) - SPoly * polyOfList N Q (bkAi.getD k.val []))) := by
      rw [mul_add, Finset.mul_sum, Finset.mul_sum]
      simp_rw [mul_sub, Finset.sum_sub_distrib]
      have ha : ∀ (k : Fin W),
          SPoly * (polyOfList N Q ((bitDecompPoly N W diffA).getD k.val (List.replicate N 0)) *
            polyOfList N Q (bkAi.getD (W + k.val) [])) =
          polyOfList N Q ((bitDecompPoly N W diffA).getD k.val (List.replicate N 0)) *
            (SPoly * polyOfList N Q (bkAi.getD (W + k.val) [])) := fun _ => by ring
      have hb : ∀ (k : Fin W),
          SPoly * (polyOfList N Q ((bitDecompPoly N W diffB).getD k.val (List.replicate N 0)) *
            polyOfList N Q (bkAi.getD k.val [])) =
          polyOfList N Q ((bitDecompPoly N W diffB).getD k.val (List.replicate N 0)) *
            (SPoly * polyOfList N Q (bkAi.getD k.val [])) := fun _ => by ring
      simp_rw [ha, hb]; ring
    rw [hcomb]
    have hconst_mul : ∀ (c : ZMod Q) (p : Negacyclic (ZMod Q) N),
        p * (Negacyclic.ofCoeffs fun j : Fin N => if j.val = 0 then c else 0) = c • p := fun c p => by
      have h1 : (Negacyclic.ofCoeffs fun j : Fin N => if j.val = 0 then c else 0) = c • (1 : Negacyclic (ZMod Q) N) := by
        ext j; simp only [Negacyclic.coeffs_smul, Pi.smul_apply, smul_eq_mul, Negacyclic.coeffs_ofCoeffs,
          Negacyclic.coeffs_one]
        by_cases hj : j.val = 0
        · have : j = ⟨0, hNpos⟩ := Fin.ext hj; simp [hj, this]
        · have : j ≠ ⟨0, hNpos⟩ := fun h => hj (congrArg Fin.val h); simp [hj, this]
      rw [h1, mul_smul_comm, mul_one]
    have hsumA :
        ∑ k : Fin W, polyOfList N Q ((bitDecompPoly N W diffA).getD k.val (List.replicate N 0)) *
          (polyOfList N Q (bkBi.getD (W + k.val) []) - SPoly * polyOfList N Q (bkAi.getD (W + k.val) [])) =
        redPolyInt Q (∑ k : Fin W, dAInt k * eBk ⟨1, by decide⟩ k) +
          if si then -(SPoly * polyOfList N Q diffA) else 0 := by
      rw [redPolyInt_sum]
      have hterm : ∀ k : Fin W,
          polyOfList N Q ((bitDecompPoly N W diffA).getD k.val (List.replicate N 0)) *
            (polyOfList N Q (bkBi.getD (W + k.val) []) - SPoly * polyOfList N Q (bkAi.getD (W + k.val) [])) =
          redPolyInt Q (dAInt k * eBk ⟨1, by decide⟩ k) +
            if si then -(SPoly * (((2 ^ k.val : ℕ) : ZMod Q) •
              polyOfList N Q ((bitDecompPoly N W diffA).getD k.val (List.replicate N 0)))) else 0 := fun k => by
        have h1 : polyOfList N Q (bkBi.getD (W + k.val) []) -
            SPoly * polyOfList N Q (bkAi.getD (W + k.val) []) =
            redPolyInt Q (eBk ⟨1, by decide⟩ k) +
              if si then -(((2 ^ k.val : ℕ) : ZMod Q) • SPoly) else 0 := by
          simpa only [one_mul, Nat.one_ne_zero, ↓reduceIte] using hbk ⟨1, by decide⟩ k
        rw [h1, redPolyInt_mul, hdA_red]
        cases si
        · simp only [Bool.false_eq_true, ↓reduceIte, add_zero]
        · simp only [↓reduceIte, mul_add, mul_neg, mul_smul_comm]
          congr 1; congr 1; congr 1; exact mul_comm _ _
      simp_rw [hterm, Finset.sum_add_distrib]
      congr 1
      cases si
      · simp
      · simp only [↓reduceIte, Finset.sum_neg_distrib, ← Finset.mul_sum]
        exact congrArg (fun p => -(SPoly * p)) (sum_bitDecompPoly_eq (N := N) (W := W) (Q := Q) rfl diffA)
    have hsumB :
        ∑ k : Fin W, polyOfList N Q ((bitDecompPoly N W diffB).getD k.val (List.replicate N 0)) *
          (polyOfList N Q (bkBi.getD k.val []) - SPoly * polyOfList N Q (bkAi.getD k.val [])) =
        redPolyInt Q (∑ k : Fin W, dBInt k * eBk ⟨0, by decide⟩ k) +
          if si then polyOfList N Q diffB else 0 := by
      rw [redPolyInt_sum]
      have hterm : ∀ k : Fin W,
          polyOfList N Q ((bitDecompPoly N W diffB).getD k.val (List.replicate N 0)) *
            (polyOfList N Q (bkBi.getD k.val []) - SPoly * polyOfList N Q (bkAi.getD k.val [])) =
          redPolyInt Q (dBInt k * eBk ⟨0, by decide⟩ k) +
            if si then (((2 ^ k.val : ℕ) : ZMod Q) •
              polyOfList N Q ((bitDecompPoly N W diffB).getD k.val (List.replicate N 0))) else 0 := fun k => by
        have h1 : polyOfList N Q (bkBi.getD k.val []) -
            SPoly * polyOfList N Q (bkAi.getD k.val []) =
            redPolyInt Q (eBk ⟨0, by decide⟩ k) +
              if si then Negacyclic.ofCoeffs fun j => if j.val = 0 then ((2 ^ k.val : ℕ) : ZMod Q) else 0 else 0 := by
          simpa only [Nat.zero_mul, zero_add, ↓reduceIte] using hbk ⟨0, by decide⟩ k
        rw [h1, redPolyInt_mul, hdB_red]
        cases si
        · simp only [Bool.false_eq_true, ↓reduceIte, add_zero]
        · simp only [↓reduceIte, mul_add]; rw [hconst_mul]
      simp_rw [hterm, Finset.sum_add_distrib]
      congr 1
      cases si
      · simp
      · simp only [↓reduceIte]
        exact sum_bitDecompPoly_eq (N := N) (W := W) (Q := Q) rfl diffB
    rw [hsumA, hsumB, redPolyInt_add]
    cases si
    · simp only [Bool.false_eq_true, ↓reduceIte, add_zero, zero_add]
    · simp only [↓reduceIte]; ring
  refine ⟨err, herr_le, ?_⟩
  change polyOfList N Q (polyAddList N Q acc.2 (externalProdList N Q W bkAi bkBi diffA diffB).2) -
    SPoly * polyOfList N Q (polyAddList N Q acc.1 (externalProdList N Q W bkAi bkBi diffA diffB).1) = _
  rw [polyOfList_polyAddList, polyOfList_polyAddList]
  have hre : (polyOfList N Q acc.2 + polyOfList N Q (externalProdList N Q W bkAi bkBi diffA diffB).2) -
      SPoly * (polyOfList N Q acc.1 + polyOfList N Q (externalProdList N Q W bkAi bkBi diffA diffB).1) =
      (polyOfList N Q acc.2 - SPoly * polyOfList N Q acc.1) +
      (polyOfList N Q (externalProdList N Q W bkAi bkBi diffA diffB).2 -
        SPoly * polyOfList N Q (externalProdList N Q W bkAi bkBi diffA diffB).1) := by ring
  rw [hre, hext_phase, hdiffA, hdiffB]
  cases si
  · simp only [Bool.false_eq_true, ↓reduceIte, one_mul, zero_add]; rfl
  · simp only [↓reduceIte]; ring

set_option maxHeartbeats 2400000 in
/-- Complete deterministic specification of `evalFn` (NAND bootstrapping + key switching). -/
theorem evalFn_spec (κ : ℕ) (sk : TfheSK κ) (S : Fin (tfheRingN κ) → Bool) (evk : TfheEvk κ)
    (eBk : Fin (tfheN κ * (2 * tfheW κ)) → Negacyclic ℤ (tfheRingN κ))
    (eKsk : Fin (tfheRingN κ * tfheW κ) → ℤ)
    (heBk : ∀ row, polyIntLe (eBk row) (tfheEta κ))
    (heKsk : ∀ idx, (eKsk idx).natAbs ≤ tfheEta κ)
    (hbk : ∀ (i : Fin (tfheN κ)) (side : Fin 2) (k : Fin (tfheW κ)),
      let row : Fin (tfheN κ * (2 * tfheW κ)) :=
        ⟨i.val * (2 * tfheW κ) + side.val * tfheW κ + k.val, by
          have hi := i.isLt; have hs := side.isLt; have hk := k.isLt
          have : side.val * tfheW κ + k.val < 2 * tfheW κ := by
            rcases (show side.val = 0 ∨ side.val = 1 by omega) with h | h <;> rw [h] <;> omega
          calc i.val * (2 * tfheW κ) + side.val * tfheW κ + k.val
              < i.val * (2 * tfheW κ) + 2 * tfheW κ := by omega
            _ = (i.val + 1) * (2 * tfheW κ) := by ring
            _ ≤ tfheN κ * (2 * tfheW κ) := Nat.mul_le_mul_right _ hi⟩
      let SPoly : Negacyclic (ZMod (tfheQ κ)) (tfheRingN κ) :=
        Negacyclic.ofCoeffs fun j => if S j then 1 else 0
      evk.bkB row - SPoly * evk.bkA row =
        redPolyInt (tfheQ κ) (eBk row) +
          if sk.s i then
            if side.val = 0 then
              Negacyclic.ofCoeffs fun j => if j.val = 0 then ((2 ^ k.val : ℕ) : ZMod (tfheQ κ)) else 0
            else -(((2 ^ k.val : ℕ) : ZMod (tfheQ κ)) • SPoly)
          else 0)
    (hksk : ∀ (j : Fin (tfheRingN κ)) (k : Fin (tfheW κ)),
      let idx : Fin (tfheRingN κ * tfheW κ) :=
        ⟨j.val * tfheW κ + k.val, by
          have hj := j.isLt; have hk := k.isLt
          calc j.val * tfheW κ + k.val < (j.val + 1) * tfheW κ := by rw [Nat.succ_mul]; omega
            _ ≤ tfheRingN κ * tfheW κ := Nat.mul_le_mul_right _ hj⟩
      evk.kskB idx - Finset.univ.sum (fun i : Fin (tfheN κ) => evk.kskA idx i * (if sk.s i then 1 else 0)) =
        (eKsk idx : ZMod (tfheQ κ)) + if S j then ((2 ^ k.val : ℕ) : ZMod (tfheQ κ)) else 0)
    (μ1 μ2 : Bool) (ct1 ct2 : TfheCT κ) (e1 e2 : ℤ)
    (he1 : e1.natAbs ≤ tfheBootNoiseBound κ) (he2 : e2.natAbs ≤ tfheBootNoiseBound κ)
    (hct1 : ct1.b - Finset.univ.sum (fun i : Fin (tfheN κ) => ct1.a i * (if sk.s i then 1 else 0)) =
      encodeBitQ κ μ1 + (e1 : ZMod (tfheQ κ)))
    (hct2 : ct2.b - Finset.univ.sum (fun i : Fin (tfheN κ) => ct2.a i * (if sk.s i then 1 else 0)) =
      encodeBitQ κ μ2 + (e2 : ZMod (tfheQ κ))) :
    ∃ (ctOut : TfheCT κ) (eOut : ℤ),
      evalFn [bits (unary κ), bits evk, bits (), bits ct1, bits ct2] = [bits ctOut] ∧
      eOut.natAbs ≤ tfheBootNoiseBound κ ∧
      ctOut.b - Finset.univ.sum (fun i : Fin (tfheN κ) => ctOut.a i * (if sk.s i then 1 else 0)) =
        encodeBitQ κ (!(μ1 && μ2)) + (eOut : ZMod (tfheQ κ)) := by
  have hQpos : 0 < tfheQ κ := by unfold tfheQ; positivity
  have hNpos : 0 < tfheRingN κ := by unfold tfheRingN; positivity
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let Q := tfheQ κ
  let Δ := tfheDelta κ
  let bkRows := n * (2 * W)
  let kskRows := N * W
  let SPoly : Negacyclic (ZMod Q) N := Negacyclic.ofCoeffs fun j => if S j then 1 else 0
  -- Decode `evk`, `ct1`, `ct2` cleanly back to their components
  have hevk_dec : decodeFixedNatList (2 * bkRows * N + kskRows * (n + 1)) W (bits evk) = evkCoeffs evk := by
    have hb : bits evk = fixedNatList W (evkCoeffs evk) := by unfold HasBits.bits; rfl
    rw [hb, ← evkCoeffs_length evk]
    exact decodeFixedNatList_fixedNatList _ (fun _ hx => evkCoeffs_lt evk hx)
  have hct_dec : ∀ ct : TfheCT κ,
      decodeFixedNatList (n + 1) W (bits ct) = (List.ofFn fun i => (ct.a i).val) ++ [ct.b.val] := fun ct => by
    have hb : bits ct = fixedNatList W ((List.ofFn fun i => (ct.a i).val) ++ [ct.b.val]) := by
      unfold HasBits.bits; rfl
    rw [hb]
    have hlen : ((List.ofFn fun i : Fin n => (ct.a i).val) ++ [ct.b.val]).length = n + 1 := by simp
    rw [← hlen]
    exact decodeFixedNatList_fixedNatList _ fun x hx => by
      rcases List.mem_append.mp hx with hx | hx
      · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hx; exact (ct.a i).val_lt
      · simp only [List.mem_singleton] at hx; subst hx; exact ct.b.val_lt
  -- Slice `evkCoeffs evk` into its 4 exact parts
  let l1 := (List.finRange bkRows).flatMap fun r => listOfPoly (evk.bkA r)
  let l2 := (List.finRange bkRows).flatMap fun r => listOfPoly (evk.bkB r)
  let l3 := (List.finRange kskRows).flatMap fun r => List.ofFn fun c => (evk.kskA r c).val
  let l4 := List.ofFn fun r => (evk.kskB r).val
  have hl1_len : l1.length = bkRows * N := by
    dsimp only [l1]; rw [List.length_flatMap]
    have hm : ((List.finRange bkRows).map fun r => (listOfPoly (evk.bkA r)).length) = List.replicate bkRows N :=
      List.ext_getElem (by simp) (by intro i _ _; simp [N])
    rw [hm, List.sum_replicate, smul_eq_mul]
  have hl2_len : l2.length = bkRows * N := by
    dsimp only [l2]; rw [List.length_flatMap]
    have hm : ((List.finRange bkRows).map fun r => (listOfPoly (evk.bkB r)).length) = List.replicate bkRows N :=
      List.ext_getElem (by simp) (by intro i _ _; simp [N])
    rw [hm, List.sum_replicate, smul_eq_mul]
  have hl3_len : l3.length = kskRows * n := by
    dsimp only [l3]; rw [List.length_flatMap]
    have hm : ((List.finRange kskRows).map fun r => (List.ofFn fun c => (evk.kskA r c).val).length) =
        List.replicate kskRows n := List.ext_getElem (by simp) (by intro i _ _; simp [n])
    rw [hm, List.sum_replicate, smul_eq_mul]
  have hl4_len : l4.length = kskRows := by simp [l4, kskRows, N, W]
  have hevk_app : evkCoeffs evk = l1 ++ (l2 ++ (l3 ++ l4)) := by
    unfold evkCoeffs; simp only [List.append_assoc]; rfl
  have htake1 : (evkCoeffs evk).take (bkRows * N) = l1 := by
    rw [hevk_app, List.take_left' hl1_len]
  have hdrop1 : (evkCoeffs evk).drop (bkRows * N) = l2 ++ (l3 ++ l4) := by
    rw [hevk_app, List.drop_left' hl1_len]
  have htake2 : (l2 ++ (l3 ++ l4)).take (bkRows * N) = l2 := List.take_left' hl2_len
  have hdrop2 : (l2 ++ (l3 ++ l4)).drop (bkRows * N) = l3 ++ l4 := List.drop_left' hl2_len
  have htake3 : (l3 ++ l4).take (kskRows * n) = l3 := List.take_left' hl3_len
  have hdrop3 : (l3 ++ l4).drop (kskRows * n) = l4 := List.drop_left' hl3_len
  have htake4 : l4.take kskRows = l4 := List.take_of_length_le hl4_len.le
  -- Recover `bkA`, `bkB`, `kskA`, `kskB` rows from `chunkRows`
  have hchunk_flat : ∀ {m len : ℕ} (f : Fin m → List ℕ), (∀ r, (f r).length = len) →
      ∀ r : Fin m, (chunkRows m len ((List.finRange m).flatMap f)).getD r.val [] = f r := by
    intro m len f hflen r
    have hflat_len : ((List.finRange m).flatMap f).length = m * len := by
      rw [List.length_flatMap]
      have hm : ((List.finRange m).map fun k => (f k).length) = List.replicate m len :=
        List.ext_getElem (by simp) (by intro i _ _; simp [hflen])
      rw [hm, List.sum_replicate, smul_eq_mul]
    rw [List.getD_eq_getElem _ _ (by simp [chunkRows, r.isLt])]
    simp only [chunkRows, List.getElem_map, List.getElem_range]
    have hsplit : ∀ (l : List (Fin m)) (idx : ℕ) (hidx : idx < l.length),
        ((l.flatMap f).drop (idx * len)).take len = f l[idx] := by
      intro l; induction l with
      | nil => intro _ hidx; simp at hidx
      | cons a as ih =>
        intro idx hidx; cases idx with
        | zero => simp [List.take_left' (hflen a)]
        | succ idx =>
          simp only [List.flatMap_cons, Nat.succ_mul, Nat.add_comm (idx * len) len, List.getElem_cons_succ]
          rw [← List.drop_drop, List.drop_left' (hflen a)]
          exact ih idx (by simpa using hidx)
    simpa [List.getElem_finRange] using hsplit (List.finRange m) r.val (by simp [r.isLt])
  let bkA := chunkRows bkRows N l1
  let bkB := chunkRows bkRows N l2
  let kskA := chunkRows kskRows n l3
  let kskB := l4
  have hbkA_get : ∀ r : Fin bkRows, bkA.getD r.val [] = listOfPoly (evk.bkA r) :=
    hchunk_flat (fun r => listOfPoly (evk.bkA r)) (fun r => length_listOfPoly _)
  have hbkB_get : ∀ r : Fin bkRows, bkB.getD r.val [] = listOfPoly (evk.bkB r) :=
    hchunk_flat (fun r => listOfPoly (evk.bkB r)) (fun r => length_listOfPoly _)
  have hkskA_get : ∀ r : Fin kskRows, kskA.getD r.val [] = List.ofFn (fun c => (evk.kskA r c).val) :=
    hchunk_flat (fun r => List.ofFn fun c => (evk.kskA r c).val) (fun _ => by simp [n])
  -- Modulus-switched input ciphertexts
  let aInFn : Fin n → ℕ := fun i => (2 * Q - (ct1.a i).val - (ct2.a i).val) % Q
  let bInVal : ℕ := (5 * Δ + 2 * Q - ct1.b.val - ct2.b.val) % Q
  let aTildes := ((List.range n).map fun i =>
    (2 * Q - ((List.ofFn fun j => (ct1.a j).val) ++ [ct1.b.val]).getD i 0 % Q -
             ((List.ofFn fun j => (ct2.a j).val) ++ [ct2.b.val]).getD i 0 % Q) % Q).map (modSwitchNat Q N)
  let bTilde := modSwitchNat Q N bInVal
  have haTildes_get : ∀ i : Fin n, aTildes.getD i.val 0 = modSwitchNat Q N (aInFn i) := fun i => by
    rw [List.getD_eq_getElem _ _ (by simp [aTildes, i.isLt])]
    simp only [aTildes, List.getElem_map, List.getElem_range]
    apply congrArg (modSwitchNat Q N)
    have h1 : ((List.ofFn fun j => (ct1.a j).val) ++ [ct1.b.val]).getD i.val 0 = (ct1.a i).val := by
      rw [List.getD_eq_getElem _ _ (by simp [n]), List.getElem_append_left (by simp [n, i.isLt]),
        List.getElem_ofFn]
    have h2 : ((List.ofFn fun j => (ct2.a j).val) ++ [ct2.b.val]).getD i.val 0 = (ct2.a i).val := by
      rw [List.getD_eq_getElem _ _ (by simp [n]), List.getElem_append_left (by simp [n, i.isLt]),
        List.getElem_ofFn]
    rw [h1, h2, Nat.mod_eq_of_lt (ct1.a i).val_lt, Nat.mod_eq_of_lt (ct2.a i).val_lt]
  -- Initial accumulator phase: `X^{2N - bTilde} · nandTestPoly N W`
  let testPoly := List.replicate N ((Q - Δ) % Q)
  let testP : Negacyclic (ZMod Q) N := nandTestPoly N W
  let initAcc := (List.replicate N 0, polyRotateList N Q (2 * N - bTilde) testPoly)
  have hinit_phase : polyOfList N Q initAcc.2 - SPoly * polyOfList N Q initAcc.1 =
      monomialPoly (N := N) (2 * N - bTilde) * testP := by
    have hz : polyOfList N Q (List.replicate N 0) = 0 := by
      ext j
      simp only [polyOfList, Negacyclic.coeffs_ofCoeffs, Negacyclic.coeffs_zero]
      rw [List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_replicate]
      simp only [Nat.cast_zero, Pi.zero_apply]
    have ht : polyOfList N Q testPoly = testP := by
      ext j
      simp only [polyOfList, testPoly, testP, nandTestPoly, Negacyclic.coeffs_ofCoeffs]
      rw [List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_replicate, ZMod.natCast_mod]
      have hDle : Δ ≤ Q := by unfold Δ Q tfheDelta tfheQ; exact Nat.pow_le_pow_right (by decide) (by omega)
      rw [Nat.cast_sub hDle, ZMod.natCast_self, zero_sub]; rfl
    dsimp only [initAcc]
    rw [hz, mul_zero, sub_zero, polyOfList_polyRotateList, ht]
  -- Blind rotation loop invariant for `m ≤ n`
  have hbr_inv : ∀ (m : ℕ) (hm : m ≤ n),
      let acc := (List.range m).foldl (fun acc i =>
        let off := i * (2 * W)
        let bkAi := (bkA.drop off).take (2 * W)
        let bkBi := (bkB.drop off).take (2 * W)
        cmuxStepList N Q W bkAi bkBi (aTildes.getD i 0) acc) initAcc
      let exp := 2 * N - bTilde +
        ∑ i : Fin m, if sk.s ⟨i.val, lt_of_lt_of_le i.isLt hm⟩ then modSwitchNat Q N (aInFn ⟨i.val, lt_of_lt_of_le i.isLt hm⟩) else 0
      ∃ err : Negacyclic ℤ N,
        polyIntLe err (m * (2 * W * N * tfheEta κ)) ∧
        polyOfList N Q acc.2 - SPoly * polyOfList N Q acc.1 =
          monomialPoly (N := N) exp * testP + redPolyInt Q err := by
    intro m; induction m with
    | zero =>
      intro _
      refine ⟨0, by simpa using polyIntLe_zero, ?_⟩
      simp only [List.range_zero, List.foldl_nil, Finset.univ_eq_empty, Finset.sum_empty, add_zero,
        redPolyInt_zero]
      exact hinit_phase
    | succ m ih =>
      intro hm
      obtain ⟨err0, herr0_le, hphase0⟩ := ih (by omega)
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      set acc0 := (List.range m).foldl (fun acc i =>
        let off := i * (2 * W)
        let bkAi := (bkA.drop off).take (2 * W)
        let bkBi := (bkB.drop off).take (2 * W)
        cmuxStepList N Q W bkAi bkBi (aTildes.getD i 0) acc) initAcc
      let im : Fin n := ⟨m, hm⟩
      let bkAm := (bkA.drop (m * (2 * W))).take (2 * W)
      let bkBm := (bkB.drop (m * (2 * W))).take (2 * W)
      have hrow_bound : ∀ (side : Fin 2) (k : Fin W), m * (2 * W) + (side.val * W + k.val) < bkRows := fun side k => by
        have hs := side.isLt; have hk := k.isLt
        have hlt2W : side.val * W + k.val < 2 * W := by
          rcases (show side.val = 0 ∨ side.val = 1 by omega) with h | h <;> rw [h] <;> omega
        calc m * (2 * W) + (side.val * W + k.val)
            < m * (2 * W) + 2 * W := by omega
          _ = (m + 1) * (2 * W) := by ring
          _ ≤ bkRows := Nat.mul_le_mul_right (2 * W) hm
      let eBkm (side : Fin 2) (k : Fin W) : Negacyclic ℤ N :=
        eBk ⟨m * (2 * W) + side.val * W + k.val, by
          have := hrow_bound side k; dsimp only [bkRows, n, W] at this ⊢; omega⟩
      have hbk_slice : ∀ (side : Fin 2) (k : Fin W),
          polyOfList N Q (bkBm.getD (side.val * W + k.val) []) -
            SPoly * polyOfList N Q (bkAm.getD (side.val * W + k.val) []) =
          redPolyInt Q (eBkm side k) +
            if sk.s im then
              if side.val = 0 then
                Negacyclic.ofCoeffs fun j => if j.val = 0 then ((2 ^ k.val : ℕ) : ZMod Q) else 0
              else -(((2 ^ k.val : ℕ) : ZMod Q) • SPoly)
            else 0 := fun side k => by
        have hlt2W : side.val * W + k.val < 2 * W := by
          have hs := side.isLt; have hk := k.isLt
          rcases (show side.val = 0 ∨ side.val = 1 by omega) with h | h <;> rw [h] <;> omega
        have hrow_lt : m * (2 * W) + (side.val * W + k.val) < bkRows := hrow_bound side k
        have hrow_lt' : m * (2 * W) + side.val * W + k.val < bkRows := by omega
        have hA : bkAm.getD (side.val * W + k.val) [] = listOfPoly (evk.bkA ⟨m * (2 * W) + side.val * W + k.val, hrow_lt'⟩) := by
          have hlenA : bkA.length = bkRows := by simp [bkA, chunkRows]
          have hlen_s : side.val * W + k.val < bkAm.length := by
            simp only [bkAm, List.length_take, List.length_drop, hlenA]; omega
          rw [List.getD_eq_getElem _ _ hlen_s, List.getElem_take, List.getElem_drop]
          have h1 := hbkA_get ⟨m * (2 * W) + side.val * W + k.val, hrow_lt'⟩
          rw [List.getD_eq_getElem _ _ (by rw [hlenA]; exact hrow_lt')] at h1
          refine Eq.trans ?_ h1
          congr 1; dsimp only; omega
        have hB : bkBm.getD (side.val * W + k.val) [] = listOfPoly (evk.bkB ⟨m * (2 * W) + side.val * W + k.val, hrow_lt'⟩) := by
          have hlenB : bkB.length = bkRows := by simp [bkB, chunkRows]
          have hlen_s : side.val * W + k.val < bkBm.length := by
            simp only [bkBm, List.length_take, List.length_drop, hlenB]; omega
          rw [List.getD_eq_getElem _ _ hlen_s, List.getElem_take, List.getElem_drop]
          have h1 := hbkB_get ⟨m * (2 * W) + side.val * W + k.val, hrow_lt'⟩
          rw [List.getD_eq_getElem _ _ (by rw [hlenB]; exact hrow_lt')] at h1
          refine Eq.trans ?_ h1
          congr 1; dsimp only; omega
        rw [hA, hB, polyOfList_listOfPoly, polyOfList_listOfPoly]
        exact hbk im side k
      obtain ⟨err1, herr1_le, hstep⟩ := cmuxStepList_phase κ S (sk.s im) bkAm bkBm eBkm
        (fun side k => heBk _) hbk_slice (aTildes.getD m 0) acc0
      change polyOfList N Q (cmuxStepList N Q W bkAm bkBm (aTildes.getD m 0) acc0).2 -
          SPoly * polyOfList N Q (cmuxStepList N Q W bkAm bkBm (aTildes.getD m 0) acc0).1 =
        (if sk.s im = true then monomialPoly (aTildes.getD m 0) else 1) *
          (polyOfList N Q acc0.2 - SPoly * polyOfList N Q acc0.1) + redPolyInt Q err1 at hstep
      let errNext : Negacyclic ℤ N :=
        (if sk.s im then monomialPoly (R := ℤ) (N := N) (aTildes.getD m 0) * err0 else err0) + err1
      have herrNext_le : polyIntLe errNext ((m + 1) * (2 * W * N * tfheEta κ)) := by
        have hrot_le : polyIntLe (if sk.s im then monomialPoly (R := ℤ) (N := N) (aTildes.getD m 0) * err0 else err0)
            (m * (2 * W * N * tfheEta κ)) := by
          split_ifs
          · exact polyIntLe_monomial_mul _ herr0_le
          · exact herr0_le
        have hadd := polyIntLe_add hrot_le herr1_le
        rwa [← Nat.succ_mul] at hadd
      refine ⟨errNext, herrNext_le, ?_⟩
      rw [hstep, hphase0, mul_add]
      have haTm : aTildes.getD m 0 = modSwitchNat Q N (aInFn im) := haTildes_get im
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, Fin.val_last]
      dsimp only [errNext]
      rw [redPolyInt_add]
      cases hsi : sk.s im
      · have hsi' : sk.s ⟨m, hm⟩ = false := hsi
        simp only [hsi', Bool.false_eq_true, ↓reduceIte, one_mul, add_zero]
        rw [add_assoc]
      · have hsi' : sk.s ⟨m, hm⟩ = true := hsi
        simp only [hsi', ↓reduceIte, redPolyInt_mul, redPolyInt_monomial, haTm]
        rw [add_assoc, ← mul_assoc, ← monomialPoly_add hNpos]
        have hexp : modSwitchNat Q N (aInFn im) +
            (2 * N - bTilde + ∑ x : Fin m, if sk.s ⟨x.val, by omega⟩ = true then modSwitchNat Q N (aInFn ⟨x.val, by omega⟩) else 0) =
            2 * N - bTilde + ((∑ x : Fin m, if sk.s ⟨x.val, by omega⟩ = true then modSwitchNat Q N (aInFn ⟨x.val, by omega⟩) else 0) +
              modSwitchNat Q N (aInFn ⟨m, hm⟩)) := by dsimp only [im]; omega
        rw [hexp]
  obtain ⟨errN, herrN_le, hbr_phase⟩ := hbr_inv n le_rfl
  -- Align blind rotation exponent with `2 * N - p`
  let p : ℕ := (bTilde + 2 * N * n - Finset.univ.sum (fun i : Fin n => if sk.s i then modSwitchNat Q N (aInFn i) else 0)) % (2 * N)
  have hp_range := nand_modSwitch_phase κ sk μ1 μ2 ct1 ct2 e1 e2 he1 he2 hct1 hct2
  have hexp_eq :
      monomialPoly (R := ZMod Q) (N := N)
        (2 * N - bTilde + ∑ i : Fin n, if sk.s i then modSwitchNat Q N (aInFn i) else 0) =
      monomialPoly (R := ZMod Q) (N := N) (2 * N - p) := by
    have hmod_eq : (2 * N - bTilde + ∑ i : Fin n, if sk.s i then modSwitchNat Q N (aInFn i) else 0) % (2 * N) =
        (2 * N - p) % (2 * N) := by
      have hb_lt : bTilde < 2 * N := by
        dsimp only [bTilde, modSwitchNat]; split_ifs
        · omega
        · exact Nat.mod_lt _ (by omega)
      have ha_le : ∑ i : Fin n, (if sk.s i then modSwitchNat Q N (aInFn i) else 0) ≤ 2 * N * n := by
        calc _ ≤ ∑ _i : Fin n, 2 * N := Finset.sum_le_sum fun i _ => by
              split_ifs
              · dsimp only [modSwitchNat]; split_ifs
                · omega
                · exact le_of_lt (Nat.mod_lt _ (by omega))
              · omega
          _ = 2 * N * n := by simp [mul_comm]
      have hp_lt : p < 2 * N := Nat.mod_lt _ (by omega)
      have hmul_eq : (n + 1) * (2 * N) = 2 * N + 2 * N * n := by ring
      have hsum_mod : (2 * N - bTilde + ∑ i : Fin n, if sk.s i then modSwitchNat Q N (aInFn i) else 0) +
          (bTilde + 2 * N * n - ∑ i : Fin n, if sk.s i then modSwitchNat Q N (aInFn i) else 0) =
          (n + 1) * (2 * N) := by omega
      have hmod0 : ((2 * N - bTilde + ∑ i : Fin n, if sk.s i then modSwitchNat Q N (aInFn i) else 0) + p) % (2 * N) = 0 := by
        dsimp only [p]
        rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, hsum_mod, Nat.mul_mod_left]
      by_cases hp0 : p = 0
      · rw [hp0, Nat.sub_zero, Nat.mod_self]; simpa [hp0] using hmod0
      · have h2Np : (2 * N - p) % (2 * N) = 2 * N - p := Nat.mod_eq_of_lt (by omega)
        rw [h2Np]
        set x := (2 * N - bTilde + ∑ i : Fin n, if sk.s i then modSwitchNat Q N (aInFn i) else 0) % (2 * N)
        have hxlt : x < 2 * N := Nat.mod_lt _ (by omega)
        have hxp : (x + p) % (2 * N) = 0 := by
          rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]; exact hmod0
        have hne0 : x + p ≠ 0 := by omega
        have hlt2 : x + p < 2 * (2 * N) := by omega
        have hdiv : 2 * N ∣ x + p := Nat.dvd_of_mod_eq_zero hxp
        obtain ⟨k, hk⟩ := hdiv
        have hk_lt : k < 2 := by
          have : 2 * N * k < 2 * N * 2 := by rw [← hk]; omega
          exact Nat.lt_of_mul_lt_mul_left this
        have hk_pos : 0 < k := by
          cases k with
          | zero => simp at hk; omega
          | succ _ => exact Nat.succ_pos _
        have hk1 : k = 1 := by omega
        subst hk1; omega
    unfold monomialPoly; rw [hmod_eq]
  -- Extract constant-term LWE sample and key-switch back to `s`
  set br := blindRotateList n N Q W bkA bkB aTildes initAcc
  set ext := sampleExtractList N Q br.1 br.2
  set ks := lweKeySwitchList n N Q W kskA kskB ext.1 ext.2
  have hbr_coeff0 : (polyOfList N Q br.2 - SPoly * polyOfList N Q br.1).coeffs ⟨0, hNpos⟩ =
      encodeBitQ κ (!(μ1 && μ2)) + (errN.coeffs ⟨0, hNpos⟩ : ZMod Q) := by
    have hbr_p : polyOfList N Q br.2 - SPoly * polyOfList N Q br.1 =
        monomialPoly (2 * N - bTilde + ∑ i : Fin n, if sk.s i = true then modSwitchNat Q N (aInFn i) else 0) * testP +
          redPolyInt Q errN := hbr_phase
    rw [hbr_p, hexp_eq, Negacyclic.coeffs_add, Pi.add_apply, redPolyInt_coeffs]
    have hrot := nandTestPoly_rotate_coeff0 (N := N) (K := W) hNpos p (Nat.mod_lt _ (by omega))
    change (monomialPoly (2 * N - p) * nandTestPoly N W).coeffs ⟨0, hNpos⟩ + (errN.coeffs ⟨0, hNpos⟩ : ZMod Q) = _
    rw [hrot]
    congr 1
    have hp_range' : if (!(μ1 && μ2)) = true then N < p ∧ p < 2 * N else 0 < p ∧ p < N := hp_range
    cases hnand : !(μ1 && μ2)
    · simp only [hnand, Bool.false_eq_true, ↓reduceIte] at hp_range'
      have h1 : ¬ p = 0 := by omega
      have h2 : p < N := hp_range'.2
      simp only [h1, h2, ↓reduceIte]; rfl
    · simp only [hnand, ↓reduceIte] at hp_range'
      have h1 : ¬ p = 0 := by omega
      have h2 : ¬ p < N := by omega
      have h3 : ¬ p = N := by omega
      simp only [h1, h2, h3, ↓reduceIte]; rfl
  have hext_eq := sampleExtractList_eq (N := N) (q := Q) hNpos br.1 br.2
  have hext_phase : ((ext.2 : ℕ) : ZMod Q) -
      Finset.univ.sum (fun j : Fin N => ((ext.1.getD j.val 0 : ℕ) : ZMod Q) * (if S j then 1 else 0)) =
      encodeBitQ κ (!(μ1 && μ2)) + (errN.coeffs ⟨0, hNpos⟩ : ZMod Q) := by
    have hsp := sampleExtract_phase hNpos SPoly (polyOfList N Q br.1) (polyOfList N Q br.2)
    rw [hext_eq.2]
    have hsum : Finset.univ.sum (fun j : Fin N => ((ext.1.getD j.val 0 : ℕ) : ZMod Q) * (if S j then 1 else 0)) =
        Finset.univ.sum (fun j : Fin N => (sampleExtract hNpos (polyOfList N Q br.1) (polyOfList N Q br.2)).1 j * SPoly.coeffs j) := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hext_eq.1 j]
    rw [hsum, hsp, mul_comm (polyOfList N Q br.1) SPoly, hbr_coeff0]
  -- Evaluate `lweKeySwitchList` via `lweKeySwitchList_eq_polySumList`
  let ctOut : TfheCT κ :=
    { a := fun i => ((ks.1.getD i.val 0 : ℕ) : ZMod Q)
      b := ((ks.2 : ℕ) : ZMod Q) }
  let eKsInt : ℤ := Finset.univ.sum fun idx : Fin kskRows =>
    if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then eKsk idx else 0
  let eOut : ℤ := errN.coeffs ⟨0, hNpos⟩ - eKsInt
  have heOut_lt : eOut.natAbs ≤ tfheBootNoiseBound κ := by
    have h1 : (errN.coeffs ⟨0, hNpos⟩).natAbs ≤ n * (2 * W * N * tfheEta κ) := herrN_le ⟨0, hNpos⟩
    have h2 : eKsInt.natAbs ≤ N * W * tfheEta κ := by
      have hsum : eKsInt.natAbs ≤ ∑ idx : Fin kskRows,
          (if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then eKsk idx else 0).natAbs := by
        have habs := Finset.abs_sum_le_sum_abs (f := fun idx : Fin kskRows =>
          if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then eKsk idx else 0) Finset.univ
        have hcast : ((eKsInt.natAbs : ℕ) : ℤ) ≤
            ((∑ idx : Fin kskRows,
              (if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then eKsk idx else 0).natAbs : ℕ) : ℤ) := by
          simpa only [Nat.cast_sum, Int.natCast_natAbs, eKsInt] using habs
        exact Int.ofNat_le.mp hcast
      refine hsum.trans ?_
      calc ∑ idx : Fin kskRows, (if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then eKsk idx else 0).natAbs
          ≤ ∑ _idx : Fin kskRows, tfheEta κ := Finset.sum_le_sum fun idx _ => by
            split_ifs
            · exact heKsk idx
            · simp
        _ = N * W * tfheEta κ := by simp [kskRows]
    have hmargin := refresh_le_boot κ
    have heq1 : n * (2 * W * N * tfheEta κ) = 2 * tfheN κ * tfheW κ * tfheRingN κ * tfheEta κ := by ring
    have hsub_le : eOut.natAbs ≤ (errN.coeffs ⟨0, hNpos⟩).natAbs + eKsInt.natAbs := Int.natAbs_sub_le _ _
    dsimp only [Δ, n, N, W] at h1 h2 heq1 ⊢
    omega
  -- Prove `ks` phase and output encoding
  have hks_eq := lweKeySwitchList_eq_polySumList (n := n) (N := N) (q := Q) (W := W) hQpos kskA kskB ext.1 ext.2
  have hks_len : ks.1.length = n := by dsimp only [ks]; rw [hks_eq]; exact length_polySubList n Q _ _
  have hks_lt : ∀ x ∈ ks.1, x < Q := by dsimp only [ks]; rw [hks_eq]; exact fun x hx => mem_polySubList_lt hQpos _ _ hx
  have hks_b_lt : ks.2 < Q := by dsimp only [ks]; rw [hks_eq]; exact Nat.mod_lt _ hQpos
  refine ⟨ctOut, eOut, ?_, heOut_lt, ?_⟩
  · have hκ : ([bits (unary κ), bits evk, bits (), bits ct1, bits ct2].getD 0 []).length = κ := by
      simp [bits_unary]
    unfold evalFn; dsimp only
    rw [hκ]
    have hevk_dec' : decodeFixedNatList
        (2 * (tfheN κ * (2 * tfheW κ)) * tfheRingN κ + tfheRingN κ * tfheW κ * (tfheN κ + 1))
        (tfheW κ) (bits evk) = evkCoeffs evk := hevk_dec
    have hct_dec' : ∀ ct : TfheCT κ,
        decodeFixedNatList (tfheN κ + 1) (tfheW κ) (bits ct) =
          (List.ofFn fun i => (ct.a i).val) ++ [ct.b.val] := hct_dec
    simp only [List.getD_cons_zero, List.getD_cons_succ, hevk_dec', hct_dec']
    change [fixedNatList W
      ((lweKeySwitchList n N Q W
          (chunkRows kskRows n ((((evkCoeffs evk).drop (bkRows * N)).drop (bkRows * N)).take (kskRows * n)))
          (((((evkCoeffs evk).drop (bkRows * N)).drop (bkRows * N)).drop (kskRows * n)).take kskRows)
          (sampleExtractList N Q
            (blindRotateList n N Q W
              (chunkRows bkRows N ((evkCoeffs evk).take (bkRows * N)))
              (chunkRows bkRows N (((evkCoeffs evk).drop (bkRows * N)).take (bkRows * N)))
              aTildes
              (List.replicate N 0,
                polyRotateList N Q
                  (2 * N - modSwitchNat Q N
                    ((5 * Δ + 2 * Q -
                        ((List.ofFn fun i => (ct1.a i).val) ++ [ct1.b.val]).getD n 0 % Q -
                        ((List.ofFn fun i => (ct2.a i).val) ++ [ct2.b.val]).getD n 0 % Q) % Q))
                  testPoly)).1
            (blindRotateList n N Q W
              (chunkRows bkRows N ((evkCoeffs evk).take (bkRows * N)))
              (chunkRows bkRows N (((evkCoeffs evk).drop (bkRows * N)).take (bkRows * N)))
              aTildes
              (List.replicate N 0,
                polyRotateList N Q
                  (2 * N - modSwitchNat Q N
                    ((5 * Δ + 2 * Q -
                        ((List.ofFn fun i => (ct1.a i).val) ++ [ct1.b.val]).getD n 0 % Q -
                        ((List.ofFn fun i => (ct2.a i).val) ++ [ct2.b.val]).getD n 0 % Q) % Q))
                  testPoly)).2).1
          (sampleExtractList N Q
            (blindRotateList n N Q W
              (chunkRows bkRows N ((evkCoeffs evk).take (bkRows * N)))
              (chunkRows bkRows N (((evkCoeffs evk).drop (bkRows * N)).take (bkRows * N)))
              aTildes
              (List.replicate N 0,
                polyRotateList N Q
                  (2 * N - modSwitchNat Q N
                    ((5 * Δ + 2 * Q -
                        ((List.ofFn fun i => (ct1.a i).val) ++ [ct1.b.val]).getD n 0 % Q -
                        ((List.ofFn fun i => (ct2.a i).val) ++ [ct2.b.val]).getD n 0 % Q) % Q))
                  testPoly)).1
            (blindRotateList n N Q W
              (chunkRows bkRows N ((evkCoeffs evk).take (bkRows * N)))
              (chunkRows bkRows N (((evkCoeffs evk).drop (bkRows * N)).take (bkRows * N)))
              aTildes
              (List.replicate N 0,
                polyRotateList N Q
                  (2 * N - modSwitchNat Q N
                    ((5 * Δ + 2 * Q -
                        ((List.ofFn fun i => (ct1.a i).val) ++ [ct1.b.val]).getD n 0 % Q -
                        ((List.ofFn fun i => (ct2.a i).val) ++ [ct2.b.val]).getD n 0 % Q) % Q))
                  testPoly)).2).2).1 ++
        [(lweKeySwitchList n N Q W
          (chunkRows kskRows n ((((evkCoeffs evk).drop (bkRows * N)).drop (bkRows * N)).take (kskRows * n)))
          (((((evkCoeffs evk).drop (bkRows * N)).drop (bkRows * N)).drop (kskRows * n)).take kskRows)
          (sampleExtractList N Q
            (blindRotateList n N Q W
              (chunkRows bkRows N ((evkCoeffs evk).take (bkRows * N)))
              (chunkRows bkRows N (((evkCoeffs evk).drop (bkRows * N)).take (bkRows * N)))
              aTildes
              (List.replicate N 0,
                polyRotateList N Q
                  (2 * N - modSwitchNat Q N
                    ((5 * Δ + 2 * Q -
                        ((List.ofFn fun i => (ct1.a i).val) ++ [ct1.b.val]).getD n 0 % Q -
                        ((List.ofFn fun i => (ct2.a i).val) ++ [ct2.b.val]).getD n 0 % Q) % Q))
                  testPoly)).1
            (blindRotateList n N Q W
              (chunkRows bkRows N ((evkCoeffs evk).take (bkRows * N)))
              (chunkRows bkRows N (((evkCoeffs evk).drop (bkRows * N)).take (bkRows * N)))
              aTildes
              (List.replicate N 0,
                polyRotateList N Q
                  (2 * N - modSwitchNat Q N
                    ((5 * Δ + 2 * Q -
                        ((List.ofFn fun i => (ct1.a i).val) ++ [ct1.b.val]).getD n 0 % Q -
                        ((List.ofFn fun i => (ct2.a i).val) ++ [ct2.b.val]).getD n 0 % Q) % Q))
                  testPoly)).2).1
          (sampleExtractList N Q
            (blindRotateList n N Q W
              (chunkRows bkRows N ((evkCoeffs evk).take (bkRows * N)))
              (chunkRows bkRows N (((evkCoeffs evk).drop (bkRows * N)).take (bkRows * N)))
              aTildes
              (List.replicate N 0,
                polyRotateList N Q
                  (2 * N - modSwitchNat Q N
                    ((5 * Δ + 2 * Q -
                        ((List.ofFn fun i => (ct1.a i).val) ++ [ct1.b.val]).getD n 0 % Q -
                        ((List.ofFn fun i => (ct2.a i).val) ++ [ct2.b.val]).getD n 0 % Q) % Q))
                  testPoly)).1
            (blindRotateList n N Q W
              (chunkRows bkRows N ((evkCoeffs evk).take (bkRows * N)))
              (chunkRows bkRows N (((evkCoeffs evk).drop (bkRows * N)).take (bkRows * N)))
              aTildes
              (List.replicate N 0,
                polyRotateList N Q
                  (2 * N - modSwitchNat Q N
                    ((5 * Δ + 2 * Q -
                        ((List.ofFn fun i => (ct1.a i).val) ++ [ct1.b.val]).getD n 0 % Q -
                        ((List.ofFn fun i => (ct2.a i).val) ++ [ct2.b.val]).getD n 0 % Q) % Q))
                  testPoly)).2).2).2])] = [bits ctOut]
    have hbIn_eq : (5 * Δ + 2 * Q -
        ((List.ofFn fun i => (ct1.a i).val) ++ [ct1.b.val]).getD n 0 % Q -
        ((List.ofFn fun i => (ct2.a i).val) ++ [ct2.b.val]).getD n 0 % Q) % Q = bInVal := by
      have h1 : ((List.ofFn fun i => (ct1.a i).val) ++ [ct1.b.val]).getD n 0 = ct1.b.val := by
        rw [List.getD_eq_getElem _ _ (by simp [n]), List.getElem_append_right (by simp [n])]; simp [n]
      have h2 : ((List.ofFn fun i => (ct2.a i).val) ++ [ct2.b.val]).getD n 0 = ct2.b.val := by
        rw [List.getD_eq_getElem _ _ (by simp [n]), List.getElem_append_right (by simp [n])]; simp [n]
      rw [h1, h2, Nat.mod_eq_of_lt ct1.b.val_lt, Nat.mod_eq_of_lt ct2.b.val_lt]
    rw [htake1, hdrop1, htake2, hdrop2, htake3, hdrop3, htake4, hbIn_eq]
    change [fixedNatList W (ks.1 ++ [ks.2])] = [bits ctOut]
    have hct_bits : bits ctOut = fixedNatList W ((List.ofFn fun i => (ctOut.a i).val) ++ [ctOut.b.val]) := by
      unfold HasBits.bits; rfl
    rw [hct_bits]
    have ha_eq : ks.1 = List.ofFn fun i : Fin n => (ctOut.a i).val := by
      apply List.ext_getElem (by simp [hks_len, n])
      intro i hi _
      have hi' : i < ks.1.length := hi
      simp only [ctOut, List.getElem_ofFn, List.getD_eq_getElem _ _ hi', ZMod.val_natCast]
      exact (Nat.mod_eq_of_lt (hks_lt _ (List.getElem_mem hi'))).symm
    have hb_eq : ks.2 = ctOut.b.val := by
      simp only [ctOut, ZMod.val_natCast]
      exact (Nat.mod_eq_of_lt hks_b_lt).symm
    rw [ha_eq, hb_eq]
  · -- Key-switching LWE phase identity
    have hksA_cast : ∀ i : Fin n, ctOut.a i =
        -(Finset.univ.sum fun idx : Fin kskRows =>
            if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then evk.kskA idx i else 0) := by
      intro i
      change ((ks.1.getD i.val 0 : ℕ) : ZMod Q) = _
      dsimp only [ks]; rw [hks_eq]
      dsimp only
      have hpol := congrArg (fun p : Negacyclic (ZMod Q) n => p.coeffs i)
        (polyOfList_polySubList (N := n) (q := Q) (List.replicate n 0)
          (polySumList n Q ((List.range kskRows).map fun idx =>
            if (ext.1.getD (idx / W) 0 / 2 ^ (idx % W)) % 2 = 1 then
              kskA.getD idx (List.replicate n 0)
            else List.replicate n 0)))
      have hz0 : (polyOfList n Q (List.replicate n 0)).coeffs i = 0 := by
        simp only [polyOfList, Negacyclic.coeffs_ofCoeffs]
        rw [List.getD_eq_getElem _ _ (by simp [i.isLt]), List.getElem_replicate]; simp only [Nat.cast_zero]
      rw [Negacyclic.coeffs_sub, Pi.sub_apply, hz0, zero_sub] at hpol
      change (polyOfList n Q _).coeffs i = _
      rw [hpol]
      congr 1
      have hsum_coeff : ∀ (xs : List (List ℕ)),
          (polyOfList n Q (polySumList n Q xs)).coeffs i =
            (xs.map fun r => ((r.getD i.val 0 : ℕ) : ZMod Q)).sum := by
        intro xs
        unfold polySumList
        have haux : ∀ (l : List (List ℕ)) (init : List ℕ),
            (polyOfList n Q (l.foldl (polyAddList n Q) init)).coeffs i =
              (polyOfList n Q init).coeffs i + (l.map fun r => ((r.getD i.val 0 : ℕ) : ZMod Q)).sum := by
          intro l; induction l with
          | nil => intro init; simp
          | cons x xs ih =>
            intro init
            simp only [List.foldl_cons, List.map_cons, List.sum_cons]
            rw [ih, polyOfList_polyAddList, Negacyclic.coeffs_add, Pi.add_apply, add_assoc]; rfl
        rw [haux, hz0, zero_add]
      rw [hsum_coeff, List.map_map]
      rw [show List.range kskRows = (List.finRange kskRows).map Fin.val from
        List.ext_getElem (by simp) (by intro m _ _; simp), List.map_map]
      rw [← List.ofFn_eq_map, List.sum_ofFn]
      refine Finset.sum_congr rfl fun idx _ => ?_
      dsimp only [Function.comp_apply]
      split_ifs
      · have hget : kskA.getD idx.val (List.replicate n 0) = List.ofFn (fun c => (evk.kskA idx c).val) := by
          have h1 := hkskA_get idx
          have hlen : idx.val < kskA.length := by simp [kskA, chunkRows, idx.isLt]
          rw [List.getD_eq_getElem _ _ hlen] at h1 ⊢; exact h1
        rw [hget, List.getD_eq_getElem _ _ (by simp [n, i.isLt]), List.getElem_ofFn, ZMod.natCast_zmod_val]
      · rw [List.getD_eq_getElem _ _ (by simp [i.isLt]), List.getElem_replicate]; simp only [Nat.cast_zero]
    have hksB_cast : ctOut.b =
        ((ext.2 : ℕ) : ZMod Q) -
          Finset.univ.sum (fun idx : Fin kskRows =>
            if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then evk.kskB idx else 0) := by
      change ((ks.2 : ℕ) : ZMod Q) = _
      dsimp only [ks]; rw [hks_eq]
      dsimp only
      set sList := polySumList 1 Q ((List.range kskRows).map fun idx =>
        if (ext.1.getD (idx / W) 0 / 2 ^ (idx % W)) % 2 = 1 then [kskB.getD idx 0] else [0])
      have hs_lt : sList.getD 0 0 < Q := by
        have hlen1 : sList.length = 1 := length_polySumList 1 Q _
        rw [List.getD_eq_getElem _ _ (by omega)]
        exact mem_polySumList_lt hQpos _ (List.getElem_mem _)
      have hle : sList.getD 0 0 ≤ ext.2 % Q + Q := by omega
      rw [ZMod.natCast_mod, Nat.cast_sub hle, Nat.cast_add, ZMod.natCast_mod, ZMod.natCast_self, add_zero]
      congr 1
      have hsum0 : ((sList.getD 0 0 : ℕ) : ZMod Q) =
          (polyOfList 1 Q sList).coeffs ⟨0, Nat.zero_lt_one⟩ := rfl
      rw [hsum0]
      have hsum_coeff : ∀ (xs : List (List ℕ)),
          (polyOfList 1 Q (polySumList 1 Q xs)).coeffs ⟨0, Nat.zero_lt_one⟩ =
            (xs.map fun r => ((r.getD 0 0 : ℕ) : ZMod Q)).sum := by
        intro xs
        unfold polySumList
        have haux : ∀ (l : List (List ℕ)) (init : List ℕ),
            (polyOfList 1 Q (l.foldl (polyAddList 1 Q) init)).coeffs ⟨0, Nat.zero_lt_one⟩ =
              (polyOfList 1 Q init).coeffs ⟨0, Nat.zero_lt_one⟩ + (l.map fun r => ((r.getD 0 0 : ℕ) : ZMod Q)).sum := by
          intro l; induction l with
          | nil => intro init; simp
          | cons x xs ih =>
            intro init
            simp only [List.foldl_cons, List.map_cons, List.sum_cons]
            rw [ih, polyOfList_polyAddList, Negacyclic.coeffs_add, Pi.add_apply, add_assoc]; rfl
        rw [haux]; simp only [polyOfList, Negacyclic.coeffs_ofCoeffs, List.replicate_one,
          List.getD_cons_zero, Nat.cast_zero, zero_add]
      rw [hsum_coeff, List.map_map]
      rw [show List.range kskRows = (List.finRange kskRows).map Fin.val from
        List.ext_getElem (by simp) (by intro m _ _; simp), List.map_map]
      rw [← List.ofFn_eq_map, List.sum_ofFn]
      refine Finset.sum_congr rfl fun idx _ => ?_
      dsimp only [Function.comp_apply]
      split_ifs
      · simp only [List.getD_cons_zero, kskB, l4]
        rw [List.getD_eq_getElem _ _ (by simp [kskRows, N, W, idx.isLt]), List.getElem_ofFn, ZMod.natCast_zmod_val]
      · simp only [List.getD_cons_zero, Nat.cast_zero]
    rw [hksB_cast]
    simp_rw [hksA_cast, neg_mul, Finset.sum_neg_distrib, sub_neg_eq_add, Finset.sum_mul]
    rw [Finset.sum_comm]
    have hsum_combine :
        ((ext.2 : ℕ) : ZMod Q) -
          (∑ idx : Fin kskRows, if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then evk.kskB idx else 0) +
          (∑ idx : Fin kskRows, ∑ i : Fin n,
            (if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then evk.kskA idx i else 0) *
              (if sk.s i then 1 else 0)) =
        ((ext.2 : ℕ) : ZMod Q) -
          ∑ idx : Fin kskRows,
            if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then
              evk.kskB idx - ∑ i : Fin n, evk.kskA idx i * (if sk.s i then 1 else 0)
            else 0 := by
      have hinner : ∀ idx : Fin kskRows,
          (∑ i : Fin n,
            (if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then evk.kskA idx i else 0) *
              (if sk.s i then 1 else 0)) =
          if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then
            ∑ i : Fin n, evk.kskA idx i * (if sk.s i then 1 else 0)
          else 0 := fun idx => by
        split_ifs <;> simp
      simp_rw [hinner]
      have hdiff : (∑ idx : Fin kskRows,
            if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then evk.kskB idx else 0) -
          (∑ idx : Fin kskRows,
            if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then
              ∑ i : Fin n, evk.kskA idx i * (if sk.s i then 1 else 0)
            else 0) =
          ∑ idx : Fin kskRows,
            if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then
              evk.kskB idx - ∑ i : Fin n, evk.kskA idx i * (if sk.s i then 1 else 0)
            else 0 := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun idx _ => by split_ifs <;> simp
      linear_combination -hdiff
    rw [hsum_combine]
    have hksk_term : ∀ idx : Fin kskRows,
        evk.kskB idx - ∑ i : Fin n, evk.kskA idx i * (if sk.s i then 1 else 0) =
          (eKsk idx : ZMod Q) +
            if S ⟨idx.val / W, Nat.div_lt_of_lt_mul (by rw [mul_comm]; exact idx.isLt)⟩ then
              ((2 ^ (idx.val % W) : ℕ) : ZMod Q)
            else 0 := fun idx => by
      have hWpos : 0 < W := by unfold W tfheW; omega
      let j : Fin N := ⟨idx.val / W, Nat.div_lt_of_lt_mul (by rw [mul_comm]; exact idx.isLt)⟩
      let k : Fin W := ⟨idx.val % W, Nat.mod_lt _ hWpos⟩
      have hidx_eq : idx = ⟨j.val * W + k.val, by
          have := Nat.div_add_mod idx.val W; rw [mul_comm] at this
          dsimp [j, k]; omega⟩ := by
        apply Fin.ext; dsimp [j, k]
        have := Nat.div_add_mod idx.val W; rw [mul_comm] at this; omega
      have h1 := hksk j k
      dsimp only at h1
      rw [← hidx_eq] at h1
      exact h1
    simp_rw [hksk_term]
    have hsplit_ks :
        (∑ idx : Fin kskRows,
          if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then
            (eKsk idx : ZMod Q) +
              if S ⟨idx.val / W, Nat.div_lt_of_lt_mul (by rw [mul_comm]; exact idx.isLt)⟩ then
                ((2 ^ (idx.val % W) : ℕ) : ZMod Q)
              else 0
          else 0) =
        (eKsInt : ZMod Q) +
          ∑ j : Fin N, ((ext.1.getD j.val 0 : ℕ) : ZMod Q) * (if S j then 1 else 0) := by
      have hite_add : ∀ idx : Fin kskRows,
          (if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then
            (eKsk idx : ZMod Q) +
              if S ⟨idx.val / W, Nat.div_lt_of_lt_mul (by rw [mul_comm]; exact idx.isLt)⟩ then
                ((2 ^ (idx.val % W) : ℕ) : ZMod Q)
              else 0
          else 0) =
          ((if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then eKsk idx else 0 : ℤ) : ZMod Q) +
          (if (ext.1.getD (idx.val / W) 0 / 2 ^ (idx.val % W)) % 2 = 1 then
            if S ⟨idx.val / W, Nat.div_lt_of_lt_mul (by rw [mul_comm]; exact idx.isLt)⟩ then
              ((2 ^ (idx.val % W) : ℕ) : ZMod Q)
            else 0
          else 0) := fun idx => by split_ifs <;> simp
      simp_rw [hite_add, Finset.sum_add_distrib]
      refine congrArg₂ (· + ·) ?_ ?_
      · exact (Int.cast_sum (R := ZMod Q) _ _).symm
      · rw [← Equiv.sum_comp (finProdFinEquiv (m := N) (n := W))]
        rw [Fintype.sum_prod_type]
        refine Finset.sum_congr rfl fun j _ => ?_
        have hWpos : 0 < W := by unfold W tfheW; omega
        have hterm_jk : ∀ k : Fin W,
            (if (ext.1.getD ((finProdFinEquiv (j, k)).val / W) 0 / 2 ^ ((finProdFinEquiv (j, k)).val % W)) % 2 = 1 then
              if S ⟨(finProdFinEquiv (j, k)).val / W, Nat.div_lt_of_lt_mul (mul_comm N W ▸ (finProdFinEquiv (j, k)).isLt)⟩ then
                ((2 ^ ((finProdFinEquiv (j, k)).val % W) : ℕ) : ZMod Q) else 0
            else 0) =
            (((2 ^ k.val * ((ext.1.getD j.val 0 / 2 ^ k.val) % 2) : ℕ) : ZMod Q) * (if S j then 1 else 0)) := fun k => by
          have hval : (finProdFinEquiv (j, k)).val = j.val * W + k.val := by simp [finProdFinEquiv]; ring
          have hd : (finProdFinEquiv (j, k)).val / W = j.val := by
            rw [hval, mul_comm j.val, Nat.mul_add_div hWpos, Nat.div_eq_of_lt k.isLt, add_zero]
          have hm : (finProdFinEquiv (j, k)).val % W = k.val := by
            rw [hval, mul_comm j.val, Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
          have hj_eq : ∀ hlt, (⟨(finProdFinEquiv (j, k)).val / W, hlt⟩ : Fin N) = j := fun _ => Fin.ext hd
          simp only [hd, hm, hj_eq]
          rcases (show (ext.1.getD j.val 0 / 2 ^ k.val) % 2 = 0 ∨ (ext.1.getD j.val 0 / 2 ^ k.val) % 2 = 1 by omega) with h | h
          · rw [h]; simp
          · rw [h]; cases S j <;> simp
        simp_rw [hterm_jk, ← Finset.sum_mul, ← Nat.cast_sum, sum_binary_digits]
        have hmodQ : ((ext.1.getD j.val 0 % 2 ^ W : ℕ) : ZMod Q) = ((ext.1.getD j.val 0 : ℕ) : ZMod Q) :=
          ZMod.natCast_mod _ (2 ^ W)
        rw [hmodQ]
    rw [hsplit_ks]
    dsimp only [eOut]; rw [Int.cast_sub]
    have hsub_eq : ((ext.2 : ℕ) : ZMod Q) -
        ((eKsInt : ZMod Q) + ∑ j : Fin N, ((ext.1.getD j.val 0 : ℕ) : ZMod Q) * (if S j then 1 else 0)) =
        (((ext.2 : ℕ) : ZMod Q) - ∑ j : Fin N, ((ext.1.getD j.val 0 : ℕ) : ZMod Q) * (if S j then 1 else 0)) -
          (eKsInt : ZMod Q) := by ring
    rw [hsub_eq, hext_phase]; ring

theorem decFn_spec (κ : ℕ) (sk : TfheSK κ) (ct : TfheCT κ) (μ : Bool) (e : ℤ)
    (he : e.natAbs < tfheDelta κ)
    (hphase : ct.b - Finset.univ.sum (fun i : Fin (tfheN κ) => ct.a i * (if sk.s i then 1 else 0)) =
      encodeBitQ κ μ + (e : ZMod (tfheQ κ))) :
    decFn [bits (unary κ), bits sk, bits ct] = [bits μ] := by
  have hQpos : 0 < tfheQ κ := by unfold tfheQ; positivity
  have hWge : 4 ≤ tfheW κ := by have := tfheW_ge κ; omega
  have hct_dec : decodeFixedNatList (tfheN κ + 1) (tfheW κ) (bits ct) =
      (List.ofFn fun i => (ct.a i).val) ++ [ct.b.val] := by
    have hb : bits ct = fixedNatList (tfheW κ) ((List.ofFn fun i => (ct.a i).val) ++ [ct.b.val]) := by
      unfold HasBits.bits; rfl
    rw [hb]
    have hlen : ((List.ofFn fun i : Fin (tfheN κ) => (ct.a i).val) ++ [ct.b.val]).length = tfheN κ + 1 := by simp
    rw [← hlen]
    exact decodeFixedNatList_fixedNatList _ fun x hx => by
      rcases List.mem_append.mp hx with hx | hx
      · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hx; exact (ct.a i).val_lt
      · simp only [List.mem_singleton] at hx; subst hx; exact ct.b.val_lt
  have htake : ((List.ofFn fun i : Fin (tfheN κ) => (ct.a i).val) ++ [ct.b.val]).take (tfheN κ) =
      List.ofFn fun i => (ct.a i).val := List.take_left' (by simp)
  have hbget : ((List.ofFn fun i : Fin (tfheN κ) => (ct.a i).val) ++ [ct.b.val]).getD (tfheN κ) 0 = ct.b.val := by
    rw [List.getD_eq_getElem _ _ (by simp), List.getElem_append_right (by simp)]; simp
  unfold decFn
  simp only [List.getD_cons_zero, List.getD_cons_succ, bits_unary, List.length_replicate,
    hct_dec, htake, hbget]
  congr 1; congr 1
  have hdot_lt : lweDotList (tfheN κ) (tfheQ κ) (List.ofFn fun i => (ct.a i).val) (bits sk) < tfheQ κ :=
    lweDotList_lt hQpos _ _
  have hphase_val : (ct.b.val + tfheQ κ - lweDotList (tfheN κ) (tfheQ κ) (List.ofFn fun i => (ct.a i).val) (bits sk)) % tfheQ κ =
      (encodeBitQ κ μ + (e : ZMod (tfheQ κ))).val := by
    rw [← hphase]
    have hle : lweDotList (tfheN κ) (tfheQ κ) (List.ofFn fun i => (ct.a i).val) (bits sk) ≤ ct.b.val + tfheQ κ := by omega
    have hcast : (((ct.b.val + tfheQ κ - lweDotList (tfheN κ) (tfheQ κ) (List.ofFn fun i => (ct.a i).val) (bits sk)) : ℕ) : ZMod (tfheQ κ)) =
        ct.b - Finset.univ.sum (fun i : Fin (tfheN κ) => ct.a i * (if sk.s i then 1 else 0)) := by
      rw [Nat.cast_sub hle, Nat.cast_add, ZMod.natCast_zmod_val, ZMod.natCast_self, add_zero]
      congr 1
      have hdot := lweDotList_eq_sum (n := tfheN κ) (q := tfheQ κ) (List.ofFn fun i => (ct.a i).val) sk.s
      rw [show bits sk = List.ofFn sk.s from rfl, hdot]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [List.getD_eq_getElem _ _ (by simp [i.isLt]), List.getElem_ofFn, ZMod.natCast_zmod_val]
    rw [← hcast, ZMod.val_natCast]
  have hhalf : tfheQ κ / 2 = 2 ^ (tfheW κ - 1) := by
    unfold tfheQ
    have : tfheW κ = (tfheW κ - 1) + 1 := by omega
    conv_lhs => rw [this, pow_succ, Nat.mul_div_cancel _ (by decide)]
  rw [hphase_val, hhalf]
  exact decodeBit_correct hWge μ he

/-- Finite NAND trees carry arbitrary encryption tapes at leaves. Shared subcircuits
can be unfolded because evaluation is deterministic. -/
inductive NandTree where
  | input (μ : Bool) (coins : List Bool)
  | nand (left right : NandTree)

def NandTree.value : NandTree → Bool
  | .input μ _ => μ
  | .nand x y => !(x.value && y.value)

def NandTree.run {κ : ℕ} (pk : TfhePK κ) (evk : TfheEvk κ) : NandTree → List Bits
  | .input μ r => encFn [bits (unary κ), bits pk, bits μ] r
  | .nand x y => evalFn ([bits (unary κ), bits evk, bits ()] ++ x.run pk evk ++ y.run pk evk)

/-- Pointwise correctness for every key tape and every finite NAND computation. -/
theorem tfhe_chained_nand_correct (κ : ℕ) (r : List Bool) (hr : r.length = keyGenCoins κ) :
    ∃ (pk : TfhePK κ) (sk : TfheSK κ) (evk : TfheEvk κ),
      keyGenFn [bits (unary κ)] r = [bits pk, bits sk, bits evk] ∧
      ∀ c : NandTree, decFn ([bits (unary κ), bits sk] ++ c.run pk evk) = [bits c.value] := by
  obtain ⟨pk, sk, S, evk, eBk, eKsk, ePk, hkg, hB, hK, hPe, hb, hk, hpk⟩ := keyGenFn_spec κ r hr
  refine ⟨pk, sk, evk, hkg, fun c => ?_⟩
  have inv : ∃ (ct : TfheCT κ) (e : ℤ), c.run pk evk = [bits ct] ∧
      e.natAbs ≤ tfheBootNoiseBound κ ∧
      ct.b - Finset.univ.sum (fun i : Fin (tfheN κ) => ct.a i * (if sk.s i then 1 else 0)) =
        encodeBitQ κ c.value + (e : ZMod (tfheQ κ)) := by
    induction c with
    | input μ coins =>
      obtain ⟨ct, e, h, he, hp⟩ := encFn_spec κ pk sk ePk hPe hpk μ coins
      exact ⟨ct, e, h, he.trans (pkFresh_le_boot κ), hp⟩
    | nand x y ix iy =>
      obtain ⟨a, ea, ha, hna, hpa⟩ := ix
      obtain ⟨b, eb, hbb, hnb, hpb⟩ := iy
      rw [NandTree.run, ha, hbb]
      exact evalFn_spec κ sk S evk eBk eKsk hB hK hb hk x.value y.value a b ea eb hna hnb hpa hpb
  obtain ⟨ct, e, h, he, hp⟩ := inv
  rw [h]
  exact decFn_spec κ sk ct c.value e (lt_of_le_of_lt he (boot_lt_delta κ)) hp

/-! ## 4. Proof of `TfheFHE.Correct` (`Pr[EvalError] = 0 ≤ 0`) -/

/-- Exact worst-case correctness of public-key bootstrapped CGGI TFHE for `Tfhe.TfheFHE`. -/
theorem tfhe_correct (I : ℕ → OracleImpl (Oracle.join []).ops) :
    (Tfhe.TfheFHE TfhePK TfheSK TfheEvk TfheCT).prop .Correct
      (Oracle.join []) tfheImpl I := by
  intro κ
  dsimp only
  refine PrLe.of_forall_inputs ?_ rfl le_rfl ?_
  · intro ⟨g, μ1, μ2⟩
    exact Prog.closed_drawable_call _ fun _ =>
      Prog.closed_drawable_call _ fun _ =>
      Prog.closed_drawable_call _ fun _ =>
      Prog.closed_drawable_call _ fun _ =>
      Prog.closed_drawable_call _ fun _ =>
      Prog.closed_ret _
  · intro ⟨g, μ1, μ2⟩ _
    cases g
    unfold prob
    suffices hzero : (Prog.drain
        (DSL.Drawable.prog (Call.ofImpl (tfheImpl κ) .KeyGen (bits (unary κ)) [] : Call (TfhePK κ × TfheSK κ × TfheEvk κ)) fun
          (p : TfhePK κ × TfheSK κ × TfheEvk κ) =>
          DSL.Drawable.prog (Call.ofImpl (tfheImpl κ) .Enc (bits (unary κ)) [bits p.1, bits μ1] : Call (TfheCT κ)) fun ct1 =>
          DSL.Drawable.prog (Call.ofImpl (tfheImpl κ) .Enc (bits (unary κ)) [bits p.1, bits μ2] : Call (TfheCT κ)) fun ct2 =>
          DSL.Drawable.prog (Call.ofImpl (tfheImpl κ) .Eval (bits (unary κ)) [bits p.2.2, bits (), bits ct1, bits ct2] : Call (TfheCT κ)) fun ct =>
          DSL.Drawable.prog (Call.ofImpl (tfheImpl κ) .Dec (bits (unary κ)) [bits p.2.1, bits ct] : Call Bool) fun μ' =>
          Prog.ret (μ' ≠ tfheNandCirc.eval () (μ1, μ2)))
        [] { ext := Ext.of (Oracle.join []) (I κ) }).toOuterMeasure
        {b | Result.event ⟨[], b.1, b.2⟩ = true} = 0 by
      have h0 : ((Prog.drain
          (DSL.Drawable.prog (Call.ofImpl (tfheImpl κ) .KeyGen (bits (unary κ)) [] : Call (TfhePK κ × TfheSK κ × TfheEvk κ)) fun
            (p : TfhePK κ × TfheSK κ × TfheEvk κ) =>
            DSL.Drawable.prog (Call.ofImpl (tfheImpl κ) .Enc (bits (unary κ)) [bits p.1, bits μ1] : Call (TfheCT κ)) fun ct1 =>
            DSL.Drawable.prog (Call.ofImpl (tfheImpl κ) .Enc (bits (unary κ)) [bits p.1, bits μ2] : Call (TfheCT κ)) fun ct2 =>
            DSL.Drawable.prog (Call.ofImpl (tfheImpl κ) .Eval (bits (unary κ)) [bits p.2.2, bits (), bits ct1, bits ct2] : Call (TfheCT κ)) fun ct =>
            DSL.Drawable.prog (Call.ofImpl (tfheImpl κ) .Dec (bits (unary κ)) [bits p.2.1, bits ct] : Call Bool) fun μ' =>
            Prog.ret (μ' ≠ tfheNandCirc.eval () (μ1, μ2)))
          [] { ext := Ext.of (Oracle.join []) (I κ) }).toOuterMeasure
          {b | Result.event ⟨[], b.1, b.2⟩ = true}).toReal = 0 := by rw [hzero]; rfl
      exact le_of_eq h0
    rw [PMF.toOuterMeasure_apply_eq_zero_iff, Set.disjoint_left]
    intro e he hwin
    change e ∈ (Prog.drain
        (DSL.Drawable.prog (AlgCall.ofImpl (tfheImpl κ) .KeyGen (bits (unary κ)) [] : AlgCall (TfhePK κ × TfheSK κ × TfheEvk κ)) fun
          (p : TfhePK κ × TfheSK κ × TfheEvk κ) =>
          DSL.Drawable.prog (AlgCall.ofImpl (tfheImpl κ) .Enc (bits (unary κ)) [bits p.1, bits μ1] : AlgCall (TfheCT κ)) fun ct1 =>
          DSL.Drawable.prog (AlgCall.ofImpl (tfheImpl κ) .Enc (bits (unary κ)) [bits p.1, bits μ2] : AlgCall (TfheCT κ)) fun ct2 =>
          DSL.Drawable.prog (AlgCall.ofImpl (tfheImpl κ) .Eval (bits (unary κ)) [bits p.2.2, bits (), bits ct1, bits ct2] : AlgCall (TfheCT κ)) fun ct =>
          DSL.Drawable.prog (AlgCall.ofImpl (tfheImpl κ) .Dec (bits (unary κ)) [bits p.2.1, bits ct] : AlgCall Bool) fun μ' =>
          Prog.ret (μ' ≠ tfheNandCirc.eval () (μ1, μ2)))
        [] { ext := Ext.of (Oracle.join []) (I κ) }).support at he
    simp only [Prog.drain_drawable_call, AlgCall.ofImpl, tfheImpl_run_keyGen,
      PMF.bind_map, PMF.mem_support_bind_iff] at he
    obtain ⟨rKG, hrKG_sup, he⟩ := he
    have hrKG_len : rKG.length = keyGenCoins κ := by
      unfold BitString.uniformList at hrKG_sup
      rw [PMF.mem_support_map_iff] at hrKG_sup
      obtain ⟨f, _, rfl⟩ := hrKG_sup; simp
    obtain ⟨pk, sk, S, evk, eBk, eKsk, ePk, hkg_eq, heBk, heKsk, hePk, hbk, hksk, hpk⟩ :=
      keyGenFn_spec κ rKG hrKG_len
    simp only [Function.comp_apply, hkg_eq, Outs.decodeOuts, HasBits.fromBits_bits,
      Option.bind_some, Option.map_some, Prog.drain_drawable_call, AlgCall.ofImpl,
      tfheImpl_run_enc, PMF.bind_map, PMF.mem_support_bind_iff] at he
    obtain ⟨r1, _, he⟩ := he
    obtain ⟨ct1, e1, henc1_eq, he1, hct1⟩ := encFn_spec κ pk sk ePk hePk hpk μ1 r1
    simp only [Function.comp_apply, henc1_eq, Prog.decodeOuts_single, HasBits.fromBits_bits,
      Prog.drain_drawable_call, AlgCall.ofImpl, tfheImpl_run_enc, PMF.bind_map,
      PMF.mem_support_bind_iff] at he
    obtain ⟨r2, _, he⟩ := he
    obtain ⟨ct2, e2, henc2_eq, he2, hct2⟩ := encFn_spec κ pk sk ePk hePk hpk μ2 r2
    simp only [Function.comp_apply, henc2_eq, Prog.decodeOuts_single, HasBits.fromBits_bits,
      Prog.drain_drawable_call, AlgCall.ofImpl, tfheImpl_run_eval, PMF.pure_bind] at he
    obtain ⟨ctOut, eOut, heval_eq, heOut, hctOut⟩ :=
      evalFn_spec κ sk S evk eBk eKsk heBk heKsk hbk hksk μ1 μ2 ct1 ct2 e1 e2
        (he1.trans (pkFresh_le_boot κ)) (he2.trans (pkFresh_le_boot κ)) hct1 hct2
    simp only [heval_eq, Prog.decodeOuts_single, HasBits.fromBits_bits,
      Prog.drain_drawable_call, AlgCall.ofImpl, tfheImpl_run_dec, PMF.pure_bind] at he
    have hdec_eq := decFn_spec κ sk ctOut (!(μ1 && μ2)) eOut (lt_of_le_of_lt heOut (boot_lt_delta κ)) hctOut
    simp only [hdec_eq, Prog.decodeOuts_single, HasBits.fromBits_bits, Prog.drain_ret,
      PMF.mem_support_pure_iff, tfheNandCirc, ne_eq, not_true_eq_false, decide_false] at he
    subst he
    simp [Set.mem_setOf_eq, Result.event] at hwin

end Tfhe
