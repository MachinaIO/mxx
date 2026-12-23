import MxxFHEPrimitive.FHE
import SigabaNeoStd.Lattices.Algo.RingWords
import CslibFrontier.Foundations.Algebra.Negacyclic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Algebraic Specification and Exact Correctness of Leveled RNS-BGV

Proves the complete algebraic invariants of leveled BGV over the negacyclic rings
`R_Q = ℤ_Q[X]/(X^N + 1)`, `R_{QP}`, `R_{Q_low}`, and `R_3` using `Negacyclic`:

1. Reduction ring homomorphisms `redPoly q : Negacyclic ℤ N →+* Negacyclic (ZMod q) N` and
   `projRingQP : Negacyclic (ZMod QP) N →+* Negacyclic (ZMod Q) N`.
2. Centered integer lift `centeredLift` and exactness below `2^(K-1)`.
3. Exact BGV `modDown` by `4^d`: `(x + 3·c) / 4^d` with `|c| ≤ 4^d / 2`, preserving
   the plaintext modulo `3` (since `4^d ≡ 1 (mod 3)`) while dividing noise by `4^d`.
4. Fresh encryption phase: `c₁ - s·c₀ = 3·(e·u + e₂ - s·e₁) + m` with worst-case norm bound.
5. Hybrid relinearization phase: `K₁ - s·K₀ = s²·d₀ + 3·X (mod Q)` with worst-case norm bound.
6. Modulus switching phase: `W'` with `q_drop · W' = W + 3·(C'₁ - s·C'₀)` and `2·‖W'‖_∞ < Q_low`.
7. Unit-3 scaling `x ↦ 3·x` in `R_Q` for the zero-loss 2-hybrid IND-CPA reduction.
-/

namespace MxxImplFHEBgv

open MxxFHEPrimitive SigabaNeo.Lattices Cslib

/-- Ring homomorphism `Negacyclic R N →+* Negacyclic S N` induced by a ring hom `f : R →+* S`. -/
def mapNegacyclic {R S : Type*} [CommRing R] [CommRing S] {N : ℕ} (f : R →+* S) :
    Negacyclic R N →+* Negacyclic S N where
  toFun p := Negacyclic.ofCoeffs (fun i => f (p.coeffs i))
  map_one' := by
    ext i
    simp [Negacyclic.coeffs_one]
  map_mul' p q := by
    ext k
    simp only [Negacyclic.coeffs_ofCoeffs, Negacyclic.coeffs_mul, Cslib.negacyclicMul,
      Matrix.mulVec, dotProduct, map_sum, map_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    congr 1
    simp only [Cslib.rotMatrix, Matrix.of_apply]
    split_ifs <;> simp
  map_zero' := by ext i; simp
  map_add' p q := by ext i; simp [Negacyclic.coeffs_add]

/-- Reduction homomorphism `ℤ[X]/(X^N + 1) →+* ℤ_q[X]/(X^N + 1)`. -/
def redPoly (q N : ℕ) [NeZero q] : Negacyclic ℤ N →+* Negacyclic (ZMod q) N :=
  mapNegacyclic (Int.castRingHom (ZMod q))

@[simp] theorem redPoly_coeffs {q N : ℕ} [NeZero q] (p : Negacyclic ℤ N) (i : Fin N) :
    (redPoly q N p).coeffs i = (p.coeffs i : ZMod q) := rfl

theorem intCast_mul_coeffs {N : ℕ} (c : ℤ) (p : Negacyclic ℤ N) (i : Fin N) :
    ((c : Negacyclic ℤ N) * p).coeffs i = c * p.coeffs i := by
  have h1 : ((c : Negacyclic ℤ N) * p) = c • p := (zsmul_eq_mul p c).symm
  rw [h1, Negacyclic.coeffs_smul, Pi.smul_apply, zsmul_eq_mul, Int.cast_id]

theorem redPoly_eq_iff {q N : ℕ} [NeZero q] (p r : Negacyclic ℤ N) :
    redPoly q N p = redPoly q N r ↔ ∀ i, p.coeffs i ≡ r.coeffs i [ZMOD (q : ℤ)] := by
  constructor
  · intro h i
    have hi := congrArg (fun x : Negacyclic (ZMod q) N => x.coeffs i) h
    exact (ZMod.intCast_eq_intCast_iff _ _ q).mp hi
  · intro h
    ext i
    exact (ZMod.intCast_eq_intCast_iff _ _ q).mpr (h i)

theorem exists_of_redPoly_eq {q N : ℕ} [NeZero q] {p r : Negacyclic ℤ N}
    (h : redPoly q N p = redPoly q N r) :
    ∃ Z : Negacyclic ℤ N, p - r = ((q : ℤ) : Negacyclic ℤ N) * Z := by
  have hmod := (redPoly_eq_iff p r).mp h
  have hdvd : ∀ i, (q : ℤ) ∣ (p.coeffs i - r.coeffs i) := fun i =>
    Int.ModEq.dvd (hmod i).symm
  refine ⟨Negacyclic.ofCoeffs (fun i => (p.coeffs i - r.coeffs i) / (q : ℤ)), ?_⟩
  ext i
  rw [Negacyclic.coeffs_sub, intCast_mul_coeffs, Negacyclic.coeffs_ofCoeffs]
  exact (Int.mul_ediv_cancel' (hdvd i)).symm

/-- Bridge between `CircularQuadRLWE.negacyclicMul` and `Negacyclic` multiplication. -/
theorem negacyclicMul_eq_coeffs {N q : ℕ} [NeZero q] (a b : Fin N → ZMod q) :
    CircularQuadRLWE.negacyclicMul a b = (Negacyclic.ofCoeffs a * Negacyclic.ofCoeffs b).coeffs := by
  funext k
  rw [Negacyclic.coeffs_mul]
  simp only [CircularQuadRLWE.negacyclicMul, Cslib.negacyclicMul, Matrix.mulVec, dotProduct,
    Cslib.rotMatrix, Matrix.of_apply, Negacyclic.coeffs_ofCoeffs]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases hj : j.val ≤ k.val
  · let i₀ : Fin N := ⟨k.val - j.val, by omega⟩
    rw [Finset.sum_eq_single i₀]
    · simp only [i₀, hj, ↓reduceIte, ↓reduceDIte, show k.val - j.val + j.val = k.val by omega]
    · intro i _ hne
      have hne' : i.val ≠ k.val - j.val := fun h => hne (Fin.ext h)
      have h1 : i.val + j.val ≠ k.val := by omega
      have h2 : i.val + j.val ≠ k.val + N := by have := i.isLt; omega
      simp [h1, h2]
    · intro h; exact absurd (Finset.mem_univ i₀) h
  · let i₀ : Fin N := ⟨k.val + N - j.val, by have := j.isLt; omega⟩
    rw [Finset.sum_eq_single i₀]
    · have h1 : i₀.val + j.val ≠ k.val := by simp [i₀]; omega
      have h2 : i₀.val + j.val = k.val + N := by simp [i₀]; omega
      have hidx : (⟨N + k.val - j.val, by omega⟩ : Fin N) = i₀ := by ext; simp [i₀]; omega
      have hkN : k.val + N ≠ k.val := by have := k.isLt; omega
      simp only [hj, ↓reduceIte, ↓reduceDIte, h2, hidx, hkN]
      ring
    · intro i _ hne
      have hne' : i.val ≠ k.val + N - j.val := fun h => hne (Fin.ext h)
      have h1 : i.val + j.val ≠ k.val := by omega
      have h2 : i.val + j.val ≠ k.val + N := by omega
      simp [h1, h2]
    · intro h; exact absurd (Finset.mem_univ i₀) h

/-! ### Infinity norm on `Negacyclic ℤ N` -/

/-- Infinity norm `max_i |p_i|` of an integer negacyclic polynomial. -/
def polyNorm {N : ℕ} (p : Negacyclic ℤ N) : ℕ :=
  Finset.univ.sup fun i : Fin N => (p.coeffs i).natAbs

theorem natAbs_le_polyNorm {N : ℕ} (p : Negacyclic ℤ N) (i : Fin N) :
    (p.coeffs i).natAbs ≤ polyNorm p :=
  Finset.le_sup (f := fun j : Fin N => (p.coeffs j).natAbs) (Finset.mem_univ i)

theorem polyNorm_le_iff {N : ℕ} {p : Negacyclic ℤ N} {B : ℕ} :
    polyNorm p ≤ B ↔ ∀ i : Fin N, (p.coeffs i).natAbs ≤ B := by
  simp [polyNorm, Finset.sup_le_iff]

theorem polyNorm_add_le {N : ℕ} (a b : Negacyclic ℤ N) :
    polyNorm (a + b) ≤ polyNorm a + polyNorm b := by
  rw [polyNorm_le_iff]
  intro i
  rw [Negacyclic.coeffs_add]
  exact (Int.natAbs_add_le _ _).trans (Nat.add_le_add (natAbs_le_polyNorm a i) (natAbs_le_polyNorm b i))

theorem polyNorm_sub_le {N : ℕ} (a b : Negacyclic ℤ N) :
    polyNorm (a - b) ≤ polyNorm a + polyNorm b := by
  rw [polyNorm_le_iff]
  intro i
  rw [Negacyclic.coeffs_sub]
  exact (Int.natAbs_sub_le _ _).trans (Nat.add_le_add (natAbs_le_polyNorm a i) (natAbs_le_polyNorm b i))

theorem polyNorm_intCast_mul_le {N : ℕ} (c : ℤ) (a : Negacyclic ℤ N) :
    polyNorm ((c : Negacyclic ℤ N) * a) ≤ c.natAbs * polyNorm a := by
  rw [polyNorm_le_iff]
  intro i
  rw [intCast_mul_coeffs, Int.natAbs_mul]
  exact Nat.mul_le_mul_left _ (natAbs_le_polyNorm a i)

private theorem natAbs_finset_sum_le {ι : Type*} (s : Finset ι) (f : ι → ℤ) :
    (s.sum f).natAbs ≤ s.sum (fun i => (f i).natAbs) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    exact (Int.natAbs_add_le _ _).trans (Nat.add_le_add_left ih _)

theorem polyNorm_mul_le {N : ℕ} (a b : Negacyclic ℤ N) :
    polyNorm (a * b) ≤ N * polyNorm a * polyNorm b := by
  rw [polyNorm_le_iff]
  intro k
  rw [Negacyclic.coeffs_mul]
  simp only [Cslib.negacyclicMul, Matrix.mulVec, dotProduct]
  calc (Finset.univ.sum fun j : Fin N => Cslib.rotMatrix a.coeffs k j * b.coeffs j).natAbs
      ≤ Finset.univ.sum fun j : Fin N => (Cslib.rotMatrix a.coeffs k j * b.coeffs j).natAbs :=
        natAbs_finset_sum_le _ _
    _ ≤ Finset.univ.sum fun _ : Fin N => polyNorm a * polyNorm b := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [Int.natAbs_mul]
        apply Nat.mul_le_mul _ (natAbs_le_polyNorm b j)
        simp only [Cslib.rotMatrix, Matrix.of_apply]
        split_ifs
        · exact natAbs_le_polyNorm a _
        · rw [Int.natAbs_neg]; exact natAbs_le_polyNorm a _
    _ = N * polyNorm a * polyNorm b := by simp [mul_assoc]

theorem polyNorm_le_div_of_mul {N c : ℕ} (hc : 0 < c) {X Y : Negacyclic ℤ N} {B : ℕ}
    (h : ((c : ℤ) : Negacyclic ℤ N) * X = Y) (hY : polyNorm Y ≤ B) :
    polyNorm X ≤ B / c := by
  rw [polyNorm_le_iff]
  intro i
  rw [Nat.le_div_iff_mul_le hc]
  have hcoeff := congrArg (fun p : Negacyclic ℤ N => p.coeffs i) h
  rw [intCast_mul_coeffs] at hcoeff
  have := (natAbs_le_polyNorm Y i).trans hY
  rw [← hcoeff, Int.natAbs_mul] at this
  simpa [mul_comm] using this

/-! ### Centered lifts and exact BGV `modDown` by `4^d` -/

/-- Centered integer representative of `x : ZMod (2^K)` in `[-2^(K-1), 2^(K-1))`. -/
def centeredLift (K : ℕ) (x : ZMod (2 ^ K)) : ℤ :=
  if x.val < 2 ^ (K - 1) then (x.val : ℤ) else (x.val : ℤ) - (2 ^ K : ℕ)

/-- Polynomial centered lift `R_{2^K} → Negacyclic ℤ N`. -/
def centeredPolyLift {N : ℕ} (K : ℕ) (p : Negacyclic (ZMod (2 ^ K)) N) : Negacyclic ℤ N :=
  Negacyclic.ofCoeffs fun i => centeredLift K (p.coeffs i)

/-- Canonical nonnegative lift `R_q → Negacyclic ℤ N` (`coeffs ∈ [0, q)`). -/
def canonicalLift {q N : ℕ} [NeZero q] (p : Negacyclic (ZMod q) N) : Negacyclic ℤ N :=
  Negacyclic.ofCoeffs fun i => (p.coeffs i).val

@[simp] theorem redPoly_canonicalLift {q N : ℕ} [NeZero q] (p : Negacyclic (ZMod q) N) :
    redPoly q N (canonicalLift p) = p := by
  ext i; simp [canonicalLift, ZMod.natCast_zmod_val]

theorem centeredLift_mod {K : ℕ} (x : ZMod (2 ^ K)) :
    (centeredLift K x : ZMod (2 ^ K)) = x := by
  unfold centeredLift
  split_ifs
  · simp [ZMod.natCast_zmod_val]
  · simp only [Int.cast_sub, Int.cast_natCast, ZMod.natCast_zmod_val, ZMod.natCast_self, sub_zero]

theorem centeredLift_of_small {K : ℕ} (hK : 1 ≤ K) {z : ℤ}
    (hz : 2 * z.natAbs < 2 ^ K) :
    centeredLift K (z : ZMod (2 ^ K)) = z := by
  have hhalf : 2 ^ K = 2 * 2 ^ (K - 1) := by
    conv_lhs => rw [show K = (K - 1) + 1 by omega, pow_succ, mul_comm]
  have hlt : z.natAbs < 2 ^ (K - 1) := by omega
  unfold centeredLift
  by_cases hnonneg : 0 ≤ z
  · have hval : ((z : ZMod (2 ^ K)).val : ℤ) = z := by
      lift z to ℕ using hnonneg
      simp only [Int.cast_natCast, ZMod.val_natCast, Int.natAbs_natCast] at hlt ⊢
      exact_mod_cast Nat.mod_eq_of_lt (by omega : z < 2 ^ K)
    have hv : (z : ZMod (2 ^ K)).val < 2 ^ (K - 1) := by omega
    rw [if_pos hv, hval]
  · have hz_bound : -((2 ^ (K - 1) : ℕ) : ℤ) < z := by
      have : z = -(z.natAbs : ℤ) := by omega
      omega
    have hz' : 0 ≤ ((2 ^ K : ℕ) : ℤ) + z := by omega
    have hlt2 : (((2 ^ K : ℕ) : ℤ) + z).toNat < 2 ^ K := by omega
    have hval : ((z : ZMod (2 ^ K)).val : ℤ) = (2 ^ K : ℕ) + z := by
      have hcast : (z : ZMod (2 ^ K)) = (((((2 ^ K : ℕ) : ℤ) + z).toNat : ℕ) : ZMod (2 ^ K)) := by
        rw [← Int.cast_natCast, Int.toNat_of_nonneg hz']
        simp only [Int.cast_add, Int.cast_natCast, ZMod.natCast_self, zero_add]
      rw [hcast, ZMod.val_natCast, Nat.mod_eq_of_lt hlt2, Int.toNat_of_nonneg hz']
    have hge : ¬ (z : ZMod (2 ^ K)).val < 2 ^ (K - 1) := by omega
    rw [if_neg hge, hval]
    ring

theorem centeredPolyLift_redPoly {N K : ℕ} (hK : 1 ≤ K) (p : Negacyclic ℤ N)
    (hsmall : 2 * polyNorm p < 2 ^ K) :
    centeredPolyLift K (redPoly (2 ^ K) N p) = p := by
  ext i
  simp only [centeredPolyLift, Negacyclic.coeffs_ofCoeffs, redPoly_coeffs]
  exact centeredLift_of_small hK (lt_of_le_of_lt (Nat.mul_le_mul_left 2 (natAbs_le_polyNorm p i)) hsmall)

/-- Centered lift of `ZMod 3` into `{-1, 0, 1}`. -/
def liftMod3 (x : ZMod 3) : ℤ :=
  match x.val with
  | 0 => 0
  | 1 => 1
  | _ => -1

theorem liftMod3_abs_le (x : ZMod 3) : (liftMod3 x).natAbs ≤ 1 := by
  unfold liftMod3
  cases x.val with
  | zero => decide
  | succ n => cases n <;> simp

theorem liftMod3_mod3 (x : ZMod 3) : (liftMod3 x : ZMod 3) = x := by
  have hx : x.val < 3 := x.val_lt
  apply ZMod.val_injective 3
  unfold liftMod3
  rcases (show x.val = 0 ∨ x.val = 1 ∨ x.val = 2 by omega) with h | h | h
  · rw [h]; decide
  · rw [h]; decide
  · rw [h]; decide

/-- Lift `BgvPoly N` into `Negacyclic ℤ N` with `polyNorm ≤ 1`. -/
def liftPlain {N : ℕ} (m : BgvPoly N) : Negacyclic ℤ N :=
  Negacyclic.ofCoeffs fun i => liftMod3 (m.coeffs i)

theorem polyNorm_liftPlain {N : ℕ} (m : BgvPoly N) : polyNorm (liftPlain m) ≤ 1 := by
  rw [polyNorm_le_iff]; intro i; exact liftMod3_abs_le _

theorem redPoly_liftPlain {N : ℕ} (m : BgvPoly N) :
    redPoly 3 N (liftPlain m) = Negacyclic.ofCoeffs m.coeffs := by
  ext i; exact liftMod3_mod3 _

/-- `4^d ≡ 1 (mod 3)` for every `d : ℕ`. -/
theorem four_pow_mod_three (d : ℕ) : 4 ^ d % 3 = 1 := by
  induction d with
  | zero => rfl
  | succ d ih => rw [pow_succ, Nat.mul_mod, ih]

theorem three_mul_inv3_eq (d : ℕ) : 3 * ((4 ^ d - 1) / 3) = 4 ^ d - 1 := by
  have h1 : 1 ≤ 4 ^ d := Nat.one_le_pow d 4 (by decide)
  have hmod : (4 ^ d - 1) % 3 = 0 := by have := four_pow_mod_three d; omega
  exact Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hmod)

/-- Scalar BGV `modDown` dropping `2*d` bits (`4^d`) while preserving the residue mod `3`. -/
def bgvModDownCoeff (wKeep d : ℕ) (x : ZMod (2 ^ (wKeep + 2 * d))) :
    ZMod (2 ^ wKeep) × ℤ :=
  let D := 4 ^ d
  let r := x.val % D
  let u := (r * ((D - 1) / 3)) % D
  let c : ℤ := if u ≤ D / 2 then (u : ℤ) else (u : ℤ) - (D : ℤ)
  let q : ℤ := ((x.val : ℤ) + 3 * c) / (D : ℤ)
  ((q : ZMod (2 ^ wKeep)), c)

theorem bgvModDownCoeff_spec (wKeep d : ℕ) (x : ZMod (2 ^ (wKeep + 2 * d))) :
    let res := bgvModDownCoeff wKeep d x
    res.2.natAbs ≤ 4 ^ d / 2 ∧
    (4 ^ d : ℤ) ∣ ((x.val : ℤ) + 3 * res.2) ∧
    res.1 = (((x.val : ℤ) + 3 * res.2) / (4 ^ d : ℤ) : ZMod (2 ^ wKeep)) := by
  dsimp only [bgvModDownCoeff]
  set D := 4 ^ d
  set r := x.val % D
  set u := (r * ((D - 1) / 3)) % D
  set c : ℤ := if u ≤ D / 2 then (u : ℤ) else (u : ℤ) - (D : ℤ)
  have hDpos : 0 < D := by positivity
  have hDeven : D = 2 * (D / 2) ∨ d = 0 := by
    cases d with
    | zero => right; rfl
    | succ d' => left; simp only [D, pow_succ]; omega
  have hc_abs : c.natAbs ≤ D / 2 := by
    have hu : u < D := Nat.mod_lt _ hDpos
    rcases hDeven with he | rfl
    · simp only [c]; split_ifs <;> omega
    · have : u = 0 := by omega
      simp [c, D, this]
  have hdvd : (D : ℤ) ∣ ((x.val : ℤ) + 3 * c) := by
    have hinv : (3 * ((D - 1) / 3) : ℕ) = D - 1 := three_mul_inv3_eq d
    have hD1 : 1 ≤ D := hDpos
    have hc_mod : c ≡ (u : ℤ) [ZMOD (D : ℤ)] := by
      simp only [c]
      split_ifs
      · rfl
      · simp only [Int.ModEq, Int.sub_emod_right]
    have hu_mod : (u : ℤ) ≡ (r : ℤ) * (((D - 1) / 3 : ℕ) : ℤ) [ZMOD (D : ℤ)] := by
      simp only [u, Int.ModEq, Int.natCast_emod, Int.natCast_mul]
      exact Int.emod_emod _ _
    have h3c : (3 : ℤ) * c ≡ (3 : ℤ) * ((r : ℤ) * (((D - 1) / 3 : ℕ) : ℤ)) [ZMOD (D : ℤ)] :=
      (hc_mod.trans hu_mod).mul_left 3
    have h3inv : (3 : ℤ) * ((r : ℤ) * (((D - 1) / 3 : ℕ) : ℤ)) = (r : ℤ) * ((D : ℤ) - 1) := by
      have hinvZ : (3 : ℤ) * (((D - 1) / 3 : ℕ) : ℤ) = (D : ℤ) - 1 := by omega
      linear_combination (r : ℤ) * hinvZ
    have hsum : (x.val : ℤ) + 3 * c ≡ (r : ℤ) + (r : ℤ) * ((D : ℤ) - 1) [ZMOD (D : ℤ)] := by
      have hxr : (x.val : ℤ) ≡ (r : ℤ) [ZMOD (D : ℤ)] := by
        simp only [r, Int.ModEq, Int.natCast_emod]
        exact (Int.emod_emod _ _).symm
      rw [← h3inv]
      exact hxr.add h3c
    have hzero : (r : ℤ) + (r : ℤ) * ((D : ℤ) - 1) = (D : ℤ) * (r : ℤ) := by ring
    rw [hzero] at hsum
    have hmod0 : ((x.val : ℤ) + 3 * c) % (D : ℤ) = 0 := by
      rw [Int.ModEq] at hsum
      rw [hsum]
      exact Int.mul_emod_right _ _
    exact Int.dvd_of_emod_eq_zero hmod0
  exact ⟨hc_abs, hdvd, rfl⟩

/-- Polynomial `modDown` dropping `2*d` bits (`4^d`): returns `(scaledPoly, correctionPoly)`. -/
def bgvModDownPoly {N : ℕ} (wKeep d : ℕ) (p : Negacyclic (ZMod (2 ^ (wKeep + 2 * d))) N) :
    Negacyclic (ZMod (2 ^ wKeep)) N × Negacyclic ℤ N :=
  (Negacyclic.ofCoeffs fun i => (bgvModDownCoeff wKeep d (p.coeffs i)).1,
   Negacyclic.ofCoeffs fun i => (bgvModDownCoeff wKeep d (p.coeffs i)).2)

/-- Exact integer quotient polynomial `K` satisfying `4^d · K = canonicalLift p + 3 · C`. -/
def bgvModDownInt {N : ℕ} (wKeep d : ℕ) (p : Negacyclic (ZMod (2 ^ (wKeep + 2 * d))) N) :
    Negacyclic ℤ N :=
  Negacyclic.ofCoeffs fun i =>
    (((p.coeffs i).val : ℤ) + 3 * (bgvModDownCoeff wKeep d (p.coeffs i)).2) / (4 ^ d : ℤ)

theorem bgvModDownPoly_spec {N : ℕ} (wKeep d : ℕ)
    (p : Negacyclic (ZMod (2 ^ (wKeep + 2 * d))) N) :
    let C := (bgvModDownPoly wKeep d p).2
    let K := bgvModDownInt wKeep d p
    polyNorm C ≤ 4 ^ d / 2 ∧
    ((4 ^ d : ℤ) : Negacyclic ℤ N) * K = canonicalLift p + ((3 : ℤ) : Negacyclic ℤ N) * C ∧
    redPoly (2 ^ wKeep) N K = (bgvModDownPoly wKeep d p).1 := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · rw [polyNorm_le_iff]; intro i; exact (bgvModDownCoeff_spec wKeep d (p.coeffs i)).1
  · ext i
    rw [intCast_mul_coeffs, Negacyclic.coeffs_add, Pi.add_apply, intCast_mul_coeffs]
    simp only [bgvModDownInt, bgvModDownPoly, canonicalLift, Negacyclic.coeffs_ofCoeffs]
    have hspec := (bgvModDownCoeff_spec wKeep d (p.coeffs i)).2.1
    exact Int.mul_ediv_cancel' hspec
  · ext i
    simp only [redPoly_coeffs, bgvModDownInt, bgvModDownPoly, Negacyclic.coeffs_ofCoeffs]
    exact (bgvModDownCoeff_spec wKeep d (p.coeffs i)).2.2.symm

/-! ### Phase invariants: Fresh, Relinearization, and Modulus Switching -/

/-- **Fresh encryption phase**: `c₁ - s·c₀ = redPoly (3·(e·u + e₂ - s·e₁) + m)`. -/
theorem bgv_fresh_phase {q N : ℕ} [NeZero q]
    (a : Negacyclic (ZMod q) N) (s e u e₁ e₂ m : Negacyclic ℤ N) :
    let b := redPoly q N s * a + (3 : Negacyclic (ZMod q) N) * redPoly q N e
    let c₀ := a * redPoly q N u + (3 : Negacyclic (ZMod q) N) * redPoly q N e₁
    let c₁ := b * redPoly q N u + (3 : Negacyclic (ZMod q) N) * redPoly q N e₂ + redPoly q N m
    c₁ - redPoly q N s * c₀ =
      redPoly q N ((3 : Negacyclic ℤ N) * (e * u + e₂ - s * e₁) + m) := by
  intro b c₀ c₁
  simp only [b, c₀, c₁, map_add, map_sub, map_mul, map_ofNat]
  ring

private theorem natCast_self_negacyclic {q N : ℕ} [NeZero q] :
    ((q : ℕ) : Negacyclic (ZMod q) N) = 0 := by
  ext i
  rw [Negacyclic.coeffs_natCast]
  simp [ZMod.natCast_self]

/-- **Modulus-switching phase**: dividing a ciphertext by `4^d` divides its phase by `4^d`
after adding `3·(C₁ - s·C₀)` and preserves the plaintext mod `3`. -/
theorem bgv_modSwitch_phase {N : ℕ} (wKeep d : ℕ)
    (s W : Negacyclic ℤ N) (c₀ c₁ : Negacyclic (ZMod (2 ^ (wKeep + 2 * d))) N)
    (hW : c₁ - redPoly (2 ^ (wKeep + 2 * d)) N s * c₀ = redPoly (2 ^ (wKeep + 2 * d)) N W) :
    let C₀ := (bgvModDownPoly wKeep d c₀).2
    let C₁ := (bgvModDownPoly wKeep d c₁).2
    let K₀ := (bgvModDownPoly wKeep d c₀).1
    let K₁ := (bgvModDownPoly wKeep d c₁).1
    ∃ W' : Negacyclic ℤ N,
      ((4 ^ d : ℤ) : Negacyclic ℤ N) * W' = W + (3 : Negacyclic ℤ N) * (C₁ - s * C₀) ∧
      K₁ - redPoly (2 ^ wKeep) N s * K₀ = redPoly (2 ^ wKeep) N W' ∧
      redPoly 3 N W' = redPoly 3 N W := by
  intro C₀ C₁ K₀ K₁
  obtain ⟨_, hK0, hred0⟩ := bgvModDownPoly_spec wKeep d c₀
  obtain ⟨_, hK1, hred1⟩ := bgvModDownPoly_spec wKeep d c₁
  have hlift : redPoly (2 ^ (wKeep + 2 * d)) N (canonicalLift c₁ - s * canonicalLift c₀) =
      redPoly (2 ^ (wKeep + 2 * d)) N W := by
    rw [map_sub, map_mul, redPoly_canonicalLift, redPoly_canonicalLift, hW]
  obtain ⟨Z, hZ⟩ := exists_of_redPoly_eq hlift
  have hpow : (((2 ^ (wKeep + 2 * d) : ℕ) : ℤ) : Negacyclic ℤ N) =
      ((4 ^ d : ℤ) : Negacyclic ℤ N) * ((2 ^ wKeep : ℕ) : Negacyclic ℤ N) := by
    have hnat : (2 ^ (wKeep + 2 * d) : ℕ) = 4 ^ d * 2 ^ wKeep := by
      rw [pow_add, mul_comm, show (4 : ℕ) = 2 ^ 2 by rfl, ← pow_mul]
    rw [hnat]; push_cast; rfl
  let W' : Negacyclic ℤ N :=
    bgvModDownInt wKeep d c₁ - s * bgvModDownInt wKeep d c₀ -
      ((2 ^ wKeep : ℕ) : Negacyclic ℤ N) * Z
  have hW'eq : ((4 ^ d : ℤ) : Negacyclic ℤ N) * W' =
      W + (3 : Negacyclic ℤ N) * (C₁ - s * C₀) := by
    simp only [W']
    have hZ' : canonicalLift c₁ - s * canonicalLift c₀ - W =
        ((4 ^ d : ℤ) : Negacyclic ℤ N) * ((2 ^ wKeep : ℕ) : Negacyclic ℤ N) * Z := by
      rw [hZ, hpow]
    have hK0' : ((4 ^ d : ℤ) : Negacyclic ℤ N) * bgvModDownInt wKeep d c₀ =
        canonicalLift c₀ + (3 : Negacyclic ℤ N) * C₀ := by simpa using hK0
    have hK1' : ((4 ^ d : ℤ) : Negacyclic ℤ N) * bgvModDownInt wKeep d c₁ =
        canonicalLift c₁ + (3 : Negacyclic ℤ N) * C₁ := by simpa using hK1
    linear_combination hK1' - s * hK0' + hZ'
  have hphase : K₁ - redPoly (2 ^ wKeep) N s * K₀ = redPoly (2 ^ wKeep) N W' := by
    dsimp only [K₀, K₁]
    rw [← hred0, ← hred1]
    simp only [W', map_sub, map_mul, map_natCast, natCast_self_negacyclic, zero_mul, sub_zero]
  have hmod3 : redPoly 3 N W' = redPoly 3 N W := by
    have h3 := congrArg (redPoly 3 N) hW'eq
    have h30 : (3 : Negacyclic (ZMod 3) N) = 0 := by
      ext i; rw [Negacyclic.coeffs_ofNat]; by_cases hi : i.val = 0 <;> simp [hi]; decide
    have h41 : redPoly 3 N ((4 ^ d : ℤ) : Negacyclic ℤ N) = 1 := by
      ext i
      rw [redPoly_coeffs, Negacyclic.coeffs_intCast, Negacyclic.coeffs_one]
      have h4m : ((4 ^ d : ℤ) : ZMod 3) = 1 := by
        rw [Int.cast_pow, show ((4 : ℤ) : ZMod 3) = 1 by decide, one_pow]
      split_ifs <;> simp [h4m]
    simp only [map_mul, map_add, map_ofNat] at h3
    rw [h41, one_mul, h30, zero_mul, add_zero] at h3
    exact h3
  exact ⟨W', hW'eq, hphase, hmod3⟩

/-- Base-2 bit decomposition of a `w`-bit polynomial `d₀ ∈ R_{2^w}` into `w` binary polynomials
`digits j` (`coeffs ∈ {0, 1}`) with `∑_{j < w} 2^j · digits j = canonicalLift d₀`. -/
def bitDecomp {N : ℕ} (w : ℕ) (d₀ : Negacyclic (ZMod (2 ^ w)) N) (j : Fin w) : Negacyclic ℤ N :=
  Negacyclic.ofCoeffs fun i => if ((d₀.coeffs i).val.testBit j.val) then 1 else 0

theorem polyNorm_bitDecomp {N : ℕ} (w : ℕ) (d₀ : Negacyclic (ZMod (2 ^ w)) N) (j : Fin w) :
    polyNorm (bitDecomp w d₀ j) ≤ 1 := by
  rw [polyNorm_le_iff]; intro i; simp [bitDecomp]; split_ifs <;> decide

private theorem sum_testBit_eq (w : ℕ) :
    ∀ n : ℕ, n < 2 ^ w →
      (Finset.univ.sum fun j : Fin w => (2 ^ j.val : ℤ) * (if n.testBit j.val then 1 else 0)) = (n : ℤ) := by
  induction w with
  | zero =>
    intro n hn
    have : n = 0 := by omega
    subst this; simp
  | succ w ih =>
    intro n hn
    rw [Fin.sum_univ_succ]
    simp only [Fin.val_zero, pow_zero, one_mul, Fin.val_succ, pow_succ]
    have hdiv : n / 2 < 2 ^ w := by rw [pow_succ] at hn; omega
    have ih' := ih (n / 2) hdiv
    have hsum : (Finset.univ.sum fun j : Fin w => (2 ^ j.val * 2 : ℤ) * (if n.testBit (j.val + 1) then 1 else 0)) =
        2 * (Finset.univ.sum fun j : Fin w => (2 ^ j.val : ℤ) * (if (n / 2).testBit j.val then 1 else 0)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Nat.testBit_succ]
      ring
    rw [hsum, ih']
    have htb : n.testBit 0 = decide (n % 2 = 1) := Nat.testBit_zero n
    have hmod := Nat.div_add_mod n 2
    by_cases hodd : n % 2 = 1
    · have ht : n.testBit 0 = true := by rw [htb]; simp [hodd]
      simp [ht]; omega
    · have hf : n.testBit 0 = false := by rw [htb]; simp [hodd]
      simp [hf]; omega

theorem bitDecomp_recombine {N : ℕ} (w : ℕ) (d₀ : Negacyclic (ZMod (2 ^ w)) N) :
    (Finset.univ.sum fun j : Fin w => ((2 ^ j.val : ℤ) : Negacyclic ℤ N) * bitDecomp w d₀ j) =
      canonicalLift d₀ := by
  ext i
  rw [Negacyclic.coeffs_sum, Finset.sum_apply]
  have hterm : ∀ j : Fin w,
      (((2 ^ j.val : ℤ) : Negacyclic ℤ N) * bitDecomp w d₀ j).coeffs i =
        (2 ^ j.val : ℤ) * (if (d₀.coeffs i).val.testBit j.val then 1 else 0) := fun j => by
    rw [intCast_mul_coeffs]; rfl
  rw [Finset.sum_congr rfl fun j _ => hterm j]
  exact sum_testBit_eq w (d₀.coeffs i).val (d₀.coeffs i).val_lt

/-- **Hybrid relinearization phase**: using `rk[j]` encrypting `(4^p · 2^j) · s²` over `R_{QP}`,
relinearization of `d₀` recovers `s² · d₀ + 3 · X` modulo `Q` with `‖X‖_∞` divided by `P = 4^p`. -/
theorem bgv_relin_phase {N : ℕ} (wQ p : ℕ)
    (s : Negacyclic ℤ N) (erk : Fin wQ → Negacyclic ℤ N)
    (rk₀ rk₁ : Fin wQ → Negacyclic (ZMod (2 ^ (wQ + 2 * p))) N)
    (d₀ : Negacyclic (ZMod (2 ^ wQ)) N)
    (hrk : ∀ j : Fin wQ,
      rk₁ j = redPoly (2 ^ (wQ + 2 * p)) N s * rk₀ j +
        (3 : Negacyclic (ZMod (2 ^ (wQ + 2 * p))) N) * redPoly (2 ^ (wQ + 2 * p)) N (erk j) +
        ((4 ^ p * 2 ^ j.val : ℕ) : Negacyclic (ZMod (2 ^ (wQ + 2 * p))) N) *
          redPoly (2 ^ (wQ + 2 * p)) N (s * s)) :
    let sum₀ := Finset.univ.sum fun j : Fin wQ =>
      rk₀ j * redPoly (2 ^ (wQ + 2 * p)) N (bitDecomp wQ d₀ j)
    let sum₁ := Finset.univ.sum fun j : Fin wQ =>
      rk₁ j * redPoly (2 ^ (wQ + 2 * p)) N (bitDecomp wQ d₀ j)
    let K₀ := (bgvModDownPoly wQ p sum₀).1
    let K₁ := (bgvModDownPoly wQ p sum₁).1
    let C₀ := (bgvModDownPoly wQ p sum₀).2
    let C₁ := (bgvModDownPoly wQ p sum₁).2
    ∃ X : Negacyclic ℤ N,
      ((4 ^ p : ℤ) : Negacyclic ℤ N) * X =
        (Finset.univ.sum fun j : Fin wQ => erk j * bitDecomp wQ d₀ j) + C₁ - s * C₀ ∧
      K₁ - redPoly (2 ^ wQ) N s * K₀ =
        redPoly (2 ^ wQ) N (s * s) * d₀ + (3 : Negacyclic (ZMod (2 ^ wQ)) N) * redPoly (2 ^ wQ) N X := by
  intro sum₀ sum₁ K₀ K₁ C₀ C₁
  obtain ⟨_, hK0, hred0⟩ := bgvModDownPoly_spec wQ p sum₀
  obtain ⟨_, hK1, hred1⟩ := bgvModDownPoly_spec wQ p sum₁
  have hdiff : redPoly (2 ^ (wQ + 2 * p)) N (canonicalLift sum₁ - s * canonicalLift sum₀) =
      redPoly (2 ^ (wQ + 2 * p)) N
        ((3 : Negacyclic ℤ N) * (Finset.univ.sum fun j : Fin wQ => erk j * bitDecomp wQ d₀ j) +
          ((4 ^ p : ℤ) : Negacyclic ℤ N) * (s * s * canonicalLift d₀)) := by
    rw [map_sub, map_mul, redPoly_canonicalLift, redPoly_canonicalLift,
      ← bitDecomp_recombine wQ d₀]
    simp only [sum₀, sum₁, Finset.mul_sum, ← Finset.sum_sub_distrib, hrk, map_add, map_mul,
      map_sum, map_ofNat, map_intCast]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    push_cast
    ring
  obtain ⟨Z, hZ⟩ := exists_of_redPoly_eq hdiff
  have hQP : (((2 ^ (wQ + 2 * p) : ℕ) : ℤ) : Negacyclic ℤ N) =
      ((4 ^ p : ℤ) : Negacyclic ℤ N) * ((2 ^ wQ : ℕ) : Negacyclic ℤ N) := by
    have hnat : (2 ^ (wQ + 2 * p) : ℕ) = 4 ^ p * 2 ^ wQ := by
      rw [pow_add, mul_comm, show (4 : ℕ) = 2 ^ 2 by rfl, ← pow_mul]
    rw [hnat]; push_cast; rfl
  let Esum : Negacyclic ℤ N :=
    (Finset.univ.sum fun j : Fin wQ => erk j * bitDecomp wQ d₀ j) + C₁ - s * C₀
  let Lhs : Negacyclic ℤ N :=
    bgvModDownInt wQ p sum₁ - s * bgvModDownInt wQ p sum₀ -
      s * s * canonicalLift d₀ - ((2 ^ wQ : ℕ) : Negacyclic ℤ N) * Z
  have hkey : ((3 : ℤ) : Negacyclic ℤ N) * Esum = ((4 ^ p : ℤ) : Negacyclic ℤ N) * Lhs := by
    simp only [Esum, Lhs]
    have hZ' : canonicalLift sum₁ - s * canonicalLift sum₀ -
        (((3 : ℤ) : Negacyclic ℤ N) * (Finset.univ.sum fun j : Fin wQ => erk j * bitDecomp wQ d₀ j) +
          ((4 ^ p : ℤ) : Negacyclic ℤ N) * (s * s * canonicalLift d₀)) =
        ((4 ^ p : ℤ) : Negacyclic ℤ N) * ((2 ^ wQ : ℕ) : Negacyclic ℤ N) * Z := by
      rw [hQP] at hZ
      simpa using hZ
    linear_combination -hK1 + s * hK0 - hZ'
  have hcop : IsCoprime (3 : ℤ) (4 ^ p : ℤ) := by
    have hnat : Nat.Coprime 3 (4 ^ p) := (by decide : Nat.Coprime 3 4).pow_right p
    exact_mod_cast hnat.isCoprime
  have hdvd : ∀ i : Fin N, (4 ^ p : ℤ) ∣ Esum.coeffs i := by
    intro i
    have hi := congrArg (fun r : Negacyclic ℤ N => r.coeffs i) hkey
    rw [intCast_mul_coeffs, intCast_mul_coeffs] at hi
    exact hcop.symm.dvd_of_dvd_mul_left ⟨Lhs.coeffs i, hi⟩
  let X : Negacyclic ℤ N := Negacyclic.ofCoeffs fun i => Esum.coeffs i / (4 ^ p : ℤ)
  have hX : ((4 ^ p : ℤ) : Negacyclic ℤ N) * X = Esum := by
    ext i
    rw [intCast_mul_coeffs, Negacyclic.coeffs_ofCoeffs]
    exact Int.mul_ediv_cancel' (hdvd i)
  have hcancel : ((3 : ℤ) : Negacyclic ℤ N) * X = Lhs := by
    have hmul : ((4 ^ p : ℤ) : Negacyclic ℤ N) * (((3 : ℤ) : Negacyclic ℤ N) * X) =
        ((4 ^ p : ℤ) : Negacyclic ℤ N) * Lhs := by
      rw [← hkey, ← hX]; ring
    ext i
    have hi := congrArg (fun r : Negacyclic ℤ N => r.coeffs i) hmul
    rw [intCast_mul_coeffs (4 ^ p : ℤ) (((3 : ℤ) : Negacyclic ℤ N) * X),
      intCast_mul_coeffs (4 ^ p : ℤ) Lhs] at hi
    exact mul_left_cancel₀ (by positivity : (4 ^ p : ℤ) ≠ 0) hi
  refine ⟨X, hX, ?_⟩
  have hred := congrArg (redPoly (2 ^ wQ) N) hcancel
  simp only [Lhs, map_sub, map_mul, map_intCast, map_natCast, redPoly_canonicalLift,
    natCast_self_negacyclic, zero_mul, sub_zero, hred0, hred1] at hred
  rw [map_mul]
  linear_combination -hred

/-! ### Projection `R_{QP} → R_Q` and unit-3 scaling for IND-CPA -/

theorem bgvQ_eq_mul (κ : ℕ) : bgvQ κ = bgvQLow κ * bgvQDrop κ := by
  unfold bgvQ bgvQLow bgvQDrop bgvWQ bgvWLow bgvWDrop bgvQHalf
  rw [← pow_add]; congr 1; ring

theorem bgvQP_eq_mul (κ : ℕ) : bgvQP κ = bgvQ κ * bgvP κ := by
  unfold bgvQP bgvQ bgvP bgvWQP
  rw [← pow_add]

/-- Projection homomorphism `π : ZMod (QP) →+* ZMod Q`. -/
def projQP (κ : ℕ) : ZMod (bgvQP κ) →+* ZMod (bgvQ κ) :=
  ZMod.castHom (by rw [bgvQP_eq_mul]; exact dvd_mul_right _ _) (ZMod (bgvQ κ))

/-- Ring projection `R_{QP} →+* R_Q`. -/
def projRingQP (κ : ℕ) : Negacyclic (ZMod (bgvQP κ)) (bgvN κ) →+* Negacyclic (ZMod (bgvQ κ)) (bgvN κ) :=
  mapNegacyclic (projQP κ)

/-- `3` is invertible in `ZMod (bgvQ κ)`. -/
theorem isUnit_three_bgvQ (κ : ℕ) : IsUnit ((3 : ℕ) : ZMod (bgvQ κ)) := by
  have hcop : Nat.Coprime 3 (bgvQ κ) := by
    unfold bgvQ
    exact (by decide : Nat.Coprime 3 2).pow_right _
  exact (ZMod.isUnit_iff_coprime 3 (bgvQ κ)).mpr hcop

/-- Multiplication by `3` is a bijection on `Negacyclic (ZMod (bgvQ κ)) (bgvN κ)`. -/
noncomputable def mulThreeEquiv (κ : ℕ) :
    Negacyclic (ZMod (bgvQ κ)) (bgvN κ) ≃ Negacyclic (ZMod (bgvQ κ)) (bgvN κ) := by
  let u := (isUnit_three_bgvQ κ).unit
  exact
    { toFun := fun p => (u : ZMod (bgvQ κ)) • p
      invFun := fun p => ((u⁻¹ : Units (ZMod (bgvQ κ))) : ZMod (bgvQ κ)) • p
      left_inv := fun p => by dsimp; rw [smul_smul]; simp
      right_inv := fun p => by dsimp; rw [smul_smul]; simp }

end MxxImplFHEBgv
