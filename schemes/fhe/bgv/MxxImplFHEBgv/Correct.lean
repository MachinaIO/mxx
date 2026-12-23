import MxxImplFHEBgv.Machines
import SigabaNeoDSL.Vocab.Lemmas

/-!
`BgvFHE.Correct` covers one gate on two fresh high-level inputs (`isLow = false`).
All gates, including addition and subtraction, switch both outputs to the low level
(`isLow = true`). Multiplication depth is one. The evaluator reads high-width limbs
unconditionally after skipping the tag, so low or mixed inputs are outside its contract.

# Exact Homomorphic Correctness of Leveled RNS-BGV (`MxxImplFHEBgv.Correct`)

Proves `Pr[PublicKeyFHE.EvalError] = 0 ≤ 0` for all `κ : ℕ` and all binary gates
`{add, sub, mul}` over `R_3 = ℤ_3[X]/(X^N + 1)` by combining:
1. Worst-case deterministic norm bounds (`‖s‖_∞ ≤ 1`, `‖u‖_∞ ≤ 1`, `‖e‖_∞ ≤ η < N`) for every
   coin sequence `r`.
2. `Algebra.{bgv_fresh_phase, bgv_relin_phase, bgv_modSwitch_phase, centeredPolyLift_redPoly}`.
3. `SigabaNeo.DSL.PrLe.of_forall_inputs`.
-/

namespace MxxImplFHEBgv

open MxxFHEPrimitive SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices LatticeIR Cslib

private theorem neZero_pow2 (k : ℕ) : NeZero (2 ^ k) := ⟨by positivity⟩
local instance (κ : ℕ) : NeZero (bgvQ κ) := neZero_pow2 (bgvWQ κ)
local instance (κ : ℕ) : NeZero (bgvQLow κ) := neZero_pow2 (bgvWLow κ)
local instance (κ : ℕ) : NeZero (bgvQP κ) := neZero_pow2 (bgvWQP κ)

/-! ## 1. Parameter inequalities (hold for ALL `κ : ℕ`) -/

theorem bgvN_ge_two (κ : ℕ) : 2 ≤ bgvN κ := by
  unfold bgvN
  have h1 : 1 ≤ Nat.size (κ + 1) := Nat.size_pos.mpr (Nat.succ_pos κ)
  exact le_trans (by decide : 2 ≤ 2 ^ 1) (Nat.pow_le_pow_right (by decide) h1)

theorem bgvEta_lt_bgvN (κ : ℕ) : bgvEta κ < bgvN κ := by
  unfold bgvEta bgvN
  exact Nat.lt_size_self (κ + 1)

theorem bgvSize_le_bgvN (κ : ℕ) : Nat.size (κ + 1) ≤ bgvN κ := by
  unfold bgvN
  exact le_of_lt Nat.lt_two_pow_self

theorem bgvWQ_le_mul_N (κ : ℕ) : bgvWQ κ ≤ 56 * bgvN κ := by
  unfold bgvWQ bgvQHalf bgvLowHalf bgvDropHalf
  have hN := bgvN_ge_two κ
  have hs := bgvSize_le_bgvN κ
  omega

theorem bgvP_eq_mul_pow (κ : ℕ) : bgvP κ = 2 ^ 16 * (bgvN κ) ^ 6 := by
  unfold bgvP bgvWP bgvPHalf bgvN
  rw [← pow_mul, ← pow_add]
  congr 1; ring

theorem bgvQDrop_eq_mul_pow (κ : ℕ) : bgvQDrop κ = 2 ^ 20 * (bgvN κ) ^ 8 := by
  unfold bgvQDrop bgvWDrop bgvDropHalf bgvN
  rw [← pow_mul, ← pow_add]
  congr 1; ring

theorem bgvQLow_eq_mul_pow (κ : ℕ) : bgvQLow κ = 2 ^ 20 * (bgvN κ) ^ 8 := by
  unfold bgvQLow bgvWLow bgvLowHalf bgvN
  rw [← pow_mul, ← pow_add]
  congr 1; ring

theorem bgvQDrop_eq_four_pow (κ : ℕ) : bgvQDrop κ = 4 ^ bgvDropHalf κ := by
  unfold bgvQDrop bgvWDrop
  rw [pow_mul]; rfl

theorem bgvP_eq_four_pow (κ : ℕ) : bgvP κ = 4 ^ bgvPHalf κ := by
  unfold bgvP bgvWP
  rw [pow_mul]; rfl

theorem bgvWQ_eq_add (κ : ℕ) : bgvWQ κ = bgvWLow κ + 2 * bgvDropHalf κ := by
  unfold bgvWQ bgvWLow bgvQHalf; ring

theorem bgvWQP_eq_add (κ : ℕ) : bgvWQP κ = bgvWQ κ + 2 * bgvPHalf κ := by
  unfold bgvWQP bgvWP; rfl

/-! ## 2. Integer CBD polynomial extraction and norm bound -/

/-- Exact integer polynomial produced by `sampleCbdList N η q bits` prior to reduction mod `q`. -/
def cbdPolyInt (N η : ℕ) (bits : List Bool) : Negacyclic ℤ N :=
  Negacyclic.ofCoeffs fun i =>
    (((BitString.listRow (2 * η) i.val bits).take η).count true : ℤ) -
    ((((BitString.listRow (2 * η) i.val bits).drop η).take η).count true : ℤ)

theorem polyNorm_cbdPolyInt_le (N η : ℕ) (bits : List Bool) :
    polyNorm (cbdPolyInt N η bits) ≤ η := by
  rw [polyNorm_le_iff]
  intro i
  simp only [cbdPolyInt, Negacyclic.coeffs_ofCoeffs]
  have h1 : ((BitString.listRow (2 * η) i.val bits).take η).count true ≤ η :=
    (List.count_le_length).trans (List.length_take_le _ _)
  have h2 : (((BitString.listRow (2 * η) i.val bits).drop η).take η).count true ≤ η :=
    (List.count_le_length).trans (List.length_take_le _ _)
  omega

private theorem zmod_natCast_toNat {q : ℕ} {z : ℤ} (hz : 0 ≤ z) :
    ((z.toNat : ℕ) : ZMod q) = (z : ZMod q) := by
  lift z to ℕ using hz
  simp

private theorem list_range_eq_map_finRange (n : ℕ) :
    List.range n = (List.finRange n).map Fin.val :=
  List.ext_getElem (by simp) (by intro i _ _; simp)

theorem polyOfList_sampleCbdList {N η q : ℕ} [NeZero q] (bits : List Bool) :
    polyOfList N q (sampleCbdList N η q bits) = redPoly q N (cbdPolyInt N η bits) := by
  ext i
  simp only [polyOfList, sampleCbdList, redPoly_coeffs, cbdPolyInt, Negacyclic.coeffs_ofCoeffs]
  have hi : i.val < ((BitString.listRows N (2 * η) bits).map (cbdCoeff η q)).length := by
    simp [i.isLt]
  rw [List.getD_eq_getElem _ _ hi, List.getElem_map]
  simp only [BitString.listRows, List.getElem_map, List.getElem_range, cbdCoeff]
  have hqpos : (0 : ℤ) < (q : ℤ) := Nat.cast_pos.mpr (NeZero.pos q)
  have hnn : (0 : ℤ) ≤
      (((BitString.listRow (2 * η) i.val bits).take η).count true -
        (((BitString.listRow (2 * η) i.val bits).drop η).take η).count true) % (q : ℤ) :=
    Int.emod_nonneg _ hqpos.ne'
  convert (zmod_natCast_toNat (q := q) hnn).trans (ZMod.intCast_mod _ q) using 1

theorem length_sampleCbdList (count η q : ℕ) (bits : List Bool) :
    (sampleCbdList count η q bits).length = count := by
  simp [sampleCbdList]

theorem mem_sampleCbdList_lt {count η q : ℕ} (hq : 0 < q) (bits : List Bool) {x : ℕ}
    (hx : x ∈ sampleCbdList count η q bits) : x < q := by
  obtain ⟨r, _, rfl⟩ := List.mem_map.mp hx
  simp only [cbdCoeff]
  have hqpos : (0 : ℤ) < (q : ℤ) := Nat.cast_pos.mpr hq
  have hlt := Int.emod_lt_of_pos
    (((r.take η).count true : ℤ) - (((r.drop η).take η).count true : ℤ)) hqpos
  have hnn := Int.emod_nonneg
    (((r.take η).count true : ℤ) - (((r.drop η).take η).count true : ℤ)) hqpos.ne'
  omega

/-- Chunking a `sampleCbdList (rows * N)` at row `r < rows` matches `cbdPolyInt` on the shifted slice. -/
theorem polyOfList_chunkPolys_sampleCbdList {rows N η q : ℕ} [NeZero q] (bits : List Bool)
    {r : ℕ} (hr : r < rows) :
    ∃ eInt : Negacyclic ℤ N,
      polyNorm eInt ≤ η ∧
      polyOfList N q ((chunkPolys rows N (sampleCbdList (rows * N) η q bits)).getD r []) =
        redPoly q N eInt := by
  refine ⟨Negacyclic.ofCoeffs fun i =>
      (((BitString.listRow (2 * η) (r * N + i.val) bits).take η).count true : ℤ) -
      ((((BitString.listRow (2 * η) (r * N + i.val) bits).drop η).take η).count true : ℤ),
    ?_, ?_⟩
  · rw [polyNorm_le_iff]; intro i; simp only [Negacyclic.coeffs_ofCoeffs]
    have h1 : ((BitString.listRow (2 * η) (r * N + i.val) bits).take η).count true ≤ η :=
      (List.count_le_length).trans (List.length_take_le _ _)
    have h2 : (((BitString.listRow (2 * η) (r * N + i.val) bits).drop η).take η).count true ≤ η :=
      (List.count_le_length).trans (List.length_take_le _ _)
    omega
  · ext i
    simp only [polyOfList, chunkPolys, redPoly_coeffs, Negacyclic.coeffs_ofCoeffs]
    have hr' : r < ((List.range rows).map fun r => ((sampleCbdList (rows * N) η q bits).drop (r * N)).take N).length := by
      simp [hr]
    rw [List.getD_eq_getElem _ _ hr', List.getElem_map, List.getElem_range]
    have hlen_sub : r * N + i.val < rows * N := by
      have hi := i.isLt
      calc r * N + i.val < r * N + N := by omega
        _ = (r + 1) * N := by ring
        _ ≤ rows * N := Nat.mul_le_mul_right N (by omega)
    have htake_len : i.val < (((sampleCbdList (rows * N) η q bits).drop (r * N)).take N).length := by
      rw [List.length_take, List.length_drop, length_sampleCbdList]
      omega
    rw [List.getD_eq_getElem _ _ htake_len, List.getElem_take, List.getElem_drop]
    simp only [sampleCbdList, List.getElem_map, BitString.listRows, List.getElem_range, cbdCoeff]
    have hqpos : (0 : ℤ) < (q : ℤ) := Nat.cast_pos.mpr (NeZero.pos q)
    have hnn : (0 : ℤ) ≤
        (((BitString.listRow (2 * η) (r * N + i.val) bits).take η).count true -
          (((BitString.listRow (2 * η) (r * N + i.val) bits).drop η).take η).count true) % (q : ℤ) :=
      Int.emod_nonneg _ hqpos.ne'
    convert (zmod_natCast_toNat (q := q) hnn).trans (ZMod.intCast_mod _ q) using 1

/-- `modList q` on a list of length `N` corresponds to `ZMod.castHom` (`q ∣ Q`). -/
theorem polyOfList_modList {N q Q : ℕ} [NeZero q] [NeZero Q] (hdvd : q ∣ Q) (xs : List ℕ)
    (hlen : xs.length = N) (_hlt : ∀ x ∈ xs, x < Q) :
    polyOfList N q (modList q xs) =
      mapNegacyclic (ZMod.castHom hdvd (ZMod q)) (polyOfList N Q xs) := by
  ext i
  simp only [polyOfList, modList, mapNegacyclic, RingHom.coe_mk, MonoidHom.coe_mk, OneHom.coe_mk,
    Negacyclic.coeffs_ofCoeffs]
  have hi : i.val < (xs.map (· % q)).length := by simp [hlen, i.isLt]
  have hi' : i.val < xs.length := by rw [hlen]; exact i.isLt
  rw [List.getD_eq_getElem _ _ hi, List.getElem_map, List.getD_eq_getElem _ _ hi',
    ZMod.natCast_mod, map_natCast]

private theorem smul_nat_negacyclic {N q : ℕ} [NeZero q] (c : ℕ) (p : Negacyclic (ZMod q) N) :
    ((c : ZMod q) • p) = ((c : ℕ) : Negacyclic (ZMod q) N) * p := by
  induction c with
  | zero => simp
  | succ n ih => rw [Nat.cast_succ, add_smul, one_smul, Nat.cast_succ, add_mul, one_mul, ih]

private theorem smul_three_negacyclic {N q : ℕ} [NeZero q] (p : Negacyclic (ZMod q) N) :
    ((3 : ZMod q) • p) = (3 : Negacyclic (ZMod q) N) * p := by
  simpa using smul_nat_negacyclic 3 p

theorem length_modList (q : ℕ) (xs : List ℕ) : (modList q xs).length = xs.length := by
  simp [modList]

theorem mem_modList_lt {q : ℕ} (hq : 0 < q) (xs : List ℕ) {x : ℕ} (hx : x ∈ modList q xs) : x < q := by
  obtain ⟨y, _, rfl⟩ := List.mem_map.mp hx
  exact Nat.mod_lt y hq

private theorem chunkPolys_getD_length {rows N : ℕ} {xs : List ℕ} (hxs : xs.length = rows * N)
    {r : ℕ} (hr : r < rows) :
    ((chunkPolys rows N xs).getD r []).length = N := by
  have hr' : r < (chunkPolys rows N xs).length := by simp [chunkPolys, hr]
  rw [List.getD_eq_getElem _ _ hr']
  simp only [chunkPolys, List.getElem_map, List.getElem_range, List.length_take, List.length_drop, hxs]
  have : (r + 1) * N ≤ rows * N := Nat.mul_le_mul_right N (by omega)
  rw [Nat.add_mul, one_mul] at this
  omega

private theorem chunkPolys_getD_mem_lt {rows N q : ℕ} {xs : List ℕ} (hxs : ∀ x ∈ xs, x < q)
    {r : ℕ} (hr : r < rows) {x : ℕ} (hx : x ∈ (chunkPolys rows N xs).getD r []) : x < q := by
  have hr' : r < (chunkPolys rows N xs).length := by simp [chunkPolys, hr]
  rw [List.getD_eq_getElem _ _ hr'] at hx
  simp only [chunkPolys, List.getElem_map, List.getElem_range] at hx
  exact hxs x (List.mem_of_mem_drop (List.mem_of_mem_take hx))

private theorem listOfPoly_polyOfList_eq {N q : ℕ} [NeZero q] (xs : List ℕ)
    (hlen : xs.length = N) (hlt : ∀ x ∈ xs, x < q) :
    listOfPoly (polyOfList N q xs) = xs :=
  listOfPoly_polyOfList xs hlen hlt

private theorem flatMap_congr_fun {α β : Type*} (l : List α) {f g : α → List β}
    (h : ∀ a, f a = g a) : l.flatMap f = l.flatMap g := by
  rw [funext h]

/-! ## 3. Per-algorithm algebraic invariants (`KeyGen`, `Enc`, `Eval`, `Dec`) -/

private theorem keyGen_bits_core (κ : ℕ)
    (sQP : List ℕ) (aRows eRows rk1Rows : List (List ℕ))
    (hs_len : sQP.length = bgvN κ) (hs_lt : ∀ x ∈ sQP, x < bgvQP κ)
    (ha_len : ∀ j, j < 1 + bgvWQ κ → (aRows.getD j []).length = bgvN κ)
    (ha_lt : ∀ j, j < 1 + bgvWQ κ → ∀ x ∈ aRows.getD j [], x < bgvQP κ)
    (hrk1_len : rk1Rows.length = bgvWQ κ)
    (hrk1_elem_len : ∀ j, j < bgvWQ κ → (rk1Rows.getD j []).length = bgvN κ)
    (hrk1_elem_lt : ∀ j, j < bgvWQ κ → ∀ x ∈ rk1Rows.getD j [], x < bgvQP κ) :
    let a0 := aRows.getD 0 []
    let e0 := eRows.getD 0 []
    let b0 := polyAddList (bgvN κ) (bgvQP κ) (polyMulList (bgvN κ) (bgvQP κ) sQP a0)
      (polyScaleList (bgvN κ) (bgvQP κ) 3 e0)
    let pk : BgvPK κ := ⟨polyOfList (bgvN κ) (bgvQ κ) (modList (bgvQ κ) a0),
      polyOfList (bgvN κ) (bgvQ κ) (modList (bgvQ κ) b0)⟩
    let sk : BgvSK κ := ⟨polyOfList (bgvN κ) (bgvQ κ) (modList (bgvQ κ) sQP)⟩
    let evk : BgvEvk κ :=
      ⟨fun j => polyOfList (bgvN κ) (bgvQP κ) (aRows.getD (j.val + 1) []),
       fun j => polyOfList (bgvN κ) (bgvQP κ) (rk1Rows.getD j.val [])⟩
    fixedNatList (bgvWQ κ) (modList (bgvQ κ) a0 ++ modList (bgvQ κ) b0) = bits pk ∧
    fixedNatList (bgvWQ κ) (modList (bgvQ κ) sQP) = bits sk ∧
    fixedNatList (bgvWQP κ)
      (((List.range (bgvWQ κ)).map fun j => aRows.getD (j + 1) []).flatten ++
        rk1Rows.flatten) = bits evk := by
  intro a0 e0 b0 pk sk evk
  have hQ_pos : 0 < bgvQ κ := by unfold bgvQ; positivity
  have ha0_len : a0.length = bgvN κ := ha_len 0 (by omega)
  have hb0_len : b0.length = bgvN κ := length_polyAddList (bgvN κ) (bgvQP κ) _ _
  refine ⟨?_, ?_, ?_⟩
  · change fixedNatList (bgvWQ κ) (modList (bgvQ κ) a0 ++ modList (bgvQ κ) b0) =
      fixedNatList (bgvWQ κ) (listOfPoly pk.a ++ listOfPoly pk.b)
    congr 1; congr 1
    · exact (listOfPoly_polyOfList_eq _ (by rw [length_modList, ha0_len])
        (fun x hx => mem_modList_lt hQ_pos _ hx)).symm
    · exact (listOfPoly_polyOfList_eq _ (by rw [length_modList, hb0_len])
        (fun x hx => mem_modList_lt hQ_pos _ hx)).symm
  · change fixedNatList (bgvWQ κ) (modList (bgvQ κ) sQP) = fixedNatList (bgvWQ κ) (listOfPoly sk.s)
    congr 1
    exact (listOfPoly_polyOfList_eq _ (by rw [length_modList, hs_len])
      (fun x hx => mem_modList_lt hQ_pos _ hx)).symm
  · change fixedNatList (bgvWQP κ) (((List.range (bgvWQ κ)).map fun j => aRows.getD (j + 1) []).flatten ++
      rk1Rows.flatten) = fixedNatList (bgvWQP κ) (evkCoeffs evk)
    congr 1; unfold evkCoeffs; congr 1
    · rw [List.flatten_eq_flatMap]
      have h1 : ((List.range (bgvWQ κ)).map fun j => aRows.getD (j + 1) []).flatMap id =
          (List.finRange (bgvWQ κ)).flatMap fun j => aRows.getD (j.val + 1) [] := by
        rw [List.flatMap_map, list_range_eq_map_finRange (bgvWQ κ), List.flatMap_map]
        rfl
      rw [h1]
      apply flatMap_congr_fun
      intro j
      exact (listOfPoly_polyOfList_eq _ (ha_len (j.val + 1) (by omega))
        (ha_lt (j.val + 1) (by omega))).symm
    · rw [List.flatten_eq_flatMap]
      have h1 : rk1Rows.flatMap id =
          (List.finRange (bgvWQ κ)).flatMap fun j => rk1Rows.getD j.val [] := by
        have heq : rk1Rows =
            (List.finRange (bgvWQ κ)).map fun j => rk1Rows.getD j.val [] := by
          apply List.ext_getElem (by simp [hrk1_len])
          intro i hi1 _
          simp only [List.getElem_map, List.getElem_finRange]
          exact (List.getD_eq_getElem _ _ hi1).symm
        conv_lhs => rw [heq]
        rw [List.flatMap_map]; rfl
      rw [h1]
      apply flatMap_congr_fun
      intro j
      exact (listOfPoly_polyOfList_eq _ (hrk1_elem_len j.val j.isLt)
        (hrk1_elem_lt j.val j.isLt)).symm

private theorem keyGen_evk_rk1 (κ : ℕ) (sQP : List ℕ) (aRows eRows : List (List ℕ))
    (sInt : Negacyclic ℤ (bgvN κ)) (erkInt : Fin (bgvWQ κ) → Negacyclic ℤ (bgvN κ))
    (hs_redQP : polyOfList (bgvN κ) (bgvQP κ) sQP = redPoly (bgvQP κ) (bgvN κ) sInt)
    (herk_red : ∀ j : Fin (bgvWQ κ),
      polyOfList (bgvN κ) (bgvQP κ) (eRows.getD (j.val + 1) []) = redPoly (bgvQP κ) (bgvN κ) (erkInt j))
    (j : Fin (bgvWQ κ)) :
    polyOfList (bgvN κ) (bgvQP κ) ((kgRk1Rows κ sQP aRows eRows).getD j.val []) =
      redPoly (bgvQP κ) (bgvN κ) sInt * polyOfList (bgvN κ) (bgvQP κ) (aRows.getD (j.val + 1) []) +
        (3 : Negacyclic (ZMod (bgvQP κ)) (bgvN κ)) * redPoly (bgvQP κ) (bgvN κ) (erkInt j) +
        ((bgvP κ * 2 ^ j.val : ℕ) : Negacyclic (ZMod (bgvQP κ)) (bgvN κ)) *
          redPoly (bgvQP κ) (bgvN κ) (sInt * sInt) := by
  have hj : j.val < (kgRk1Rows κ sQP aRows eRows).length := by simp [kgRk1Rows, j.isLt]
  rw [List.getD_eq_getElem _ _ hj]
  simp only [kgRk1Rows, List.getElem_map, List.getElem_range, polyOfList_polyAddList,
    polyOfList_polyMulList, polyOfList_polyScaleList, hs_redQP, herk_red j, map_mul,
    smul_nat_negacyclic, smul_three_negacyclic, Nat.cast_ofNat]

/-- Exact structural invariant of every `(pk, sk, evk)` output by `keyGenFn` on ANY coin string `r`. -/
theorem keyGenFn_spec (κ : ℕ) (r : List Bool) :
    ∃ (pk : BgvPK κ) (sk : BgvSK κ) (evk : BgvEvk κ)
      (sInt e0Int : Negacyclic ℤ (bgvN κ))
      (erkInt : Fin (bgvWQ κ) → Negacyclic ℤ (bgvN κ)),
      keyGenFn [bits (unary κ)] r = [bits pk, bits sk, bits evk] ∧
      polyNorm sInt ≤ 1 ∧
      polyNorm e0Int ≤ bgvEta κ ∧
      (∀ j : Fin (bgvWQ κ), polyNorm (erkInt j) ≤ bgvEta κ) ∧
      pk.b = redPoly (bgvQ κ) (bgvN κ) sInt * pk.a +
        (3 : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) * redPoly (bgvQ κ) (bgvN κ) e0Int ∧
      sk.s = redPoly (bgvQ κ) (bgvN κ) sInt ∧
      (∀ j : Fin (bgvWQ κ),
        evk.rk1 j = redPoly (bgvQP κ) (bgvN κ) sInt * evk.rk0 j +
          (3 : Negacyclic (ZMod (bgvQP κ)) (bgvN κ)) * redPoly (bgvQP κ) (bgvN κ) (erkInt j) +
          ((bgvP κ * 2 ^ j.val : ℕ) : Negacyclic (ZMod (bgvQP κ)) (bgvN κ)) *
            redPoly (bgvQP κ) (bgvN κ) (sInt * sInt)) := by
  have hQ_pos : 0 < bgvQ κ := by unfold bgvQ; positivity
  have hQP_pos : 0 < bgvQP κ := by unfold bgvQP; positivity
  let sQP := kgSecretQP κ r
  let aRows := kgARows κ r
  let eRows := kgERows κ r
  let a0 := aRows.getD 0 []
  let e0 := eRows.getD 0 []
  let b0 := polyAddList (bgvN κ) (bgvQP κ) (polyMulList (bgvN κ) (bgvQP κ) sQP a0)
    (polyScaleList (bgvN κ) (bgvQP κ) 3 e0)
  let sInt := cbdPolyInt (bgvN κ) 1 (r.take (bgvN κ * 2))
  have hs_norm : polyNorm sInt ≤ 1 := polyNorm_cbdPolyInt_le (bgvN κ) 1 _
  have hs_redQP : polyOfList (bgvN κ) (bgvQP κ) sQP = redPoly (bgvQP κ) (bgvN κ) sInt :=
    polyOfList_sampleCbdList _
  have hs_len : sQP.length = bgvN κ := length_sampleCbdList _ _ _ _
  have hs_lt : ∀ x ∈ sQP, x < bgvQP κ := fun x hx => mem_sampleCbdList_lt hQP_pos _ hx
  have haFlat_len : (decodeFixedNatList ((1 + bgvWQ κ) * bgvN κ) (bgvWQP κ)
      ((r.drop (bgvN κ * 2)).take ((1 + bgvWQ κ) * bgvN κ * bgvWQP κ))).length = (1 + bgvWQ κ) * bgvN κ :=
    length_decodeFixedNatList _ _ _
  have haFlat_lt : ∀ x ∈ decodeFixedNatList ((1 + bgvWQ κ) * bgvN κ) (bgvWQP κ)
      ((r.drop (bgvN κ * 2)).take ((1 + bgvWQ κ) * bgvN κ * bgvWQP κ)), x < bgvQP κ := by
    intro x hx
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hx
    have hrlen := BitString.length_of_mem_listRows hrow
    simpa [bgvQP, hrlen] using BitString.binaryValue_lt_two_pow row
  have ha_len : ∀ j, j < 1 + bgvWQ κ → (aRows.getD j []).length = bgvN κ :=
    fun j hj => chunkPolys_getD_length haFlat_len hj
  have ha_lt : ∀ j, j < 1 + bgvWQ κ → ∀ x ∈ aRows.getD j [], x < bgvQP κ :=
    fun j hj x hx => chunkPolys_getD_mem_lt haFlat_lt hj hx
  have ha0_len : a0.length = bgvN κ := ha_len 0 (by omega)
  have ha0_lt : ∀ x ∈ a0, x < bgvQP κ := ha_lt 0 (by omega)
  have hb0_len : b0.length = bgvN κ := length_polyAddList (bgvN κ) (bgvQP κ) _ _
  have hb0_lt : ∀ x ∈ b0, x < bgvQP κ := fun x hx => mem_polyAddList_lt hQP_pos _ _ hx
  obtain ⟨e0Int, he0_norm, he0_redQP⟩ :=
    polyOfList_chunkPolys_sampleCbdList (rows := 1 + bgvWQ κ) (N := bgvN κ) (η := bgvEta κ) (q := bgvQP κ)
      (((r.drop (bgvN κ * 2)).drop ((1 + bgvWQ κ) * bgvN κ * bgvWQP κ)).take
        ((1 + bgvWQ κ) * bgvN κ * (2 * bgvEta κ))) (r := 0) (by omega)
  have herk_exists : ∀ j : Fin (bgvWQ κ), ∃ eInt : Negacyclic ℤ (bgvN κ),
      polyNorm eInt ≤ bgvEta κ ∧
      polyOfList (bgvN κ) (bgvQP κ) (eRows.getD (j.val + 1) []) = redPoly (bgvQP κ) (bgvN κ) eInt := fun j =>
    polyOfList_chunkPolys_sampleCbdList (rows := 1 + bgvWQ κ) (N := bgvN κ) (η := bgvEta κ) (q := bgvQP κ)
      (((r.drop (bgvN κ * 2)).drop ((1 + bgvWQ κ) * bgvN κ * bgvWQP κ)).take
        ((1 + bgvWQ κ) * bgvN κ * (2 * bgvEta κ)))
      (r := j.val + 1) (by omega)
  let erkInt : Fin (bgvWQ κ) → Negacyclic ℤ (bgvN κ) := fun j => Classical.choose (herk_exists j)
  have herk_norm : ∀ j, polyNorm (erkInt j) ≤ bgvEta κ := fun j => (Classical.choose_spec (herk_exists j)).1
  have herk_red : ∀ j, polyOfList (bgvN κ) (bgvQP κ) (eRows.getD (j.val + 1) []) = redPoly (bgvQP κ) (bgvN κ) (erkInt j) :=
    fun j => (Classical.choose_spec (herk_exists j)).2
  let pk : BgvPK κ := ⟨polyOfList (bgvN κ) (bgvQ κ) (modList (bgvQ κ) a0),
    polyOfList (bgvN κ) (bgvQ κ) (modList (bgvQ κ) b0)⟩
  let sk : BgvSK κ := ⟨polyOfList (bgvN κ) (bgvQ κ) (modList (bgvQ κ) sQP)⟩
  let evk : BgvEvk κ :=
    ⟨fun j => polyOfList (bgvN κ) (bgvQP κ) (aRows.getD (j.val + 1) []),
     fun j => polyOfList (bgvN κ) (bgvQP κ) ((kgRk1Rows κ sQP aRows eRows).getD j.val [])⟩
  have hproj_red : ∀ p : Negacyclic ℤ (bgvN κ),
      projRingQP κ (redPoly (bgvQP κ) (bgvN κ) p) = redPoly (bgvQ κ) (bgvN κ) p := fun p => by
    ext i
    simp only [projRingQP, mapNegacyclic, projQP, RingHom.coe_mk, MonoidHom.coe_mk, OneHom.coe_mk,
      redPoly_coeffs, Negacyclic.coeffs_ofCoeffs, map_intCast]
  have hpk_b : pk.b = redPoly (bgvQ κ) (bgvN κ) sInt * pk.a +
      (3 : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) * redPoly (bgvQ κ) (bgvN κ) e0Int := by
    have hdvd : bgvQ κ ∣ bgvQP κ := by rw [bgvQP_eq_mul κ]; exact dvd_mul_right _ _
    have ha_proj : pk.a = projRingQP κ (polyOfList (bgvN κ) (bgvQP κ) a0) :=
      polyOfList_modList hdvd a0 ha0_len ha0_lt
    have hb_proj : pk.b = projRingQP κ (polyOfList (bgvN κ) (bgvQP κ) b0) :=
      polyOfList_modList hdvd b0 hb0_len hb0_lt
    rw [hb_proj, ha_proj]
    have he0_redQP' : polyOfList (bgvN κ) (bgvQP κ) e0 = redPoly (bgvQP κ) (bgvN κ) e0Int := he0_redQP
    have hb0_alg : polyOfList (bgvN κ) (bgvQP κ) b0 =
        redPoly (bgvQP κ) (bgvN κ) sInt * polyOfList (bgvN κ) (bgvQP κ) a0 +
          (3 : Negacyclic (ZMod (bgvQP κ)) (bgvN κ)) * redPoly (bgvQP κ) (bgvN κ) e0Int := by
      simp only [b0, polyOfList_polyAddList, polyOfList_polyMulList, polyOfList_polyScaleList,
        hs_redQP, he0_redQP', smul_three_negacyclic, Nat.cast_ofNat]
    rw [hb0_alg, map_add, map_mul, map_mul, map_ofNat, hproj_red, hproj_red]
  have hsk_s : sk.s = redPoly (bgvQ κ) (bgvN κ) sInt := by
    have hdvd : bgvQ κ ∣ bgvQP κ := by rw [bgvQP_eq_mul κ]; exact dvd_mul_right _ _
    rw [show sk.s = polyOfList (bgvN κ) (bgvQ κ) (modList (bgvQ κ) sQP) from rfl,
      polyOfList_modList hdvd sQP hs_len hs_lt, hs_redQP]
    exact hproj_red sInt
  have hevk_rk1 : ∀ j : Fin (bgvWQ κ),
      evk.rk1 j = redPoly (bgvQP κ) (bgvN κ) sInt * evk.rk0 j +
        (3 : Negacyclic (ZMod (bgvQP κ)) (bgvN κ)) * redPoly (bgvQP κ) (bgvN κ) (erkInt j) +
        ((bgvP κ * 2 ^ j.val : ℕ) : Negacyclic (ZMod (bgvQP κ)) (bgvN κ)) *
          redPoly (bgvQP κ) (bgvN κ) (sInt * sInt) :=
    fun j => keyGen_evk_rk1 κ sQP aRows eRows sInt erkInt hs_redQP herk_red j
  have hrk1_len : (kgRk1Rows κ sQP aRows eRows).length = bgvWQ κ := by simp [kgRk1Rows]
  have hrk1_elem_len : ∀ j, j < bgvWQ κ → ((kgRk1Rows κ sQP aRows eRows).getD j []).length = bgvN κ := by
    intro j hj
    rw [List.getD_eq_getElem _ _ (by rw [hrk1_len]; exact hj)]
    simp [kgRk1Rows]
  have hrk1_elem_lt : ∀ j, j < bgvWQ κ → ∀ x ∈ (kgRk1Rows κ sQP aRows eRows).getD j [], x < bgvQP κ := by
    intro j hj
    rw [List.getD_eq_getElem _ _ (by rw [hrk1_len]; exact hj)]
    simp only [kgRk1Rows, List.getElem_map, List.getElem_range]
    exact fun x hx => mem_polyAddList_lt hQP_pos _ _ hx
  obtain ⟨hpk_eq, hsk_eq, hevk_eq⟩ := keyGen_bits_core κ sQP aRows eRows (kgRk1Rows κ sQP aRows eRows)
    hs_len hs_lt ha_len ha_lt hrk1_len hrk1_elem_len hrk1_elem_lt
  refine ⟨pk, sk, evk, sInt, e0Int, erkInt, ?_, hs_norm, he0_norm, herk_norm, hpk_b, hsk_s, hevk_rk1⟩
  have hκ : ([bits (unary κ)].getD 0 []).length = κ := by simp [bits_unary]
  have hlist : ∀ {a₁ a₂ b₁ b₂ c₁ c₂ : Bits}, a₁ = a₂ → b₁ = b₂ → c₁ = c₂ →
      [a₁, b₁, c₁] = [a₂, b₂, c₂] := by
    rintro _ _ _ _ _ _ rfl rfl rfl; rfl
  unfold keyGenFn
  rw [hκ]
  exact hlist hpk_eq hsk_eq hevk_eq

/-- Exact phase & norm invariant of every fresh ciphertext output by `encFn` on ANY coin string `r`. -/
theorem encFn_spec (κ : ℕ) (pk : BgvPK κ) (μ : BgvPoly (bgvN κ)) (r : List Bool)
    (sInt e0Int : Negacyclic ℤ (bgvN κ))
    (hs : polyNorm sInt ≤ 1) (he0 : polyNorm e0Int ≤ bgvEta κ)
    (hpk : pk.b = redPoly (bgvQ κ) (bgvN κ) sInt * pk.a +
      (3 : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) * redPoly (bgvQ κ) (bgvN κ) e0Int) :
    ∃ (c0 c1 : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) (W : Negacyclic ℤ (bgvN κ)),
      encFn [bits (unary κ), bits pk, bits μ] r = [bits (BgvCT.fresh c0 c1)] ∧
      c1 - redPoly (bgvQ κ) (bgvN κ) sInt * c0 = redPoly (bgvQ κ) (bgvN κ) W ∧
      polyNorm W ≤ 10 * (bgvN κ) ^ 2 ∧
      redPoly 3 (bgvN κ) W = Negacyclic.ofCoeffs μ.coeffs := by
  have hQ_pos : 0 < bgvQ κ := by unfold bgvQ; positivity
  have hpk_dec : decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) (bits pk) = listOfPoly pk.a ++ listOfPoly pk.b := by
    have hlen : (listOfPoly pk.a ++ listOfPoly pk.b).length = 2 * bgvN κ := by simp; ring
    have hlt : ∀ x ∈ listOfPoly pk.a ++ listOfPoly pk.b, x < 2 ^ bgvWQ κ := by
      intro x hx; rcases List.mem_append.mp hx with hx | hx
      · exact mem_listOfPoly_lt pk.a hx
      · exact mem_listOfPoly_lt pk.b hx
    change decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) (fixedNatList (bgvWQ κ) (listOfPoly pk.a ++ listOfPoly pk.b)) = _
    simpa [hlen] using decodeFixedNatList_fixedNatList (w := bgvWQ κ) (listOfPoly pk.a ++ listOfPoly pk.b) hlt
  have htake_a : (decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) (bits pk)).take (bgvN κ) = listOfPoly pk.a := by
    rw [hpk_dec, List.take_left' (length_listOfPoly pk.a)]
  have htake_b : ((decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) (bits pk)).drop (bgvN κ)).take (bgvN κ) = listOfPoly pk.b := by
    rw [hpk_dec, List.drop_left' (length_listOfPoly pk.a), List.take_of_length_le (by simp)]
  let uInt := cbdPolyInt (bgvN κ) 1 (r.take (bgvN κ * 2))
  let e1Int := cbdPolyInt (bgvN κ) (bgvEta κ) ((r.drop (bgvN κ * 2)).take (bgvN κ * (2 * bgvEta κ)))
  let e2Int := cbdPolyInt (bgvN κ) (bgvEta κ)
    (((r.drop (bgvN κ * 2)).drop (bgvN κ * (2 * bgvEta κ))).take (bgvN κ * (2 * bgvEta κ)))
  let u := sampleCbdList (bgvN κ) 1 (bgvQ κ) (r.take (bgvN κ * 2))
  let e1 := sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ) ((r.drop (bgvN κ * 2)).take (bgvN κ * (2 * bgvEta κ)))
  let e2 := sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ)
    (((r.drop (bgvN κ * 2)).drop (bgvN κ * (2 * bgvEta κ))).take (bgvN κ * (2 * bgvEta κ)))
  let m := decodePlainLiftList (bgvN κ) (bgvQ κ) (bits μ)
  let c0L := polyAddList (bgvN κ) (bgvQ κ) (polyMulList (bgvN κ) (bgvQ κ) (listOfPoly pk.a) u)
    (polyScaleList (bgvN κ) (bgvQ κ) 3 e1)
  let c1L := polyAddList (bgvN κ) (bgvQ κ)
    (polyAddList (bgvN κ) (bgvQ κ) (polyMulList (bgvN κ) (bgvQ κ) (listOfPoly pk.b) u)
      (polyScaleList (bgvN κ) (bgvQ κ) 3 e2)) m
  let c0 := polyOfList (bgvN κ) (bgvQ κ) c0L
  let c1 := polyOfList (bgvN κ) (bgvQ κ) c1L
  let W : Negacyclic ℤ (bgvN κ) := (3 : Negacyclic ℤ (bgvN κ)) * (e0Int * uInt + e2Int - sInt * e1Int) + liftPlain μ
  have hc0_alg : c0 = pk.a * redPoly (bgvQ κ) (bgvN κ) uInt +
      (3 : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) * redPoly (bgvQ κ) (bgvN κ) e1Int := by
      simp only [c0, c0L, u, e1, uInt, e1Int, polyOfList_polyAddList, polyOfList_polyMulList, polyOfList_polyScaleList,
        polyOfList_listOfPoly, polyOfList_sampleCbdList, smul_nat_negacyclic, smul_three_negacyclic,
        Nat.cast_ofNat]
  have hc1_alg : c1 = pk.b * redPoly (bgvQ κ) (bgvN κ) uInt +
      (3 : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) * redPoly (bgvQ κ) (bgvN κ) e2Int +
      redPoly (bgvQ κ) (bgvN κ) (liftPlain μ) := by
    simp only [c1, c1L, u, e2, uInt, e2Int, m, polyOfList_polyAddList, polyOfList_polyMulList, polyOfList_polyScaleList,
      polyOfList_listOfPoly, polyOfList_sampleCbdList, smul_nat_negacyclic, smul_three_negacyclic,
      Nat.cast_ofNat, polyOfList_decodePlainLiftList (show 1 ≤ bgvQ κ from hQ_pos) μ]
  have hphase : c1 - redPoly (bgvQ κ) (bgvN κ) sInt * c0 = redPoly (bgvQ κ) (bgvN κ) W := by
    rw [hc0_alg, hc1_alg, hpk]
    exact bgv_fresh_phase pk.a sInt e0Int uInt e1Int e2Int (liftPlain μ)
  have hW_norm : polyNorm W ≤ 10 * (bgvN κ) ^ 2 := by
    have hu := polyNorm_cbdPolyInt_le (bgvN κ) 1 (r.take (bgvN κ * 2))
    have he1 := polyNorm_cbdPolyInt_le (bgvN κ) (bgvEta κ) ((r.drop (bgvN κ * 2)).take (bgvN κ * (2 * bgvEta κ)))
    have he2 := polyNorm_cbdPolyInt_le (bgvN κ) (bgvEta κ)
      (((r.drop (bgvN κ * 2)).drop (bgvN κ * (2 * bgvEta κ))).take (bgvN κ * (2 * bgvEta κ)))
    have hm_n := polyNorm_liftPlain μ
    have hηN : bgvEta κ < bgvN κ := bgvEta_lt_bgvN κ
    have hN2 : 2 ≤ bgvN κ := bgvN_ge_two κ
    have h1 : polyNorm (e0Int * uInt) ≤ (bgvN κ) ^ 2 := by
      have := polyNorm_mul_le e0Int uInt
      have hmul : bgvN κ * polyNorm e0Int * polyNorm uInt ≤ bgvN κ * bgvN κ * 1 :=
        Nat.mul_le_mul (Nat.mul_le_mul_left (bgvN κ) (le_of_lt (lt_of_le_of_lt he0 hηN))) hu
      nlinarith
    have h2 : polyNorm (sInt * e1Int) ≤ (bgvN κ) ^ 2 := by
      have := polyNorm_mul_le sInt e1Int
      have hmul : bgvN κ * polyNorm sInt * polyNorm e1Int ≤ bgvN κ * 1 * bgvN κ :=
        Nat.mul_le_mul (Nat.mul_le_mul_left (bgvN κ) hs) (le_of_lt (lt_of_le_of_lt he1 hηN))
      nlinarith
    have hinner : polyNorm (e0Int * uInt + e2Int - sInt * e1Int) ≤ 3 * (bgvN κ) ^ 2 := by
      have ha := (polyNorm_sub_le (e0Int * uInt + e2Int) (sInt * e1Int)).trans
        (Nat.add_le_add ((polyNorm_add_le (e0Int * uInt) e2Int).trans (Nat.add_le_add h1 (by omega))) h2)
      nlinarith
    have h3 : polyNorm ((3 : Negacyclic ℤ (bgvN κ)) * (e0Int * uInt + e2Int - sInt * e1Int)) ≤
        3 * polyNorm (e0Int * uInt + e2Int - sInt * e1Int) :=
      polyNorm_intCast_mul_le (3 : ℤ) (e0Int * uInt + e2Int - sInt * e1Int)
    have hW : polyNorm W ≤ 3 * (3 * (bgvN κ) ^ 2) + 1 :=
      (polyNorm_add_le _ _).trans (Nat.add_le_add (h3.trans (Nat.mul_le_mul_left 3 hinner)) hm_n)
    have hN2_sq : 1 ≤ (bgvN κ) ^ 2 := Nat.one_le_pow 2 (bgvN κ) (by omega)
    omega
  have hW_mod3 : redPoly 3 (bgvN κ) W = Negacyclic.ofCoeffs μ.coeffs := by
    have h30 : (3 : Negacyclic (ZMod 3) (bgvN κ)) = 0 := by
      ext i; rw [Negacyclic.coeffs_ofNat]; by_cases hi : i.val = 0 <;> simp [hi]; decide
    simp only [W, map_add, map_mul, map_ofNat, h30, zero_mul, zero_add, redPoly_liftPlain]
  refine ⟨c0, c1, W, ?_, hphase, hW_norm, hW_mod3⟩
  have hκ : ([bits (unary κ), bits pk, bits μ].getD 0 []).length = κ := by simp [bits_unary]
  dsimp only [encFn]
  rw [hκ]
  simp only [List.getD_cons_zero, List.getD_cons_succ, htake_a, htake_b]
  change [false :: fixedNatList (bgvWQ κ) (c0L ++ c1L)] =
    [false :: fixedNatList (bgvWQ κ) (listOfPoly c0 ++ listOfPoly c1)]
  congr 1; congr 1; congr 1; congr 1
  · exact (listOfPoly_polyOfList_eq c0L (length_polyAddList (bgvN κ) (bgvQ κ) _ _)
      (fun x hx => mem_polyAddList_lt hQ_pos _ _ hx)).symm
  · exact (listOfPoly_polyOfList_eq c1L (length_polyAddList (bgvN κ) (bgvQ κ) _ _)
      (fun x hx => mem_polyAddList_lt hQ_pos _ _ hx)).symm

private theorem polyNorm_sum_le {N : ℕ} {ι : Type*} (s : Finset ι) (f : ι → Negacyclic ℤ N) :
    polyNorm (s.sum f) ≤ s.sum (fun j => polyNorm (f j)) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [polyNorm]
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    exact (polyNorm_add_le _ _).trans (Nat.add_le_add_left ih _)

private theorem bgv_relin_list_phase {N wQ p Q QP B : ℕ} [NeZero Q] [NeZero QP]
    (hQ : Q = 2 ^ wQ) (hQP : QP = 2 ^ (wQ + 2 * p))
    (sInt : Negacyclic ℤ N) (erkInt : Fin wQ → Negacyclic ℤ N)
    (rk0 rk1 : Fin wQ → Negacyclic (ZMod QP) N)
    (d0 : Negacyclic (ZMod Q) N)
    (hrk : ∀ j : Fin wQ,
      rk1 j = redPoly QP N sInt * rk0 j +
        (3 : Negacyclic (ZMod QP) N) * redPoly QP N (erkInt j) +
        ((4 ^ p * 2 ^ j.val : ℕ) : Negacyclic (ZMod QP) N) *
          redPoly QP N (sInt * sInt))
    (hs : polyNorm sInt ≤ 1)
    (herk : ∀ j, polyNorm (erkInt j) ≤ B)
    (hB : wQ * (N * B) ≤ 4 ^ p)
    (hN_ge : 2 ≤ N) :
    let digits := bitDecompList N wQ (listOfPoly d0)
    let rk0F := (List.finRange wQ).flatMap fun k => listOfPoly (rk0 k)
    let rk1F := (List.finRange wQ).flatMap fun k => listOfPoly (rk1 k)
    let k0L := bgvModDownList wQ p (polySumList N QP ((List.range wQ).map fun j =>
      polyMulList N QP ((rk0F.drop (j * N)).take N) (digits.getD j [])))
    let k1L := bgvModDownList wQ p (polySumList N QP ((List.range wQ).map fun j =>
      polyMulList N QP ((rk1F.drop (j * N)).take N) (digits.getD j [])))
    ∃ X : Negacyclic ℤ N,
      polyNorm X ≤ 2 * N ∧
      polyOfList N Q k1L - redPoly Q N sInt * polyOfList N Q k0L =
        redPoly Q N (sInt * sInt) * d0 +
          (3 : Negacyclic (ZMod Q) N) * redPoly Q N X := by
  subst hQ; subst hQP
  intro digits rk0F rk1F k0L k1L
  have hsum_bd : polyNorm (Finset.univ.sum fun j : Fin wQ => erkInt j * bitDecomp wQ d0 j) ≤ 4 ^ p := by
    calc polyNorm (Finset.univ.sum fun j : Fin wQ => erkInt j * bitDecomp wQ d0 j)
        ≤ Finset.univ.sum fun j : Fin wQ => polyNorm (erkInt j * bitDecomp wQ d0 j) := polyNorm_sum_le _ _
      _ ≤ Finset.univ.sum fun _ : Fin wQ => N * B := by
          refine Finset.sum_le_sum fun j _ => ?_
          calc polyNorm (erkInt j * bitDecomp wQ d0 j)
              ≤ N * polyNorm (erkInt j) * polyNorm (bitDecomp wQ d0 j) := polyNorm_mul_le _ _
            _ ≤ N * B * 1 := Nat.mul_le_mul (Nat.mul_le_mul_left N (herk j)) (polyNorm_bitDecomp wQ d0 j)
            _ = N * B := by ring
      _ = wQ * (N * B) := by simp
      _ ≤ 4 ^ p := hB
  have hQP_pos : 0 < 2 ^ (wQ + 2 * p) := by positivity
  have hrk_slice : ∀ (F : Fin wQ → Negacyclic (ZMod (2 ^ (wQ + 2 * p))) N) (j : Fin wQ),
      ((((List.finRange wQ).flatMap fun k => listOfPoly (F k)).drop (j.val * N)).take N) = listOfPoly (F j) := by
    intro F j
    have hsplit : ∀ (l : List (Fin wQ)) (idx : ℕ) (hidx : idx < l.length),
        ((l.flatMap fun k => listOfPoly (F k)).drop (idx * N)).take N = listOfPoly (F l[idx]) := by
      intro l; induction l with
      | nil => intro _ hidx; simp at hidx
      | cons a as ih =>
        intro idx hidx; cases idx with
        | zero =>
          simp only [List.flatMap_cons, Nat.zero_mul, List.drop_zero, List.getElem_cons_zero]
          exact List.take_left' (length_listOfPoly (F a))
        | succ idx =>
          simp only [List.flatMap_cons, Nat.succ_mul, Nat.add_comm (idx * N) N, List.getElem_cons_succ]
          rw [← List.drop_drop, List.drop_left' (length_listOfPoly (F a))]
          exact ih idx (by simpa using hidx)
    have hj : j.val < (List.finRange wQ).length := by simp [j.isLt]
    simpa [List.getElem_finRange] using hsplit (List.finRange wQ) j.val hj
  have hrelin_eval : ∀ (F : Fin wQ → Negacyclic (ZMod (2 ^ (wQ + 2 * p))) N),
      let sumF := Finset.univ.sum fun j : Fin wQ => F j * redPoly (2 ^ (wQ + 2 * p)) N (bitDecomp wQ d0 j)
      polyOfList N (2 ^ wQ) (bgvModDownList wQ p (polySumList N (2 ^ (wQ + 2 * p))
        ((List.range wQ).map fun j =>
          polyMulList N (2 ^ (wQ + 2 * p))
            ((((List.finRange wQ).flatMap fun k => listOfPoly (F k)).drop (j * N)).take N)
            (digits.getD j [])))) =
        (bgvModDownPoly wQ p sumF).1 := by
    intro F sumF
    have hprods_sum : polyOfList N (2 ^ (wQ + 2 * p))
        (polySumList N (2 ^ (wQ + 2 * p)) ((List.range wQ).map fun j =>
          polyMulList N (2 ^ (wQ + 2 * p))
            ((((List.finRange wQ).flatMap fun k => listOfPoly (F k)).drop (j * N)).take N)
            (digits.getD j []))) = sumF := by
      rw [polyOfList_polySumList, List.map_map, list_range_eq_map_finRange wQ, List.map_map]
      have hfin : ((List.finRange wQ).map ((polyOfList N (2 ^ (wQ + 2 * p)) ∘ fun j =>
          polyMulList N (2 ^ (wQ + 2 * p))
            ((((List.finRange wQ).flatMap fun k => listOfPoly (F k)).drop (j * N)).take N)
            (digits.getD j [])) ∘ Fin.val)) =
          (List.finRange wQ).map fun j : Fin wQ => F j * redPoly (2 ^ (wQ + 2 * p)) N (bitDecomp wQ d0 j) := by
        congr 1; funext j
        dsimp only [Function.comp_apply]
        rw [hrk_slice F j, polyOfList_polyMulList, polyOfList_listOfPoly]
        congr 1
        exact bitDecompList_spec d0 j (2 ^ (wQ + 2 * p))
      rw [hfin, ← Fin.sum_univ_def]
    have hsumL_eq := listOfPoly_polyOfList_eq
      (polySumList N (2 ^ (wQ + 2 * p)) ((List.range wQ).map fun j =>
        polyMulList N (2 ^ (wQ + 2 * p))
          ((((List.finRange wQ).flatMap fun k => listOfPoly (F k)).drop (j * N)).take N)
          (digits.getD j [])))
      (length_polySumList N (2 ^ (wQ + 2 * p)) _) (fun x hx => mem_polySumList_lt hQP_pos _ hx)
    rw [hprods_sum] at hsumL_eq
    rw [← hsumL_eq]
    exact bgvModDownList_spec wQ p sumF
  obtain ⟨X, hX_eq, hX_phase⟩ := bgv_relin_phase wQ p sInt erkInt rk0 rk1 d0 hrk
  refine ⟨X, ?_, ?_⟩
  · let sum0 := Finset.univ.sum fun j : Fin wQ => rk0 j * redPoly (2 ^ (wQ + 2 * p)) N (bitDecomp wQ d0 j)
    let sum1 := Finset.univ.sum fun j : Fin wQ => rk1 j * redPoly (2 ^ (wQ + 2 * p)) N (bitDecomp wQ d0 j)
    have hC0 := (bgvModDownPoly_spec wQ p sum0).1
    have hC1 := (bgvModDownPoly_spec wQ p sum1).1
    have hP_pos : 0 < 4 ^ p := by positivity
    have hsC0 : polyNorm (sInt * (bgvModDownPoly wQ p sum0).2) ≤ N * (4 ^ p / 2) := by
      calc polyNorm (sInt * (bgvModDownPoly wQ p sum0).2)
          ≤ N * polyNorm sInt * polyNorm (bgvModDownPoly wQ p sum0).2 := polyNorm_mul_le _ _
        _ ≤ N * 1 * (4 ^ p / 2) := Nat.mul_le_mul (Nat.mul_le_mul_left N hs) hC0
        _ = N * (4 ^ p / 2) := by ring
    have htot := (polyNorm_sub_le ((Finset.univ.sum fun j : Fin wQ => erkInt j * bitDecomp wQ d0 j) +
        (bgvModDownPoly wQ p sum1).2) (sInt * (bgvModDownPoly wQ p sum0).2)).trans
      (Nat.add_le_add ((polyNorm_add_le _ _).trans (Nat.add_le_add hsum_bd hC1)) hsC0)
    have h2div : 2 * (4 ^ p / 2) ≤ 4 ^ p := Nat.mul_div_le _ 2
    have h2E : 2 * (4 ^ p + 4 ^ p / 2 + N * (4 ^ p / 2)) ≤ 2 * (2 * N * 4 ^ p) := by
      have hmul : 2 * (4 ^ p / 2 + N * (4 ^ p / 2)) = (N + 1) * (2 * (4 ^ p / 2)) := by ring
      have hstep : (N + 1) * (2 * (4 ^ p / 2)) ≤ (N + 1) * 4 ^ p := Nat.mul_le_mul_left _ h2div
      have hbd : (2 + (N + 1)) * 4 ^ p ≤ (4 * N) * 4 ^ p := Nat.mul_le_mul_right _ (by omega)
      calc 2 * (4 ^ p + 4 ^ p / 2 + N * (4 ^ p / 2))
          = 2 * 4 ^ p + 2 * (4 ^ p / 2 + N * (4 ^ p / 2)) := by ring
        _ = 2 * 4 ^ p + (N + 1) * (2 * (4 ^ p / 2)) := by rw [hmul]
        _ ≤ 2 * 4 ^ p + (N + 1) * 4 ^ p := Nat.add_le_add_left hstep _
        _ = (2 + (N + 1)) * 4 ^ p := by ring
        _ ≤ (4 * N) * 4 ^ p := hbd
        _ = 2 * (2 * N * 4 ^ p) := by ring
    have hE_bd : polyNorm ((Finset.univ.sum fun j : Fin wQ => erkInt j * bitDecomp wQ d0 j) +
        (bgvModDownPoly wQ p sum1).2 - sInt * (bgvModDownPoly wQ p sum0).2) ≤ 2 * N * 4 ^ p := by
      omega
    simpa [Nat.mul_div_cancel _ hP_pos] using polyNorm_le_div_of_mul hP_pos hX_eq hE_bd
  · rw [hrelin_eval rk0, hrelin_eval rk1]
    exact hX_phase

private theorem bgv_modSwitch_list_phase {N wLow d QLow Q : ℕ} [NeZero QLow] [NeZero Q]
    (hQLow : QLow = 2 ^ wLow) (hQ : Q = 2 ^ (wLow + 2 * d))
    (sInt Wpre : Negacyclic ℤ N) (res0L res1L : List ℕ)
    (hr0_len : res0L.length = N) (hr0_lt : ∀ x ∈ res0L, x < Q)
    (hr1_len : res1L.length = N) (hr1_lt : ∀ x ∈ res1L, x < Q)
    (hphase : polyOfList N Q res1L - redPoly Q N sInt * polyOfList N Q res0L =
      redPoly Q N Wpre)
    (hs : polyNorm sInt ≤ 1) (hWpre_norm : polyNorm Wpre ≤ 4 ^ d) (hN_ge : 2 ≤ N) :
    let out0 := polyOfList N QLow (bgvModDownList wLow d res0L)
    let out1 := polyOfList N QLow (bgvModDownList wLow d res1L)
    ∃ W' : Negacyclic ℤ N,
      polyNorm W' ≤ 4 * N ∧
      out1 - redPoly QLow N sInt * out0 = redPoly QLow N W' ∧
      redPoly 3 N W' = redPoly 3 N Wpre := by
  subst hQLow; subst hQ
  intro out0 out1
  set c0 := polyOfList N (2 ^ (wLow + 2 * d)) res0L
  set c1 := polyOfList N (2 ^ (wLow + 2 * d)) res1L
  obtain ⟨W', hW'eq, hW'phase, hW'mod3⟩ := bgv_modSwitch_phase wLow d sInt Wpre c0 c1 hphase
  have hout0 : out0 = (bgvModDownPoly wLow d c0).1 := by
    have h1 : res0L = listOfPoly c0 := (listOfPoly_polyOfList_eq res0L hr0_len hr0_lt).symm
    change polyOfList N (2 ^ wLow) (bgvModDownList wLow d res0L) = _
    rw [h1]; exact bgvModDownList_spec wLow d c0
  have hout1 : out1 = (bgvModDownPoly wLow d c1).1 := by
    have h1 : res1L = listOfPoly c1 := (listOfPoly_polyOfList_eq res1L hr1_len hr1_lt).symm
    change polyOfList N (2 ^ wLow) (bgvModDownList wLow d res1L) = _
    rw [h1]; exact bgvModDownList_spec wLow d c1
  refine ⟨W', ?_, by rw [hout0, hout1]; exact hW'phase, hW'mod3⟩
  have hD_pos : 0 < 4 ^ d := by positivity
  have hC0 := (bgvModDownPoly_spec wLow d c0).1
  have hC1 := (bgvModDownPoly_spec wLow d c1).1
  have hsC0 : polyNorm (sInt * (bgvModDownPoly wLow d c0).2) ≤ N * (4 ^ d / 2) := by
    have h1 := polyNorm_mul_le sInt (bgvModDownPoly wLow d c0).2
    have h2 := Nat.mul_le_mul (Nat.mul_le_mul_left N hs) hC0
    nlinarith
  have hdiff := (polyNorm_sub_le (bgvModDownPoly wLow d c1).2 (sInt * (bgvModDownPoly wLow d c0).2)).trans
    (Nat.add_le_add hC1 hsC0)
  have h3d : polyNorm ((3 : Negacyclic ℤ N) *
      ((bgvModDownPoly wLow d c1).2 - sInt * (bgvModDownPoly wLow d c0).2)) ≤
      3 * polyNorm ((bgvModDownPoly wLow d c1).2 - sInt * (bgvModDownPoly wLow d c0).2) :=
    polyNorm_intCast_mul_le (3 : ℤ) ((bgvModDownPoly wLow d c1).2 - sInt * (bgvModDownPoly wLow d c0).2)
  have htot := (polyNorm_add_le Wpre ((3 : Negacyclic ℤ N) *
    ((bgvModDownPoly wLow d c1).2 - sInt * (bgvModDownPoly wLow d c0).2))).trans (Nat.add_le_add hWpre_norm h3d)
  have h2div : 2 * (4 ^ d / 2) ≤ 4 ^ d := Nat.mul_div_le _ 2
  have h3le : polyNorm ((3 : Negacyclic ℤ N) *
      ((bgvModDownPoly wLow d c1).2 - sInt * (bgvModDownPoly wLow d c0).2)) ≤
      3 * (4 ^ d / 2 + N * (4 ^ d / 2)) :=
    h3d.trans (Nat.mul_le_mul_left 3 hdiff)
  have hmul : 2 * (3 * (4 ^ d / 2 + N * (4 ^ d / 2))) = 3 * (N + 1) * (2 * (4 ^ d / 2)) := by ring
  have hstep : 3 * (N + 1) * (2 * (4 ^ d / 2)) ≤ 3 * (N + 1) * 4 ^ d :=
    Nat.mul_le_mul_left _ h2div
  have hbound : 2 * 4 ^ d + 3 * (N + 1) * 4 ^ d ≤ 2 * (4 * N * 4 ^ d) := by
    have : 2 + 3 * (N + 1) ≤ 8 * N := by omega
    calc 2 * 4 ^ d + 3 * (N + 1) * 4 ^ d = (2 + 3 * (N + 1)) * 4 ^ d := by ring
      _ ≤ (8 * N) * 4 ^ d := Nat.mul_le_mul_right _ this
      _ = 2 * (4 * N * 4 ^ d) := by ring
  have hnum_bd : polyNorm (Wpre + (3 : Negacyclic ℤ N) *
      ((bgvModDownPoly wLow d c1).2 - sInt * (bgvModDownPoly wLow d c0).2)) ≤ 4 * N * 4 ^ d := by
    omega
  simpa [Nat.mul_div_cancel _ hD_pos] using polyNorm_le_div_of_mul hD_pos hW'eq hnum_bd

private theorem mul_phase_ring {R : Type*} [CommRing R]
    (a0 a1 b0 b1 s k0 k1 x : R)
    (hk : k1 - s * k0 = s * s * (a0 * b0) + 3 * x) :
    (a1 * b1 + k1) - s * (a1 * b0 + a0 * b1 + k0) = (a1 - s * a0) * (b1 - s * b0) + 3 * x := by
  linear_combination hk

set_option maxHeartbeats 400000 in
/-- Exact phase, norm, and mod-3 invariant of `evalFn` on every gate `{add, sub, mul}`. -/
theorem evalFn_spec (κ : ℕ) (evk : BgvEvk κ) (g : BgvGate)
    (a0 a1 b0 b1 : Negacyclic (ZMod (bgvQ κ)) (bgvN κ))
    (sInt : Negacyclic ℤ (bgvN κ)) (erkInt : Fin (bgvWQ κ) → Negacyclic ℤ (bgvN κ))
    (W1 W2 : Negacyclic ℤ (bgvN κ)) (μ1 μ2 : BgvPoly (bgvN κ))
    (hs : polyNorm sInt ≤ 1)
    (herk : ∀ j, polyNorm (erkInt j) ≤ bgvEta κ)
    (hevk : ∀ j : Fin (bgvWQ κ),
      evk.rk1 j = redPoly (bgvQP κ) (bgvN κ) sInt * evk.rk0 j +
        (3 : Negacyclic (ZMod (bgvQP κ)) (bgvN κ)) * redPoly (bgvQP κ) (bgvN κ) (erkInt j) +
        ((bgvP κ * 2 ^ j.val : ℕ) : Negacyclic (ZMod (bgvQP κ)) (bgvN κ)) *
          redPoly (bgvQP κ) (bgvN κ) (sInt * sInt))
    (hW1 : a1 - redPoly (bgvQ κ) (bgvN κ) sInt * a0 = redPoly (bgvQ κ) (bgvN κ) W1)
    (hW2 : b1 - redPoly (bgvQ κ) (bgvN κ) sInt * b0 = redPoly (bgvQ κ) (bgvN κ) W2)
    (hN1 : polyNorm W1 ≤ 10 * (bgvN κ) ^ 2)
    (hN2 : polyNorm W2 ≤ 10 * (bgvN κ) ^ 2)
    (hm1 : redPoly 3 (bgvN κ) W1 = Negacyclic.ofCoeffs μ1.coeffs)
    (hm2 : redPoly 3 (bgvN κ) W2 = Negacyclic.ofCoeffs μ2.coeffs) :
    ∃ (out0 out1 : Negacyclic (ZMod (bgvQLow κ)) (bgvN κ)) (W' : Negacyclic ℤ (bgvN κ)),
      evalFn [bits (unary κ), bits evk, bits g, bits (BgvCT.fresh a0 a1), bits (BgvCT.fresh b0 b1)] =
        [bits (BgvCT.low out0 out1)] ∧
      out1 - redPoly (bgvQLow κ) (bgvN κ) sInt * out0 = redPoly (bgvQLow κ) (bgvN κ) W' ∧
      2 * polyNorm W' < bgvQLow κ ∧
      redPoly 3 (bgvN κ) W' = Negacyclic.ofCoeffs (BgvGate.eval g (μ1, μ2)).coeffs := by
  have hQ_pos : 0 < bgvQ κ := by unfold bgvQ; positivity
  have hQLow_pos : 0 < bgvQLow κ := by unfold bgvQLow; positivity
  have hN2_ge : 2 ≤ bgvN κ := bgvN_ge_two κ
  -- Decode `ct1`, `ct2`, `evk` from their fixed-width bitstrings
  have hct1_dec : decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) ((bits (BgvCT.fresh a0 a1)).drop 1) =
      listOfPoly a0 ++ listOfPoly a1 := by
    have hlen : (listOfPoly a0 ++ listOfPoly a1).length = 2 * bgvN κ := by simp; ring
    have hlt : ∀ x ∈ listOfPoly a0 ++ listOfPoly a1, x < 2 ^ bgvWQ κ := by
      intro x hx; rcases List.mem_append.mp hx with hx | hx
      · exact mem_listOfPoly_lt a0 hx
      · exact mem_listOfPoly_lt a1 hx
    change decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) (fixedNatList (bgvWQ κ) (listOfPoly a0 ++ listOfPoly a1)) = _
    simpa [hlen] using decodeFixedNatList_fixedNatList (w := bgvWQ κ) (listOfPoly a0 ++ listOfPoly a1) hlt
  have hct2_dec : decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) ((bits (BgvCT.fresh b0 b1)).drop 1) =
      listOfPoly b0 ++ listOfPoly b1 := by
    have hlen : (listOfPoly b0 ++ listOfPoly b1).length = 2 * bgvN κ := by simp; ring
    have hlt : ∀ x ∈ listOfPoly b0 ++ listOfPoly b1, x < 2 ^ bgvWQ κ := by
      intro x hx; rcases List.mem_append.mp hx with hx | hx
      · exact mem_listOfPoly_lt b0 hx
      · exact mem_listOfPoly_lt b1 hx
    change decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) (fixedNatList (bgvWQ κ) (listOfPoly b0 ++ listOfPoly b1)) = _
    simpa [hlen] using decodeFixedNatList_fixedNatList (w := bgvWQ κ) (listOfPoly b0 ++ listOfPoly b1) hlt
  have hevk_dec : decodeFixedNatList (2 * bgvWQ κ * bgvN κ) (bgvWQP κ) (bits evk) = evkCoeffs evk := by
    have hlen := evkCoeffs_length evk
    have hlt : ∀ x ∈ evkCoeffs evk, x < 2 ^ bgvWQP κ := fun x hx => evkCoeffs_lt evk hx
    change decodeFixedNatList (2 * bgvWQ κ * bgvN κ) (bgvWQP κ) (fixedNatList (bgvWQP κ) (evkCoeffs evk)) = _
    simpa [hlen] using decodeFixedNatList_fixedNatList (w := bgvWQP κ) (evkCoeffs evk) hlt
  have ha0_eq : (decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) ((bits (BgvCT.fresh a0 a1)).drop 1)).take (bgvN κ) = listOfPoly a0 := by
    rw [hct1_dec, List.take_left' (length_listOfPoly a0)]
  have ha1_eq : ((decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) ((bits (BgvCT.fresh a0 a1)).drop 1)).drop (bgvN κ)).take (bgvN κ) = listOfPoly a1 := by
    rw [hct1_dec, List.drop_left' (length_listOfPoly a0), List.take_of_length_le (by simp)]
  have hb0_eq : (decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) ((bits (BgvCT.fresh b0 b1)).drop 1)).take (bgvN κ) = listOfPoly b0 := by
    rw [hct2_dec, List.take_left' (length_listOfPoly b0)]
  have hb1_eq : ((decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) ((bits (BgvCT.fresh b0 b1)).drop 1)).drop (bgvN κ)).take (bgvN κ) = listOfPoly b1 := by
    rw [hct2_dec, List.drop_left' (length_listOfPoly b0), List.take_of_length_le (by simp)]
  have hlen_rk0 : ((List.finRange (bgvWQ κ)).flatMap fun k => listOfPoly (evk.rk0 k)).length = bgvWQ κ * bgvN κ := by
    rw [List.length_flatMap]
    have hmap : ((List.finRange (bgvWQ κ)).map fun k => (listOfPoly (evk.rk0 k)).length) = List.replicate (bgvWQ κ) (bgvN κ) := by
      apply List.ext_getElem (by simp); intro i h1 _; simp
    rw [hmap, List.sum_replicate, smul_eq_mul]
  have hlen_rk1 : ((List.finRange (bgvWQ κ)).flatMap fun k => listOfPoly (evk.rk1 k)).length = bgvWQ κ * bgvN κ := by
    rw [List.length_flatMap]
    have hmap : ((List.finRange (bgvWQ κ)).map fun k => (listOfPoly (evk.rk1 k)).length) = List.replicate (bgvWQ κ) (bgvN κ) := by
      apply List.ext_getElem (by simp); intro i h1 _; simp
    rw [hmap, List.sum_replicate, smul_eq_mul]
  have hrk0_flat : (decodeFixedNatList (2 * bgvWQ κ * bgvN κ) (bgvWQP κ) (bits evk)).take (bgvWQ κ * bgvN κ) =
      (List.finRange (bgvWQ κ)).flatMap fun k => listOfPoly (evk.rk0 k) := by
    rw [hevk_dec, evkCoeffs, List.take_left' hlen_rk0]
  have hrk1_flat : ((decodeFixedNatList (2 * bgvWQ κ * bgvN κ) (bgvWQP κ) (bits evk)).drop (bgvWQ κ * bgvN κ)).take (bgvWQ κ * bgvN κ) =
      (List.finRange (bgvWQ κ)).flatMap fun k => listOfPoly (evk.rk1 k) := by
    rw [hevk_dec, evkCoeffs, List.drop_left' hlen_rk0, List.take_of_length_le (le_of_eq hlen_rk1)]
  -- Step 1: Pre-modulus-switch ciphertext `(res0, res1) ∈ R_Q × R_Q` with phase `W_pre` (`‖W_pre‖_∞ ≤ 106 N^5`)
  have hpre : ∃ (res0L res1L : List ℕ) (Wpre : Negacyclic ℤ (bgvN κ)),
      res0L.length = bgvN κ ∧ (∀ x ∈ res0L, x < bgvQ κ) ∧
      res1L.length = bgvN κ ∧ (∀ x ∈ res1L, x < bgvQ κ) ∧
      (let gate := decodeGateNat (bits g)
       let add0 := polyAddList (bgvN κ) (bgvQ κ) (listOfPoly a0) (listOfPoly b0)
       let add1 := polyAddList (bgvN κ) (bgvQ κ) (listOfPoly a1) (listOfPoly b1)
       let sub0 := polySubList (bgvN κ) (bgvQ κ) (listOfPoly a0) (listOfPoly b0)
       let sub1 := polySubList (bgvN κ) (bgvQ κ) (listOfPoly a1) (listOfPoly b1)
       let d0 := polyMulList (bgvN κ) (bgvQ κ) (listOfPoly a0) (listOfPoly b0)
       let t0 := polyAddList (bgvN κ) (bgvQ κ) (polyMulList (bgvN κ) (bgvQ κ) (listOfPoly a1) (listOfPoly b0))
           (polyMulList (bgvN κ) (bgvQ κ) (listOfPoly a0) (listOfPoly b1))
       let t1 := polyMulList (bgvN κ) (bgvQ κ) (listOfPoly a1) (listOfPoly b1)
       let digits := bitDecompList (bgvN κ) (bgvWQ κ) d0
       let mul0 := polyAddList (bgvN κ) (bgvQ κ) t0
           (evalRelinComp κ ((List.finRange (bgvWQ κ)).flatMap fun k => listOfPoly (evk.rk0 k)) digits)
       let mul1 := polyAddList (bgvN κ) (bgvQ κ) t1
           (evalRelinComp κ ((List.finRange (bgvWQ κ)).flatMap fun k => listOfPoly (evk.rk1 k)) digits)
       (if gate = 0 then add0 else if gate = 1 then sub0 else mul0) = res0L ∧
       (if gate = 0 then add1 else if gate = 1 then sub1 else mul1) = res1L) ∧
      polyOfList (bgvN κ) (bgvQ κ) res1L - redPoly (bgvQ κ) (bgvN κ) sInt * polyOfList (bgvN κ) (bgvQ κ) res0L =
        redPoly (bgvQ κ) (bgvN κ) Wpre ∧
      polyNorm Wpre ≤ 106 * (bgvN κ) ^ 5 ∧
      redPoly 3 (bgvN κ) Wpre = Negacyclic.ofCoeffs (BgvGate.eval g (μ1, μ2)).coeffs := by
    cases g with
    | add =>
      have hg0 : decodeGateNat (bits BgvGate.add) = 0 := rfl
      refine ⟨polyAddList (bgvN κ) (bgvQ κ) (listOfPoly a0) (listOfPoly b0),
        polyAddList (bgvN κ) (bgvQ κ) (listOfPoly a1) (listOfPoly b1), W1 + W2,
        length_polyAddList _ _ _ _, fun x hx => mem_polyAddList_lt hQ_pos _ _ hx,
        length_polyAddList _ _ _ _, fun x hx => mem_polyAddList_lt hQ_pos _ _ hx,
        by dsimp only; rw [hg0]; exact ⟨rfl, rfl⟩, ?_, ?_, ?_⟩
      · simp only [polyOfList_polyAddList, polyOfList_listOfPoly, map_add]
        rw [← hW1, ← hW2]; ring
      · calc polyNorm (W1 + W2)
            ≤ 10 * (bgvN κ) ^ 2 + 10 * (bgvN κ) ^ 2 := (polyNorm_add_le W1 W2).trans (Nat.add_le_add hN1 hN2)
          _ = 20 * (bgvN κ) ^ 2 := by ring
          _ ≤ 106 * (bgvN κ) ^ 2 := Nat.mul_le_mul_right _ (by omega)
          _ ≤ 106 * ((bgvN κ) ^ 2 * (bgvN κ) ^ 3) :=
              Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_right _ (Nat.pow_pos (by omega)))
          _ = 106 * (bgvN κ) ^ 5 := by ring
      · simp only [map_add, hm1, hm2, BgvGate.eval]; ext i; simp
    | sub =>
      have hg1 : decodeGateNat (bits BgvGate.sub) = 1 := rfl
      refine ⟨polySubList (bgvN κ) (bgvQ κ) (listOfPoly a0) (listOfPoly b0),
        polySubList (bgvN κ) (bgvQ κ) (listOfPoly a1) (listOfPoly b1), W1 - W2,
        length_polySubList _ _ _ _, fun x hx => mem_polySubList_lt hQ_pos _ _ hx,
        length_polySubList _ _ _ _, fun x hx => mem_polySubList_lt hQ_pos _ _ hx,
        by dsimp only; rw [hg1]; exact ⟨rfl, rfl⟩, ?_, ?_, ?_⟩
      · simp only [polyOfList_polySubList, polyOfList_listOfPoly, map_sub]
        rw [← hW1, ← hW2]; ring
      · calc polyNorm (W1 - W2)
            ≤ 10 * (bgvN κ) ^ 2 + 10 * (bgvN κ) ^ 2 := (polyNorm_sub_le W1 W2).trans (Nat.add_le_add hN1 hN2)
          _ = 20 * (bgvN κ) ^ 2 := by ring
          _ ≤ 106 * (bgvN κ) ^ 2 := Nat.mul_le_mul_right _ (by omega)
          _ ≤ 106 * ((bgvN κ) ^ 2 * (bgvN κ) ^ 3) :=
              Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_right _ (Nat.pow_pos (by omega)))
          _ = 106 * (bgvN κ) ^ 5 := by ring
      · simp only [map_sub, hm1, hm2, BgvGate.eval]; ext i; simp
    | mul =>
      have hg2 : decodeGateNat (bits BgvGate.mul) = 2 := rfl
      let d0L := polyMulList (bgvN κ) (bgvQ κ) (listOfPoly a0) (listOfPoly b0)
      let t0L := polyAddList (bgvN κ) (bgvQ κ) (polyMulList (bgvN κ) (bgvQ κ) (listOfPoly a1) (listOfPoly b0))
          (polyMulList (bgvN κ) (bgvQ κ) (listOfPoly a0) (listOfPoly b1))
      let t1L := polyMulList (bgvN κ) (bgvQ κ) (listOfPoly a1) (listOfPoly b1)
      let digits := bitDecompList (bgvN κ) (bgvWQ κ) d0L
      let rk0F := (List.finRange (bgvWQ κ)).flatMap fun k => listOfPoly (evk.rk0 k)
      let rk1F := (List.finRange (bgvWQ κ)).flatMap fun k => listOfPoly (evk.rk1 k)
      let k0L := evalRelinComp κ rk0F digits
      let k1L := evalRelinComp κ rk1F digits
      let d0 : Negacyclic (ZMod (bgvQ κ)) (bgvN κ) := a0 * b0
      have hd0L_eq : d0L = listOfPoly d0 := by
        have hpoly : polyOfList (bgvN κ) (bgvQ κ) d0L = d0 := by
          simp [d0L, d0, polyOfList_polyMulList, polyOfList_listOfPoly]
        rw [← hpoly]
        exact (listOfPoly_polyOfList_eq d0L (length_polyMulList (bgvN κ) (bgvQ κ) _ _)
          (fun x hx => mem_polyMulList_lt hQ_pos _ _ hx)).symm
      have hB_bd : bgvWQ κ * (bgvN κ * bgvEta κ) ≤ 4 ^ bgvPHalf κ := by
        have hηN : bgvEta κ ≤ bgvN κ := le_of_lt (bgvEta_lt_bgvN κ)
        calc bgvWQ κ * (bgvN κ * bgvEta κ)
            ≤ (56 * bgvN κ) * (bgvN κ * bgvN κ) :=
              Nat.mul_le_mul (bgvWQ_le_mul_N κ) (Nat.mul_le_mul_left _ hηN)
          _ = 56 * (bgvN κ) ^ 3 := by ring
          _ ≤ 2 ^ 16 * (bgvN κ) ^ 3 := Nat.mul_le_mul_right _ (by decide)
          _ ≤ 2 ^ 16 * ((bgvN κ) ^ 3 * (bgvN κ) ^ 3) :=
              Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_right _ (Nat.pow_pos (by omega)))
          _ = 2 ^ 16 * (bgvN κ) ^ 6 := by ring
          _ = bgvP κ := (bgvP_eq_mul_pow κ).symm
          _ = 4 ^ bgvPHalf κ := bgvP_eq_four_pow κ
      have hevk4 : ∀ j : Fin (bgvWQ κ),
          evk.rk1 j = redPoly (bgvQP κ) (bgvN κ) sInt * evk.rk0 j +
            (3 : Negacyclic (ZMod (bgvQP κ)) (bgvN κ)) * redPoly (bgvQP κ) (bgvN κ) (erkInt j) +
            ((4 ^ bgvPHalf κ * 2 ^ j.val : ℕ) : Negacyclic (ZMod (bgvQP κ)) (bgvN κ)) *
              redPoly (bgvQP κ) (bgvN κ) (sInt * sInt) := fun j => by
        rw [← bgvP_eq_four_pow κ]
        exact hevk j
      have hQP_pow : bgvQP κ = 2 ^ (bgvWQ κ + 2 * bgvPHalf κ) := by
        rw [bgvQP, bgvWQP_eq_add κ]
      obtain ⟨X, hX_norm, hX_phase⟩ :=
        bgv_relin_list_phase (rfl : bgvQ κ = 2 ^ bgvWQ κ) hQP_pow sInt erkInt evk.rk0 evk.rk1 d0
          hevk4 hs herk hB_bd hN2_ge
      have hX_phase' : polyOfList (bgvN κ) (bgvQ κ) k1L - redPoly (bgvQ κ) (bgvN κ) sInt * polyOfList (bgvN κ) (bgvQ κ) k0L =
          redPoly (bgvQ κ) (bgvN κ) sInt * redPoly (bgvQ κ) (bgvN κ) sInt * (a0 * b0) +
            (3 : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) * redPoly (bgvQ κ) (bgvN κ) X := by
        have hk0 : k0L = bgvModDownList (bgvWQ κ) (bgvPHalf κ)
            (polySumList (bgvN κ) (bgvQP κ) ((List.range (bgvWQ κ)).map fun j =>
              polyMulList (bgvN κ) (bgvQP κ)
                ((((List.finRange (bgvWQ κ)).flatMap fun k => listOfPoly (evk.rk0 k)).drop (j * bgvN κ)).take (bgvN κ))
                ((bitDecompList (bgvN κ) (bgvWQ κ) (listOfPoly d0)).getD j []))) := by
          dsimp only [k0L, evalRelinComp, digits, rk0F]; rw [hd0L_eq]
        have hk1 : k1L = bgvModDownList (bgvWQ κ) (bgvPHalf κ)
            (polySumList (bgvN κ) (bgvQP κ) ((List.range (bgvWQ κ)).map fun j =>
              polyMulList (bgvN κ) (bgvQP κ)
                ((((List.finRange (bgvWQ κ)).flatMap fun k => listOfPoly (evk.rk1 k)).drop (j * bgvN κ)).take (bgvN κ))
                ((bitDecompList (bgvN κ) (bgvWQ κ) (listOfPoly d0)).getD j []))) := by
          dsimp only [k1L, evalRelinComp, digits, rk1F]; rw [hd0L_eq]
        rw [hk0, hk1, ← map_mul]
        exact hX_phase
      refine ⟨polyAddList (bgvN κ) (bgvQ κ) t0L k0L, polyAddList (bgvN κ) (bgvQ κ) t1L k1L,
        W1 * W2 + (3 : Negacyclic ℤ (bgvN κ)) * X,
        length_polyAddList _ _ _ _, fun x hx => mem_polyAddList_lt hQ_pos _ _ hx,
        length_polyAddList _ _ _ _, fun x hx => mem_polyAddList_lt hQ_pos _ _ hx,
        by dsimp only; rw [hg2]; exact ⟨rfl, rfl⟩, ?_, ?_, ?_⟩
      · have ht0_alg : polyOfList (bgvN κ) (bgvQ κ) t0L = a1 * b0 + a0 * b1 := by
          simp [t0L, polyOfList_polyAddList, polyOfList_polyMulList, polyOfList_listOfPoly]
        have ht1_alg : polyOfList (bgvN κ) (bgvQ κ) t1L = a1 * b1 := by
          simp [t1L, polyOfList_polyMulList, polyOfList_listOfPoly]
        simp only [polyOfList_polyAddList, ht0_alg, ht1_alg, map_add, map_mul, map_ofNat]
        have hW12 : redPoly (bgvQ κ) (bgvN κ) W1 * redPoly (bgvQ κ) (bgvN κ) W2 =
            (a1 - redPoly (bgvQ κ) (bgvN κ) sInt * a0) * (b1 - redPoly (bgvQ κ) (bgvN κ) sInt * b0) := by
          rw [hW1, hW2]
        rw [hW12]
        exact mul_phase_ring a0 a1 b0 b1 (redPoly (bgvQ κ) (bgvN κ) sInt)
          (polyOfList (bgvN κ) (bgvQ κ) k0L) (polyOfList (bgvN κ) (bgvQ κ) k1L)
          (redPoly (bgvQ κ) (bgvN κ) X) hX_phase'
      · have hmul_bd : polyNorm (W1 * W2) ≤ 100 * (bgvN κ) ^ 5 := by
          calc polyNorm (W1 * W2)
              ≤ bgvN κ * polyNorm W1 * polyNorm W2 := polyNorm_mul_le W1 W2
            _ ≤ bgvN κ * (10 * (bgvN κ) ^ 2) * (10 * (bgvN κ) ^ 2) :=
                Nat.mul_le_mul (Nat.mul_le_mul_left (bgvN κ) hN1) hN2
            _ = 100 * (bgvN κ) ^ 5 := by ring
        have h3X : polyNorm ((3 : Negacyclic ℤ (bgvN κ)) * X) ≤ 6 * (bgvN κ) ^ 5 := by
          calc polyNorm ((3 : Negacyclic ℤ (bgvN κ)) * X)
              ≤ 3 * polyNorm X := polyNorm_intCast_mul_le (3 : ℤ) X
            _ ≤ 3 * (2 * bgvN κ) := Nat.mul_le_mul_left 3 hX_norm
            _ = 6 * bgvN κ := by ring
            _ ≤ 6 * (bgvN κ * (bgvN κ) ^ 4) :=
                Nat.mul_le_mul_left 6 (Nat.le_mul_of_pos_right _ (Nat.pow_pos (by omega)))
            _ = 6 * (bgvN κ) ^ 5 := by ring
        calc polyNorm (W1 * W2 + (3 : Negacyclic ℤ (bgvN κ)) * X)
            ≤ 100 * (bgvN κ) ^ 5 + 6 * (bgvN κ) ^ 5 :=
              (polyNorm_add_le _ _).trans (Nat.add_le_add hmul_bd h3X)
          _ = 106 * (bgvN κ) ^ 5 := by ring
      · have h30 : (3 : Negacyclic (ZMod 3) (bgvN κ)) = 0 := by
          ext i; rw [Negacyclic.coeffs_ofNat]; by_cases hi : i.val = 0 <;> simp [hi]; decide
        simp only [map_add, map_mul, map_ofNat, hm1, hm2, h30, zero_mul, add_zero, BgvGate.eval]
        ext i
        rw [Negacyclic.coeffs_ofCoeffs, negacyclicMul_eq_coeffs]
  -- Step 2: Modulus switch `(res0, res1) ∈ R_Q × R_Q` down to `R_{Q_low}`
  obtain ⟨res0L, res1L, Wpre, hr0_len, hr0_lt, hr1_len, hr1_lt, ⟨hres0_eq, hres1_eq⟩,
    hWpre_phase, hWpre_norm, hWpre_mod3⟩ := hpre
  let out0L := bgvModDownList (bgvWLow κ) (bgvDropHalf κ) res0L
  let out1L := bgvModDownList (bgvWLow κ) (bgvDropHalf κ) res1L
  let out0 := polyOfList (bgvN κ) (bgvQLow κ) out0L
  let out1 := polyOfList (bgvN κ) (bgvQLow κ) out1L
  have hWpre_le_D : polyNorm Wpre ≤ 4 ^ bgvDropHalf κ := by
    have hD_big : 106 * (bgvN κ) ^ 5 ≤ 4 ^ bgvDropHalf κ := by
      rw [← bgvQDrop_eq_four_pow κ, bgvQDrop_eq_mul_pow κ]
      calc 106 * (bgvN κ) ^ 5
          ≤ 2 ^ 20 * (bgvN κ) ^ 5 := Nat.mul_le_mul_right _ (by decide)
        _ ≤ 2 ^ 20 * ((bgvN κ) ^ 5 * (bgvN κ) ^ 3) :=
            Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_right _ (Nat.pow_pos (by omega)))
        _ = 2 ^ 20 * (bgvN κ) ^ 8 := by ring
    exact hWpre_norm.trans hD_big
  have hQ_pow : bgvQ κ = 2 ^ (bgvWLow κ + 2 * bgvDropHalf κ) := by
    rw [bgvQ, bgvWQ_eq_add κ]
  obtain ⟨W', hW'_bd, hW'phase, hW'mod3⟩ :=
    bgv_modSwitch_list_phase (rfl : bgvQLow κ = 2 ^ bgvWLow κ) hQ_pow sInt Wpre res0L res1L hr0_len hr0_lt hr1_len hr1_lt
      hWpre_phase hs hWpre_le_D hN2_ge
  have hW'_small : 2 * polyNorm W' < bgvQLow κ := by
    rw [bgvQLow_eq_mul_pow κ]
    calc 2 * polyNorm W'
        ≤ 2 * (4 * bgvN κ) := Nat.mul_le_mul_left 2 hW'_bd
      _ = 8 * bgvN κ := by ring
      _ < 2 ^ 20 * bgvN κ := Nat.mul_lt_mul_of_pos_right (by decide) (by omega)
      _ ≤ 2 ^ 20 * (bgvN κ * (bgvN κ) ^ 7) :=
          Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_right _ (Nat.pow_pos (by omega)))
      _ = 2 ^ 20 * (bgvN κ) ^ 8 := by ring
  refine ⟨out0, out1, W', ?_, hW'phase, hW'_small, hW'mod3.trans hWpre_mod3⟩
  have hκ : ([bits (unary κ), bits evk, bits g, bits (BgvCT.fresh a0 a1), bits (BgvCT.fresh b0 b1)].getD 0 []).length = κ := by
    simp [bits_unary]
  dsimp only [evalFn]
  rw [hκ]
  simp only [List.getD_cons_zero, List.getD_cons_succ, ha0_eq, ha1_eq, hb0_eq, hb1_eq,
    hrk0_flat, hrk1_flat, hres0_eq, hres1_eq]
  change [true :: fixedNatList (bgvWLow κ) (out0L ++ out1L)] =
    [true :: fixedNatList (bgvWLow κ) (listOfPoly out0 ++ listOfPoly out1)]
  congr 1; congr 1; congr 1; congr 1
  · exact (listOfPoly_polyOfList_eq out0L (by rw [length_bgvModDownList, hr0_len])
      (fun x hx => mem_bgvModDownList_lt (bgvWLow κ) _ _ hx)).symm
  · exact (listOfPoly_polyOfList_eq out1L (by rw [length_bgvModDownList, hr1_len])
      (fun x hx => mem_bgvModDownList_lt (bgvWLow κ) _ _ hx)).symm

/-- Exact decryption of a `.low` ciphertext whose phase `W'` satisfies `2 * ‖W'‖_∞ < Q_low`. -/
theorem decFn_low_spec (κ : ℕ) (sk : BgvSK κ)
    (out0 out1 : Negacyclic (ZMod (bgvQLow κ)) (bgvN κ))
    (sInt W' : Negacyclic ℤ (bgvN κ)) (μ : BgvPoly (bgvN κ))
    (hsk : sk.s = redPoly (bgvQ κ) (bgvN κ) sInt)
    (hphase : out1 - redPoly (bgvQLow κ) (bgvN κ) sInt * out0 = redPoly (bgvQLow κ) (bgvN κ) W')
    (hsmall : 2 * polyNorm W' < bgvQLow κ)
    (hmod3 : redPoly 3 (bgvN κ) W' = Negacyclic.ofCoeffs μ.coeffs) :
    decFn [bits (unary κ), bits sk, bits (BgvCT.low out0 out1)] = [bits μ] := by
  have hsk_dec : decodeFixedNatList (bgvN κ) (bgvWQ κ) (bits sk) = listOfPoly sk.s := by
    have hlen := length_listOfPoly sk.s
    have hlt : ∀ x ∈ listOfPoly sk.s, x < 2 ^ bgvWQ κ := fun x hx => mem_listOfPoly_lt sk.s hx
    change decodeFixedNatList (bgvN κ) (bgvWQ κ) (fixedNatList (bgvWQ κ) (listOfPoly sk.s)) = _
    simpa [hlen] using decodeFixedNatList_fixedNatList (w := bgvWQ κ) (listOfPoly sk.s) hlt
  have hct_dec : decodeFixedNatList (2 * bgvN κ) (bgvWLow κ) ((bits (BgvCT.low out0 out1)).drop 1) =
      listOfPoly out0 ++ listOfPoly out1 := by
    have hlen : (listOfPoly out0 ++ listOfPoly out1).length = 2 * bgvN κ := by simp; ring
    have hlt : ∀ x ∈ listOfPoly out0 ++ listOfPoly out1, x < 2 ^ bgvWLow κ := by
      intro x hx; rcases List.mem_append.mp hx with hx | hx
      · exact mem_listOfPoly_lt out0 hx
      · exact mem_listOfPoly_lt out1 hx
    change decodeFixedNatList (2 * bgvN κ) (bgvWLow κ) (fixedNatList (bgvWLow κ) (listOfPoly out0 ++ listOfPoly out1)) = _
    simpa [hlen] using decodeFixedNatList_fixedNatList (w := bgvWLow κ) (listOfPoly out0 ++ listOfPoly out1) hlt
  have hc0_eq : (decodeFixedNatList (2 * bgvN κ) (bgvWLow κ) ((bits (BgvCT.low out0 out1)).drop 1)).take (bgvN κ) = listOfPoly out0 := by
    rw [hct_dec, List.take_left' (length_listOfPoly out0)]
  have hc1_eq : ((decodeFixedNatList (2 * bgvN κ) (bgvWLow κ) ((bits (BgvCT.low out0 out1)).drop 1)).drop (bgvN κ)).take (bgvN κ) = listOfPoly out1 := by
    rw [hct_dec, List.drop_left' (length_listOfPoly out0), List.take_of_length_le (by simp)]
  have hisLow : (bits (BgvCT.low out0 out1)).getD 0 false = true := rfl
  have hsLow : polyOfList (bgvN κ) (bgvQLow κ) (modList (bgvQLow κ) (listOfPoly sk.s)) = redPoly (bgvQLow κ) (bgvN κ) sInt := by
    have hdvd : bgvQLow κ ∣ bgvQ κ := by rw [bgvQ_eq_mul κ]; exact dvd_mul_right _ _
    rw [polyOfList_modList hdvd (listOfPoly sk.s) (length_listOfPoly sk.s) (fun x hx => mem_listOfPoly_lt sk.s hx),
      polyOfList_listOfPoly, hsk]
    ext i
    simp only [mapNegacyclic, RingHom.coe_mk, MonoidHom.coe_mk, OneHom.coe_mk, redPoly_coeffs,
      Negacyclic.coeffs_ofCoeffs, map_intCast]
  have hphaseL_alg : polyOfList (bgvN κ) (bgvQLow κ) (polySubList (bgvN κ) (bgvQLow κ) (listOfPoly out1)
      (polyMulList (bgvN κ) (bgvQLow κ) (modList (bgvQLow κ) (listOfPoly sk.s)) (listOfPoly out0))) =
      redPoly (bgvQLow κ) (bgvN κ) W' := by
    rw [polyOfList_polySubList, polyOfList_polyMulList, polyOfList_listOfPoly, polyOfList_listOfPoly, hsLow]
    exact hphase
  have hQLow_pos : 0 < bgvQLow κ := by unfold bgvQLow; positivity
  have hphaseL_eq : polySubList (bgvN κ) (bgvQLow κ) (listOfPoly out1)
      (polyMulList (bgvN κ) (bgvQLow κ) (modList (bgvQLow κ) (listOfPoly sk.s)) (listOfPoly out0)) =
      listOfPoly (redPoly (bgvQLow κ) (bgvN κ) W') := by
    rw [← hphaseL_alg]
    exact (listOfPoly_polyOfList_eq _ (length_polySubList (bgvN κ) (bgvQLow κ) _ _)
      (fun x hx => mem_polySubList_lt hQLow_pos _ _ hx)).symm
  have hwLow_pos : 1 ≤ bgvWLow κ := by unfold bgvWLow bgvLowHalf; omega
  have hκ : ([bits (unary κ), bits sk, bits (BgvCT.low out0 out1)].getD 0 []).length = κ := by
    simp [bits_unary]
  dsimp only [decFn]
  rw [hκ]
  simp only [List.getD_cons_zero, List.getD_cons_succ, hsk_dec, hisLow, ↓reduceIte,
    hc0_eq, hc1_eq, hphaseL_eq]
  congr 1
  change encodePlainList (centeredMod3List (bgvWLow κ) (listOfPoly (redPoly (2 ^ bgvWLow κ) (bgvN κ) W'))) = bits μ
  rw [centeredMod3List_spec (redPoly (2 ^ bgvWLow κ) (bgvN κ) W'),
    centeredPolyLift_redPoly hwLow_pos W' hsmall, hmod3]
  exact encodePlainList_spec μ

/-! ## 4. Proof of `BgvFHE.Correct` (`Pr[EvalError] = 0 ≤ 0`) -/

/-- Exact worst-case correctness of leveled RNS-BGV for `MxxFHEPrimitive.BgvFHE`. -/
theorem bgv_correct (I : ℕ → OracleImpl (Oracle.join []).ops) :
    (MxxFHEPrimitive.BgvFHE BgvPK BgvSK BgvEvk BgvCT).prop .Correct
      (Oracle.join []) bgvImpl I := by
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
    change BgvGate at g
    unfold prob
    suffices hzero : (Prog.drain
        (DSL.Drawable.prog (Call.ofImpl (bgvImpl κ) .KeyGen (bits (unary κ)) [] : Call (BgvPK κ × BgvSK κ × BgvEvk κ)) fun
          (p : BgvPK κ × BgvSK κ × BgvEvk κ) =>
          DSL.Drawable.prog (Call.ofImpl (bgvImpl κ) .Enc (bits (unary κ)) [bits p.1, bits μ1] : Call (BgvCT κ)) fun ct1 =>
          DSL.Drawable.prog (Call.ofImpl (bgvImpl κ) .Enc (bits (unary κ)) [bits p.1, bits μ2] : Call (BgvCT κ)) fun ct2 =>
          DSL.Drawable.prog (Call.ofImpl (bgvImpl κ) .Eval (bits (unary κ)) [bits p.2.2, bits g, bits ct1, bits ct2] : Call (BgvCT κ)) fun ct =>
          DSL.Drawable.prog (Call.ofImpl (bgvImpl κ) .Dec (bits (unary κ)) [bits p.2.1, bits ct] : Call (BgvPoly (bgvN κ))) fun μ' =>
          Prog.ret (μ' ≠ (bgvCirc κ).eval g (μ1, μ2)))
        [] { ext := Ext.of (Oracle.join []) (I κ) }).toOuterMeasure
        {b | Result.event ⟨[], b.1, b.2⟩ = true} = 0 by
      have h0 : ((Prog.drain
          (DSL.Drawable.prog (Call.ofImpl (bgvImpl κ) .KeyGen (bits (unary κ)) [] : Call (BgvPK κ × BgvSK κ × BgvEvk κ)) fun
            (p : BgvPK κ × BgvSK κ × BgvEvk κ) =>
            DSL.Drawable.prog (Call.ofImpl (bgvImpl κ) .Enc (bits (unary κ)) [bits p.1, bits μ1] : Call (BgvCT κ)) fun ct1 =>
            DSL.Drawable.prog (Call.ofImpl (bgvImpl κ) .Enc (bits (unary κ)) [bits p.1, bits μ2] : Call (BgvCT κ)) fun ct2 =>
            DSL.Drawable.prog (Call.ofImpl (bgvImpl κ) .Eval (bits (unary κ)) [bits p.2.2, bits g, bits ct1, bits ct2] : Call (BgvCT κ)) fun ct =>
            DSL.Drawable.prog (Call.ofImpl (bgvImpl κ) .Dec (bits (unary κ)) [bits p.2.1, bits ct] : Call (BgvPoly (bgvN κ))) fun μ' =>
            Prog.ret (μ' ≠ (bgvCirc κ).eval g (μ1, μ2)))
          [] { ext := Ext.of (Oracle.join []) (I κ) }).toOuterMeasure
          {b | Result.event ⟨[], b.1, b.2⟩ = true}).toReal = 0 := by rw [hzero]; rfl
      exact le_of_eq h0
    rw [PMF.toOuterMeasure_apply_eq_zero_iff, Set.disjoint_left]
    intro e he hwin
    change e ∈ (Prog.drain
        (DSL.Drawable.prog (AlgCall.ofImpl (bgvImpl κ) .KeyGen (bits (unary κ)) [] : AlgCall (BgvPK κ × BgvSK κ × BgvEvk κ)) fun
          (p : BgvPK κ × BgvSK κ × BgvEvk κ) =>
          DSL.Drawable.prog (AlgCall.ofImpl (bgvImpl κ) .Enc (bits (unary κ)) [bits p.1, bits μ1] : AlgCall (BgvCT κ)) fun ct1 =>
          DSL.Drawable.prog (AlgCall.ofImpl (bgvImpl κ) .Enc (bits (unary κ)) [bits p.1, bits μ2] : AlgCall (BgvCT κ)) fun ct2 =>
          DSL.Drawable.prog (AlgCall.ofImpl (bgvImpl κ) .Eval (bits (unary κ)) [bits p.2.2, bits g, bits ct1, bits ct2] : AlgCall (BgvCT κ)) fun ct =>
          DSL.Drawable.prog (AlgCall.ofImpl (bgvImpl κ) .Dec (bits (unary κ)) [bits p.2.1, bits ct] : AlgCall (BgvPoly (bgvN κ))) fun μ' =>
          Prog.ret (μ' ≠ (bgvCirc κ).eval g (μ1, μ2)))
        [] { ext := Ext.of (Oracle.join []) (I κ) }).support at he
    simp only [Prog.drain_drawable_call, AlgCall.ofImpl, bgvImpl_run_keyGen,
      PMF.bind_map, PMF.mem_support_bind_iff] at he
    obtain ⟨rKG, _, he⟩ := he
    obtain ⟨pk, sk, evk, sInt, e0Int, erkInt, hkg_eq, hs_n, he0_n, herk_n, hpk_b, hsk_s, hevk_rk⟩ :=
      keyGenFn_spec κ rKG
    simp only [Function.comp_apply, hkg_eq, Outs.decodeOuts, HasBits.fromBits_bits,
      Option.bind_some, Option.map_some, Prog.drain_drawable_call, AlgCall.ofImpl,
      bgvImpl_run_enc, PMF.bind_map, PMF.mem_support_bind_iff] at he
    obtain ⟨r1, _, he⟩ := he
    obtain ⟨a0, a1, W1, henc1_eq, hW1, hN1, hm1⟩ := encFn_spec κ pk μ1 r1 sInt e0Int hs_n he0_n hpk_b
    simp only [Function.comp_apply, henc1_eq, Prog.decodeOuts_single, HasBits.fromBits_bits,
      Prog.drain_drawable_call, AlgCall.ofImpl, bgvImpl_run_enc, PMF.bind_map,
      PMF.mem_support_bind_iff] at he
    obtain ⟨r2, _, he⟩ := he
    obtain ⟨b0, b1, W2, henc2_eq, hW2, hN2, hm2⟩ := encFn_spec κ pk μ2 r2 sInt e0Int hs_n he0_n hpk_b
    simp only [Function.comp_apply, henc2_eq, Prog.decodeOuts_single, HasBits.fromBits_bits,
      Prog.drain_drawable_call, AlgCall.ofImpl, bgvImpl_run_eval, PMF.pure_bind] at he
    obtain ⟨out0, out1, W', heval_eq, hW'p, hW's, hW'm3⟩ :=
      evalFn_spec κ evk g a0 a1 b0 b1 sInt erkInt W1 W2 μ1 μ2 hs_n herk_n hevk_rk hW1 hW2 hN1 hN2 hm1 hm2
    simp only [heval_eq, Prog.decodeOuts_single, HasBits.fromBits_bits,
      Prog.drain_drawable_call, AlgCall.ofImpl, bgvImpl_run_dec, PMF.pure_bind] at he
    have hdec_eq := decFn_low_spec κ sk out0 out1 sInt W' (BgvGate.eval g (μ1, μ2)) hsk_s hW'p hW's hW'm3
    simp only [hdec_eq, Prog.decodeOuts_single, HasBits.fromBits_bits, Prog.drain_ret,
      PMF.mem_support_pure_iff, bgvCirc, ne_eq, not_true_eq_false, decide_false] at he
    subst he
    simp [Set.mem_setOf_eq, Result.event] at hwin

end MxxImplFHEBgv
