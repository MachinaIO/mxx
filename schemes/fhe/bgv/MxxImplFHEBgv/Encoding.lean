import LatticeIR.PolyRing
import MxxImplFHEBgv.Algebra

/-!
# BGV Key, Ciphertext, and Plaintext Encodings (`MxxImplFHEBgv.Encoding`)

Defines the concrete `PK`, `SK`, `Evk`, `CT` types for `MxxFHEPrimitive.BgvFHE` with injective
fixed-width binary `HasBits` encodings, plus polynomial-time list-level codecs for BGV
parameters, `R_3` plaintexts, gates, bit decomposition, `bgvModDown`, and centered mod-3
decoding.
-/

namespace MxxImplFHEBgv

open MxxFHEPrimitive SigabaNeo SigabaNeo.DSL LatticeIR Cslib Turing Turing.MultiTapeTM

/-! ## 1. Concrete BGV key and ciphertext types -/

/-- BGV public key `pk = (a, b) ∈ R_Q × R_Q`. -/
structure BgvPK (κ : ℕ) where
  a : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)
  b : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)
  deriving DecidableEq

/-- BGV secret key `s ∈ R_Q`. -/
structure BgvSK (κ : ℕ) where
  s : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)
  deriving DecidableEq

/-- BGV hybrid relinearization key `rk = (rk₀, rk₁)` with `wQ` rows over `R_{QP}`. -/
structure BgvEvk (κ : ℕ) where
  rk0 : Fin (bgvWQ κ) → Negacyclic (ZMod (bgvQP κ)) (bgvN κ)
  rk1 : Fin (bgvWQ κ) → Negacyclic (ZMod (bgvQP κ)) (bgvN κ)
  deriving DecidableEq

/-- BGV ciphertext, tagged by level: `.fresh` over `R_Q` or `.low` over `R_{Q_low}`. -/
inductive BgvCT (κ : ℕ) where
  | fresh (c0 c1 : Negacyclic (ZMod (bgvQ κ)) (bgvN κ))
  | low   (c0 c1 : Negacyclic (ZMod (bgvQLow κ)) (bgvN κ))
  deriving DecidableEq

/-! ## 2. Injective fixed-width `HasBits` instances -/

private theorem neZero_pow2 (k : ℕ) : NeZero (2 ^ k) := ⟨by positivity⟩
local instance (κ : ℕ) : NeZero (bgvQ κ) := neZero_pow2 (bgvWQ κ)
local instance (κ : ℕ) : NeZero (bgvQLow κ) := neZero_pow2 (bgvWLow κ)
local instance (κ : ℕ) : NeZero (bgvQP κ) := neZero_pow2 (bgvWQP κ)

private theorem listOfPoly_injective {N w : ℕ} {p q : Negacyclic (ZMod (2 ^ w)) N}
    (h : listOfPoly p = listOfPoly q) : p = q := by
  have := congrArg (polyOfList N (2 ^ w)) h
  simpa using this

def evkCoeffs {κ : ℕ} (evk : BgvEvk κ) : List ℕ :=
  ((List.finRange (bgvWQ κ)).flatMap fun j => listOfPoly (evk.rk0 j)) ++
  ((List.finRange (bgvWQ κ)).flatMap fun j => listOfPoly (evk.rk1 j))

private theorem length_flatMap_poly {m N q : ℕ} [NeZero q]
    (f : Fin m → Negacyclic (ZMod q) N) :
    ((List.finRange m).flatMap fun j => listOfPoly (f j)).length = m * N := by
  rw [List.length_flatMap]
  have hmap : ((List.finRange m).map fun j => (listOfPoly (f j)).length) = List.replicate m N := by
    apply List.ext_getElem (by simp)
    intro i h1 _; simp
  rw [hmap, List.sum_replicate, smul_eq_mul]

theorem evkCoeffs_length {κ : ℕ} (evk : BgvEvk κ) :
    (evkCoeffs evk).length = 2 * bgvWQ κ * bgvN κ := by
  simp only [evkCoeffs, List.length_append, length_flatMap_poly]; ring

theorem evkCoeffs_lt {κ : ℕ} (evk : BgvEvk κ) {x : ℕ} (hx : x ∈ evkCoeffs evk) :
    x < 2 ^ bgvWQP κ := by
  simp only [evkCoeffs, List.mem_append, List.mem_flatMap] at hx
  rcases hx with ⟨j, _, hx⟩ | ⟨j, _, hx⟩
  · exact mem_listOfPoly_lt (evk.rk0 j) hx
  · exact mem_listOfPoly_lt (evk.rk1 j) hx

private theorem flatMap_listOfPoly_inj {m N w : ℕ}
    {f g : Fin m → Negacyclic (ZMod (2 ^ w)) N}
    (h : ((List.finRange m).flatMap fun j => listOfPoly (f j)) =
         ((List.finRange m).flatMap fun j => listOfPoly (g j))) : f = g := by
  funext j
  apply listOfPoly_injective
  have h1 : ∀ (F : Fin m → Negacyclic (ZMod (2 ^ w)) N),
      (((List.finRange m).flatMap fun k => listOfPoly (F k)).drop (j.val * N)).take N = listOfPoly (F j) := by
    intro F
    have hsplit : ∀ (l : List (Fin m)) (idx : ℕ) (hidx : idx < l.length),
        ((l.flatMap fun k => listOfPoly (F k)).drop (idx * N)).take N = listOfPoly (F l[idx]) := by
      intro l
      induction l with
      | nil => intro _ hidx; simp at hidx
      | cons a as ih =>
        intro idx hidx
        cases idx with
        | zero =>
          simp only [List.flatMap_cons, Nat.zero_mul, List.drop_zero, List.getElem_cons_zero]
          exact List.take_left' (length_listOfPoly (F a))
        | succ idx =>
          simp only [List.flatMap_cons, Nat.succ_mul, Nat.add_comm (idx * N) N, List.getElem_cons_succ]
          rw [← List.drop_drop, List.drop_left' (length_listOfPoly (F a))]
          exact ih idx (by simpa using hidx)
    have hj : j.val < (List.finRange m).length := by simp [j.isLt]
    simpa [List.getElem_finRange] using hsplit (List.finRange m) j.val hj
  rw [← h1 f, ← h1 g, h]

instance {κ : ℕ} : HasBits (BgvPK κ) where
  enc :=
    ⟨fun pk => fixedNatList (bgvWQ κ) (listOfPoly pk.a ++ listOfPoly pk.b), by
      intro p q h
      have hlist := fixedNatList_injective (by simp)
        (fun x hx => by
          rcases List.mem_append.mp hx with hx | hx
          · exact mem_listOfPoly_lt p.a hx
          · exact mem_listOfPoly_lt p.b hx)
        (fun x hx => by
          rcases List.mem_append.mp hx with hx | hx
          · exact mem_listOfPoly_lt q.a hx
          · exact mem_listOfPoly_lt q.b hx) h
      have hpair := List.append_inj hlist (by simp)
      cases p; cases q
      congr 1
      · exact listOfPoly_injective hpair.1
      · exact listOfPoly_injective hpair.2⟩

instance {κ : ℕ} : HasBits (BgvSK κ) where
  enc :=
    ⟨fun sk => fixedNatList (bgvWQ κ) (listOfPoly sk.s), by
      intro p q h
      have hlist := fixedNatList_injective (by simp)
        (fun x hx => mem_listOfPoly_lt p.s hx)
        (fun x hx => mem_listOfPoly_lt q.s hx) h
      cases p; cases q
      congr 1; exact listOfPoly_injective hlist⟩

instance {κ : ℕ} : HasBits (BgvEvk κ) where
  enc :=
    ⟨fun evk => fixedNatList (bgvWQP κ) (evkCoeffs evk), by
      intro p q h
      have hlist := fixedNatList_injective (by rw [evkCoeffs_length, evkCoeffs_length])
        (fun x hx => evkCoeffs_lt p hx) (fun x hx => evkCoeffs_lt q hx) h
      have hpair := List.append_inj hlist (by simp [length_flatMap_poly])
      cases p; cases q
      congr 1
      · exact flatMap_listOfPoly_inj hpair.1
      · exact flatMap_listOfPoly_inj hpair.2⟩

instance {κ : ℕ} : HasBits (BgvCT κ) where
  enc :=
    ⟨fun ct => match ct with
      | .fresh c0 c1 => false :: fixedNatList (bgvWQ κ) (listOfPoly c0 ++ listOfPoly c1)
      | .low c0 c1   => true  :: fixedNatList (bgvWLow κ) (listOfPoly c0 ++ listOfPoly c1), by
      intro p q h
      cases p with
      | fresh a0 a1 =>
        cases q with
        | low _ _ => simp at h
        | fresh b0 b1 =>
          simp only [List.cons.injEq, true_and] at h
          have hlist := fixedNatList_injective (by simp)
            (fun x hx => by
              rcases List.mem_append.mp hx with hx | hx
              · exact mem_listOfPoly_lt a0 hx
              · exact mem_listOfPoly_lt a1 hx)
            (fun x hx => by
              rcases List.mem_append.mp hx with hx | hx
              · exact mem_listOfPoly_lt b0 hx
              · exact mem_listOfPoly_lt b1 hx) h
          have hpair := List.append_inj hlist (by simp)
          congr 1
          · exact listOfPoly_injective hpair.1
          · exact listOfPoly_injective hpair.2
      | low a0 a1 =>
        cases q with
        | fresh _ _ => simp at h
        | low b0 b1 =>
          simp only [List.cons.injEq, true_and] at h
          have hlist := fixedNatList_injective (by simp)
            (fun x hx => by
              rcases List.mem_append.mp hx with hx | hx
              · exact mem_listOfPoly_lt a0 hx
              · exact mem_listOfPoly_lt a1 hx)
            (fun x hx => by
              rcases List.mem_append.mp hx with hx | hx
              · exact mem_listOfPoly_lt b0 hx
              · exact mem_listOfPoly_lt b1 hx) h
          have hpair := List.append_inj hlist (by simp)
          congr 1
          · exact listOfPoly_injective hpair.1
          · exact listOfPoly_injective hpair.2⟩

@[simp] theorem bits_bgvPK_length {κ : ℕ} (pk : BgvPK κ) :
    (bits pk).length = 2 * bgvN κ * bgvWQ κ := by
  change (fixedNatList (bgvWQ κ) (listOfPoly pk.a ++ listOfPoly pk.b)).length = _
  rw [length_fixedNatList, List.length_append, length_listOfPoly, length_listOfPoly]; ring

@[simp] theorem bits_bgvEvk_length {κ : ℕ} (evk : BgvEvk κ) :
    (bits evk).length = 2 * bgvWQ κ * bgvN κ * bgvWQP κ := by
  change (fixedNatList (bgvWQP κ) (evkCoeffs evk)).length = _
  rw [length_fixedNatList, evkCoeffs_length]

/-- Exact bit length of the public message `encodeTuple [bits (unary κ), bits (pk, evk)]` in `IndCPA`. -/
def bgvIndCPAPubLen (κ : ℕ) : ℕ :=
  (2 * κ + 1) +
  (2 * ((2 * (2 * bgvN κ * bgvWQ κ) + 1) + (2 * (2 * bgvWQ κ * bgvN κ * bgvWQP κ) + 1)) + 1)

private theorem length_encodeTuple_pair (u v : List Bool) :
    (encodeTuple [u, v]).length = (2 * u.length + 1) + (2 * v.length + 1) := by
  have h : encodeTuple [u, v] = frame u ++ frame v := by
    change frame u ++ (frame v ++ []) = _
    simp
  rw [h, List.length_append]
  have hf : ∀ w : List Bool, (frame w).length = 2 * w.length + 1 := fun w => by
    simp [frame]; omega
  rw [hf u, hf v]

theorem length_bgvIndCPAPub {κ : ℕ} (pk : BgvPK κ) (evk : BgvEvk κ) :
    (encodeTuple [bits (unary κ), bits (pk, evk)]).length = bgvIndCPAPubLen κ := by
  unfold bgvIndCPAPubLen
  rw [length_encodeTuple_pair]
  have hp : bits (pk, evk) = encodeTuple [bits pk, bits evk] := rfl
  rw [hp, length_encodeTuple_pair, bits_bgvPK_length, bits_bgvEvk_length, bits_unary, List.length_replicate]

/-! ## 3. List-level codecs for BGV plaintexts, gates, `bgvModDown`, bit decomposition, and decode -/

/-- Decode a `BgvPoly N` bitstring into `N` lifted residues in `[0, q)` representing `{-1, 0, 1}`:
`00 ↦ 0`, `10 ↦ 1`, `01 ↦ q - 1`. -/
def decodePlainLiftList (N q : ℕ) (bs : List Bool) : List ℕ :=
  (BitString.listRows N 2 bs).map fun r =>
    if r.getD 0 false then 1 else if r.getD 1 false then q - 1 else 0

/-- Encode a list of `N` mod-3 residues (`0, 1, 2`) into `BgvPoly N` bits. -/
def encodePlainList (xs : List ℕ) : List Bool :=
  xs.flatMap fun x =>
    if x % 3 = 0 then [false, false]
    else if x % 3 = 1 then [true, false]
    else [false, true]

/-- Decode `BgvGate` bits into `0` (`add`), `1` (`sub`), `2` (`mul`). -/
def decodeGateNat (bs : List Bool) : ℕ :=
  if bs.getD 0 false then 1 else if bs.getD 1 false then 2 else 0

/-- List-level `bgvModDownCoeff`: drops `2*d` bits (`D = 4^d`), returning `(x + 3*c) / D mod 2^wKeep`
using pure natural-number arithmetic (`(x + 3*(u - D))/D = (x + 3*u)/D - 3`). -/
def bgvModDownNat (qKeep D inv3 x : ℕ) : ℕ :=
  let r := x % D
  let u := (r * inv3) % D
  let qPos := (x + 3 * u) / D
  if u ≤ D / 2 then qPos % qKeep else (qPos + qKeep - 3 % qKeep) % qKeep

/-- List-level polynomial `bgvModDown`. -/
def bgvModDownList (wKeep d : ℕ) (xs : List ℕ) : List ℕ :=
  let qKeep := 2 ^ wKeep
  let D := 2 ^ (2 * d)
  let inv3 := (D - 1) / 3
  xs.map (bgvModDownNat qKeep D inv3)

/-- List-level base-2 bit decomposition: returns `w` binary lists of length `N`. -/
def bitDecompList (N w : ℕ) (xs : List ℕ) : List (List ℕ) :=
  (List.range w).map fun j =>
    (List.range N).map fun i => if (xs.getD i 0).testBit j then 1 else 0

/-- List-level centered mod-3 decoding of a phase polynomial over `ZMod (2^K)`. -/
def centeredMod3List (K : ℕ) (xs : List ℕ) : List ℕ :=
  let q := 2 ^ K
  let half := 2 ^ (K - 1)
  xs.map fun x : ℕ =>
    let z : ℤ := if x < half then (x : ℤ) else (x : ℤ) - (q : ℤ)
    (z % 3).toNat

/-! ## 4. Exact algebraic correctness of list-level codecs -/

theorem polyOfList_decodePlainLiftList {N q : ℕ} [NeZero q] (hq : 1 ≤ q) (m : BgvPoly N) :
    polyOfList N q (decodePlainLiftList N q (bits m)) = redPoly q N (liftPlain m) := by
  ext i
  simp only [polyOfList, decodePlainLiftList, redPoly_coeffs, liftPlain, Negacyclic.coeffs_ofCoeffs]
  have hi : i.val < ((BitString.listRows N 2 (bits m)).map fun r =>
      if r.getD 0 false then 1 else if r.getD 1 false then q - 1 else 0).length := by
    simp [i.isLt]
  rw [List.getD_eq_getElem _ _ hi]
  simp only [List.getElem_map, BitString.listRows, List.getElem_range]
  have hrow : BitString.listRow 2 i.val (bits m) = encodeZMod3 (m.coeffs i) := by
    have hbits : bits m = (List.ofFn m.coeffs).flatMap encodeZMod3 := rfl
    rw [hbits]
    have hi' : i.val < (List.ofFn m.coeffs).length := by simp [i.isLt]
    simpa [List.append_nil] using
      BitString.listRow_flatMap_append encodeZMod3 (List.ofFn m.coeffs)
        (fun _ _ => encodeZMod3_length _) [] i.val hi'
  rw [hrow]
  have hv : (m.coeffs i).val < 3 := (m.coeffs i).val_lt
  rcases (show (m.coeffs i).val = 0 ∨ (m.coeffs i).val = 1 ∨ (m.coeffs i).val = 2 by omega) with h | h | h
  · simp [encodeZMod3, liftMod3, h]
  · simp [encodeZMod3, liftMod3, h]
  · simp only [encodeZMod3, liftMod3, h, List.getD_cons_zero, List.getD_cons_succ, Bool.false_eq_true,
      ↓reduceIte, Int.cast_neg, Int.cast_one]
    rw [Nat.cast_sub hq, ZMod.natCast_self, zero_sub, Nat.cast_one]

theorem encodePlainList_spec {N : ℕ} (m : BgvPoly N) :
    encodePlainList (List.ofFn fun i : Fin N => (m.coeffs i).val) = bits m := by
  change ((List.ofFn fun i : Fin N => (m.coeffs i).val).flatMap _) =
    (List.ofFn m.coeffs).flatMap encodeZMod3
  rw [List.ofFn_eq_map, List.ofFn_eq_map, List.flatMap_map, List.flatMap_map]
  congr 1; funext i
  have hv : (m.coeffs i).val < 3 := (m.coeffs i).val_lt
  rcases (show (m.coeffs i).val = 0 ∨ (m.coeffs i).val = 1 ∨ (m.coeffs i).val = 2 by omega) with h | h | h <;>
    simp [encodeZMod3, h]

theorem decodeGateNat_bits (g : BgvGate) :
    decodeGateNat (bits g) = match g with | .add => 0 | .sub => 1 | .mul => 2 := by
  cases g <;> rfl

theorem bgvModDownList_spec {N : ℕ} (wKeep d : ℕ) (p : Negacyclic (ZMod (2 ^ (wKeep + 2 * d))) N) :
    polyOfList N (2 ^ wKeep) (bgvModDownList wKeep d (listOfPoly p)) =
      (bgvModDownPoly wKeep d p).1 := by
  ext i
  simp only [polyOfList, bgvModDownList, bgvModDownPoly, Negacyclic.coeffs_ofCoeffs]
  have hi : i.val < ((listOfPoly p).map (bgvModDownNat (2 ^ wKeep) (2 ^ (2 * d)) ((2 ^ (2 * d) - 1) / 3))).length := by
    simp [i.isLt]
  rw [List.getD_eq_getElem _ _ hi, List.getElem_map]
  simp only [listOfPoly, List.getElem_ofFn, bgvModDownNat, bgvModDownCoeff, Fin.eta]
  clear hi
  have h4 : 2 ^ (2 * d) = 4 ^ d := by rw [pow_mul]; rfl
  rw [h4]
  set x := (p.coeffs i).val
  set D := 4 ^ d
  set u := x % D * ((D - 1) / 3) % D
  have hDpos : 0 < D := by positivity
  by_cases hle : u ≤ D / 2
  · simp only [hle, ↓reduceIte, ZMod.natCast_mod]
    have hdiv : ((x : ℤ) + 3 * (u : ℤ)) / (D : ℤ) = (((x + 3 * u) / D : ℕ) : ℤ) := by
      have : ((x : ℤ) + 3 * (u : ℤ)) = ((x + 3 * u : ℕ) : ℤ) := by push_cast; ring
      rw [this, Int.natCast_ediv]
    rw [hdiv, Int.cast_natCast]
  · simp only [hle, ↓reduceIte, ZMod.natCast_mod]
    have hsub : 3 % 2 ^ wKeep ≤ (x + 3 * u) / D + 2 ^ wKeep :=
      le_trans (le_of_lt (Nat.mod_lt 3 (by positivity))) (Nat.le_add_left _ _)
    rw [Nat.cast_sub hsub, Nat.cast_add, ZMod.natCast_self, add_zero, ZMod.natCast_mod]
    have hdiv : ((x : ℤ) + 3 * ((u : ℤ) - (D : ℤ))) / (D : ℤ) = (((x + 3 * u) / D : ℕ) : ℤ) - 3 := by
      have hre : ((x : ℤ) + 3 * ((u : ℤ) - (D : ℤ))) = ((x + 3 * u : ℕ) : ℤ) + (-3) * (D : ℤ) := by
        push_cast; ring
      rw [hre, Int.add_mul_ediv_right _ _ (by positivity : (D : ℤ) ≠ 0), Int.natCast_ediv]
      ring
    rw [hdiv, Int.cast_sub, Int.cast_natCast, Int.cast_ofNat]
    rfl

theorem length_bgvModDownList (wKeep d : ℕ) (xs : List ℕ) :
    (bgvModDownList wKeep d xs).length = xs.length := by simp [bgvModDownList]

theorem mem_bgvModDownList_lt (wKeep d : ℕ) (xs : List ℕ) {x : ℕ}
    (hx : x ∈ bgvModDownList wKeep d xs) : x < 2 ^ wKeep := by
  obtain ⟨y, _, rfl⟩ := List.mem_map.mp hx
  simp only [bgvModDownNat]
  split_ifs <;> exact Nat.mod_lt _ (by positivity)

theorem bitDecompList_spec {N w : ℕ} (d₀ : Negacyclic (ZMod (2 ^ w)) N) (j : Fin w) (q : ℕ) [NeZero q] :
    polyOfList N q ((bitDecompList N w (listOfPoly d₀)).getD j.val []) =
      redPoly q N (bitDecomp w d₀ j) := by
  ext i
  simp only [polyOfList, bitDecompList, redPoly_coeffs, bitDecomp, Negacyclic.coeffs_ofCoeffs]
  have hj : j.val < ((List.range w).map fun j =>
      (List.range N).map fun i => if ((listOfPoly d₀).getD i 0).testBit j then 1 else 0).length := by
    simp [j.isLt]
  rw [List.getD_eq_getElem _ _ hj, List.getElem_map, List.getElem_range]
  have hi : i.val < ((List.range N).map fun i => if ((listOfPoly d₀).getD i 0).testBit j.val then 1 else 0).length := by
    simp [i.isLt]
  rw [List.getD_eq_getElem _ _ hi, List.getElem_map, List.getElem_range, getD_listOfPoly]
  split_ifs <;> simp

theorem centeredMod3List_spec {N K : ℕ} (p : Negacyclic (ZMod (2 ^ K)) N) :
    centeredMod3List K (listOfPoly p) =
      List.ofFn fun i : Fin N => ((redPoly 3 N (centeredPolyLift K p)).coeffs i).val := by
  apply List.ext_getElem (by simp [centeredMod3List])
  intro i h1 h2
  simp only [centeredMod3List, listOfPoly, List.getElem_map, List.getElem_ofFn,
    redPoly_coeffs, centeredPolyLift, centeredLift]
  set z : ℤ := if (p.coeffs ⟨i, by simpa using h2⟩).val < 2 ^ (K - 1)
    then ((p.coeffs ⟨i, by simpa using h2⟩).val : ℤ)
    else ((p.coeffs ⟨i, by simpa using h2⟩).val : ℤ) - (2 ^ K : ℕ)
  have hnn : (0 : ℤ) ≤ z % 3 := Int.emod_nonneg _ (by decide)
  have hlt : z % 3 < 3 := Int.emod_lt_of_pos _ (by decide)
  have hcast : (z : ZMod 3) = (((z % 3).toNat : ℕ) : ZMod 3) := by
    rw [← Int.cast_natCast, Int.toNat_of_nonneg hnn]
    exact (ZMod.intCast_mod z 3).symm
  rw [hcast, ZMod.val_natCast, Nat.mod_eq_of_lt (by omega)]
  simp only [z, Nat.cast_pow, Nat.cast_ofNat]

/-! ## 5. Polynomial-time certificates for BGV parameters and codecs -/

theorem bgvN_le (κ : ℕ) : bgvN κ ≤ 2 * (κ + 1) := by
  unfold bgvN
  have hpos : 0 < κ + 1 := Nat.succ_pos κ
  have h1 : 1 ≤ Nat.size (κ + 1) := Nat.size_pos.mpr hpos
  have hge : 2 ^ (Nat.size (κ + 1) - 1) ≤ κ + 1 := by
    by_contra hlt
    have hlt' : κ + 1 < 2 ^ (Nat.size (κ + 1) - 1) := Nat.lt_of_not_ge hlt
    have := Nat.size_le.mpr hlt'
    omega
  have hpow : 2 ^ Nat.size (κ + 1) = 2 * 2 ^ (Nat.size (κ + 1) - 1) := by
    conv_lhs => rw [show Nat.size (κ + 1) = (Nat.size (κ + 1) - 1) + 1 by omega, pow_succ, mul_comm]
  omega

@[fun_prop] theorem computableInPolyTime_size_succ {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => Nat.size (f x + 1)) enc encUnary := by
  have hbin : ComputableInPolyTime (fun x => f x + 1) enc encNat :=
    (ComputableInPolyTime.of_tidy ComputableTidilyInPolyTime.unary_to_binary).comp (by fun_prop)
  exact ComputableInPolyTime.binary_size.comp hbin

@[fun_prop] theorem computableInPolyTime_bgvN {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvN (f x)) enc encUnary := by
  unfold bgvN
  have hval : ComputableInPolyTime (fun x => 2 ^ Nat.size (f x + 1)) enc encNat :=
    ComputableInPolyTime.binary_two_pow.comp (computableInPolyTime_size_succ hf)
  have hbd : ComputableInPolyTime (fun x => 2 * (f x + 1)) enc encUnary := by fun_prop
  exact ComputableInPolyTime.binary_to_unary_bounded hval hbd (fun x => bgvN_le (f x))

@[fun_prop] theorem computableInPolyTime_bgvLowHalf {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvLowHalf (f x)) enc encUnary := by
  unfold bgvLowHalf; fun_prop

@[fun_prop] theorem computableInPolyTime_bgvDropHalf {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvDropHalf (f x)) enc encUnary := by
  unfold bgvDropHalf; fun_prop

@[fun_prop] theorem computableInPolyTime_bgvQHalf {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvQHalf (f x)) enc encUnary := by
  unfold bgvQHalf; fun_prop

@[fun_prop] theorem computableInPolyTime_bgvPHalf {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvPHalf (f x)) enc encUnary := by
  unfold bgvPHalf; fun_prop

@[fun_prop] theorem computableInPolyTime_bgvWLow {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvWLow (f x)) enc encUnary := by
  unfold bgvWLow; fun_prop

@[fun_prop] theorem computableInPolyTime_bgvWQ {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvWQ (f x)) enc encUnary := by
  unfold bgvWQ; fun_prop

@[fun_prop] theorem computableInPolyTime_bgvWP {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvWP (f x)) enc encUnary := by
  unfold bgvWP; fun_prop

@[fun_prop] theorem computableInPolyTime_bgvWQP {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvWQP (f x)) enc encUnary := by
  unfold bgvWQP; fun_prop

@[fun_prop] theorem computableInPolyTime_bgvQLow {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvQLow (f x)) enc encNat := by
  unfold bgvQLow; exact ComputableInPolyTime.binary_two_pow.comp (by fun_prop)

@[fun_prop] theorem computableInPolyTime_bgvQ {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvQ (f x)) enc encNat := by
  unfold bgvQ; exact ComputableInPolyTime.binary_two_pow.comp (by fun_prop)

@[fun_prop] theorem computableInPolyTime_bgvP {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvP (f x)) enc encNat := by
  unfold bgvP; exact ComputableInPolyTime.binary_two_pow.comp (by fun_prop)

@[fun_prop] theorem computableInPolyTime_bgvQP {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvQP (f x)) enc encNat := by
  unfold bgvQP; exact ComputableInPolyTime.binary_two_pow.comp (by fun_prop)

@[fun_prop] theorem computableInPolyTime_bgvEta {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => bgvEta (f x)) enc encUnary := by
  unfold bgvEta; fun_prop

@[fun_prop] theorem computableInPolyTime_decodePlainLiftList {α : Type} {enc : α ↪ List Bool}
    {N q : α → ℕ} {bs : α → List Bool}
    (hN : ComputableInPolyTime N enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (hbs : ComputableInPolyTime bs enc encBits) :
    ComputableInPolyTime (fun x => decodePlainLiftList (N x) (q x) (bs x)) enc (encList encNat) := by
  unfold decodePlainLiftList
  have hrows : ComputableInPolyTime (fun x => BitString.listRows (N x) 2 (bs x))
      enc (encList encBits) := by fun_prop
  refine ComputableInPolyTime.mapWithInput hrows ?_
  have hb0 : ComputableInPolyTime (fun p : α × List Bool => p.2.getD 0 false)
      (encPair enc encBits) encBool := by
    have hL : ComputableInPolyTime (fun p : α × List Bool => p.2) (encPair enc encBits) (encList encBool) :=
      .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp (ComputableTidilyInPolyTime.snd enc encBits))
    fun_prop
  have hb1 : ComputableInPolyTime (fun p : α × List Bool => p.2.getD 1 false)
      (encPair enc encBits) encBool := by
    have hL : ComputableInPolyTime (fun p : α × List Bool => p.2) (encPair enc encBits) (encList encBool) :=
      .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp (ComputableTidilyInPolyTime.snd enc encBits))
    fun_prop
  have hqm1 : ComputableInPolyTime (fun p : α × List Bool => q p.1 - 1) (encPair enc encBits) encNat :=
    ComputableInPolyTime.binary_sub' (hq.comp (ComputableInPolyTime.fst enc encBits))
      (ComputableInPolyTime.const 1)
  exact ComputableInPolyTime.ite' hb0 (ComputableInPolyTime.const 1)
    (ComputableInPolyTime.ite' hb1 hqm1 (ComputableInPolyTime.const 0))

@[fun_prop] theorem computableInPolyTime_encodePlainList {α : Type} {enc : α ↪ List Bool}
    {xs : α → List ℕ} (hxs : ComputableInPolyTime xs enc (encList encNat)) :
    ComputableInPolyTime (fun x => encodePlainList (xs x)) enc encBits := by
  unfold encodePlainList
  refine .of_tidy (ComputableTidilyInPolyTime.flatMapToBitsWithInput hxs.tidy ?_)
  have hm : ComputableInPolyTime (fun p : α × ℕ => p.2 % 3) (encPair enc encNat) encNat :=
    .of_tidy (ComputableTidilyInPolyTime.binary_mod' (ComputableTidilyInPolyTime.snd enc encNat)
      (ComputableTidilyInPolyTime.const 3))
  have h0 : ComputableInPolyTime (fun p : α × ℕ => decide (p.2 % 3 = 0)) (encPair enc encNat) encBool := by
    fun_prop
  have h1 : ComputableInPolyTime (fun p : α × ℕ => decide (p.2 % 3 = 1)) (encPair enc encNat) encBool := by
    fun_prop
  have hite : ComputableInPolyTime
      (fun p : α × ℕ => if p.2 % 3 = 0 then [false, false] else if p.2 % 3 = 1 then [true, false] else [false, true])
      (encPair enc encNat) encBits := by
    simpa only [decide_eq_true_eq] using ComputableInPolyTime.ite' h0
      (ComputableInPolyTime.const [false, false])
      (ComputableInPolyTime.ite' h1 (ComputableInPolyTime.const [true, false])
        (ComputableInPolyTime.const [false, true]))
  exact hite.tidy

@[fun_prop] theorem computableInPolyTime_decodeGateNat {α : Type} {enc : α ↪ List Bool}
    {bs : α → List Bool} (hbs : ComputableInPolyTime bs enc encBits) :
    ComputableInPolyTime (fun x => decodeGateNat (bs x)) enc encUnary := by
  unfold decodeGateNat
  have hL : ComputableInPolyTime bs enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
  have hb0 : ComputableInPolyTime (fun x => (bs x).getD 0 false) enc encBool := by fun_prop
  have hb1 : ComputableInPolyTime (fun x => (bs x).getD 1 false) enc encBool := by fun_prop
  exact ComputableInPolyTime.ite' hb0 (ComputableInPolyTime.const 1)
    (ComputableInPolyTime.ite' hb1 (ComputableInPolyTime.const 2) (ComputableInPolyTime.const 0))

private theorem computableInPolyTime_bgvModDownNat :
    ComputableInPolyTime (fun p : (ℕ × ℕ) × (ℕ × ℕ) => bgvModDownNat p.1.1 p.1.2 p.2.1 p.2.2)
      (encPair (encPair encNat encNat) (encPair encNat encNat)) encNat := by
  unfold bgvModDownNat
  let encIn := encPair (encPair encNat encNat) (encPair encNat encNat)
  have hqKeep : ComputableInPolyTime (fun p : (ℕ × ℕ) × (ℕ × ℕ) => p.1.1) encIn encNat := by fun_prop
  have hD : ComputableInPolyTime (fun p : (ℕ × ℕ) × (ℕ × ℕ) => p.1.2) encIn encNat := by fun_prop
  have hinv3 : ComputableInPolyTime (fun p : (ℕ × ℕ) × (ℕ × ℕ) => p.2.1) encIn encNat := by fun_prop
  have hx : ComputableInPolyTime (fun p : (ℕ × ℕ) × (ℕ × ℕ) => p.2.2) encIn encNat := by fun_prop
  have hr : ComputableInPolyTime (fun p : (ℕ × ℕ) × (ℕ × ℕ) => p.2.2 % p.1.2) encIn encNat :=
    .of_tidy (ComputableTidilyInPolyTime.binary_mod' hx.tidy hD.tidy)
  have hu : ComputableInPolyTime (fun p : (ℕ × ℕ) × (ℕ × ℕ) => (p.2.2 % p.1.2 * p.2.1) % p.1.2) encIn encNat :=
    .of_tidy (ComputableTidilyInPolyTime.binary_mod' (ComputableInPolyTime.binary_mul' hr hinv3).tidy hD.tidy)
  have hD2 : ComputableInPolyTime (fun p : (ℕ × ℕ) × (ℕ × ℕ) => p.1.2 / 2) encIn encNat :=
    ComputableInPolyTime.binary_div' hD (ComputableInPolyTime.const 2)
  have hle : ComputableInPolyTime
      (fun p : (ℕ × ℕ) × (ℕ × ℕ) => decide ((p.2.2 % p.1.2 * p.2.1) % p.1.2 ≤ p.1.2 / 2))
      encIn encBool := by fun_prop
  have hqPos := ComputableInPolyTime.binary_div'
    (ComputableInPolyTime.binary_add' hx (ComputableInPolyTime.binary_mul' (ComputableInPolyTime.const 3) hu)) hD
  have hbr1 : ComputableInPolyTime _ encIn encNat :=
    .of_tidy (ComputableTidilyInPolyTime.binary_mod' hqPos.tidy hqKeep.tidy)
  have h3m : ComputableInPolyTime _ encIn encNat :=
    .of_tidy (ComputableTidilyInPolyTime.binary_mod' (ComputableTidilyInPolyTime.const 3) hqKeep.tidy)
  have hbr2 : ComputableInPolyTime _ encIn encNat :=
    .of_tidy (ComputableTidilyInPolyTime.binary_mod'
      (ComputableInPolyTime.binary_sub' (ComputableInPolyTime.binary_add' hqPos hqKeep) h3m).tidy hqKeep.tidy)
  simpa only [decide_eq_true_eq] using ComputableInPolyTime.ite' hle hbr1 hbr2

theorem computableInPolyTime_bgvModDownList {α : Type} {enc : α ↪ List Bool}
    {wKeep d : α → ℕ} {xs : α → List ℕ}
    (hwKeep : ComputableInPolyTime wKeep enc encUnary)
    (hd : ComputableInPolyTime d enc encUnary)
    (hxs : ComputableInPolyTime xs enc (encList encNat)) :
    ComputableInPolyTime (fun x => bgvModDownList (wKeep x) (d x) (xs x)) enc (encList encNat) := by
  unfold bgvModDownList
  refine ComputableInPolyTime.mapWithInput hxs ?_
  let encIn := encPair enc encNat
  have hqKeep : ComputableInPolyTime (fun p : α × ℕ => 2 ^ wKeep p.1) encIn encNat :=
    ComputableInPolyTime.binary_two_pow.comp (hwKeep.comp (ComputableInPolyTime.fst enc encNat))
  have hD : ComputableInPolyTime (fun p : α × ℕ => 2 ^ (2 * d p.1)) encIn encNat :=
    ComputableInPolyTime.binary_two_pow.comp (by fun_prop)
  have hinv3 : ComputableInPolyTime (fun p : α × ℕ => (2 ^ (2 * d p.1) - 1) / 3) encIn encNat :=
    ComputableInPolyTime.binary_div'
      (ComputableInPolyTime.binary_sub' hD (ComputableInPolyTime.const 1))
      (ComputableInPolyTime.const 3)
  have hx : ComputableInPolyTime (fun p : α × ℕ => p.2) encIn encNat :=
    ComputableInPolyTime.snd enc encNat
  exact computableInPolyTime_bgvModDownNat.comp ((hqKeep.prod hD).prod (hinv3.prod hx))

@[fun_prop] theorem computableInPolyTime_bitDecompList {α : Type} {enc : α ↪ List Bool}
    {N w : α → ℕ} {xs : α → List ℕ}
    (hN : ComputableInPolyTime N enc encUnary)
    (hw : ComputableInPolyTime w enc encUnary)
    (hxs : ComputableInPolyTime xs enc (encList encNat)) :
    ComputableInPolyTime (fun x => bitDecompList (N x) (w x) (xs x)) enc (encList (encList encNat)) := by
  unfold bitDecompList
  have hwR : ComputableInPolyTime (fun x => List.range (w x)) enc (encList encUnary) := by fun_prop
  refine ComputableInPolyTime.mapWithInput hwR ?_
  have hNR : ComputableInPolyTime (fun p : α × ℕ => List.range (N p.1))
      (encPair enc encUnary) (encList encUnary) := by fun_prop
  refine ComputableInPolyTime.mapWithInput hNR ?_
  have hval : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => (xs r.1.1).getD r.2 0)
      (encPair (encPair enc encUnary) encUnary) encNat := by fun_prop
  have hj : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => r.1.2)
      (encPair (encPair enc encUnary) encUnary) encUnary := by fun_prop
  have htb : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => ((xs r.1.1).getD r.2 0).testBit r.1.2)
      (encPair (encPair enc encUnary) encUnary) encBool := by
    have hj1 : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => r.1.2 + 1)
        (encPair (encPair enc encUnary) encUnary) encUnary := by fun_prop
    have hlow : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => BitString.lowBits (r.1.2 + 1) ((xs r.1.1).getD r.2 0))
        (encPair (encPair enc encUnary) encUnary) (encList encBool) :=
      .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp
        (ComputableTidilyInPolyTime.bitsLow hj1.tidy hval.tidy))
    have hget : ComputableInPolyTime
        (fun r : (α × ℕ) × ℕ => (BitString.lowBits (r.1.2 + 1) ((xs r.1.1).getD r.2 0)).getD r.1.2 false)
        (encPair (encPair enc encUnary) encUnary) encBool := by fun_prop
    convert hget using 1
    funext r
    have hlen : r.1.2 < (BitString.lowBits (r.1.2 + 1) ((xs r.1.1).getD r.2 0)).length := by
      simp [BitString.lowBits]
    rw [List.getD_eq_getElem _ _ hlen]
    simp [BitString.lowBits]
  exact ComputableInPolyTime.ite' htb (ComputableInPolyTime.const 1) (ComputableInPolyTime.const 0)

theorem computableInPolyTime_centeredMod3List {α : Type} {enc : α ↪ List Bool}
    {K : α → ℕ} {xs : α → List ℕ}
    (hK : ComputableInPolyTime K enc encUnary)
    (hxs : ComputableInPolyTime xs enc (encList encNat)) :
    ComputableInPolyTime (fun x => centeredMod3List (K x) (xs x)) enc (encList encNat) := by
  unfold centeredMod3List
  refine ComputableInPolyTime.mapWithInput hxs ?_
  let encIn := encPair enc encNat
  have hq : ComputableInPolyTime (fun p : α × ℕ => 2 ^ K p.1) encIn encNat :=
    ComputableInPolyTime.binary_two_pow.comp (hK.comp (ComputableInPolyTime.fst enc encNat))
  have hhalf : ComputableInPolyTime (fun p : α × ℕ => 2 ^ (K p.1 - 1)) encIn encNat :=
    ComputableInPolyTime.binary_two_pow.comp (by fun_prop)
  have hx : ComputableInPolyTime (fun p : α × ℕ => p.2) encIn encNat :=
    ComputableInPolyTime.snd enc encNat
  have hlt : ComputableInPolyTime (fun p : α × ℕ => decide (p.2 < 2 ^ (K p.1 - 1))) encIn encBool := by
    fun_prop
  have hxZ := ComputableInPolyTime.intBin_natCast.comp hx
  have hqZ := ComputableInPolyTime.intBin_natCast.comp hq
  have hz : ComputableInPolyTime
      (fun p : α × ℕ => if p.2 < 2 ^ (K p.1 - 1) then (p.2 : ℤ) else (p.2 : ℤ) - ((2 ^ K p.1 : ℕ) : ℤ))
      encIn encIntBin := by
    simpa only [decide_eq_true_eq, Function.comp_apply] using ComputableInPolyTime.ite' hlt hxZ
      (ComputableInPolyTime.intBin_sub.comp (hxZ.prod hqZ))
  exact ComputableInPolyTime.intBin_emodNat' hz (ComputableInPolyTime.const 3)

end MxxImplFHEBgv
