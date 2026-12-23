import LatticeIR.PolyMachine
import SigabaNeoStd.Lattices.ModuleLWE
import CslibFrontier.Foundations.Data.BitString.List.Binary
import CslibFrontier.Foundations.Data.BitString.List
import CslibFrontier.Probability.BitString
import CslibFrontier.Probability.BitString.List
import CslibFrontier.Probability.UniformNat
import CslibFrontier.Computability.Machines.Turing.MultiTape.Complexity.PolyTime.BitString
import CslibFrontier.Computability.Machines.Turing.MultiTape.Complexity.PolyTime.Int.BinaryDiv

/-!
# Shared Fixed-Width Binary Codecs & Exact Coin-Sampling Lemmas (`LatticeIR.FixedBits`)

Provides scheme-agnostic building blocks shared by BGV and TFHE:
1. Fixed-width `w`-bit MSB encoding `fixedNat w x := (BitString.lowBits w x).reverse` (length `w`,
   decoding via `BitString.binaryValue`) with `ComputableInPolyTime` certificates.
2. Fixed-width list encoding `fixedNatList w xs` (length `xs.length * w`) and decoding
   `decodeFixedNatList n w bs` via `BitString.listRows`.
3. Exact coin-to-uniform (`BitString.uniformList w → PMF.uniformOfFintype (ZMod (2^w))`),
   coin-to-CBD (`BitString.uniformList (2*η) → ModuleLWE.coeffLaw q (.cbd η)`), and
   `BitString.uniformList (n * w) → SigabaNeo.Lattices.sampleList` bridges.
-/

namespace LatticeIR

open SigabaNeo SigabaNeo.Lattices Cslib Cslib.BitString Cslib.Probability
open Turing Turing.MultiTapeTM

/-! ## 1. Fixed-width `w`-bit binary natural encoding -/

/-- Exact `w`-bit MSB encoding of `x % 2^w`, always of length `w`. -/
def fixedNat (w x : ℕ) : List Bool :=
  (BitString.lowBits w x).reverse

@[simp] theorem length_fixedNat (w x : ℕ) : (fixedNat w x).length = w := by
  simp [fixedNat]

theorem binaryValue_fixedNat (w x : ℕ) : BitString.binaryValue (fixedNat w x) = x % 2 ^ w := by
  induction w generalizing x with
  | zero =>
    simp [fixedNat, BitString.lowBits, BitString.binaryValue, Nat.mod_one]
  | succ w ih =>
    unfold fixedNat BitString.lowBits
    rw [List.range_succ_eq_map, List.map_cons, List.reverse_cons, BitString.binaryValue_snoc]
    have hmap : ((List.range w).map Nat.succ).map x.testBit =
        (List.range w).map (x / 2).testBit := by
      rw [List.map_map]
      exact List.map_congr_left fun j _ => Nat.testBit_succ x j
    have ih' : BitString.binaryValue ((List.range w).map (x / 2).testBit).reverse = (x / 2) % 2 ^ w := ih (x / 2)
    rw [hmap, ih', Nat.testBit_zero]
    have hpow : 2 ^ (w + 1) = 2 * 2 ^ w := by rw [pow_succ, mul_comm]
    have hdiv2 : x % (2 * 2 ^ w) / 2 = x / 2 % 2 ^ w := Nat.mod_mul_right_div_self x 2 (2 ^ w)
    have hmod2 : x % (2 * 2 ^ w) % 2 = x % 2 := Nat.mod_mul_right_mod x 2 (2 ^ w)
    rw [hpow]
    by_cases hodd : x % 2 = 1
    · simp only [hodd, decide_true, Bool.toNat_true]; omega
    · have hev : x % 2 = 0 := by omega
      simp only [hev, show (0 : ℕ) ≠ 1 by decide, decide_false, Bool.toNat_false]; omega

theorem binaryValue_fixedNat_of_lt {w x : ℕ} (hx : x < 2 ^ w) :
    BitString.binaryValue (fixedNat w x) = x := by
  rw [binaryValue_fixedNat, Nat.mod_eq_of_lt hx]

theorem fixedNat_binaryValue {w : ℕ} {bs : List Bool} (h : bs.length = w) :
    fixedNat w (BitString.binaryValue bs) = bs := by
  apply BitString.binaryValue_injective_of_length_eq
  · simp [h]
  · rw [binaryValue_fixedNat_of_lt (h ▸ BitString.binaryValue_lt_two_pow bs)]

theorem fixedNat_injective {w : ℕ} {a b : ℕ} (ha : a < 2 ^ w) (hb : b < 2 ^ w)
    (h : fixedNat w a = fixedNat w b) : a = b := by
  have hv := congrArg BitString.binaryValue h
  rwa [binaryValue_fixedNat_of_lt ha, binaryValue_fixedNat_of_lt hb] at hv

/-- Fixed-width encoding of a list of naturals (concatenation of `w`-bit blocks). -/
def fixedNatList (w : ℕ) (xs : List ℕ) : List Bool :=
  xs.flatMap (fixedNat w)

@[simp] theorem length_fixedNatList (w : ℕ) (xs : List ℕ) :
    (fixedNatList w xs).length = xs.length * w := by
  induction xs with
  | nil => simp [fixedNatList]
  | cons x xs ih =>
    simp only [fixedNatList, List.flatMap_cons, List.length_append, length_fixedNat, List.length_cons]
    change w + (fixedNatList w xs).length = (xs.length + 1) * w
    rw [ih]; ring

/-- Decode `n` fixed-width `w`-bit blocks from a raw bit string into a list of naturals. -/
def decodeFixedNatList (n w : ℕ) (bs : List Bool) : List ℕ :=
  (BitString.listRows n w bs).map BitString.binaryValue

@[simp] theorem length_decodeFixedNatList (n w : ℕ) (bs : List Bool) :
    (decodeFixedNatList n w bs).length = n := by
  simp [decodeFixedNatList]

theorem decodeFixedNatList_fixedNatList {w : ℕ} (xs : List ℕ) (hxs : ∀ x ∈ xs, x < 2 ^ w) :
    decodeFixedNatList xs.length w (fixedNatList w xs) = xs := by
  unfold decodeFixedNatList fixedNatList
  apply List.ext_getElem
  · simp
  · intro i h1 h2
    simp only [List.getElem_map, BitString.listRows, List.getElem_range]
    have hrow : BitString.listRow w i (xs.flatMap (fixedNat w)) = fixedNat w xs[i] := by
      simpa only [List.append_nil] using
        BitString.listRow_flatMap_append (fixedNat w) xs (fun _ _ => length_fixedNat w _) [] i h2
    rw [hrow]
    exact binaryValue_fixedNat_of_lt (hxs xs[i] (List.getElem_mem h2))

theorem fixedNatList_injective {w : ℕ} {xs ys : List ℕ}
    (hlen : xs.length = ys.length)
    (hx : ∀ x ∈ xs, x < 2 ^ w) (hy : ∀ y ∈ ys, y < 2 ^ w)
    (h : fixedNatList w xs = fixedNatList w ys) : xs = ys := by
  have hd := congrArg (decodeFixedNatList xs.length w) h
  rw [decodeFixedNatList_fixedNatList xs hx, hlen, decodeFixedNatList_fixedNatList ys hy] at hd
  exact hd

/-! ## 2. Polynomial-time certificates for fixed-width codecs and CBD -/

@[fun_prop] theorem computableInPolyTime_fixedNat {α : Type} {enc : α ↪ List Bool}
    {width value : α → ℕ}
    (hwidth : ComputableInPolyTime width enc encUnary)
    (hvalue : ComputableInPolyTime value enc encNat) :
    ComputableInPolyTime (fun a => fixedNat (width a) (value a)) enc encBits := by
  unfold fixedNat
  have hlow : ComputableInPolyTime (fun a => BitString.lowBits (width a) (value a)) enc encBits :=
    .of_tidy (ComputableTidilyInPolyTime.bitsLow hwidth.tidy hvalue.tidy)
  exact ComputableInPolyTime.of_tidy (ComputableTidilyInPolyTime.bitsReverse.comp hlow.tidy)

@[fun_prop] theorem computableInPolyTime_fixedNatList {α : Type} {enc : α ↪ List Bool}
    {width : α → ℕ} {xs : α → List ℕ}
    (hwidth : ComputableInPolyTime width enc encUnary)
    (hxs : ComputableInPolyTime xs enc (encList encNat)) :
    ComputableInPolyTime (fun a => fixedNatList (width a) (xs a)) enc encBits := by
  unfold fixedNatList
  refine .of_tidy (ComputableTidilyInPolyTime.flatMapToBitsWithInput hxs.tidy ?_)
  have h1 : ComputableInPolyTime (fun p : α × ℕ => fixedNat (width p.1) p.2)
      (encPair enc encNat) encBits := by fun_prop
  exact h1.tidy

@[fun_prop] theorem computableInPolyTime_decodeFixedNatList {α : Type} {enc : α ↪ List Bool}
    {count width : α → ℕ} {bs : α → List Bool}
    (hcount : ComputableInPolyTime count enc encUnary)
    (hwidth : ComputableInPolyTime width enc encUnary)
    (hbs : ComputableInPolyTime bs enc encBits) :
    ComputableInPolyTime (fun a => decodeFixedNatList (count a) (width a) (bs a))
      enc (encList encNat) := by
  unfold decodeFixedNatList
  have hrows : ComputableInPolyTime (fun a => BitString.listRows (count a) (width a) (bs a))
      enc (encList encBits) := by fun_prop
  exact ComputableInPolyTime.mapWithInput hrows
    (ComputableInPolyTime.bitsBinaryValue.comp (ComputableInPolyTime.snd _ _))

/-- Exact CBD coefficient in `[0, q)` from `2 * η` fair coin bits:
`((count true (bs.take η) : ℤ) - (count true ((bs.drop η).take η) : ℤ)) % q` as `Nat`. -/
def cbdCoeff (η q : ℕ) (bs : List Bool) : ℕ :=
  ((((bs.take η).count true : ℤ) - (((bs.drop η).take η).count true : ℤ)) % (q : ℤ)).toNat

@[fun_prop] theorem computableInPolyTime_cbdCoeff {α : Type} {enc : α ↪ List Bool}
    {eta q : α → ℕ} {bs : α → List Bool}
    (heta : ComputableInPolyTime eta enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (hbs : ComputableInPolyTime bs enc encBits) :
    ComputableInPolyTime (fun a => cbdCoeff (eta a) (q a) (bs a)) enc encNat := by
  unfold cbdCoeff
  have htake : ComputableInPolyTime (fun a => (bs a).take (eta a)) enc encBits := by
    have h1 : ComputableInPolyTime (fun a => (bs a).take (eta a)) enc (encList encBool) := by
      have hbsL : ComputableInPolyTime bs enc (encList encBool) :=
        .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
      fun_prop
    exact .of_tidy (ComputableTidilyInPolyTime.listToBits.comp h1.tidy)
  have hdrop : ComputableInPolyTime (fun a => ((bs a).drop (eta a)).take (eta a)) enc encBits := by
    have h1 : ComputableInPolyTime (fun a => ((bs a).drop (eta a)).take (eta a)) enc (encList encBool) := by
      have hbsL : ComputableInPolyTime bs enc (encList encBool) :=
        .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
      fun_prop
    exact .of_tidy (ComputableTidilyInPolyTime.listToBits.comp h1.tidy)
  have hc1 : ComputableInPolyTime (fun a => ((bs a).take (eta a)).count true) enc encUnary :=
    .of_tidy (ComputableTidilyInPolyTime.bitsCountWithInput htake.tidy
      (ComputableTidilyInPolyTime.const true))
  have hc2 : ComputableInPolyTime (fun a => (((bs a).drop (eta a)).take (eta a)).count true)
      enc encUnary :=
    .of_tidy (ComputableTidilyInPolyTime.bitsCountWithInput hdrop.tidy
      (ComputableTidilyInPolyTime.const true))
  have hbin : ComputableInPolyTime (fun n : ℕ => n) encUnary encNat :=
    .of_tidy ComputableTidilyInPolyTime.unary_to_binary
  have hz1 : ComputableInPolyTime (fun a => (((bs a).take (eta a)).count true : ℤ)) enc encIntBin :=
    ComputableInPolyTime.intBin_natCast.comp (hbin.comp hc1)
  have hz2 : ComputableInPolyTime (fun a => ((((bs a).drop (eta a)).take (eta a)).count true : ℤ))
      enc encIntBin :=
    ComputableInPolyTime.intBin_natCast.comp (hbin.comp hc2)
  exact ComputableInPolyTime.intBin_emodNat'
    (ComputableInPolyTime.intBin_sub.comp (hz1.prod hz2)) hq

/-! ## 3. Exact distributional equivalences on `BitString.uniformList` -/

/-- Exact uniformity of `w` fair coins decoded via `binaryValue` into `ZMod (2^w)`. -/
theorem uniformList_binaryValue_zmod (w : ℕ) :
    (BitString.uniformList w).map (fun bs => (BitString.binaryValue bs : ZMod (2 ^ w))) =
      PMF.uniformOfFintype (ZMod (2 ^ w)) := by
  have h1 : (fun bs : List Bool => (BitString.binaryValue bs : ZMod (2 ^ w))) =
      (fun n : ℕ => (n : ZMod (2 ^ w))) ∘ BitString.binaryValue := rfl
  rw [h1, ← PMF.map_comp, BitString.uniformList_binaryValue, PMF.map_comp]
  let e : Fin (2 ^ w) ≃ ZMod (2 ^ w) :=
    { toFun := fun i => (i.val : ZMod (2 ^ w))
      invFun := fun z => ⟨z.val, z.val_lt⟩
      left_inv := fun i => Fin.ext (by simp [ZMod.val_natCast, Nat.mod_eq_of_lt i.isLt])
      right_inv := fun z => by simp [ZMod.natCast_zmod_val] }
  have he : ((fun n : ℕ => (n : ZMod (2 ^ w))) ∘ Fin.val) = e := rfl
  rw [he]
  exact PMF.uniformOfFintype_map_equiv e

/-- Exact equality between `cbdCoeff η q` on `2 * η` fair coins and `ModuleLWE.coeffLaw q (.cbd η)`. -/
theorem uniformList_cbdCoeff_eq (η q : ℕ) [NeZero q] :
    (BitString.uniformList (2 * η)).map (fun bs => (cbdCoeff η q bs : ZMod q)) =
      ModuleLWE.coeffLaw q (.cbd η) := by
  have h2 : 2 * η = η + η := by ring
  rw [h2]
  have hcast : ∀ bs : List Bool, (cbdCoeff η q bs : ZMod q) =
      (((bs.take η).count true : ℤ) - (((bs.drop η).take η).count true : ℤ) : ZMod q) := by
    intro bs
    simp only [cbdCoeff]
    have hqpos : (0 : ℤ) < (q : ℤ) := Nat.cast_pos.mpr (NeZero.pos q)
    have hnonneg : (0 : ℤ) ≤
        (((bs.take η).count true : ℤ) - (((bs.drop η).take η).count true : ℤ)) % (q : ℤ) :=
      Int.emod_nonneg _ hqpos.ne'
    rw [← Int.cast_natCast, Int.toNat_of_nonneg hnonneg, ZMod.intCast_mod]
    push_cast; rfl
  simp_rw [hcast]
  let next : List Bool → List Bool → PMF (ZMod q) :=
    fun u v => PMF.pure (((u.count true : ℤ) - ((v.take η).count true : ℤ) : ZMod q))
  change (BitString.uniformList (η + η)).bind (fun bs => next (bs.take η) (bs.drop η)) = _
  rw [BitString.uniformList_bind_split η η next]
  have hcount : ∀ f : Fin η → Bool,
      (List.ofFn f).count true = (Finset.univ.filter fun i : Fin η => f i).card := by
    intro f
    have hfin : (Finset.univ.filter fun i : Fin η => f i).card =
        (List.finRange η).countP (fun i => f i) := by
      rw [List.countP_eq_length_filter]
      rw [← List.toFinset_card_of_nodup ((List.nodup_finRange η).filter _)]
      congr 1; ext i; simp
    rw [hfin, List.count_eq_countP, List.ofFn_eq_map, List.countP_map]
    simp [Function.comp_def]
  simp only [next, BitString.uniformList, PMF.bind_map]
  unfold ModuleLWE.coeffLaw
  dsimp only
  rw [← PMF.uniformOfFintype_prod, PMF.map_bind]
  apply PMF.bind_congr_on_support
  intro f _
  simp only [Function.comp_apply, PMF.map_comp]
  change ((PMF.uniformOfFintype (Fin η → Bool)).map fun g =>
      (((List.ofFn f).count true : ℤ) - (((List.ofFn g).take η).count true : ℤ) : ZMod q)) = _
  congr 1; funext g
  simp only [Function.comp_apply, List.take_of_length_le (show (List.ofFn g).length ≤ η by simp),
    hcount f, hcount g]

/-- Splitting `BitString.uniformList (n * w)` into `n` independent `w`-bit rows matches
`SigabaNeo.Lattices.sampleList`. -/
theorem uniformList_listRows_map_eq_sampleList {α : Type} (n w : ℕ) (f : List Bool → α) :
    (BitString.uniformList (n * w)).map (fun bs => (BitString.listRows n w bs).map f) =
      SigabaNeo.Lattices.sampleList ((BitString.uniformList w).map f) n := by
  induction n with
  | zero =>
    simp [BitString.listRows, SigabaNeo.Lattices.sampleList, PMF.pure_map]
  | succ n ih =>
    rw [Nat.succ_mul, add_comm (n * w) w, BitString.uniformList_add w (n * w),
      SigabaNeo.Lattices.sampleList, PMF.map_bind, PMF.bind_map]
    apply PMF.bind_congr_on_support
    intro u hu
    have hulen : u.length = w := BitString.length_of_mem_support_uniformList hu
    rw [PMF.map_comp, ← ih]
    simp only [Function.comp_apply, PMF.map_comp]
    congr 1; funext v
    simp only [Function.comp_apply, BitString.listRows_succ_append n w hulen v, List.map_cons]

/-- Uniform sampling of `n` elements in `ZMod (2^w)` from `n * w` fair coins via `decodeFixedNatList`. -/
theorem uniformList_decodeFixedNatList_zmod (n w : ℕ) :
    (BitString.uniformList (n * w)).map
        (fun bs => List.map (fun x : ℕ => (x : ZMod (2 ^ w))) (decodeFixedNatList n w bs)) =
      SigabaNeo.Lattices.sampleList (PMF.uniformOfFintype (ZMod (2 ^ w))) n := by
  have hfn : (fun bs => List.map (fun x : ℕ => (x : ZMod (2 ^ w))) (decodeFixedNatList n w bs)) =
      (fun bs => List.map (fun r => (BitString.binaryValue r : ZMod (2 ^ w))) (BitString.listRows n w bs)) := by
    funext bs
    unfold decodeFixedNatList
    rw [List.map_map]
    rfl
  rw [hfn, uniformList_listRows_map_eq_sampleList, uniformList_binaryValue_zmod]

/-- Exact CBD sampling of `n` elements in `ZMod q` from `n * (2 * η)` fair coins via `listRows`. -/
theorem uniformList_cbdList_zmod (n η q : ℕ) [NeZero q] :
    (BitString.uniformList (n * (2 * η))).map
        (fun bs => (BitString.listRows n (2 * η) bs).map (fun r => (cbdCoeff η q r : ZMod q))) =
      SigabaNeo.Lattices.sampleList (ModuleLWE.coeffLaw q (.cbd η)) n := by
  rw [uniformList_listRows_map_eq_sampleList, uniformList_cbdCoeff_eq]

/-- Exact binary `{0, 1}` sampling of `n` elements in `ZMod q` from `n` fair coins. -/
theorem uniformList_binaryList_zmod (n q : ℕ) [NeZero q] :
    (BitString.uniformList n).map
        (fun bs => (BitString.listRows n 1 bs).map (fun r => if r.getD 0 false then (1 : ZMod q) else 0)) =
      SigabaNeo.Lattices.sampleList ((PMF.uniformOfFintype Bool).map fun b => if b then (1 : ZMod q) else 0) n := by
  have hn : n = n * 1 := (Nat.mul_one n).symm
  have h : (BitString.uniformList (n * 1)).map
        (fun bs => (BitString.listRows n 1 bs).map (fun r => if r.getD 0 false then (1 : ZMod q) else 0)) =
      SigabaNeo.Lattices.sampleList ((BitString.uniformList 1).map fun r => if r.getD 0 false then (1 : ZMod q) else 0) n :=
    uniformList_listRows_map_eq_sampleList n 1 _
  rw [← hn] at h
  rw [h]
  congr 1
  rw [BitString.uniformList_succ 0, BitString.uniformList_zero, PMF.map_bind]
  simp only [PMF.pure_map, List.getD_cons_zero]
  rfl

end LatticeIR
