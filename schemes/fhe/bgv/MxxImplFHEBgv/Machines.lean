import LatticeIR.PolyMachine
import MxxImplFHEBgv.Design
import MxxImplFHEBgv.Encoding

/-!
# BGV Polynomial-Time Turing Machines & Exact Run Lemmas (`MxxImplFHEBgv.Machines`)

Compiles the four stages of leveled RNS-BGV (`KeyGen`, `Enc`, `Eval`, `Dec`) into single
constant-state `padClock` multi-tape Turing machines via `LatticeIR.exists_polyRandMachine`
and `LatticeIR.exists_polyDetMachine`, and wires them through `LatticeIR.compileWith`.
-/

namespace MxxImplFHEBgv

open MxxFHEPrimitive SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices LatticeIR Cslib
open Turing Turing.MultiTapeTM

private theorem neZero_pow2 (k : ℕ) : NeZero (2 ^ k) := ⟨by positivity⟩
local instance (κ : ℕ) : NeZero (bgvQ κ) := neZero_pow2 (bgvWQ κ)
local instance (κ : ℕ) : NeZero (bgvQLow κ) := neZero_pow2 (bgvWLow κ)
local instance (κ : ℕ) : NeZero (bgvQP κ) := neZero_pow2 (bgvWQP κ)

/-! ## 1. Modular list-level helpers for `KeyGen`, `Enc`, `Eval`, `Dec` -/

/-- Number of fair coin bits consumed by `KeyGen` at security parameter `κ`. -/
def keyGenCoins (κ : ℕ) : ℕ :=
  bgvN κ * 2 +
  (1 + bgvWQ κ) * bgvN κ * bgvWQP κ +
  (1 + bgvWQ κ) * bgvN κ * (2 * bgvEta κ)

/-- Number of fair coin bits consumed by `Enc` at security parameter `κ`. -/
def encCoins (κ : ℕ) : ℕ :=
  bgvN κ * 2 + bgvN κ * (2 * bgvEta κ) + bgvN κ * (2 * bgvEta κ)

/-- Split a flat list of `rows * N` coefficients into `rows` chunks of length `N`. -/
def chunkPolys (rows N : ℕ) (xs : List ℕ) : List (List ℕ) :=
  (List.range rows).map fun r => (xs.drop (r * N)).take N

/-- Reduce every coefficient in a list modulo `q`. -/
def modList (q : ℕ) (xs : List ℕ) : List ℕ :=
  xs.map (· % q)

/-- Sample `count` CBD(`η`) coefficients modulo `q` from `count * (2 * η)` fair bits. -/
def sampleCbdList (count η q : ℕ) (bits : List Bool) : List ℕ :=
  (BitString.listRows count (2 * η) bits).map (cbdCoeff η q)

/-- Extract the secret `s` over `R_{QP}` from `KeyGen` coins. -/
def kgSecretQP (κ : ℕ) (coins : List Bool) : List ℕ :=
  sampleCbdList (bgvN κ) 1 (bgvQP κ) (coins.take (bgvN κ * 2))

/-- Extract the `1 + wQ` uniform rows `A` over `R_{QP}` from `KeyGen` coins. -/
def kgARows (κ : ℕ) (coins : List Bool) : List (List ℕ) :=
  let rows := 1 + bgvWQ κ
  let aBits := (coins.drop (bgvN κ * 2)).take (rows * bgvN κ * bgvWQP κ)
  chunkPolys rows (bgvN κ) (decodeFixedNatList (rows * bgvN κ) (bgvWQP κ) aBits)

/-- Extract the `1 + wQ` CBD(`η`) error rows `e` over `R_{QP}` from `KeyGen` coins. -/
def kgERows (κ : ℕ) (coins : List Bool) : List (List ℕ) :=
  let rows := 1 + bgvWQ κ
  let lenA := rows * bgvN κ * bgvWQP κ
  let eBits := ((coins.drop (bgvN κ * 2)).drop lenA).take (rows * bgvN κ * (2 * bgvEta κ))
  chunkPolys rows (bgvN κ) (sampleCbdList (rows * bgvN κ) (bgvEta κ) (bgvQP κ) eBits)

/-- Compute the `wQ` relinearization `rk₁` rows over `R_{QP}`. -/
def kgRk1Rows (κ : ℕ) (sQP : List ℕ) (aRows eRows : List (List ℕ)) : List (List ℕ) :=
  let N := bgvN κ
  let QP := bgvQP κ
  let P := bgvP κ
  let s2 := polyMulList N QP sQP sQP
  (List.range (bgvWQ κ)).map fun j =>
    let aj := aRows.getD (j + 1) []
    let ej := eRows.getD (j + 1) []
    let base := polyAddList N QP (polyMulList N QP sQP aj) (polyScaleList N QP 3 ej)
    let shift := polyScaleList N QP (P * 2 ^ j) s2
    polyAddList N QP base shift

/-- Public key bitstring produced by `KeyGen`. -/
def kgPkBits (κ : ℕ) (coins : List Bool) : Bits :=
  let sQP := kgSecretQP κ coins
  let a0 := (kgARows κ coins).getD 0 []
  let e0 := (kgERows κ coins).getD 0 []
  let b0 := polyAddList (bgvN κ) (bgvQP κ) (polyMulList (bgvN κ) (bgvQP κ) sQP a0)
    (polyScaleList (bgvN κ) (bgvQP κ) 3 e0)
  fixedNatList (bgvWQ κ) (modList (bgvQ κ) a0 ++ modList (bgvQ κ) b0)

/-- Secret key bitstring produced by `KeyGen`. -/
def kgSkBits (κ : ℕ) (coins : List Bool) : Bits :=
  fixedNatList (bgvWQ κ) (modList (bgvQ κ) (kgSecretQP κ coins))

/-- Relinearization key bitstring produced by `KeyGen`. -/
def kgEvkBits (κ : ℕ) (coins : List Bool) : Bits :=
  let sQP := kgSecretQP κ coins
  let aRows := kgARows κ coins
  let eRows := kgERows κ coins
  let rk0List := (List.range (bgvWQ κ)).map fun j => aRows.getD (j + 1) []
  let rk1List := kgRk1Rows κ sQP aRows eRows
  fixedNatList (bgvWQP κ) (rk0List.flatten ++ rk1List.flatten)

/-- Pure `KeyGen` function on `(args, coins)` producing `[bits pk, bits sk, bits evk]`. -/
def keyGenFn (args : List Bits) (coins : List Bool) : List Bits :=
  let κ := (args.getD 0 []).length
  [kgPkBits κ coins, kgSkBits κ coins, kgEvkBits κ coins]

/-- Pure `Enc` function on `(args, coins)` producing `[bits ct]`. -/
def encFn (args : List Bits) (coins : List Bool) : List Bits :=
  let κ := (args.getD 0 []).length
  let pkBits := args.getD 1 []
  let msgBits := args.getD 2 []
  let N := bgvN κ
  let wQ := bgvWQ κ
  let Q := bgvQ κ
  let η := bgvEta κ
  let lenU := N * 2
  let lenE := N * (2 * η)
  let uBits := coins.take lenU
  let rest1 := coins.drop lenU
  let e1Bits := rest1.take lenE
  let e2Bits := (rest1.drop lenE).take lenE
  let pkCoeffs := decodeFixedNatList (2 * N) wQ pkBits
  let a := pkCoeffs.take N
  let b := (pkCoeffs.drop N).take N
  let u := sampleCbdList N 1 Q uBits
  let e1 := sampleCbdList N η Q e1Bits
  let e2 := sampleCbdList N η Q e2Bits
  let m := decodePlainLiftList N Q msgBits
  let c0 := polyAddList N Q (polyMulList N Q a u) (polyScaleList N Q 3 e1)
  let c1 := polyAddList N Q (polyAddList N Q (polyMulList N Q b u) (polyScaleList N Q 3 e2)) m
  [false :: fixedNatList wQ (c0 ++ c1)]

/-- Hybrid relinearization inner product: `bgvModDown(∑_{j < wQ} rk[j] * digit[j])`. -/
def evalRelinComp (κ : ℕ) (rkFlat : List ℕ) (digits : List (List ℕ)) : List ℕ :=
  let N := bgvN κ
  let wQ := bgvWQ κ
  let QP := bgvQP κ
  let prods := (List.range wQ).map fun j =>
    polyMulList N QP ((rkFlat.drop (j * N)).take N) (digits.getD j [])
  bgvModDownList wQ (bgvPHalf κ) (polySumList N QP prods)

/-- Pure deterministic `Eval` function on `args = [unary κ, evk, C, ct₁, ct₂]` producing `[bits ct]`. -/
def evalFn (args : List Bits) : List Bits :=
  let κ := (args.getD 0 []).length
  let evkBits := args.getD 1 []
  let gateBits := args.getD 2 []
  let ct1Bits := args.getD 3 []
  let ct2Bits := args.getD 4 []
  let N := bgvN κ
  let wQ := bgvWQ κ
  let wLow := bgvWLow κ
  let wQP := bgvWQP κ
  let Q := bgvQ κ
  let c1Coeffs := decodeFixedNatList (2 * N) wQ (ct1Bits.drop 1)
  let a0 := c1Coeffs.take N
  let a1 := (c1Coeffs.drop N).take N
  let c2Coeffs := decodeFixedNatList (2 * N) wQ (ct2Bits.drop 1)
  let b0 := c2Coeffs.take N
  let b1 := (c2Coeffs.drop N).take N
  let gate := decodeGateNat gateBits
  let add0 := polyAddList N Q a0 b0
  let add1 := polyAddList N Q a1 b1
  let sub0 := polySubList N Q a0 b0
  let sub1 := polySubList N Q a1 b1
  let d0 := polyMulList N Q a0 b0
  let t0 := polyAddList N Q (polyMulList N Q a1 b0) (polyMulList N Q a0 b1)
  let t1 := polyMulList N Q a1 b1
  let evkFlat := decodeFixedNatList (2 * wQ * N) wQP evkBits
  let rk0Flat := evkFlat.take (wQ * N)
  let rk1Flat := (evkFlat.drop (wQ * N)).take (wQ * N)
  let digits := bitDecompList N wQ d0
  let mul0 := polyAddList N Q t0 (evalRelinComp κ rk0Flat digits)
  let mul1 := polyAddList N Q t1 (evalRelinComp κ rk1Flat digits)
  let res0 := if gate = 0 then add0 else if gate = 1 then sub0 else mul0
  let res1 := if gate = 0 then add1 else if gate = 1 then sub1 else mul1
  let out0 := bgvModDownList wLow (bgvDropHalf κ) res0
  let out1 := bgvModDownList wLow (bgvDropHalf κ) res1
  [true :: fixedNatList wLow (out0 ++ out1)]

/-- Pure deterministic `Dec` function on `args = [unary κ, sk, ct]` producing `[bits μ]`. -/
def decFn (args : List Bits) : List Bits :=
  let κ := (args.getD 0 []).length
  let skBits := args.getD 1 []
  let ctBits := args.getD 2 []
  let N := bgvN κ
  let wQ := bgvWQ κ
  let wLow := bgvWLow κ
  let Q := bgvQ κ
  let QLow := bgvQLow κ
  let sQ := decodeFixedNatList N wQ skBits
  let isLow := ctBits.getD 0 false
  let body := ctBits.drop 1
  if isLow then
    let coeffs := decodeFixedNatList (2 * N) wLow body
    let c0 := coeffs.take N
    let c1 := (coeffs.drop N).take N
    let sLow := modList QLow sQ
    let phase := polySubList N QLow c1 (polyMulList N QLow sLow c0)
    [encodePlainList (centeredMod3List wLow phase)]
  else
    let coeffs := decodeFixedNatList (2 * N) wQ body
    let c0 := coeffs.take N
    let c1 := (coeffs.drop N).take N
    let phase := polySubList N Q c1 (polyMulList N Q sQ c0)
    [encodePlainList (centeredMod3List wQ phase)]

/-! ## 2. Polynomial-time certificates for modular helpers and all four algorithms -/

private theorem polyBitsTake {α : Type} {enc : α ↪ List Bool}
    {bs : α → List Bool} {n : α → ℕ}
    (hbs : ComputableInPolyTime bs enc encBits)
    (hn : ComputableInPolyTime n enc encUnary) :
    ComputableInPolyTime (fun x => (bs x).take (n x)) enc encBits := by
  have hL : ComputableInPolyTime bs enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
  have ht : ComputableInPolyTime (fun x => (bs x).take (n x)) enc (encList encBool) := by fun_prop
  exact .of_tidy (ComputableTidilyInPolyTime.listToBits.comp ht.tidy)

private theorem polyBitsDrop {α : Type} {enc : α ↪ List Bool}
    {bs : α → List Bool} {n : α → ℕ}
    (hbs : ComputableInPolyTime bs enc encBits)
    (hn : ComputableInPolyTime n enc encUnary) :
    ComputableInPolyTime (fun x => (bs x).drop (n x)) enc encBits := by
  have hL : ComputableInPolyTime bs enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
  have hd : ComputableInPolyTime (fun x => (bs x).drop (n x)) enc (encList encBool) := by fun_prop
  exact .of_tidy (ComputableTidilyInPolyTime.listToBits.comp hd.tidy)

private theorem polyBitsCons {α : Type} {enc : α ↪ List Bool}
    {b : α → Bool} {bs : α → List Bool}
    (hb : ComputableInPolyTime b enc encBool)
    (hbs : ComputableInPolyTime bs enc encBits) :
    ComputableInPolyTime (fun x => b x :: bs x) enc encBits := by
  have hL : ComputableInPolyTime bs enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
  have hc : ComputableInPolyTime (fun x => b x :: bs x) enc (encList encBool) := by fun_prop
  exact .of_tidy (ComputableTidilyInPolyTime.listToBits.comp hc.tidy)

private theorem polyBitsLen {α : Type} {enc : α ↪ List Bool}
    {bs : α → List Bool} (hbs : ComputableInPolyTime bs enc encBits) :
    ComputableInPolyTime (fun x => (bs x).length) enc encUnary := by
  have hL : ComputableInPolyTime bs enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
  fun_prop

private theorem polyChunkPolys {α : Type} {enc : α ↪ List Bool}
    {rows N : α → ℕ} {xs : α → List ℕ}
    (hrows : ComputableInPolyTime rows enc encUnary)
    (hN : ComputableInPolyTime N enc encUnary)
    (hxs : ComputableInPolyTime xs enc (encList encNat)) :
    ComputableInPolyTime (fun x => chunkPolys (rows x) (N x) (xs x)) enc (encList (encList encNat)) := by
  unfold chunkPolys
  have hR : ComputableInPolyTime (fun x => List.range (rows x)) enc (encList encUnary) := by fun_prop
  refine ComputableInPolyTime.mapWithInput hR ?_
  fun_prop

private theorem polyModList {α : Type} {enc : α ↪ List Bool}
    {q : α → ℕ} {xs : α → List ℕ}
    (hq : ComputableInPolyTime q enc encNat)
    (hxs : ComputableInPolyTime xs enc (encList encNat)) :
    ComputableInPolyTime (fun x => modList (q x) (xs x)) enc (encList encNat) := by
  unfold modList
  refine ComputableInPolyTime.mapWithInput hxs ?_
  exact .of_tidy (ComputableTidilyInPolyTime.binary_mod'
    (ComputableTidilyInPolyTime.snd enc encNat) (hq.comp (ComputableInPolyTime.fst enc encNat)).tidy)

private theorem polySampleCbdList {α : Type} {enc : α ↪ List Bool}
    {count η q : α → ℕ} {bs : α → List Bool}
    (hc : ComputableInPolyTime count enc encUnary)
    (hη : ComputableInPolyTime η enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (hbs : ComputableInPolyTime bs enc encBits) :
    ComputableInPolyTime (fun x => sampleCbdList (count x) (η x) (q x) (bs x)) enc (encList encNat) := by
  unfold sampleCbdList
  have hR : ComputableInPolyTime (fun x => BitString.listRows (count x) (2 * η x) (bs x))
      enc (encList encBits) := by fun_prop
  exact ComputableInPolyTime.mapWithInput hR (by fun_prop)

private theorem polyKgSecretQP {α : Type} {enc : α ↪ List Bool}
    {κ : α → ℕ} {coins : α → List Bool}
    (hκ : ComputableInPolyTime κ enc encUnary)
    (hcoins : ComputableInPolyTime coins enc encBits) :
    ComputableInPolyTime (fun x => kgSecretQP (κ x) (coins x)) enc (encList encNat) := by
  unfold kgSecretQP
  have hN : ComputableInPolyTime (fun x => bgvN (κ x)) enc encUnary := by fun_prop
  have hQP : ComputableInPolyTime (fun x => bgvQP (κ x)) enc encNat := by fun_prop
  have hlen : ComputableInPolyTime (fun x => bgvN (κ x) * 2) enc encUnary := by fun_prop
  exact polySampleCbdList hN (ComputableInPolyTime.const 1) hQP (polyBitsTake hcoins hlen)

private theorem polyKgARows {α : Type} {enc : α ↪ List Bool}
    {κ : α → ℕ} {coins : α → List Bool}
    (hκ : ComputableInPolyTime κ enc encUnary)
    (hcoins : ComputableInPolyTime coins enc encBits) :
    ComputableInPolyTime (fun x => kgARows (κ x) (coins x)) enc (encList (encList encNat)) := by
  unfold kgARows
  have hN : ComputableInPolyTime (fun x => bgvN (κ x)) enc encUnary := by fun_prop
  have hrows : ComputableInPolyTime (fun x => 1 + bgvWQ (κ x)) enc encUnary := by fun_prop
  have hwQP : ComputableInPolyTime (fun x => bgvWQP (κ x)) enc encUnary := by fun_prop
  have hdrop : ComputableInPolyTime (fun x => bgvN (κ x) * 2) enc encUnary := by fun_prop
  have hcnt : ComputableInPolyTime (fun x => (1 + bgvWQ (κ x)) * bgvN (κ x)) enc encUnary := by fun_prop
  have hlenA : ComputableInPolyTime (fun x => (1 + bgvWQ (κ x)) * bgvN (κ x) * bgvWQP (κ x)) enc encUnary := by fun_prop
  have haBits := polyBitsTake (polyBitsDrop hcoins hdrop) hlenA
  have hdec := computableInPolyTime_decodeFixedNatList hcnt hwQP haBits
  exact polyChunkPolys hrows hN hdec

private theorem polyKgERows {α : Type} {enc : α ↪ List Bool}
    {κ : α → ℕ} {coins : α → List Bool}
    (hκ : ComputableInPolyTime κ enc encUnary)
    (hcoins : ComputableInPolyTime coins enc encBits) :
    ComputableInPolyTime (fun x => kgERows (κ x) (coins x)) enc (encList (encList encNat)) := by
  unfold kgERows
  have hN : ComputableInPolyTime (fun x => bgvN (κ x)) enc encUnary := by fun_prop
  have hrows : ComputableInPolyTime (fun x => 1 + bgvWQ (κ x)) enc encUnary := by fun_prop
  have hη : ComputableInPolyTime (fun x => bgvEta (κ x)) enc encUnary := by fun_prop
  have hQP : ComputableInPolyTime (fun x => bgvQP (κ x)) enc encNat := by fun_prop
  have hdrop1 : ComputableInPolyTime (fun x => bgvN (κ x) * 2) enc encUnary := by fun_prop
  have hcnt : ComputableInPolyTime (fun x => (1 + bgvWQ (κ x)) * bgvN (κ x)) enc encUnary := by fun_prop
  have hlenA : ComputableInPolyTime (fun x => (1 + bgvWQ (κ x)) * bgvN (κ x) * bgvWQP (κ x)) enc encUnary := by fun_prop
  have hlenE : ComputableInPolyTime (fun x => (1 + bgvWQ (κ x)) * bgvN (κ x) * (2 * bgvEta (κ x))) enc encUnary := by fun_prop
  have heBits := polyBitsTake (polyBitsDrop (polyBitsDrop hcoins hdrop1) hlenA) hlenE
  have hcbd := polySampleCbdList hcnt hη hQP heBits
  exact polyChunkPolys hrows hN hcbd

private theorem polyKgRk1Rows {α : Type} {enc : α ↪ List Bool}
    {κ : α → ℕ} {sQP : α → List ℕ} {aRows eRows : α → List (List ℕ)}
    (hκ : ComputableInPolyTime κ enc encUnary)
    (hs : ComputableInPolyTime sQP enc (encList encNat))
    (ha : ComputableInPolyTime aRows enc (encList (encList encNat)))
    (he : ComputableInPolyTime eRows enc (encList (encList encNat))) :
    ComputableInPolyTime (fun x => kgRk1Rows (κ x) (sQP x) (aRows x) (eRows x))
      enc (encList (encList encNat)) := by
  unfold kgRk1Rows
  have hN : ComputableInPolyTime (fun x => bgvN (κ x)) enc encUnary := by fun_prop
  have hQP : ComputableInPolyTime (fun x => bgvQP (κ x)) enc encNat := by fun_prop
  have hQP_pos : ∀ x, 0 < bgvQP (κ x) := fun _ => by unfold bgvQP; positivity
  have hs2 := computableInPolyTime_polyMulList hN hQP hQP_pos hs hs
  have hR : ComputableInPolyTime (fun x => List.range (bgvWQ (κ x))) enc (encList encUnary) := by fun_prop
  refine ComputableInPolyTime.mapWithInput hR ?_
  let encJ := encPair enc encUnary
  have hκj : ComputableInPolyTime (fun q : α × ℕ => κ q.1) encJ encUnary :=
    hκ.comp (ComputableInPolyTime.fst _ _)
  have hNj : ComputableInPolyTime (fun q : α × ℕ => bgvN (κ q.1)) encJ encUnary := by fun_prop
  have hQPj : ComputableInPolyTime (fun q : α × ℕ => bgvQP (κ q.1)) encJ encNat := by fun_prop
  have hPj : ComputableInPolyTime (fun q : α × ℕ => bgvP (κ q.1)) encJ encNat := by fun_prop
  have hQPj_pos : ∀ q : α × ℕ, 0 < bgvQP (κ q.1) := fun q => hQP_pos q.1
  have hsj := hs.comp (ComputableInPolyTime.fst enc encUnary)
  have hs2j := hs2.comp (ComputableInPolyTime.fst enc encUnary)
  have haj : ComputableInPolyTime (fun q : α × ℕ => (aRows q.1).getD (q.2 + 1) []) encJ (encList encNat) := by
    have ha' := ha.comp (ComputableInPolyTime.fst enc encUnary)
    fun_prop
  have hej : ComputableInPolyTime (fun q : α × ℕ => (eRows q.1).getD (q.2 + 1) []) encJ (encList encNat) := by
    have he' := he.comp (ComputableInPolyTime.fst enc encUnary)
    fun_prop
  have hbase := computableInPolyTime_polyAddList hNj hQPj
    (computableInPolyTime_polyMulList hNj hQPj hQPj_pos hsj haj)
    (computableInPolyTime_polyScaleList hNj hQPj (ComputableInPolyTime.const 3) hej)
  have hscale : ComputableInPolyTime (fun q : α × ℕ => bgvP (κ q.1) * 2 ^ q.2) encJ encNat :=
    ComputableInPolyTime.binary_mul' hPj
      (ComputableInPolyTime.binary_two_pow.comp (ComputableInPolyTime.snd _ _))
  have hshift := computableInPolyTime_polyScaleList hNj hQPj hscale hs2j
  exact computableInPolyTime_polyAddList hNj hQPj hbase hshift

private theorem polyListTake {α β : Type} {encA : α ↪ List Bool} {encB : β ↪ List Bool}
    {l : α → List β} {n : α → ℕ}
    (hl : ComputableInPolyTime l encA (encList encB))
    (hn : ComputableInPolyTime n encA encUnary) :
    ComputableInPolyTime (fun x => (l x).take (n x)) encA (encList encB) := by
  have ht : ComputableInPolyTime (fun p : List β × ℕ => p.1.take p.2) (encPair (encList encB) encUnary) (encList encB) := by
    fun_prop
  exact ht.comp (hl.prod hn)

private theorem polyListDrop {α β : Type} {encA : α ↪ List Bool} {encB : β ↪ List Bool}
    {l : α → List β} {n : α → ℕ}
    (hl : ComputableInPolyTime l encA (encList encB))
    (hn : ComputableInPolyTime n encA encUnary) :
    ComputableInPolyTime (fun x => (l x).drop (n x)) encA (encList encB) := by
  have hd : ComputableInPolyTime (fun p : List β × ℕ => p.1.drop p.2) (encPair (encList encB) encUnary) (encList encB) := by
    fun_prop
  exact hd.comp (hl.prod hn)

private theorem polyListFlatten {α β : Type} {encA : α ↪ List Bool} {encB : β ↪ List Bool}
    {l : α → List (List β)} (hl : ComputableInPolyTime l encA (encList (encList encB))) :
    ComputableInPolyTime (fun x => (l x).flatten) encA (encList encB) := by
  have hf : ComputableInPolyTime (fun x : List (List β) => x.flatten) (encList (encList encB)) (encList encB) := by
    fun_prop
  exact hf.comp hl

private theorem polySingleton {α β : Type} {encA : α ↪ List Bool} {encB : β ↪ List Bool}
    {f : α → β} (hf : ComputableInPolyTime f encA encB) :
    ComputableInPolyTime (fun x => [f x]) encA (encList encB) :=
  ComputableInPolyTime.cons' hf (ComputableInPolyTime.const [])

private theorem polyEvalRelinComp {α : Type} {enc : α ↪ List Bool}
    {κ : α → ℕ} {rkFlat : α → List ℕ} {digits : α → List (List ℕ)}
    (hκ : ComputableInPolyTime κ enc encUnary)
    (hrk : ComputableInPolyTime rkFlat enc (encList encNat))
    (hdig : ComputableInPolyTime digits enc (encList (encList encNat))) :
    ComputableInPolyTime (fun x => evalRelinComp (κ x) (rkFlat x) (digits x)) enc (encList encNat) := by
  unfold evalRelinComp
  have hN : ComputableInPolyTime (fun x => bgvN (κ x)) enc encUnary := by fun_prop
  have hwQ : ComputableInPolyTime (fun x => bgvWQ (κ x)) enc encUnary := by fun_prop
  have hpHalf : ComputableInPolyTime (fun x => bgvPHalf (κ x)) enc encUnary := by fun_prop
  have hQP : ComputableInPolyTime (fun x => bgvQP (κ x)) enc encNat := by fun_prop
  have hQP_pos : ∀ x, 0 < bgvQP (κ x) := fun _ => by unfold bgvQP; positivity
  have hR : ComputableInPolyTime (fun x => List.range (bgvWQ (κ x))) enc (encList encUnary) := by fun_prop
  have hprods : ComputableInPolyTime
      (fun x => (List.range (bgvWQ (κ x))).map fun j =>
        polyMulList (bgvN (κ x)) (bgvQP (κ x)) (((rkFlat x).drop (j * bgvN (κ x))).take (bgvN (κ x)))
          ((digits x).getD j []))
      enc (encList (encList encNat)) := by
    refine ComputableInPolyTime.mapWithInput hR ?_
    let encJ := encPair enc encUnary
    have hκj : ComputableInPolyTime (fun q : α × ℕ => κ q.1) encJ encUnary :=
      hκ.comp (ComputableInPolyTime.fst enc encUnary)
    have hNj : ComputableInPolyTime (fun q : α × ℕ => bgvN (κ q.1)) encJ encUnary := by fun_prop
    have hQPj : ComputableInPolyTime (fun q : α × ℕ => bgvQP (κ q.1)) encJ encNat := by fun_prop
    have hQPj_pos : ∀ q : α × ℕ, 0 < bgvQP (κ q.1) := fun q => hQP_pos q.1
    have hf : ComputableInPolyTime (fun q : α × ℕ => rkFlat q.1) encJ (encList encNat) :=
      hrk.comp (ComputableInPolyTime.fst enc encUnary)
    have hmulj : ComputableInPolyTime (fun q : α × ℕ => q.2 * bgvN (κ q.1)) encJ encUnary := by fun_prop
    have hrkj := polyListTake (polyListDrop hf hmulj) hNj
    have hdj : ComputableInPolyTime (fun q : α × ℕ => (digits q.1).getD q.2 []) encJ (encList encNat) := by
      have hd : ComputableInPolyTime (fun q : α × ℕ => digits q.1) encJ (encList (encList encNat)) :=
        hdig.comp (ComputableInPolyTime.fst enc encUnary)
      fun_prop
    exact computableInPolyTime_polyMulList hNj hQPj hQPj_pos hrkj hdj
  exact computableInPolyTime_bgvModDownList hwQ hpHalf
    (computableInPolyTime_polySumList hN hQP hQP_pos hprods)

theorem computableInPolyTime_keyGenCoins :
    ComputableInPolyTime (fun args : List Bits => keyGenCoins (args.getD 0 []).length)
      (encList encBits) encUnary := by
  unfold keyGenCoins
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun args : List Bits => args.getD 0 [])
    (encList encBits) encBits)
  fun_prop

theorem computableInPolyTime_encCoins :
    ComputableInPolyTime (fun args : List Bits => encCoins (args.getD 0 []).length)
      (encList encBits) encUnary := by
  unfold encCoins
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun args : List Bits => args.getD 0 [])
    (encList encBits) encBits)
  fun_prop

private theorem polyListGetD {α β : Type} {encA : α ↪ List Bool} {encB : β ↪ List Bool}
    {l : α → List β} {n : α → ℕ} {d : β}
    (hl : ComputableInPolyTime l encA (encList encB))
    (hn : ComputableInPolyTime n encA encUnary) :
    ComputableInPolyTime (fun x => (l x).getD (n x) d) encA encB := by
  fun_prop

private theorem polyKgPkBits {α : Type} {enc : α ↪ List Bool}
    {κ : α → ℕ} {coins : α → List Bool}
    (hκ : ComputableInPolyTime κ enc encUnary)
    (hcoins : ComputableInPolyTime coins enc encBits) :
    ComputableInPolyTime (fun x => kgPkBits (κ x) (coins x)) enc encBits := by
  suffices h : ∀ {sQP : α → List ℕ} {aRows eRows : α → List (List ℕ)},
      ComputableInPolyTime sQP enc (encList encNat) →
      ComputableInPolyTime aRows enc (encList (encList encNat)) →
      ComputableInPolyTime eRows enc (encList (encList encNat)) →
      ComputableInPolyTime (fun x =>
        let a0 := (aRows x).getD 0 []
        let e0 := (eRows x).getD 0 []
        let b0 := polyAddList (bgvN (κ x)) (bgvQP (κ x))
          (polyMulList (bgvN (κ x)) (bgvQP (κ x)) (sQP x) a0)
          (polyScaleList (bgvN (κ x)) (bgvQP (κ x)) 3 e0)
        fixedNatList (bgvWQ (κ x)) (modList (bgvQ (κ x)) a0 ++ modList (bgvQ (κ x)) b0))
        enc encBits from
    h (polyKgSecretQP hκ hcoins) (polyKgARows hκ hcoins) (polyKgERows hκ hcoins)
  intro sQP aRows eRows hsQP haRows heRows
  dsimp only
  have hN : ComputableInPolyTime (fun x => bgvN (κ x)) enc encUnary := by fun_prop
  have hwQ : ComputableInPolyTime (fun x => bgvWQ (κ x)) enc encUnary := by fun_prop
  have hQ : ComputableInPolyTime (fun x => bgvQ (κ x)) enc encNat := by fun_prop
  have hQP : ComputableInPolyTime (fun x => bgvQP (κ x)) enc encNat := by fun_prop
  have hQP_pos : ∀ x, 0 < bgvQP (κ x) := fun _ => by unfold bgvQP; positivity
  have ha0 : ComputableInPolyTime (fun x => (aRows x).getD 0 []) enc (encList encNat) :=
    polyListGetD haRows (ComputableInPolyTime.const 0)
  have he0 : ComputableInPolyTime (fun x => (eRows x).getD 0 []) enc (encList encNat) :=
    polyListGetD heRows (ComputableInPolyTime.const 0)
  have hb0 := computableInPolyTime_polyAddList hN hQP
    (computableInPolyTime_polyMulList hN hQP hQP_pos hsQP ha0)
    (computableInPolyTime_polyScaleList hN hQP (ComputableInPolyTime.const 3) he0)
  have happ := ComputableInPolyTime.listAppend' (polyModList hQ ha0) (polyModList hQ hb0)
  exact computableInPolyTime_fixedNatList hwQ happ

private theorem polyKgSkBits {α : Type} {enc : α ↪ List Bool}
    {κ : α → ℕ} {coins : α → List Bool}
    (hκ : ComputableInPolyTime κ enc encUnary)
    (hcoins : ComputableInPolyTime coins enc encBits) :
    ComputableInPolyTime (fun x => kgSkBits (κ x) (coins x)) enc encBits := by
  unfold kgSkBits
  have hwQ : ComputableInPolyTime (fun x => bgvWQ (κ x)) enc encUnary := by fun_prop
  have hQ : ComputableInPolyTime (fun x => bgvQ (κ x)) enc encNat := by fun_prop
  exact computableInPolyTime_fixedNatList hwQ (polyModList hQ (polyKgSecretQP hκ hcoins))

private theorem polyKgEvkBits {α : Type} {enc : α ↪ List Bool}
    {κ : α → ℕ} {coins : α → List Bool}
    (hκ : ComputableInPolyTime κ enc encUnary)
    (hcoins : ComputableInPolyTime coins enc encBits) :
    ComputableInPolyTime (fun x => kgEvkBits (κ x) (coins x)) enc encBits := by
  suffices h : ∀ {sQP : α → List ℕ} {aRows eRows : α → List (List ℕ)},
      ComputableInPolyTime sQP enc (encList encNat) →
      ComputableInPolyTime aRows enc (encList (encList encNat)) →
      ComputableInPolyTime eRows enc (encList (encList encNat)) →
      ComputableInPolyTime (fun x =>
        let rk0List := (List.range (bgvWQ (κ x))).map fun j => (aRows x).getD (j + 1) []
        let rk1List := kgRk1Rows (κ x) (sQP x) (aRows x) (eRows x)
        fixedNatList (bgvWQP (κ x)) (rk0List.flatten ++ rk1List.flatten))
        enc encBits from
    h (polyKgSecretQP hκ hcoins) (polyKgARows hκ hcoins) (polyKgERows hκ hcoins)
  intro sQP aRows eRows hsQP haRows heRows
  dsimp only
  have hwQP : ComputableInPolyTime (fun x => bgvWQP (κ x)) enc encUnary := by fun_prop
  have hR : ComputableInPolyTime (fun x => List.range (bgvWQ (κ x))) enc (encList encUnary) := by fun_prop
  have hrk0 : ComputableInPolyTime
      (fun x => (List.range (bgvWQ (κ x))).map fun j => (aRows x).getD (j + 1) [])
      enc (encList (encList encNat)) := by
    refine ComputableInPolyTime.mapWithInput hR ?_
    have ha' := haRows.comp (ComputableInPolyTime.fst enc encUnary)
    have hj1 : ComputableInPolyTime (fun q : α × ℕ => q.2 + 1) (encPair enc encUnary) encUnary := by fun_prop
    exact polyListGetD ha' hj1
  have hrk1 := polyKgRk1Rows hκ hsQP haRows heRows
  have happ := ComputableInPolyTime.listAppend' (polyListFlatten hrk0) (polyListFlatten hrk1)
  exact computableInPolyTime_fixedNatList hwQP happ

theorem computableInPolyTime_keyGenFn :
    ComputableInPolyTime (fun p : List Bits × List Bool => keyGenFn p.1 p.2)
      (encPair (encList encBits) encBits) (encList encBits) := by
  unfold keyGenFn
  let encIn := encPair (encList encBits) encBits
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun p : List Bits × List Bool => p.1.getD 0 [])
    encIn encBits)
  have hcoins : ComputableInPolyTime (fun p : List Bits × List Bool => p.2) encIn encBits :=
    ComputableInPolyTime.snd _ _
  exact ComputableInPolyTime.cons' (polyKgPkBits hκ hcoins)
    (ComputableInPolyTime.cons' (polyKgSkBits hκ hcoins) (polySingleton (polyKgEvkBits hκ hcoins)))

theorem computableInPolyTime_encFn :
    ComputableInPolyTime (fun p : List Bits × List Bool => encFn p.1 p.2)
      (encPair (encList encBits) encBits) (encList encBits) := by
  unfold encFn
  let encIn := encPair (encList encBits) encBits
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun p : List Bits × List Bool => p.1.getD 0 [])
    encIn encBits)
  have hpkBits : ComputableInPolyTime (fun p : List Bits × List Bool => p.1.getD 1 []) encIn encBits := by fun_prop
  have hmsgBits : ComputableInPolyTime (fun p : List Bits × List Bool => p.1.getD 2 []) encIn encBits := by fun_prop
  have hcoins : ComputableInPolyTime (fun p : List Bits × List Bool => p.2) encIn encBits :=
    ComputableInPolyTime.snd _ _
  have hN : ComputableInPolyTime (fun p : List Bits × List Bool => bgvN (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have h2N : ComputableInPolyTime (fun p : List Bits × List Bool => 2 * bgvN (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have hwQ : ComputableInPolyTime (fun p : List Bits × List Bool => bgvWQ (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have hQ : ComputableInPolyTime (fun p : List Bits × List Bool => bgvQ (p.1.getD 0 []).length) encIn encNat := by fun_prop
  have hη : ComputableInPolyTime (fun p : List Bits × List Bool => bgvEta (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have hlenU : ComputableInPolyTime (fun p : List Bits × List Bool => bgvN (p.1.getD 0 []).length * 2) encIn encUnary := by fun_prop
  have hlenE : ComputableInPolyTime (fun p : List Bits × List Bool => bgvN (p.1.getD 0 []).length * (2 * bgvEta (p.1.getD 0 []).length)) encIn encUnary := by fun_prop
  have hQ_pos : ∀ p : List Bits × List Bool, 0 < bgvQ (p.1.getD 0 []).length := fun _ => by
    unfold bgvQ; positivity
  have huBits := polyBitsTake hcoins hlenU
  have hrest1 := polyBitsDrop hcoins hlenU
  have he1Bits := polyBitsTake hrest1 hlenE
  have he2Bits := polyBitsTake (polyBitsDrop hrest1 hlenE) hlenE
  have hpkCoeffs := computableInPolyTime_decodeFixedNatList h2N hwQ hpkBits
  have ha := polyListTake hpkCoeffs hN
  have hb := polyListTake (polyListDrop hpkCoeffs hN) hN
  have hu := polySampleCbdList hN (ComputableInPolyTime.const 1) hQ huBits
  have he1 := polySampleCbdList hN hη hQ he1Bits
  have he2 := polySampleCbdList hN hη hQ he2Bits
  have hm := computableInPolyTime_decodePlainLiftList hN hQ hmsgBits
  have hc0 := computableInPolyTime_polyAddList hN hQ
    (computableInPolyTime_polyMulList hN hQ hQ_pos ha hu)
    (computableInPolyTime_polyScaleList hN hQ (ComputableInPolyTime.const 3) he1)
  have hc1 := computableInPolyTime_polyAddList hN hQ
    (computableInPolyTime_polyAddList hN hQ
      (computableInPolyTime_polyMulList hN hQ hQ_pos hb hu)
      (computableInPolyTime_polyScaleList hN hQ (ComputableInPolyTime.const 3) he2)) hm
  have hct := polyBitsCons (ComputableInPolyTime.const false)
    (computableInPolyTime_fixedNatList hwQ (ComputableInPolyTime.listAppend' hc0 hc1))
  exact polySingleton hct

theorem computableInPolyTime_evalFn :
    ComputableInPolyTime evalFn (encList encBits) (encList encBits) := by
  unfold evalFn
  let encIn := encList encBits
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun args : List Bits => args.getD 0 []) encIn encBits)
  have hN : ComputableInPolyTime (fun args : List Bits => bgvN (args.getD 0 []).length) encIn encUnary := by fun_prop
  have h2N : ComputableInPolyTime (fun args : List Bits => 2 * bgvN (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hwQ : ComputableInPolyTime (fun args : List Bits => bgvWQ (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hwLow : ComputableInPolyTime (fun args : List Bits => bgvWLow (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hwQP : ComputableInPolyTime (fun args : List Bits => bgvWQP (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hdDrop : ComputableInPolyTime (fun args : List Bits => bgvDropHalf (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hwQN : ComputableInPolyTime (fun args : List Bits => bgvWQ (args.getD 0 []).length * bgvN (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hEvkCnt : ComputableInPolyTime (fun args : List Bits => 2 * bgvWQ (args.getD 0 []).length * bgvN (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hQ : ComputableInPolyTime (fun args : List Bits => bgvQ (args.getD 0 []).length) encIn encNat := by fun_prop
  have hQ_pos : ∀ args : List Bits, 0 < bgvQ (args.getD 0 []).length := fun _ => by unfold bgvQ; positivity
  have hevkBits : ComputableInPolyTime (fun args : List Bits => args.getD 1 []) encIn encBits := by fun_prop
  have hgateBits : ComputableInPolyTime (fun args : List Bits => args.getD 2 []) encIn encBits := by fun_prop
  have hct1Drop := polyBitsDrop (by fun_prop : ComputableInPolyTime (fun args : List Bits => args.getD 3 []) encIn encBits)
    (ComputableInPolyTime.const 1)
  have hct2Drop := polyBitsDrop (by fun_prop : ComputableInPolyTime (fun args : List Bits => args.getD 4 []) encIn encBits)
    (ComputableInPolyTime.const 1)
  have hc1Coeffs := computableInPolyTime_decodeFixedNatList h2N hwQ hct1Drop
  have ha0 := polyListTake hc1Coeffs hN
  have ha1 := polyListTake (polyListDrop hc1Coeffs hN) hN
  have hc2Coeffs := computableInPolyTime_decodeFixedNatList h2N hwQ hct2Drop
  have hb0 := polyListTake hc2Coeffs hN
  have hb1 := polyListTake (polyListDrop hc2Coeffs hN) hN
  have hadd0 := computableInPolyTime_polyAddList hN hQ ha0 hb0
  have hadd1 := computableInPolyTime_polyAddList hN hQ ha1 hb1
  have hsub0 := computableInPolyTime_polySubList hN hQ ha0 hb0
  have hsub1 := computableInPolyTime_polySubList hN hQ ha1 hb1
  have hd0 := computableInPolyTime_polyMulList hN hQ hQ_pos ha0 hb0
  have ht0 := computableInPolyTime_polyAddList hN hQ
    (computableInPolyTime_polyMulList hN hQ hQ_pos ha1 hb0)
    (computableInPolyTime_polyMulList hN hQ hQ_pos ha0 hb1)
  have ht1 := computableInPolyTime_polyMulList hN hQ hQ_pos ha1 hb1
  have hevkFlat := computableInPolyTime_decodeFixedNatList hEvkCnt hwQP hevkBits
  have hrk0Flat := polyListTake hevkFlat hwQN
  have hrk1Flat := polyListTake (polyListDrop hevkFlat hwQN) hwQN
  have hdigits := computableInPolyTime_bitDecompList hN hwQ hd0
  have hmul0 := computableInPolyTime_polyAddList hN hQ ht0
    (polyEvalRelinComp hκ hrk0Flat hdigits)
  have hmul1 := computableInPolyTime_polyAddList hN hQ ht1
    (polyEvalRelinComp hκ hrk1Flat hdigits)
  have hg0 : ComputableInPolyTime (fun args : List Bits => decide (decodeGateNat (args.getD 2 []) = 0))
      encIn encBool := by fun_prop
  have hg1 : ComputableInPolyTime (fun args : List Bits => decide (decodeGateNat (args.getD 2 []) = 1))
      encIn encBool := by fun_prop
  have hres0 := by
    simpa only [decide_eq_true_eq] using ComputableInPolyTime.ite' hg0 hadd0
      (ComputableInPolyTime.ite' hg1 hsub0 hmul0)
  have hres1 := by
    simpa only [decide_eq_true_eq] using ComputableInPolyTime.ite' hg0 hadd1
      (ComputableInPolyTime.ite' hg1 hsub1 hmul1)
  have hout0 := computableInPolyTime_bgvModDownList hwLow hdDrop hres0
  have hout1 := computableInPolyTime_bgvModDownList hwLow hdDrop hres1
  have hct := polyBitsCons (ComputableInPolyTime.const true)
    (computableInPolyTime_fixedNatList hwLow (ComputableInPolyTime.listAppend' hout0 hout1))
  exact polySingleton hct

theorem computableInPolyTime_decFn :
    ComputableInPolyTime decFn (encList encBits) (encList encBits) := by
  unfold decFn
  let encIn := encList encBits
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun args : List Bits => args.getD 0 []) encIn encBits)
  have hN : ComputableInPolyTime (fun args : List Bits => bgvN (args.getD 0 []).length) encIn encUnary := by fun_prop
  have h2N : ComputableInPolyTime (fun args : List Bits => 2 * bgvN (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hwQ : ComputableInPolyTime (fun args : List Bits => bgvWQ (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hwLow : ComputableInPolyTime (fun args : List Bits => bgvWLow (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hQ : ComputableInPolyTime (fun args : List Bits => bgvQ (args.getD 0 []).length) encIn encNat := by fun_prop
  have hQLow : ComputableInPolyTime (fun args : List Bits => bgvQLow (args.getD 0 []).length) encIn encNat := by fun_prop
  have hQ_pos : ∀ args : List Bits, 0 < bgvQ (args.getD 0 []).length := fun _ => by unfold bgvQ; positivity
  have hQLow_pos : ∀ args : List Bits, 0 < bgvQLow (args.getD 0 []).length := fun _ => by unfold bgvQLow; positivity
  have hskBits : ComputableInPolyTime (fun args : List Bits => args.getD 1 []) encIn encBits := by fun_prop
  have hctBits : ComputableInPolyTime (fun args : List Bits => args.getD 2 []) encIn encBits := by fun_prop
  have hsQ := computableInPolyTime_decodeFixedNatList hN hwQ hskBits
  have hisLow : ComputableInPolyTime (fun args : List Bits => (args.getD 2 []).getD 0 false)
      encIn encBool := by
    have hL : ComputableInPolyTime (fun args : List Bits => args.getD 2 []) encIn (encList encBool) :=
      .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hctBits.tidy)
    fun_prop
  have hbody := polyBitsDrop hctBits (ComputableInPolyTime.const 1)
  have hlowBranch := by
    have hcoeffs := computableInPolyTime_decodeFixedNatList h2N hwLow hbody
    have hc0 := polyListTake hcoeffs hN
    have hc1 := polyListTake (polyListDrop hcoeffs hN) hN
    have hsLow := polyModList hQLow hsQ
    have hphase := computableInPolyTime_polySubList hN hQLow hc1
      (computableInPolyTime_polyMulList hN hQLow hQLow_pos hsLow hc0)
    exact polySingleton (computableInPolyTime_encodePlainList (computableInPolyTime_centeredMod3List hwLow hphase))
  have hfreshBranch := by
    have hcoeffs := computableInPolyTime_decodeFixedNatList h2N hwQ hbody
    have hc0 := polyListTake hcoeffs hN
    have hc1 := polyListTake (polyListDrop hcoeffs hN) hN
    have hphase := computableInPolyTime_polySubList hN hQ hc1
      (computableInPolyTime_polyMulList hN hQ hQ_pos hsQ hc0)
    exact polySingleton (computableInPolyTime_encodePlainList (computableInPolyTime_centeredMod3List hwQ hphase))
  exact ComputableInPolyTime.ite' hisLow hlowBranch hfreshBranch

/-! ## 3. Input length bounds and compiled single-machine `SigabaNeo.Impl` family -/

/-- Uniform polynomial upper bound on the encoded input length of all four BGV algorithms at `κ`. -/
def bgvInputBound (κ : ℕ) : ℕ :=
  60000 * (κ + 1) ^ 3

private theorem size_succ_le (κ : ℕ) : Nat.size (κ + 1) ≤ κ + 1 :=
  Nat.size_le.mpr Nat.lt_two_pow_self

private theorem bgvWQ_le (κ : ℕ) : bgvWQ κ ≤ 56 * (κ + 1) := by
  unfold bgvWQ bgvQHalf bgvLowHalf bgvDropHalf
  have hs := size_succ_le κ; omega

private theorem bgvWLow_le (κ : ℕ) : bgvWLow κ ≤ 28 * (κ + 1) := by
  unfold bgvWLow bgvLowHalf
  have hs := size_succ_le κ; omega

private theorem bgvWQP_le (κ : ℕ) : bgvWQP κ ≤ 78 * (κ + 1) := by
  unfold bgvWQP bgvWP bgvPHalf
  have hwQ := bgvWQ_le κ; have hs := size_succ_le κ; omega

private theorem length_encodeTuple_le (xs : List Bits) :
    (encodeTuple xs).length = (xs.map fun w => 2 * w.length + 1).sum := by
  induction xs with
  | nil => change ([] : List Bool).length = 0; rfl
  | cons w ws ih =>
    have hcons : encodeTuple (w :: ws) = frame w ++ encodeTuple ws := rfl
    rw [hcons, List.length_append, ih]
    have hf : (frame w).length = 2 * w.length + 1 := by simp [frame]; omega
    simp [hf]

private theorem bits_bgvPoly_length {N : ℕ} (μ : BgvPoly N) : (bits μ).length = 2 * N := by
  change ((List.ofFn μ.coeffs).flatMap encodeZMod3).length = 2 * N
  rw [List.length_flatMap]
  have hmap : ((List.ofFn μ.coeffs).map fun x => (encodeZMod3 x).length) = List.replicate N 2 := by
    apply List.ext_getElem (by simp); intro i h1 _; simp
  rw [hmap, List.sum_replicate, smul_eq_mul, mul_comm]

private theorem bits_bgvCT_length_le {κ : ℕ} (ct : BgvCT κ) :
    (bits ct).length ≤ 1 + 2 * bgvN κ * bgvWQ κ := by
  cases ct with
  | fresh c0 c1 =>
    change (false :: fixedNatList (bgvWQ κ) (listOfPoly c0 ++ listOfPoly c1)).length ≤ _
    rw [List.length_cons, length_fixedNatList, List.length_append, length_listOfPoly, length_listOfPoly]
    have : (bgvN κ + bgvN κ) * bgvWQ κ = 2 * bgvN κ * bgvWQ κ := by ring
    omega
  | low c0 c1 =>
    change (true :: fixedNatList (bgvWLow κ) (listOfPoly c0 ++ listOfPoly c1)).length ≤ _
    rw [List.length_cons, length_fixedNatList, List.length_append, length_listOfPoly, length_listOfPoly]
    have hle : bgvWLow κ ≤ bgvWQ κ := by unfold bgvWLow bgvWQ bgvQHalf; omega
    have h1 : (bgvN κ + bgvN κ) * bgvWLow κ ≤ (bgvN κ + bgvN κ) * bgvWQ κ :=
      Nat.mul_le_mul_left _ hle
    have h2 : (bgvN κ + bgvN κ) * bgvWQ κ = 2 * bgvN κ * bgvWQ κ := by ring
    omega

private theorem bits_bgvGate_length (g : BgvGate) : (bits g).length = 2 := by
  cases g <;> rfl

theorem keyGen_inLen_le (κ : ℕ) :
    (encodeTuple [bits (unary κ)]).length ≤ bgvInputBound κ := by
  rw [length_encodeTuple_le]
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
    bits_unary, List.length_replicate, bgvInputBound]
  have h1 : 1 ≤ (κ + 1) ^ 2 := Nat.one_le_pow 2 (κ + 1) (Nat.succ_pos κ)
  nlinarith [show (κ + 1) ^ 3 = (κ + 1) * (κ + 1) ^ 2 by ring]

theorem enc_inLen_le (κ : ℕ) (pk : BgvPK κ) (μ : BgvPoly (bgvN κ)) :
    (encodeTuple [bits (unary κ), bits pk, bits μ]).length ≤ bgvInputBound κ := by
  rw [length_encodeTuple_le]
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
    bits_unary, List.length_replicate, bits_bgvPK_length, bits_bgvPoly_length, bgvInputBound]
  have hN := bgvN_le κ
  have hwQ := bgvWQ_le κ
  have hprod : bgvN κ * bgvWQ κ ≤ 2 * (κ + 1) * (56 * (κ + 1)) := Nat.mul_le_mul hN hwQ
  nlinarith [show (κ + 1) ^ 3 = (κ + 1) * (κ + 1) * (κ + 1) by ring]

theorem eval_inLen_le (κ : ℕ) (evk : BgvEvk κ) (g : BgvGate) (ct1 ct2 : BgvCT κ) :
    (encodeTuple [bits (unary κ), bits evk, bits g, bits ct1, bits ct2]).length ≤ bgvInputBound κ := by
  rw [length_encodeTuple_le]
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
    bits_unary, List.length_replicate, bits_bgvEvk_length, bits_bgvGate_length, bgvInputBound]
  have hN := bgvN_le κ
  have hwQ := bgvWQ_le κ
  have hwQP := bgvWQP_le κ
  have hct1 := bits_bgvCT_length_le ct1
  have hct2 := bits_bgvCT_length_le ct2
  have hNwQ : bgvN κ * bgvWQ κ ≤ 112 * (κ + 1) ^ 2 := by
    have := Nat.mul_le_mul hN hwQ
    linarith [show 2 * (κ + 1) * (56 * (κ + 1)) = 112 * (κ + 1) ^ 2 by ring]
  have htriple : bgvWQ κ * bgvN κ * bgvWQP κ ≤ 8736 * (κ + 1) ^ 3 := by
    have h1 : bgvWQ κ * bgvN κ ≤ 112 * (κ + 1) ^ 2 := by linarith [mul_comm (bgvWQ κ) (bgvN κ)]
    have h2 := Nat.mul_le_mul h1 hwQP
    linarith [show 112 * (κ + 1) ^ 2 * (78 * (κ + 1)) = 8736 * (κ + 1) ^ 3 by ring]
  have h1 : (κ + 1) ≤ (κ + 1) ^ 3 := by nlinarith
  have h2 : (κ + 1) ^ 2 ≤ (κ + 1) ^ 3 := by nlinarith
  linarith

theorem dec_inLen_le (κ : ℕ) (sk : BgvSK κ) (ct : BgvCT κ) :
    (encodeTuple [bits (unary κ), bits sk, bits ct]).length ≤ bgvInputBound κ := by
  rw [length_encodeTuple_le]
  have hsk : (bits sk).length = bgvN κ * bgvWQ κ := by
    change (fixedNatList (bgvWQ κ) (listOfPoly sk.s)).length = _
    rw [length_fixedNatList, length_listOfPoly]
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
    bits_unary, List.length_replicate, hsk, bgvInputBound]
  have hN := bgvN_le κ
  have hwQ := bgvWQ_le κ
  have hct := bits_bgvCT_length_le ct
  have hNwQ : bgvN κ * bgvWQ κ ≤ 112 * (κ + 1) ^ 2 := by
    have := Nat.mul_le_mul hN hwQ
    linarith [show 2 * (κ + 1) * (56 * (κ + 1)) = 112 * (κ + 1) ^ 2 by ring]
  have h1 : (κ + 1) ≤ (κ + 1) ^ 3 := by nlinarith
  have h2 : (κ + 1) ^ 2 ≤ (κ + 1) ^ 3 := by nlinarith
  linarith

/-- Package of a single constant-state `padClock` machine for a randomized poly-time algorithm. -/
structure PolyRandPkg (coins : List Bits → ℕ) (G : List Bits × List Bool → List Bits) where
  k : ℕ
  S : Type
  [fin : Finite S]
  ptm : MultiTapePTM k Bool (Option S)
  c : ℕ
  e : ℕ
  fullClock : ∀ T, SigabaNeo.Tape.Trace.FullClock (Machine.ofPTM ptm T)
  execCost : ∀ T, (Machine.ofPTM ptm T).executionCost (fun q => q.1.elim0) =
    T + (Machine.ofPTM ptm 0).descLen
  run_eq : ∀ T xs, c * ((encodeTuple xs).length + 1) ^ e ≤ T →
    (Machine.ofPTM ptm T).run (encodeTuple xs) =
      (BitString.uniformList (coins xs)).map (fun r => encodeTuple (G (xs, r)))

attribute [instance] PolyRandPkg.fin

/-- Package of a single constant-state `padClock` machine for a deterministic poly-time algorithm. -/
structure PolyDetPkg (f : List Bits → List Bits) where
  k : ℕ
  S : Type
  [fin : Finite S]
  ptm : MultiTapePTM k Bool (Option S)
  c : ℕ
  e : ℕ
  det : ∀ T, (Machine.ofPTM ptm T).Deterministic
  fullClock : ∀ T, SigabaNeo.Tape.Trace.FullClock (Machine.ofPTM ptm T)
  execCost : ∀ T, (Machine.ofPTM ptm T).executionCost (fun q => q.1.elim0) =
    T + (Machine.ofPTM ptm 0).descLen
  run_eq : ∀ T xs, c * ((encodeTuple xs).length + 1) ^ e ≤ T →
    (Machine.ofPTM ptm T).run (encodeTuple xs) = PMF.pure (encodeTuple (f xs))

attribute [instance] PolyDetPkg.fin

noncomputable def mkPolyRandPkg {coins : List Bits → ℕ} {G : List Bits × List Bool → List Bits}
    (hcoins : ComputableInPolyTime coins (encList encBits) encUnary)
    (hG : ComputableInPolyTime G (encPair (encList encBits) encBits) (encList encBits)) :
    PolyRandPkg coins G := by
  have h := LatticeIR.exists_polyRandMachine (encIn := encList encBits) (encOut := encList encBits)
    hcoins hG
  exact
    { k := Classical.choose h
      S := Classical.choose (Classical.choose_spec h)
      fin := Classical.choose (Classical.choose_spec (Classical.choose_spec h))
      ptm := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))
      c := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h))))
      e := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))
      fullClock := (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))).1
      execCost := (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))).2.1
      run_eq := (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))).2.2 }

noncomputable def mkPolyDetPkg {f : List Bits → List Bits}
    (hf : ComputableInPolyTime f (encList encBits) (encList encBits)) :
    PolyDetPkg f := by
  have h := LatticeIR.exists_polyDetMachine (encIn := encList encBits) (encOut := encList encBits) hf
  exact
    { k := Classical.choose h
      S := Classical.choose (Classical.choose_spec h)
      fin := Classical.choose (Classical.choose_spec (Classical.choose_spec h))
      ptm := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))
      c := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h))))
      e := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))
      det := (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))).1
      fullClock := (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))).2.1
      execCost := (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))).2.2.1
      run_eq := (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))).2.2.2 }

noncomputable def keyGenPkg :=
  mkPolyRandPkg computableInPolyTime_keyGenCoins computableInPolyTime_keyGenFn

noncomputable def encPkg :=
  mkPolyRandPkg computableInPolyTime_encCoins computableInPolyTime_encFn

noncomputable def evalPkg := mkPolyDetPkg computableInPolyTime_evalFn
noncomputable def decPkg := mkPolyDetPkg computableInPolyTime_decFn

/-- Tight polynomial clock schedule dominating `c * (bgvInputBound κ + 1)^e` of exact degree `3 * e + 1`. -/
def bgvClock (c e κ : ℕ) : ℕ :=
  c * (bgvInputBound κ + 1) ^ e + (κ + 1) ^ (3 * e + 1)

theorem bgvClock_ge {c e κ L : ℕ} (hL : L ≤ bgvInputBound κ) :
    c * (L + 1) ^ e ≤ bgvClock c e κ := by
  unfold bgvClock
  exact le_trans (Nat.mul_le_mul_left c (Nat.pow_le_pow_left (Nat.add_le_add_right hL 1) e))
    (Nat.le_add_right _ _)

noncomputable def bgvMachine (κ : ℕ) : PublicKeyFHE.Alg → Machine 0
  | .KeyGen => Machine.ofPTM keyGenPkg.ptm (bgvClock keyGenPkg.c keyGenPkg.e κ)
  | .Enc    => Machine.ofPTM encPkg.ptm    (bgvClock encPkg.c    encPkg.e    κ)
  | .Eval   => Machine.ofPTM evalPkg.ptm   (bgvClock evalPkg.c   evalPkg.e   κ)
  | .Dec    => Machine.ofPTM decPkg.ptm    (bgvClock decPkg.c    decPkg.e    κ)

/-- The leveled RNS-BGV `SigabaNeo.Impl` family. -/
noncomputable def bgvImpl (κ : ℕ) : Impl PublicKeyFHE.sig 0 where
  machine := bgvMachine κ
  deterministic a hdet := by
    cases a
    · simp [PublicKeyFHE.sig] at hdet
    · simp [PublicKeyFHE.sig] at hdet
    · exact evalPkg.det _
    · exact decPkg.det _

/-- Stage compiler connecting the shared `LatticeIR` BGV design to `bgvImpl`. -/
noncomputable def irCompiler :
    StageCompiler (spec := opSpec) (stageIn := stageIn) (stageOut := stageOut)
      PublicKeyFHE.sig 0 where
  compileDesign _design _opTM := bgvImpl

/-- Uniform opcode machines. The family index bounds encoded operand length, including
explicit dimensions and modulus. The clock polynomial is independent of the operands. -/
structure Kernel where
  Input : Type
  encode : Input ↪ List Bool
  law : Input → PMF (List Bool)
  certified : ∃ (m : ℕ → Machine 0) (c e : ℕ), ∀ T x,
    c * ((encode x).length + 1) ^ e ≤ T → (m T).run (encode x) = law x

namespace Kernel

noncomputable def det {α β : Type} (i : α ↪ List Bool) (o : β ↪ List Bool)
    (f : α → β) (h : ComputableInPolyTime f i o) : Kernel where
  Input := α
  encode := i
  law x := PMF.pure (o (f x))
  certified := by
    obtain ⟨k, S, hS, m, c, e, _, _, _, hr⟩ := exists_polyDetMachine h
    exact ⟨fun T => Machine.ofPTM m T, c, e, hr⟩

noncomputable def rand {α β : Type} (i : α ↪ List Bool) (o : β ↪ List Bool)
    (coins : α → ℕ) (f : α × List Bool → β)
    (hc : ComputableInPolyTime coins i encUnary)
    (hf : ComputableInPolyTime f (encPair i encBits) o) : Kernel where
  Input := α
  encode := i
  law x := (BitString.uniformList (coins x)).map fun w => o (f (x, w))
  certified := by
    obtain ⟨k, S, hS, m, c, e, _, _, hr⟩ := exists_polyRandMachine hc hf
    exact ⟨fun T => Machine.ofPTM m T, c, e, hr⟩

noncomputable def machine (d : Kernel) (n : ℕ) : Machine 0 :=
  d.certified.choose (d.certified.choose_spec.choose *
    (n + 1) ^ d.certified.choose_spec.choose_spec.choose)

theorem run (d : Kernel) (n : ℕ) (x : d.Input) (h : (d.encode x).length ≤ n) :
    (d.machine n).run (d.encode x) = d.law x := by
  apply d.certified.choose_spec.choose_spec.choose_spec
  exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (Nat.add_le_add_right h 1) _)

end Kernel

open Kernel

noncomputable section

private abbrev vec := encList encNat
private abbrev dims := encPair encUnary encUnary
private abbrev binaryArgs := encPair dims (encPair vec vec)

def opcode : LatticeIR.Op → Kernel
  | .matrixAdd => det binaryArgs vec
      (fun x => polyAddList x.1.1 (2 ^ x.1.2) x.2.1 x.2.2) (by
        apply computableInPolyTime_polyAddList
        · fun_prop
        · exact ComputableInPolyTime.binary_two_pow.comp (by fun_prop)
        all_goals fun_prop)
  | .matrixSub => det binaryArgs vec
      (fun x => polySubList x.1.1 (2 ^ x.1.2) x.2.1 x.2.2) (by
        apply computableInPolyTime_polySubList
        · fun_prop
        · exact ComputableInPolyTime.binary_two_pow.comp (by fun_prop)
        all_goals fun_prop)
  | .matrixMul => det binaryArgs vec
      (fun x => polyMulList x.1.1 (2 ^ x.1.2) x.2.1 x.2.2) (by
        apply computableInPolyTime_polyMulList
        · fun_prop
        · exact ComputableInPolyTime.binary_two_pow.comp (by fun_prop)
        · intro; positivity
        all_goals fun_prop)
  | .uniformResidueSample => rand dims vec (fun p => p.1 * p.2)
      (fun x => decodeFixedNatList x.1.1 x.1.2 x.2) (by fun_prop) (by fun_prop)
  | .gaussianSample => rand (encPair dims encNat) vec (fun p => p.1.1 * (2 * p.1.2))
      (fun x => sampleCbdList x.1.1.1 x.1.1.2 x.1.2 x.2)
      (by fun_prop) (by apply polySampleCbdList <;> fun_prop)
  | .rnsModUp => det (encPair encNat vec) vec (fun x => modList x.1 x.2)
      (by apply polyModList <;> fun_prop)
  | .rnsModDown => det (encPair encUnary vec) vec
      (fun x => bgvModDownList (bgvWQ x.1) (bgvPHalf x.1) x.2)
      (by apply computableInPolyTime_bgvModDownList <;> fun_prop)
  | .blockModSwitch => det (encPair encUnary vec) vec
      (fun x => bgvModDownList (bgvWLow x.1) (bgvDropHalf x.1) x.2)
      (by apply computableInPolyTime_bgvModDownList <;> fun_prop)
  | .gadgetDecompose => det (encPair dims vec) (encList vec)
      (fun x => bitDecompList x.1.1 x.1.2 x.2) (by fun_prop)
  | .packPolyCoeffs => det (encPair (encPair encUnary encNat) encBits) vec
      (fun x => decodePlainLiftList x.1.1 x.1.2 x.2) (by fun_prop)
  | .thresholdDecode => det (encPair encUnary vec) vec
      (fun x => centeredMod3List x.1 x.2) (by apply computableInPolyTime_centeredMod3List <;> fun_prop)
  | .select => det (encPair encBool (encPair vec vec)) vec
      (fun x => if x.1 then x.2.1 else x.2.2) (by apply ComputableInPolyTime.ite' <;> fun_prop)
  | .rowDotProduct =>
      let encRows := encList vec
      let encArg := encPair (encPair dims encUnary) (encPair encRows encRows)
      det encArg vec
        (fun x => polySumList x.1.1.1 (2 ^ x.1.1.2)
          ((List.range x.1.2).map fun j =>
            polyMulList x.1.1.1 (2 ^ x.1.1.2) (x.2.1.getD j []) (x.2.2.getD j [])))
        (by
          have hN : ComputableInPolyTime (fun x : ((ℕ × ℕ) × ℕ) × (List (List ℕ) × List (List ℕ)) => x.1.1.1) encArg encUnary := by fun_prop
          have hQ : ComputableInPolyTime (fun x : ((ℕ × ℕ) × ℕ) × (List (List ℕ) × List (List ℕ)) => 2 ^ x.1.1.2) encArg encNat :=
            ComputableInPolyTime.binary_two_pow.comp (by fun_prop)
          have hR : ComputableInPolyTime (fun x : ((ℕ × ℕ) × ℕ) × (List (List ℕ) × List (List ℕ)) => List.range x.1.2) encArg (encList encUnary) := by fun_prop
          have hprods : ComputableInPolyTime
              (fun x : ((ℕ × ℕ) × ℕ) × (List (List ℕ) × List (List ℕ)) =>
                (List.range x.1.2).map fun j =>
                  polyMulList x.1.1.1 (2 ^ x.1.1.2) (x.2.1.getD j []) (x.2.2.getD j []))
              encArg (encList vec) := by
            refine ComputableInPolyTime.mapWithInput hR ?_
            apply computableInPolyTime_polyMulList
            · fun_prop
            · exact ComputableInPolyTime.binary_two_pow.comp (by fun_prop)
            · intro; positivity
            all_goals fun_prop
          exact computableInPolyTime_polySumList hN hQ (fun _ => by positivity) hprods)
  | _ => det encBits encBits (fun _ => []) (ComputableInPolyTime.const [])

/-- The unreferenced opcodes use an empty response. -/
def opTable (o : LatticeIR.Op) : ℕ → Machine 0 := (opcode o).machine

theorem opTable_spec (o : LatticeIR.Op) (n : ℕ) (x : (opcode o).Input)
    (h : ((opcode o).encode x).length ≤ n) :
    (opTable o n).run ((opcode o).encode x) = (opcode o).law x :=
  (opcode o).run n x h

end

/-- Stage 1 submission bridge returning the independently verified monolithic BGV TM family
`bgvImpl`. Structural graph compilation lives in `LatticeIR.Compiler`; end-to-end
whole-schedule refinement between `design` + `opTable` and `bgvImpl` is deferred to Stage 2. -/
noncomputable def compiledImpl : ℕ → Impl PublicKeyFHE.sig 0 :=
  LatticeIR.compileWith design irCompiler opTable

theorem compiledImpl_eq : compiledImpl = bgvImpl := rfl

private theorem length_keyGenFn (args : List Bits) (r : List Bool) : (keyGenFn args r).length = 3 := rfl
private theorem length_encFn (args : List Bits) (r : List Bool) : (encFn args r).length = 1 := rfl
private theorem length_evalFn (args : List Bits) : (evalFn args).length = 1 := rfl
private theorem length_decFn (args : List Bits) : (decFn args).length = 1 := by
  unfold decFn; dsimp only; split_ifs <;> rfl

theorem bgvImpl_run_keyGen (κ : ℕ) :
    (bgvImpl κ).run .KeyGen (bits (unary κ)) [] =
      (BitString.uniformList (keyGenCoins κ)).map
        (fun r => keyGenFn [bits (unary κ)] r) := by
  simp only [Impl.run, bgvImpl, bgvMachine]
  have hrun := keyGenPkg.run_eq (bgvClock keyGenPkg.c keyGenPkg.e κ) [bits (unary κ)]
    (bgvClock_ge (keyGen_inLen_le κ))
  have hlen : ([bits (unary κ)].getD 0 []).length = κ := by simp [bits_unary]
  rw [hlen] at hrun
  rw [hrun, PMF.map_comp]
  congr 1; funext r
  have h3 : (PublicKeyFHE.sig .KeyGen).outputs.length = (keyGenFn [bits (unary κ)] r).length := by
    rw [length_keyGenFn]; rfl
  rw [Function.comp_apply, h3, decodeTuple_encodeTuple]

theorem bgvImpl_run_enc (κ : ℕ) (pk : BgvPK κ) (μ : BgvPoly (bgvN κ)) :
    (bgvImpl κ).run .Enc (bits (unary κ)) [bits pk, bits μ] =
      (BitString.uniformList (encCoins κ)).map
        (fun r => encFn [bits (unary κ), bits pk, bits μ] r) := by
  simp only [Impl.run, bgvImpl, bgvMachine]
  have hrun := encPkg.run_eq (bgvClock encPkg.c encPkg.e κ) [bits (unary κ), bits pk, bits μ]
    (bgvClock_ge (enc_inLen_le κ pk μ))
  have hlen : ([bits (unary κ), bits pk, bits μ].getD 0 []).length = κ := by simp [bits_unary]
  rw [hlen] at hrun
  rw [hrun, PMF.map_comp]
  congr 1; funext r
  have h1 : (PublicKeyFHE.sig .Enc).outputs.length = (encFn [bits (unary κ), bits pk, bits μ] r).length := by
    rw [length_encFn]; rfl
  rw [Function.comp_apply, h1, decodeTuple_encodeTuple]

theorem bgvImpl_run_eval (κ : ℕ) (evk : BgvEvk κ) (g : BgvGate) (ct1 ct2 : BgvCT κ) :
    (bgvImpl κ).run .Eval (bits (unary κ)) [bits evk, bits g, bits ct1, bits ct2] =
      PMF.pure (evalFn [bits (unary κ), bits evk, bits g, bits ct1, bits ct2]) := by
  simp only [Impl.run, bgvImpl, bgvMachine]
  have hrun := evalPkg.run_eq (bgvClock evalPkg.c evalPkg.e κ)
    [bits (unary κ), bits evk, bits g, bits ct1, bits ct2]
    (bgvClock_ge (eval_inLen_le κ evk g ct1 ct2))
  rw [hrun, PMF.pure_map]
  have h1 : (PublicKeyFHE.sig .Eval).outputs.length =
      (evalFn [bits (unary κ), bits evk, bits g, bits ct1, bits ct2]).length := by
    rw [length_evalFn]; rfl
  rw [h1, decodeTuple_encodeTuple]

theorem bgvImpl_run_dec (κ : ℕ) (sk : BgvSK κ) (ct : BgvCT κ) :
    (bgvImpl κ).run .Dec (bits (unary κ)) [bits sk, bits ct] =
      PMF.pure (decFn [bits (unary κ), bits sk, bits ct]) := by
  simp only [Impl.run, bgvImpl, bgvMachine]
  have hrun := decPkg.run_eq (bgvClock decPkg.c decPkg.e κ)
    [bits (unary κ), bits sk, bits ct]
    (bgvClock_ge (dec_inLen_le κ sk ct))
  rw [hrun, PMF.pure_map]
  have h1 : (PublicKeyFHE.sig .Dec).outputs.length =
      (decFn [bits (unary κ), bits sk, bits ct]).length := by
    rw [length_decFn]; rfl
  rw [h1, decodeTuple_encodeTuple]

end MxxImplFHEBgv
