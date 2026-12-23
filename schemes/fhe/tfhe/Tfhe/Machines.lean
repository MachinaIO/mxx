import LatticeIR.PolyMachine
import Tfhe.Design
import Tfhe.Encoding

/-!
# TFHE Polynomial-Time Turing Machines & Exact Run Lemmas (`Tfhe.Machines`)

Compiles the four stages of bootstrapped CGGI TFHE (`KeyGen`, `Enc`, `Eval`, `Dec`) into single
constant-state `padClock` multi-tape Turing machines via `LatticeIR.exists_polyRandMachine`
and `LatticeIR.exists_polyDetMachine`, and wires them through `LatticeIR.compileWith` over
`tfheOpSpec` (shared `LatticeIR.Op` plus ONLY the
TFHE-local `tfhe.blind_rotation` opcode).
-/

namespace Tfhe

open FHE SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices LatticeIR Cslib
open Turing Turing.MultiTapeTM

private theorem neZero_pow2 (k : ℕ) : NeZero (2 ^ k) := ⟨by positivity⟩
local instance (κ : ℕ) : NeZero (tfheQ κ) := neZero_pow2 (tfheW κ)

/-! ## 1. Pure list-level `KeyGen`, `Enc`, `Eval`, `Dec` functions -/

/-- Number of fair coin bits consumed by TFHE `KeyGen` at security parameter `κ`. -/
def keyGenCoins (κ : ℕ) : ℕ :=
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let η := tfheEta κ
  let bkRows := n * (2 * W)
  let kskRows := N * W
  let pkRows := tfhePkRows κ
  n + N + bkRows * N * W + bkRows * N * (2 * η) + kskRows * n * W + kskRows * (2 * η) +
    pkRows * n * W + pkRows * (2 * η)

/-- Number of fair coin bits consumed by public-key TFHE `Enc` at security parameter `κ`:
one binary subset-sum coin per public-key row. -/
def encCoins (κ : ℕ) : ℕ :=
  tfhePkRows κ

/-- Split a flat list of `rows * cols` numbers into `rows` chunks of length `cols`. -/
def chunkRows (rows cols : ℕ) (xs : List ℕ) : List (List ℕ) :=
  (List.range rows).map fun r => (xs.drop (r * cols)).take cols

/-- Sample `count` CBD(`η`) residues modulo `q` from `count * (2 * η)` fair coin bits. -/
def sampleCbdList (count η q : ℕ) (bits : List Bool) : List ℕ :=
  (BitString.listRows count (2 * η) bits).map (cbdCoeff η q)

/-- Extract binary LWE secret `s` (`n` bits) from `KeyGen` coins. -/
def kgSBits (κ : ℕ) (coins : List Bool) : List Bool :=
  coins.take (tfheN κ)

/-- Extract binary RLWE secret `S` (`N` bits) from `KeyGen` coins. -/
def kgRLWEBits (κ : ℕ) (coins : List Bool) : List Bool :=
  (coins.drop (tfheN κ)).take (tfheRingN κ)

/-- Extract `bkRows` uniform polynomials `A_bk` over `R_Q`. -/
def kgBkARows (κ : ℕ) (coins : List Bool) : List (List ℕ) :=
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let bkRows := n * (2 * W)
  let off := n + N
  let aBits := (coins.drop off).take (bkRows * N * W)
  chunkRows bkRows N (decodeFixedNatList (bkRows * N) W aBits)

/-- Extract `bkRows` CBD(`η`) error polynomials `e_bk` over `R_Q`. -/
def kgBkERows (κ : ℕ) (coins : List Bool) : List (List ℕ) :=
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let η := tfheEta κ
  let bkRows := n * (2 * W)
  let off := n + N + bkRows * N * W
  let eBits := (coins.drop off).take (bkRows * N * (2 * η))
  chunkRows bkRows N (sampleCbdList (bkRows * N) η (tfheQ κ) eBits)

/-- Extract `kskRows` uniform LWE vectors `A_ksk` in `ℤ_q^n`. -/
def kgKskARows (κ : ℕ) (coins : List Bool) : List (List ℕ) :=
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let η := tfheEta κ
  let bkRows := n * (2 * W)
  let kskRows := N * W
  let off := n + N + bkRows * N * W + bkRows * N * (2 * η)
  let aBits := (coins.drop off).take (kskRows * n * W)
  chunkRows kskRows n (decodeFixedNatList (kskRows * n) W aBits)

/-- Extract `kskRows` CBD(`η`) LWE errors `e_ksk` in `ℤ_q`. -/
def kgKskEs (κ : ℕ) (coins : List Bool) : List ℕ :=
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let η := tfheEta κ
  let bkRows := n * (2 * W)
  let kskRows := N * W
  let off := n + N + bkRows * N * W + bkRows * N * (2 * η) + kskRows * n * W
  let eBits := (coins.drop off).take (kskRows * (2 * η))
  sampleCbdList kskRows η (tfheQ κ) eBits

/-- Compute the `bkRows` bootstrapping-key `B_bk` rows matching `tfheBkShift`. -/
def kgBkBRows (κ : ℕ) (sBits SBits : List Bool) (aRows eRows : List (List ℕ)) : List (List ℕ) :=
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let Q := tfheQ κ
  let bkRows := n * (2 * W)
  let SList := (List.range N).map fun j => if SBits.getD j false then 1 else 0
  (List.range bkRows).map fun r =>
    let i := r / (2 * W)
    let rem := r % (2 * W)
    let side := rem / W
    let k := rem % W
    let aR := aRows.getD r []
    let eR := eRows.getD r []
    let base := polyAddList N Q (polyMulList N Q SList aR) eR
    let si := sBits.getD i false
    let shift :=
      if si then
        if side = 0 then
          (List.range N).map fun j => if j = 0 then 2 ^ k % Q else 0
        else
          (List.range N).map fun j => if SBits.getD j false then (Q - 2 ^ k % Q) % Q else 0
      else
        List.replicate N 0
    polyAddList N Q base shift

/-- Compute the `kskRows` key-switching `B_ksk` scalars matching `tfheLweShift`. -/
def kgKskBs (κ : ℕ) (sBits SBits : List Bool) (kskA : List (List ℕ)) (kskE : List ℕ) : List ℕ :=
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let Q := tfheQ κ
  (List.range (N * W)).map fun r =>
    let j := r / W
    let k := r % W
    let dot := lweDotList n Q (kskA.getD r []) sBits
    let e := kskE.getD r 0
    let shift := if SBits.getD j false then 2 ^ k % Q else 0
    (dot + e + shift) % Q

/-- Extract `pkRows` uniform LWE vectors `A_pk` in `ℤ_q^n` for the public key. -/
def kgPkARows (κ : ℕ) (coins : List Bool) : List (List ℕ) :=
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let η := tfheEta κ
  let bkRows := n * (2 * W)
  let kskRows := N * W
  let pkRows := tfhePkRows κ
  let off := n + N + bkRows * N * W + bkRows * N * (2 * η) + kskRows * n * W + kskRows * (2 * η)
  let aBits := (coins.drop off).take (pkRows * n * W)
  chunkRows pkRows n (decodeFixedNatList (pkRows * n) W aBits)

/-- Extract `pkRows` CBD(`η`) LWE errors `e_pk` in `ℤ_q` for the public key. -/
def kgPkEs (κ : ℕ) (coins : List Bool) : List ℕ :=
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let η := tfheEta κ
  let bkRows := n * (2 * W)
  let kskRows := N * W
  let pkRows := tfhePkRows κ
  let off := n + N + bkRows * N * W + bkRows * N * (2 * η) + kskRows * n * W + kskRows * (2 * η) +
    pkRows * n * W
  let eBits := (coins.drop off).take (pkRows * (2 * η))
  sampleCbdList pkRows η (tfheQ κ) eBits

/-- Compute the `pkRows` public-key `B_pk` scalars encrypting `0` under `s`. -/
def kgPkBs (κ : ℕ) (sBits : List Bool) (pkA : List (List ℕ)) (pkE : List ℕ) : List ℕ :=
  let n := tfheN κ
  let Q := tfheQ κ
  (List.range (tfhePkRows κ)).map fun r =>
    let dot := lweDotList n Q (pkA.getD r []) sBits
    let e := pkE.getD r 0
    (dot + e) % Q

/-- Public key bitstring produced by TFHE `KeyGen`. -/
def kgPkBits (κ : ℕ) (coins : List Bool) : Bits :=
  let sBits := kgSBits κ coins
  let pkA := kgPkARows κ coins
  let pkE := kgPkEs κ coins
  let pkB := kgPkBs κ sBits pkA pkE
  fixedNatList (tfheW κ) (pkA.flatten ++ pkB)

/-- Evaluation key bitstring produced by TFHE `KeyGen`. -/
def kgEvkBits (κ : ℕ) (coins : List Bool) : Bits :=
  let sBits := kgSBits κ coins
  let SBits := kgRLWEBits κ coins
  let bkA := kgBkARows κ coins
  let bkE := kgBkERows κ coins
  let bkB := kgBkBRows κ sBits SBits bkA bkE
  let kskA := kgKskARows κ coins
  let kskE := kgKskEs κ coins
  let kskB := kgKskBs κ sBits SBits kskA kskE
  fixedNatList (tfheW κ) (bkA.flatten ++ bkB.flatten ++ kskA.flatten ++ kskB)

/-- Pure `KeyGen` function on `(args, coins)` producing `[bits pk, bits sk, bits evk]`. -/
def keyGenFn (args : List Bits) (coins : List Bool) : List Bits :=
  let κ := (args.getD 0 []).length
  [kgPkBits κ coins, kgSBits κ coins, kgEvkBits κ coins]

/-- Pure public-key `Enc` function on `(args, coins)` producing `[bits ct]`:
`ct = (∑_{r_j = 1} pkA_j, (∑_{r_j = 1} pkB_j) + encodeBit μ)`. -/
def encFn (args : List Bits) (coins : List Bool) : List Bits :=
  let κ := (args.getD 0 []).length
  let pkBits := args.getD 1 []
  let msgBits := args.getD 2 []
  let n := tfheN κ
  let W := tfheW κ
  let Q := tfheQ κ
  let Δ := tfheDelta κ
  let pkRows := tfhePkRows κ
  let pkFlat := decodeFixedNatList (pkRows * (n + 1)) W pkBits
  let pkA := chunkRows pkRows n (pkFlat.take (pkRows * n))
  let pkB := (pkFlat.drop (pkRows * n)).take pkRows
  let a := polySumList n Q ((List.range pkRows).map fun r =>
    if coins.getD r false then pkA.getD r [] else [])
  let b0 := (polySumList 1 Q ((List.range pkRows).map fun r =>
    if coins.getD r false then [pkB.getD r 0] else [])).getD 0 0
  let μ := msgBits.getD 0 false
  let msgShift := if μ then Δ else Q - Δ
  let b := (b0 + msgShift) % Q
  [fixedNatList W (a ++ [b])]

/-- Pure deterministic `Eval` function (bootstrapped NAND): `[unary κ, evk, (), ct₁, ct₂] ↦ [ct]`. -/
def evalFn (args : List Bits) : List Bits :=
  let κ := (args.getD 0 []).length
  let evkBits := args.getD 1 []
  let ct1Bits := args.getD 3 []
  let ct2Bits := args.getD 4 []
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let Q := tfheQ κ
  let Δ := tfheDelta κ
  let bkRows := n * (2 * W)
  let kskRows := N * W
  let ct1 := decodeFixedNatList (n + 1) W ct1Bits
  let ct2 := decodeFixedNatList (n + 1) W ct2Bits
  let aIn := (List.range n).map fun i => (2 * Q - ct1.getD i 0 % Q - ct2.getD i 0 % Q) % Q
  let bIn := (5 * Δ + 2 * Q - ct1.getD n 0 % Q - ct2.getD n 0 % Q) % Q
  let aTildes := aIn.map (modSwitchNat Q N)
  let bTilde := modSwitchNat Q N bIn
  let testPoly := List.replicate N ((Q - Δ) % Q)
  let initAcc := (List.replicate N 0, polyRotateList N Q (2 * N - bTilde) testPoly)
  let totalEvk := 2 * bkRows * N + kskRows * (n + 1)
  let evkFlat := decodeFixedNatList totalEvk W evkBits
  let bkA := chunkRows bkRows N (evkFlat.take (bkRows * N))
  let rest1 := evkFlat.drop (bkRows * N)
  let bkB := chunkRows bkRows N (rest1.take (bkRows * N))
  let rest2 := rest1.drop (bkRows * N)
  let kskA := chunkRows kskRows n (rest2.take (kskRows * n))
  let kskB := (rest2.drop (kskRows * n)).take kskRows
  let br := blindRotateList n N Q W bkA bkB aTildes initAcc
  let ext := sampleExtractList N Q br.1 br.2
  let ks := lweKeySwitchList n N Q W kskA kskB ext.1 ext.2
  [fixedNatList W (ks.1 ++ [ks.2])]

/-- Pure deterministic `Dec` function: `[unary κ, sk, ct] ↦ [bits μ]`. -/
def decFn (args : List Bits) : List Bits :=
  let κ := (args.getD 0 []).length
  let skBits := args.getD 1 []
  let ctBits := args.getD 2 []
  let n := tfheN κ
  let W := tfheW κ
  let Q := tfheQ κ
  let coeffs := decodeFixedNatList (n + 1) W ctBits
  let a := coeffs.take n
  let b := coeffs.getD n 0
  let phase := (b + Q - lweDotList n Q a skBits) % Q
  [[decide (phase < Q / 2)]]

/-! ## 2. Equivalence of `externalProdList` and `lweKeySwitchList` with flat `polySumList` forms -/

private theorem foldl_polyAdd_pair {N q : ℕ} {α : Type*} (l : List α) (f g : α → List ℕ)
    (init1 init2 : List ℕ) :
    l.foldl (fun (acc : List ℕ × List ℕ) x =>
      (polyAddList N q acc.1 (f x), polyAddList N q acc.2 (g x))) (init1, init2) =
    (l.foldl (fun acc x => polyAddList N q acc (f x)) init1,
     l.foldl (fun acc x => polyAddList N q acc (g x)) init2) := by
  induction l generalizing init1 init2 with
  | nil => rfl
  | cons a l ih => exact ih _ _

/-- `externalProdList` equals two `polySumList` calls over the `2 * W` gadget products. -/
theorem externalProdList_eq_polySumList (N q W : ℕ) (bkA bkB : List (List ℕ)) (da db : List ℕ) :
    externalProdList N q W bkA bkB da db =
      let decA := bitDecompPoly N W da
      let decB := bitDecompPoly N W db
      let zeroP := List.replicate N 0
      let pA1 := (List.range W).map fun k => polyMulList N q (decA.getD k zeroP) (bkA.getD (W + k) zeroP)
      let pB1 := (List.range W).map fun k => polyMulList N q (decB.getD k zeroP) (bkA.getD k zeroP)
      let pA2 := (List.range W).map fun k => polyMulList N q (decA.getD k zeroP) (bkB.getD (W + k) zeroP)
      let pB2 := (List.range W).map fun k => polyMulList N q (decB.getD k zeroP) (bkB.getD k zeroP)
      (polySumList N q (pA1 ++ pB1), polySumList N q (pA2 ++ pB2)) := by
  unfold externalProdList polySumList
  dsimp only
  rw [foldl_polyAdd_pair, foldl_polyAdd_pair, List.foldl_append, List.foldl_append,
    List.foldl_map, List.foldl_map, List.foldl_map, List.foldl_map]

private theorem polyAddList_zero_self {N q : ℕ} (hq : 0 < q) (xs : List ℕ)
    (hlen : xs.length = N) (hlt : ∀ x ∈ xs, x < q) :
    polyAddList N q (List.replicate N 0) xs = xs := by
  apply List.ext_getElem (by simp [polyAddList, hlen])
  intro i hi _
  have hiN : i < N := by simpa [polyAddList] using hi
  have hrep : (List.replicate N 0).getD i 0 = 0 := by
    rw [List.getD_eq_getElem _ _ (by simp [hiN]), List.getElem_replicate]
  simp only [polyAddList, List.getElem_map, List.getElem_range, hrep, zero_add,
    List.getD_eq_getElem _ _ (by rw [hlen]; exact hiN)]
  exact Nat.mod_eq_of_lt (hlt _ (List.getElem_mem _))

private theorem lweKeySwitch_step_eq {n q : ℕ} (hq : 0 < q) (a acc_a : List ℕ) (b acc_b : ℕ)
    (hlen : acc_a.length = n) (hlt : ∀ x ∈ acc_a, x < q) (hb : acc_b < q) :
    ((List.range n).map fun i => (acc_a.getD i 0 + q - a.getD i 0 % q) % q,
     (acc_b + q - b % q) % q) =
    (polySubList n q acc_a a, (acc_b + q - b % q) % q) := by
  apply Prod.ext _ rfl
  apply List.ext_getElem (by simp)
  intro i hi _
  simp only [polySubList, List.getElem_map, List.getElem_range]

/-- Express `lweKeySwitchList` as subtracting two `polySumList` aggregates (avoids nested `foldl`). -/
theorem lweKeySwitchList_eq_polySumList {n N q W : ℕ} (hq : 0 < q)
    (kskA : List (List ℕ)) (kskB : List ℕ) (aExt : List ℕ) (bExt : ℕ) :
    lweKeySwitchList n N q W kskA kskB aExt bExt =
      let rowsA := (List.range (N * W)).map fun idx =>
        let j := idx / W
        let k := idx % W
        if (aExt.getD j 0 / 2 ^ k) % 2 = 1 then kskA.getD idx (List.replicate n 0) else List.replicate n 0
      let rowsB := (List.range (N * W)).map fun idx =>
        let j := idx / W
        let k := idx % W
        if (aExt.getD j 0 / 2 ^ k) % 2 = 1 then [kskB.getD idx 0] else [0]
      (polySubList n q (List.replicate n 0) (polySumList n q rowsA),
       (bExt % q + q - (polySumList 1 q rowsB).getD 0 0) % q) := by
  have hsub_add : ∀ (a b c : ℕ), a < q → b < q →
      ((a + q - b % q) % q + q - c % q) % q = (a + q - (b + c) % q) % q := by
    intro a b c ha hb
    have h1 : ((a + q - b % q) % q + q - c % q) % q =
        ((((a + q - b % q) % q + q - c % q : ℕ) : ZMod q)).val := by
      rw [ZMod.val_natCast]
    have h2 : (a + q - (b + c) % q) % q = (((a + q - (b + c) % q : ℕ) : ZMod q)).val := by
      rw [ZMod.val_natCast]
    have : NeZero q := ⟨hq.ne'⟩
    rw [h1, h2]
    congr 1
    have hbm : b % q ≤ a + q := by have := Nat.mod_lt b hq; omega
    have hcm : c % q ≤ (a + q - b % q) % q + q := by have := Nat.mod_lt c hq; omega
    have hbc : (b + c) % q ≤ a + q := by have := Nat.mod_lt (b + c) hq; omega
    simp only [Nat.cast_sub hcm, Nat.cast_sub hbm, Nat.cast_sub hbc, Nat.cast_add,
      ZMod.natCast_mod, ZMod.natCast_self, add_zero]
    ring
  have hstep_fold : ∀ (l : List (List ℕ × ℕ)) (initA : List ℕ) (initB : ℕ)
      (hA_len : initA.length = n) (hA_lt : ∀ x ∈ initA, x < q) (hB_lt : initB < q),
      l.foldl (fun (acc : List ℕ × ℕ) (p : List ℕ × ℕ) =>
        ((List.range n).map fun i => (acc.1.getD i 0 + q - p.1.getD i 0 % q) % q,
         (acc.2 + q - p.2 % q) % q)) (initA, initB) =
      (polySubList n q initA (polySumList n q (l.map Prod.fst)),
       (initB + q - (polySumList 1 q (l.map fun p => [p.2])).getD 0 0) % q) := by
    intro l
    induction l with
    | nil =>
      intro initA initB hA_len hA_lt hB_lt
      simp only [List.foldl_nil, List.map_nil, polySumList]
      apply Prod.ext
      · apply List.ext_getElem (by simp [polySubList, hA_len])
        intro i hi _
        have hin : i < n := by simpa [hA_len] using hi
        have hrep : (List.replicate n 0).getD i 0 = 0 := by
          rw [List.getD_eq_getElem _ _ (by simp [hin]), List.getElem_replicate]
        simp only [polySubList, List.getElem_map, List.getElem_range, hrep, Nat.zero_mod,
          Nat.sub_zero, List.getD_eq_getElem _ _ (by rw [hA_len]; exact hin)]
        have hlt := hA_lt initA[i] (List.getElem_mem (by rw [hA_len]; exact hin))
        rw [Nat.add_mod_right, Nat.mod_eq_of_lt hlt]
      · have hrep1 : (List.replicate 1 0).getD 0 0 = 0 := rfl
        simp only [hrep1, Nat.sub_zero, Nat.add_mod_right]
        exact (Nat.mod_eq_of_lt hB_lt).symm
    | cons hd tl ih =>
      intro initA initB hA_len hA_lt hB_lt
      simp only [List.foldl_cons, List.map_cons]
      have h1_len : ((List.range n).map fun i => (initA.getD i 0 + q - hd.1.getD i 0 % q) % q).length = n := by simp
      have h1_lt : ∀ x ∈ ((List.range n).map fun i => (initA.getD i 0 + q - hd.1.getD i 0 % q) % q), x < q := by
        intro x hx; obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx; exact Nat.mod_lt _ hq
      have h1_b : (initB + q - hd.2 % q) % q < q := Nat.mod_lt _ hq
      rw [ih _ _ h1_len h1_lt h1_b]
      have hsum_cons : ∀ {M : ℕ} (x : List ℕ) (xs : List (List ℕ)),
          polySumList M q (x :: xs) = polyAddList M q x (polySumList M q xs) := fun {M} x xs => by
        unfold polySumList
        simp only [List.foldl_cons]
        have hcomm : ∀ (ys : List (List ℕ)) (a b : List ℕ),
            ys.foldl (polyAddList M q) (polyAddList M q a b) =
              polyAddList M q a (ys.foldl (polyAddList M q) b) := by
          intro ys; induction ys with
          | nil => intro a b; rfl
          | cons y ys ihy =>
            intro a b
            simp only [List.foldl_cons]
            have hassoc : polyAddList M q (polyAddList M q a b) y =
                polyAddList M q a (polyAddList M q b y) := by
              apply List.ext_getElem (by simp [polyAddList])
              intro i hi _
              have hiM : i < M := by simpa [polyAddList] using hi
              have hl : ((List.range M).map fun j => (a.getD j 0 + b.getD j 0) % q).getD i 0 =
                  (a.getD i 0 + b.getD i 0) % q := by
                rw [List.getD_eq_getElem _ _ (by simp [hiM]), List.getElem_map, List.getElem_range]
              have hr : ((List.range M).map fun j => (b.getD j 0 + y.getD j 0) % q).getD i 0 =
                  (b.getD i 0 + y.getD i 0) % q := by
                rw [List.getD_eq_getElem _ _ (by simp [hiM]), List.getElem_map, List.getElem_range]
              simp only [polyAddList, List.getElem_map, List.getElem_range, hl, hr,
                Nat.mod_add_mod, Nat.add_mod_mod, add_assoc]
            rw [hassoc, ihy]
        have hzero : polyAddList M q (List.replicate M 0) x = polyAddList M q x (List.replicate M 0) := by
          apply List.ext_getElem (by simp [polyAddList])
          intro i hi _
          have hiM : i < M := by simpa [polyAddList] using hi
          simp only [polyAddList, List.getElem_map, List.getElem_range, add_comm]
        rw [hzero, hcomm]
      rw [hsum_cons hd.1 _, hsum_cons [hd.2] _]
      apply Prod.ext
      · apply List.ext_getElem (by simp [polySubList])
        intro i hi _
        have hin : i < n := by simpa [polySubList] using hi
        have hl : ((List.range n).map fun j => (initA.getD j 0 + q - hd.1.getD j 0 % q) % q).getD i 0 =
            (initA.getD i 0 + q - hd.1.getD i 0 % q) % q := by
          rw [List.getD_eq_getElem _ _ (by simp [hin]), List.getElem_map, List.getElem_range]
        have hr : ((List.range n).map fun j =>
            (hd.1.getD j 0 + (polySumList n q (tl.map Prod.fst)).getD j 0) % q).getD i 0 =
            (hd.1.getD i 0 + (polySumList n q (tl.map Prod.fst)).getD i 0) % q := by
          rw [List.getD_eq_getElem _ _ (by simp [hin]), List.getElem_map, List.getElem_range]
        simp only [polySubList, polyAddList, List.getElem_map, List.getElem_range, hl, hr]
        have ha_lt : initA.getD i 0 < q := by
          rw [List.getD_eq_getElem _ _ (by rw [hA_len]; exact hin)]
          exact hA_lt _ (List.getElem_mem _)
        have hsub1 := hsub_add (initA.getD i 0) (hd.1.getD i 0 % q)
          ((polySumList n q (tl.map Prod.fst)).getD i 0) ha_lt (Nat.mod_lt _ hq)
        simp only [Nat.mod_mod, Nat.mod_add_mod, Nat.add_mod_mod] at hsub1 ⊢
        exact hsub1
      · simp only [polyAddList, List.range_one, List.map_cons, List.map_nil, List.getD_cons_zero]
        have hsum_lt : (polySumList 1 q (tl.map fun p => [p.2])).getD 0 0 < q := by
          have hlen1 : (polySumList 1 q (tl.map fun p => [p.2])).length = 1 :=
            length_polySumList 1 q _
          rw [List.getD_eq_getElem _ _ (by omega)]
          exact mem_polySumList_lt hq _ (List.getElem_mem _)
        have hsub1 := hsub_add initB (hd.2 % q)
          ((polySumList 1 q (tl.map fun p => [p.2])).getD 0 0) hB_lt (Nat.mod_lt _ hq)
        simp only [Nat.mod_mod, Nat.mod_add_mod, Nat.add_mod_mod, Nat.mod_eq_of_lt hsum_lt] at hsub1 ⊢
        exact hsub1
  -- Flatten the nested `(List.range N).foldl (fun acc j => (List.range W).foldl ...)` into `List.range (N * W)`
  let item (idx : ℕ) : List ℕ × ℕ :=
    let j := idx / W
    let k := idx % W
    if (aExt.getD j 0 / 2 ^ k) % 2 = 1 then (kskA.getD idx (List.replicate n 0), kskB.getD idx 0)
    else (List.replicate n 0, 0)
  have hstep_zero : ∀ (acc : List ℕ × ℕ), acc.1.length = n → (∀ x ∈ acc.1, x < q) → acc.2 < q →
      ((List.range n).map fun i => (acc.1.getD i 0 + q - (List.replicate n 0).getD i 0 % q) % q,
       (acc.2 + q - 0 % q) % q) = acc := by
    intro ⟨a, b⟩ ha_len ha_lt hb_lt
    apply Prod.ext
    · apply List.ext_getElem (by simp [ha_len])
      intro i hi _
      have hin : i < n := by simpa using hi
      have hrep : (List.replicate n 0).getD i 0 = 0 := by
        rw [List.getD_eq_getElem _ _ (by simp [hin]), List.getElem_replicate]
      simp only [List.getElem_map, List.getElem_range, hrep, Nat.zero_mod, Nat.sub_zero,
        List.getD_eq_getElem _ _ (by rw [ha_len]; exact hin)]
      rw [Nat.add_mod_right, Nat.mod_eq_of_lt (ha_lt _ (List.getElem_mem _))]
    · simp only [Nat.zero_mod, Nat.sub_zero, Nat.add_mod_right, Nat.mod_eq_of_lt hb_lt]
  have hflat : ∀ (M : ℕ) (acc : List ℕ × ℕ), acc.1.length = n → (∀ x ∈ acc.1, x < q) → acc.2 < q →
      (List.range M).foldl (fun (acc : List ℕ × ℕ) j =>
        let aj := aExt.getD j 0
        (List.range W).foldl (fun (acc' : List ℕ × ℕ) k =>
          if (aj / 2 ^ k) % 2 = 1 then
            let idx := j * W + k
            let ka := kskA.getD idx (List.replicate n 0)
            let kb := kskB.getD idx 0
            ((List.range n).map fun i => (acc'.1.getD i 0 + q - ka.getD i 0 % q) % q,
             (acc'.2 + q - kb % q) % q)
          else acc') acc) acc =
      ((List.range (M * W)).map item).foldl (fun (acc : List ℕ × ℕ) (p : List ℕ × ℕ) =>
        ((List.range n).map fun i => (acc.1.getD i 0 + q - p.1.getD i 0 % q) % q,
         (acc.2 + q - p.2 % q) % q)) acc := by
    intro M
    induction M with
    | zero => intro acc _ _ _; simp [List.range_zero]
    | succ M ih =>
      intro acc hlen hlt hb
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
        Nat.succ_mul, List.range_add, List.map_append, List.foldl_append, ih acc hlen hlt hb]
      set acc1 := ((List.range (M * W)).map item).foldl (fun (acc : List ℕ × ℕ) (p : List ℕ × ℕ) =>
        ((List.range n).map fun i => (acc.1.getD i 0 + q - p.1.getD i 0 % q) % q,
         (acc.2 + q - p.2 % q) % q)) acc
      have hacc1 : acc1.1.length = n ∧ (∀ x ∈ acc1.1, x < q) ∧ acc1.2 < q := by
        have hpres : ∀ (l : List (List ℕ × ℕ)) (a : List ℕ × ℕ),
            a.1.length = n → (∀ x ∈ a.1, x < q) → a.2 < q →
            let r := l.foldl (fun (acc : List ℕ × ℕ) (p : List ℕ × ℕ) =>
              ((List.range n).map fun i => (acc.1.getD i 0 + q - p.1.getD i 0 % q) % q,
               (acc.2 + q - p.2 % q) % q)) a
            r.1.length = n ∧ (∀ x ∈ r.1, x < q) ∧ r.2 < q := by
          intro l; induction l with
          | nil => intro a h1 h2 h3; exact ⟨h1, h2, h3⟩
          | cons p ps ihp =>
            intro a _ _ _
            exact ihp _ (by simp) (fun x hx => by obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx; exact Nat.mod_lt _ hq)
              (Nat.mod_lt _ hq)
        exact hpres _ acc hlen hlt hb
      -- Match the inner `List.range W` fold
      have hinner : ∀ (K : ℕ) (hKW : K ≤ W) (a : List ℕ × ℕ),
          a.1.length = n → (∀ x ∈ a.1, x < q) → a.2 < q →
          (List.range K).foldl (fun (acc' : List ℕ × ℕ) k =>
            if (aExt.getD M 0 / 2 ^ k) % 2 = 1 then
              let idx := M * W + k
              let ka := kskA.getD idx (List.replicate n 0)
              let kb := kskB.getD idx 0
              ((List.range n).map fun i => (acc'.1.getD i 0 + q - ka.getD i 0 % q) % q,
               (acc'.2 + q - kb % q) % q)
            else acc') a =
          ((List.range K).map fun k => item (M * W + k)).foldl (fun (acc : List ℕ × ℕ) (p : List ℕ × ℕ) =>
            ((List.range n).map fun i => (acc.1.getD i 0 + q - p.1.getD i 0 % q) % q,
             (acc.2 + q - p.2 % q) % q)) a := by
        intro K; induction K with
        | zero => intro _ a _ _ _; rfl
        | succ K ihK =>
          intro hKW a h1 h2 h3
          have hWpos : 0 < W := by omega
          rw [List.range_succ, List.foldl_append, List.map_append, List.foldl_append,
            ihK (by omega) a h1 h2 h3]
          simp only [List.map_cons, List.map_nil, List.foldl_cons, List.foldl_nil]
          set cur := ((List.range K).map fun k => item (M * W + k)).foldl _ a
          have hcur : cur.1.length = n ∧ (∀ x ∈ cur.1, x < q) ∧ cur.2 < q := by
            have hpres : ∀ (l : List (List ℕ × ℕ)) (a : List ℕ × ℕ),
                a.1.length = n → (∀ x ∈ a.1, x < q) → a.2 < q →
                let r := l.foldl (fun (acc : List ℕ × ℕ) (p : List ℕ × ℕ) =>
                  ((List.range n).map fun i => (acc.1.getD i 0 + q - p.1.getD i 0 % q) % q,
                   (acc.2 + q - p.2 % q) % q)) a
                r.1.length = n ∧ (∀ x ∈ r.1, x < q) ∧ r.2 < q := by
              intro l; induction l with
              | nil => intro a h1 h2 h3; exact ⟨h1, h2, h3⟩
              | cons p ps ihp =>
                intro a _ _ _
                exact ihp _ (by simp) (fun x hx => by obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx; exact Nat.mod_lt _ hq)
                  (Nat.mod_lt _ hq)
            exact hpres _ a h1 h2 h3
          have hdiv : (M * W + K) / W = M := by
            rw [mul_comm M W, Nat.mul_add_div hWpos, Nat.div_eq_of_lt (by omega), add_zero]
          have hmod : (M * W + K) % W = K := by
            rw [mul_comm M W, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
          dsimp only [item]
          rw [hdiv, hmod]
          split_ifs
          · rfl
          · exact (hstep_zero cur hcur.1 hcur.2.1 hcur.2.2).symm
      rw [hinner W le_rfl acc1 hacc1.1 hacc1.2.1 hacc1.2.2, List.map_map]
      rfl
  unfold lweKeySwitchList
  dsimp only
  rw [hflat N (List.replicate n 0, bExt % q) (by simp)
      (fun x hx => by rw [List.mem_replicate] at hx; omega) (Nat.mod_lt _ hq),
    hstep_fold _ (List.replicate n 0) (bExt % q) (by simp)
      (fun x hx => by rw [List.mem_replicate] at hx; omega) (Nat.mod_lt _ hq)]
  rw [List.map_map, List.map_map]
  congr 1
  · congr 1; congr 1; congr 1; funext idx
    dsimp only [Function.comp_apply, item]; split_ifs <;> rfl
  · congr 1; congr 1; congr 1; congr 1; congr 1; congr 1; funext idx
    dsimp only [Function.comp_apply, item]; split_ifs <;> rfl

/-! ## 3. Polynomial-time certificates for TFHE helpers and all four algorithms -/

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

private theorem polyBitsLen {α : Type} {enc : α ↪ List Bool}
    {bs : α → List Bool} (hbs : ComputableInPolyTime bs enc encBits) :
    ComputableInPolyTime (fun x => (bs x).length) enc encUnary := by
  have hL : ComputableInPolyTime bs enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
  fun_prop

private theorem polyBitsGetD {α : Type} {enc : α ↪ List Bool}
    {bs : α → List Bool} {n : α → ℕ} {d : Bool}
    (hbs : ComputableInPolyTime bs enc encBits)
    (hn : ComputableInPolyTime n enc encUnary) :
    ComputableInPolyTime (fun x => (bs x).getD (n x) d) enc encBool := by
  have hL : ComputableInPolyTime bs enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
  fun_prop

private theorem polyChunkRows {α : Type} {enc : α ↪ List Bool}
    {rows cols : α → ℕ} {xs : α → List ℕ}
    (hrows : ComputableInPolyTime rows enc encUnary)
    (hcols : ComputableInPolyTime cols enc encUnary)
    (hxs : ComputableInPolyTime xs enc (encList encNat)) :
    ComputableInPolyTime (fun x => chunkRows (rows x) (cols x) (xs x)) enc (encList (encList encNat)) := by
  unfold chunkRows
  have hR : ComputableInPolyTime (fun x => List.range (rows x)) enc (encList encUnary) := by fun_prop
  refine ComputableInPolyTime.mapWithInput hR ?_
  fun_prop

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

private theorem polyUnaryDiv {α : Type} {enc : α ↪ List Bool}
    {a b : α → ℕ}
    (ha : ComputableInPolyTime a enc encUnary)
    (hb : ComputableInPolyTime b enc encUnary) :
    ComputableInPolyTime (fun x => a x / b x) enc encUnary := by
  have ha' : ComputableInPolyTime a enc encNat :=
    (ComputableInPolyTime.of_tidy ComputableTidilyInPolyTime.unary_to_binary).comp ha
  have hb' : ComputableInPolyTime b enc encNat :=
    (ComputableInPolyTime.of_tidy ComputableTidilyInPolyTime.unary_to_binary).comp hb
  exact ComputableInPolyTime.binary_to_unary_bounded
    (ComputableInPolyTime.binary_div' ha' hb') ha (fun x => Nat.div_le_self _ _)

private theorem polyUnaryMod {α : Type} {enc : α ↪ List Bool}
    {a b : α → ℕ}
    (ha : ComputableInPolyTime a enc encUnary)
    (hb : ComputableInPolyTime b enc encUnary) :
    ComputableInPolyTime (fun x => a x % b x) enc encUnary := by
  have ha' : ComputableInPolyTime a enc encNat :=
    (ComputableInPolyTime.of_tidy ComputableTidilyInPolyTime.unary_to_binary).comp ha
  have hb' : ComputableInPolyTime b enc encNat :=
    (ComputableInPolyTime.of_tidy ComputableTidilyInPolyTime.unary_to_binary).comp hb
  exact ComputableInPolyTime.binary_to_unary_bounded
    (ComputableInPolyTime.of_tidy (ComputableTidilyInPolyTime.binary_mod' ha'.tidy hb'.tidy))
    ha (fun x => Nat.mod_le _ _)

theorem computableInPolyTime_keyGenCoins :
    ComputableInPolyTime (fun args : List Bits => keyGenCoins (args.getD 0 []).length)
      (encList encBits) encUnary := by
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun args : List Bits => args.getD 0 [])
    (encList encBits) encBits)
  have hadd : ∀ {f g : ℕ → ℕ}, ComputableInPolyTime f encUnary encUnary →
      ComputableInPolyTime g encUnary encUnary →
      ComputableInPolyTime (fun κ => f κ + g κ) encUnary encUnary := fun hf hg => by fun_prop
  have hbase : ComputableInPolyTime keyGenCoins encUnary encUnary := by
    unfold keyGenCoins
    have h1 : ComputableInPolyTime (fun κ => tfheN κ + tfheRingN κ) encUnary encUnary := by fun_prop
    have h2 : ComputableInPolyTime (fun κ => tfheN κ * (2 * tfheW κ) * tfheRingN κ * tfheW κ) encUnary encUnary := by fun_prop
    have h3 : ComputableInPolyTime (fun κ => tfheN κ * (2 * tfheW κ) * tfheRingN κ * (2 * tfheEta κ)) encUnary encUnary := by fun_prop
    have h4 : ComputableInPolyTime (fun κ => tfheRingN κ * tfheW κ * tfheN κ * tfheW κ) encUnary encUnary := by fun_prop
    have h5 : ComputableInPolyTime (fun κ => tfheRingN κ * tfheW κ * (2 * tfheEta κ)) encUnary encUnary := by fun_prop
    have h6 : ComputableInPolyTime (fun κ => tfhePkRows κ * tfheN κ * tfheW κ) encUnary encUnary := by fun_prop
    have h7 : ComputableInPolyTime (fun κ => tfhePkRows κ * (2 * tfheEta κ)) encUnary encUnary := by fun_prop
    exact hadd (hadd (hadd (hadd (hadd (hadd h1 h2) h3) h4) h5) h6) h7
  exact hbase.comp hκ

theorem computableInPolyTime_encCoins :
    ComputableInPolyTime (fun args : List Bits => encCoins (args.getD 0 []).length)
      (encList encBits) encUnary := by
  unfold encCoins
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun args : List Bits => args.getD 0 [])
    (encList encBits) encBits)
  fun_prop

private theorem polyBitDecompPoly {α : Type} {enc : α ↪ List Bool}
    {N W : α → ℕ} {p : α → List ℕ}
    (hN : ComputableInPolyTime N enc encUnary)
    (hW : ComputableInPolyTime W enc encUnary)
    (hp : ComputableInPolyTime p enc (encList encNat)) :
    ComputableInPolyTime (fun x => bitDecompPoly (N x) (W x) (p x)) enc (encList (encList encNat)) := by
  unfold bitDecompPoly
  have hRW : ComputableInPolyTime (fun x => List.range (W x)) enc (encList encUnary) := by fun_prop
  refine ComputableInPolyTime.mapWithInput hRW ?_
  have hRN : ComputableInPolyTime (fun q : α × ℕ => List.range (N q.1))
      (encPair enc encUnary) (encList encUnary) := by
    have hN' := hN.comp (ComputableInPolyTime.fst enc encUnary); fun_prop
  refine ComputableInPolyTime.mapWithInput hRN ?_
  let encIn := encPair (encPair enc encUnary) encUnary
  have hp' : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => p r.1.1) encIn (encList encNat) :=
    hp.comp ((ComputableInPolyTime.fst enc encUnary).comp (ComputableInPolyTime.fst (encPair enc encUnary) encUnary))
  have hj : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => r.2) encIn encUnary := by fun_prop
  have hk : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => r.1.2) encIn encUnary := by fun_prop
  have hval : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => (p r.1.1).getD r.2 0) encIn encNat := by fun_prop
  have hpow : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => 2 ^ r.1.2) encIn encNat :=
    ComputableInPolyTime.binary_two_pow.comp hk
  have hdiv := ComputableInPolyTime.binary_div' hval hpow
  exact .of_tidy (ComputableTidilyInPolyTime.binary_mod' hdiv.tidy (ComputableTidilyInPolyTime.const 2))

private theorem polyExternalProdList {α : Type} {enc : α ↪ List Bool}
    {N q W : α → ℕ} {bkA bkB : α → List (List ℕ)} {da db : α → List ℕ}
    (hN : ComputableInPolyTime N enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (hq_pos : ∀ x, 0 < q x)
    (hW : ComputableInPolyTime W enc encUnary)
    (hbkA : ComputableInPolyTime bkA enc (encList (encList encNat)))
    (hbkB : ComputableInPolyTime bkB enc (encList (encList encNat)))
    (hda : ComputableInPolyTime da enc (encList encNat))
    (hdb : ComputableInPolyTime db enc (encList encNat)) :
    ComputableInPolyTime (fun x => externalProdList (N x) (q x) (W x) (bkA x) (bkB x) (da x) (db x))
      enc (encPair (encList encNat) (encList encNat)) := by
  have heq : (fun x => externalProdList (N x) (q x) (W x) (bkA x) (bkB x) (da x) (db x)) =
      fun x =>
        let decA := bitDecompPoly (N x) (W x) (da x)
        let decB := bitDecompPoly (N x) (W x) (db x)
        let zeroP := List.replicate (N x) 0
        let pA1 := (List.range (W x)).map fun k => polyMulList (N x) (q x) (decA.getD k zeroP) ((bkA x).getD (W x + k) zeroP)
        let pB1 := (List.range (W x)).map fun k => polyMulList (N x) (q x) (decB.getD k zeroP) ((bkA x).getD k zeroP)
        let pA2 := (List.range (W x)).map fun k => polyMulList (N x) (q x) (decA.getD k zeroP) ((bkB x).getD (W x + k) zeroP)
        let pB2 := (List.range (W x)).map fun k => polyMulList (N x) (q x) (decB.getD k zeroP) ((bkB x).getD k zeroP)
        (polySumList (N x) (q x) (pA1 ++ pB1), polySumList (N x) (q x) (pA2 ++ pB2)) :=
    funext fun x => externalProdList_eq_polySumList (N x) (q x) (W x) (bkA x) (bkB x) (da x) (db x)
  rw [heq]
  have hdecA := polyBitDecompPoly hN hW hda
  have hdecB := polyBitDecompPoly hN hW hdb
  have hzeroP : ComputableInPolyTime (fun x => List.replicate (N x) 0) enc (encList encNat) := by
    have h1 : ComputableInPolyTime (fun k : ℕ => List.replicate k (0 : ℕ)) encUnary (encList encNat) := by fun_prop
    exact h1.comp hN
  have hRW : ComputableInPolyTime (fun x => List.range (W x)) enc (encList encUnary) := by fun_prop
  have mkProds : ∀ {dec bk : α → List (List ℕ)} {off : α → ℕ},
      ComputableInPolyTime dec enc (encList (encList encNat)) →
      ComputableInPolyTime bk enc (encList (encList encNat)) →
      ComputableInPolyTime off enc encUnary →
      ComputableInPolyTime
        (fun x => (List.range (W x)).map fun k =>
          polyMulList (N x) (q x) ((dec x).getD k (List.replicate (N x) 0))
            ((bk x).getD (off x + k) (List.replicate (N x) 0)))
        enc (encList (encList encNat)) := by
    intro dec bk off hdec hbk hoff
    refine ComputableInPolyTime.mapWithInput hRW ?_
    let encIn := encPair enc encUnary
    have hN1 := hN.comp (ComputableInPolyTime.fst enc encUnary)
    have hq1 := hq.comp (ComputableInPolyTime.fst enc encUnary)
    have hdec1 := hdec.comp (ComputableInPolyTime.fst enc encUnary)
    have hbk1 := hbk.comp (ComputableInPolyTime.fst enc encUnary)
    have hoff1 := hoff.comp (ComputableInPolyTime.fst enc encUnary)
    have hzp1 := hzeroP.comp (ComputableInPolyTime.fst enc encUnary)
    have hk : ComputableInPolyTime (fun p : α × ℕ => p.2) encIn encUnary := ComputableInPolyTime.snd _ _
    have hidx : ComputableInPolyTime (fun p : α × ℕ => off p.1 + p.2) encIn encUnary := by fun_prop
    have hgetD : ∀ {f : α × ℕ → List (List ℕ)} {idx : α × ℕ → ℕ},
        ComputableInPolyTime f encIn (encList (encList encNat)) →
        ComputableInPolyTime idx encIn encUnary →
        ComputableInPolyTime (fun p : α × ℕ => (f p).getD (idx p) (List.replicate (N p.1) 0))
          encIn (encList encNat) := by
      intro f idx hf hidx'
      have hlen : ComputableInPolyTime (fun p : α × ℕ => (f p).length) encIn encUnary := by fun_prop
      have hcond : ComputableInPolyTime (fun p : α × ℕ => decide (idx p < (f p).length)) encIn encBool := by fun_prop
      have hbase : ComputableInPolyTime (fun p : α × ℕ => (f p).getD (idx p) []) encIn (encList encNat) := by fun_prop
      convert ComputableInPolyTime.ite' hcond hbase hzp1 using 1
      funext p
      by_cases h : idx p < (f p).length
      · simp [h, List.getD_eq_getElem]
      · simp [h, List.getD_eq_default _ _ (Nat.le_of_not_lt h)]
    have hd1 := hgetD hdec1 hk
    have hb1 := hgetD hbk1 hidx
    exact computableInPolyTime_polyMulList hN1 hq1 (fun p => hq_pos p.1) hd1 hb1
  have hpA1 := mkProds hdecA hbkA hW
  have hpB1 := by simpa only [zero_add] using mkProds hdecB hbkA (ComputableInPolyTime.const 0)
  have hpA2 := mkProds hdecA hbkB hW
  have hpB2 := by simpa only [zero_add] using mkProds hdecB hbkB (ComputableInPolyTime.const 0)
  exact (computableInPolyTime_polySumList hN hq hq_pos (ComputableInPolyTime.listAppend' hpA1 hpB1)).prod
    (computableInPolyTime_polySumList hN hq hq_pos (ComputableInPolyTime.listAppend' hpA2 hpB2))

private theorem polyCmuxStepList {α : Type} {enc : α ↪ List Bool}
    {N q W aTilde : α → ℕ} {bkA bkB : α → List (List ℕ)} {acc : α → List ℕ × List ℕ}
    (hN : ComputableInPolyTime N enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (hq_pos : ∀ x, 0 < q x)
    (hW : ComputableInPolyTime W enc encUnary)
    (hbkA : ComputableInPolyTime bkA enc (encList (encList encNat)))
    (hbkB : ComputableInPolyTime bkB enc (encList (encList encNat)))
    (haT : ComputableInPolyTime aTilde enc encUnary)
    (hacc : ComputableInPolyTime acc enc (encPair (encList encNat) (encList encNat))) :
    ComputableInPolyTime (fun x => cmuxStepList (N x) (q x) (W x) (bkA x) (bkB x) (aTilde x) (acc x))
      enc (encPair (encList encNat) (encList encNat)) := by
  unfold cmuxStepList
  have ha1 : ComputableInPolyTime (fun x => (acc x).1) enc (encList encNat) :=
    (ComputableInPolyTime.fst _ _).comp hacc
  have ha2 : ComputableInPolyTime (fun x => (acc x).2) enc (encList encNat) :=
    (ComputableInPolyTime.snd _ _).comp hacc
  have hrotA := computableInPolyTime_polyRotateList hN hq haT ha1
  have hrotB := computableInPolyTime_polyRotateList hN hq haT ha2
  have hdiffA := computableInPolyTime_polySubList hN hq hrotA ha1
  have hdiffB := computableInPolyTime_polySubList hN hq hrotB ha2
  have hext := polyExternalProdList hN hq hq_pos hW hbkA hbkB hdiffA hdiffB
  have he1 := (ComputableInPolyTime.fst (encList encNat) (encList encNat)).comp hext
  have he2 := (ComputableInPolyTime.snd (encList encNat) (encList encNat)).comp hext
  exact (computableInPolyTime_polyAddList hN hq ha1 he1).prod
    (computableInPolyTime_polyAddList hN hq ha2 he2)

set_option maxHeartbeats 800000 in
theorem computableInPolyTime_keyGenFn :
    ComputableInPolyTime (fun p : List Bits × List Bool => keyGenFn p.1 p.2)
      (encPair (encList encBits) encBits) (encList encBits) := by
  unfold keyGenFn
  let encIn := encPair (encList encBits) encBits
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun p : List Bits × List Bool => p.1.getD 0 [])
    encIn encBits)
  have hcoins : ComputableInPolyTime (fun p : List Bits × List Bool => p.2) encIn encBits :=
    ComputableInPolyTime.snd _ _
  have hn : ComputableInPolyTime (fun p : List Bits × List Bool => tfheN (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have hN : ComputableInPolyTime (fun p : List Bits × List Bool => tfheRingN (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have hW : ComputableInPolyTime (fun p : List Bits × List Bool => tfheW (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have hη : ComputableInPolyTime (fun p : List Bits × List Bool => tfheEta (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have hQ : ComputableInPolyTime (fun p : List Bits × List Bool => tfheQ (p.1.getD 0 []).length) encIn encNat := by fun_prop
  have hQ_pos : ∀ p : List Bits × List Bool, 0 < tfheQ (p.1.getD 0 []).length := fun _ => by unfold tfheQ; positivity
  have hsBits : ComputableInPolyTime (fun p : List Bits × List Bool => kgSBits (p.1.getD 0 []).length p.2) encIn encBits :=
    polyBitsTake hcoins hn
  have hSBits : ComputableInPolyTime (fun p : List Bits × List Bool => kgRLWEBits (p.1.getD 0 []).length p.2) encIn encBits :=
    polyBitsTake (polyBitsDrop hcoins hn) hN
  have hbkRows : ComputableInPolyTime (fun p : List Bits × List Bool => tfheN (p.1.getD 0 []).length * (2 * tfheW (p.1.getD 0 []).length)) encIn encUnary := by fun_prop
  have hkskRows : ComputableInPolyTime (fun p : List Bits × List Bool => tfheRingN (p.1.getD 0 []).length * tfheW (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have hbkA : ComputableInPolyTime (fun p : List Bits × List Bool => kgBkARows (p.1.getD 0 []).length p.2) encIn (encList (encList encNat)) := by
    unfold kgBkARows
    have hoff : ComputableInPolyTime (fun p : List Bits × List Bool => tfheN (p.1.getD 0 []).length + tfheRingN (p.1.getD 0 []).length) encIn encUnary := by fun_prop
    have hcnt : ComputableInPolyTime (fun p : List Bits × List Bool => tfheN (p.1.getD 0 []).length * (2 * tfheW (p.1.getD 0 []).length) * tfheRingN (p.1.getD 0 []).length) encIn encUnary := by fun_prop
    have hlen : ComputableInPolyTime (fun p : List Bits × List Bool => tfheN (p.1.getD 0 []).length * (2 * tfheW (p.1.getD 0 []).length) * tfheRingN (p.1.getD 0 []).length * tfheW (p.1.getD 0 []).length) encIn encUnary := by fun_prop
    exact polyChunkRows hbkRows hN (computableInPolyTime_decodeFixedNatList hcnt hW (polyBitsTake (polyBitsDrop hcoins hoff) hlen))
  have hbkE : ComputableInPolyTime (fun p : List Bits × List Bool => kgBkERows (p.1.getD 0 []).length p.2) encIn (encList (encList encNat)) := by
    unfold kgBkERows
    have hoff : ComputableInPolyTime (fun p : List Bits × List Bool => tfheN (p.1.getD 0 []).length + tfheRingN (p.1.getD 0 []).length + tfheN (p.1.getD 0 []).length * (2 * tfheW (p.1.getD 0 []).length) * tfheRingN (p.1.getD 0 []).length * tfheW (p.1.getD 0 []).length) encIn encUnary := by fun_prop
    have hcnt : ComputableInPolyTime (fun p : List Bits × List Bool => tfheN (p.1.getD 0 []).length * (2 * tfheW (p.1.getD 0 []).length) * tfheRingN (p.1.getD 0 []).length) encIn encUnary := by fun_prop
    have hlen : ComputableInPolyTime (fun p : List Bits × List Bool => tfheN (p.1.getD 0 []).length * (2 * tfheW (p.1.getD 0 []).length) * tfheRingN (p.1.getD 0 []).length * (2 * tfheEta (p.1.getD 0 []).length)) encIn encUnary := by fun_prop
    exact polyChunkRows hbkRows hN (polySampleCbdList hcnt hη hQ (polyBitsTake (polyBitsDrop hcoins hoff) hlen))
  have hkskA : ComputableInPolyTime (fun p : List Bits × List Bool => kgKskARows (p.1.getD 0 []).length p.2) encIn (encList (encList encNat)) := by
    unfold kgKskARows
    have hoff : ComputableInPolyTime (fun p : List Bits × List Bool =>
        tfheN (p.1.getD 0 []).length + tfheRingN (p.1.getD 0 []).length +
        tfheN (p.1.getD 0 []).length * (2 * tfheW (p.1.getD 0 []).length) * tfheRingN (p.1.getD 0 []).length * tfheW (p.1.getD 0 []).length +
        tfheN (p.1.getD 0 []).length * (2 * tfheW (p.1.getD 0 []).length) * tfheRingN (p.1.getD 0 []).length * (2 * tfheEta (p.1.getD 0 []).length)) encIn encUnary := by fun_prop
    have hcnt : ComputableInPolyTime (fun p : List Bits × List Bool => tfheRingN (p.1.getD 0 []).length * tfheW (p.1.getD 0 []).length * tfheN (p.1.getD 0 []).length) encIn encUnary := by fun_prop
    have hlen : ComputableInPolyTime (fun p : List Bits × List Bool => tfheRingN (p.1.getD 0 []).length * tfheW (p.1.getD 0 []).length * tfheN (p.1.getD 0 []).length * tfheW (p.1.getD 0 []).length) encIn encUnary := by fun_prop
    exact polyChunkRows hkskRows hn (computableInPolyTime_decodeFixedNatList hcnt hW (polyBitsTake (polyBitsDrop hcoins hoff) hlen))
  have hkskE : ComputableInPolyTime (fun p : List Bits × List Bool => kgKskEs (p.1.getD 0 []).length p.2) encIn (encList encNat) := by
    unfold kgKskEs
    have huAdd : ComputableInPolyTime (fun q : ℕ × ℕ => q.1 + q.2) (encPair encUnary encUnary) encUnary := by fun_prop
    have huMul : ComputableInPolyTime (fun q : ℕ × ℕ => q.1 * q.2) (encPair encUnary encUnary) encUnary := by fun_prop
    have h2η : ComputableInPolyTime (fun p : List Bits × List Bool => 2 * tfheEta (p.1.getD 0 []).length) encIn encUnary := by fun_prop
    have hbkN := huMul.comp (hbkRows.prod hN)
    have ht1 := huAdd.comp (hn.prod hN)
    have ht2 := huMul.comp (hbkN.prod hW)
    have ht3 := huMul.comp (hbkN.prod h2η)
    have ht4 := huMul.comp ((huMul.comp (hkskRows.prod hn)).prod hW)
    have hoff := huAdd.comp ((huAdd.comp ((huAdd.comp (ht1.prod ht2)).prod ht3)).prod ht4)
    have hlen := huMul.comp (hkskRows.prod h2η)
    exact polySampleCbdList hkskRows hη hQ (polyBitsTake (polyBitsDrop hcoins hoff) hlen)
  have hRN : ComputableInPolyTime (fun p : List Bits × List Bool => List.range (tfheRingN (p.1.getD 0 []).length)) encIn (encList encUnary) :=
    (by fun_prop : ComputableInPolyTime List.range encUnary (encList encUnary)).comp hN
  have hbkB : ComputableInPolyTime (fun p : List Bits × List Bool =>
      kgBkBRows (p.1.getD 0 []).length (kgSBits (p.1.getD 0 []).length p.2)
        (kgRLWEBits (p.1.getD 0 []).length p.2) (kgBkARows (p.1.getD 0 []).length p.2)
        (kgBkERows (p.1.getD 0 []).length p.2)) encIn (encList (encList encNat)) := by
    unfold kgBkBRows
    have hSList : ComputableInPolyTime (fun p : List Bits × List Bool =>
        (List.range (tfheRingN (p.1.getD 0 []).length)).map fun j =>
          if (kgRLWEBits (p.1.getD 0 []).length p.2).getD j false then 1 else 0) encIn (encList encNat) := by
      refine ComputableInPolyTime.mapWithInput hRN ?_
      have hgb := polyBitsGetD (d := false) (hSBits.comp (ComputableInPolyTime.fst encIn encUnary)) (ComputableInPolyTime.snd _ _)
      exact ComputableInPolyTime.ite' hgb (ComputableInPolyTime.const 1) (ComputableInPolyTime.const 0)
    have hRbk : ComputableInPolyTime (fun p : List Bits × List Bool => List.range (tfheN (p.1.getD 0 []).length * (2 * tfheW (p.1.getD 0 []).length))) encIn (encList encUnary) :=
      (by fun_prop : ComputableInPolyTime List.range encUnary (encList encUnary)).comp hbkRows
    refine ComputableInPolyTime.mapWithInput hRbk ?_
    let encR := encPair encIn encUnary
    have hN1 := hN.comp (ComputableInPolyTime.fst encIn encUnary)
    have hW1 := hW.comp (ComputableInPolyTime.fst encIn encUnary)
    have hQ1 := hQ.comp (ComputableInPolyTime.fst encIn encUnary)
    have hSL1 := hSList.comp (ComputableInPolyTime.fst encIn encUnary)
    have hbkA1 := hbkA.comp (ComputableInPolyTime.fst encIn encUnary)
    have hbkE1 := hbkE.comp (ComputableInPolyTime.fst encIn encUnary)
    have hs1 := hsBits.comp (ComputableInPolyTime.fst encIn encUnary)
    have hS1 := hSBits.comp (ComputableInPolyTime.fst encIn encUnary)
    have hr : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ => q.2) encR encUnary := ComputableInPolyTime.snd _ _
    have h2W : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ => 2 * tfheW (q.1.1.getD 0 []).length) encR encUnary :=
      (by fun_prop : ComputableInPolyTime (fun x : ℕ => 2 * x) encUnary encUnary).comp hW1
    have hi := polyUnaryDiv hr h2W
    have hrem := polyUnaryMod hr h2W
    have hside := polyUnaryDiv hrem hW1
    have hk := polyUnaryMod hrem hW1
    have hgetL : ComputableInPolyTime (fun z : List (List ℕ) × ℕ => z.1.getD z.2 [])
        (encPair (encList (encList encNat)) encUnary) (encList encNat) := by fun_prop
    have haR := hgetL.comp (hbkA1.prod hr)
    have heR := hgetL.comp (hbkE1.prod hr)
    have hbase := computableInPolyTime_polyAddList hN1 hQ1
      (computableInPolyTime_polyMulList hN1 hQ1 (fun q => hQ_pos q.1) hSL1 haR) heR
    have hsi := polyBitsGetD (d := false) hs1 hi
    have hside0 : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ => decide (q.2 % (2 * tfheW (q.1.1.getD 0 []).length) / tfheW (q.1.1.getD 0 []).length = 0)) encR encBool :=
      (by fun_prop : ComputableInPolyTime (fun x : ℕ => decide (x = 0)) encUnary encBool).comp hside
    have hRN1 : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ => List.range (tfheRingN (q.1.1.getD 0 []).length)) encR (encList encUnary) :=
      (by fun_prop : ComputableInPolyTime List.range encUnary (encList encUnary)).comp hN1
    have hpowMod : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ =>
        2 ^ (q.2 % (2 * tfheW (q.1.1.getD 0 []).length) % tfheW (q.1.1.getD 0 []).length) % tfheQ (q.1.1.getD 0 []).length) encR encNat :=
      .of_tidy (ComputableTidilyInPolyTime.binary_mod' (ComputableInPolyTime.binary_two_pow.comp hk).tidy hQ1.tidy)
    have hnegMod : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ =>
        (tfheQ (q.1.1.getD 0 []).length - 2 ^ (q.2 % (2 * tfheW (q.1.1.getD 0 []).length) % tfheW (q.1.1.getD 0 []).length) % tfheQ (q.1.1.getD 0 []).length) % tfheQ (q.1.1.getD 0 []).length) encR encNat :=
      .of_tidy (ComputableTidilyInPolyTime.binary_mod' (ComputableInPolyTime.binary_sub' hQ1 hpowMod).tidy hQ1.tidy)
    have hbr0 : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ =>
        (List.range (tfheRingN (q.1.1.getD 0 []).length)).map fun j =>
          if j = 0 then 2 ^ (q.2 % (2 * tfheW (q.1.1.getD 0 []).length) % tfheW (q.1.1.getD 0 []).length) % tfheQ (q.1.1.getD 0 []).length else 0)
        encR (encList encNat) := by
      refine ComputableInPolyTime.mapWithInput hRN1 ?_
      have hj0 : ComputableInPolyTime (fun z : ((List Bits × List Bool) × ℕ) × ℕ => decide (z.2 = 0))
          (encPair encR encUnary) encBool := by fun_prop
      simpa only [Function.comp_apply, decide_eq_true_eq] using ComputableInPolyTime.ite' hj0
        (hpowMod.comp (ComputableInPolyTime.fst encR encUnary)) (ComputableInPolyTime.const 0)
    have hbr1 : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ =>
        (List.range (tfheRingN (q.1.1.getD 0 []).length)).map fun j =>
          if (kgRLWEBits (q.1.1.getD 0 []).length q.1.2).getD j false then
            (tfheQ (q.1.1.getD 0 []).length - 2 ^ (q.2 % (2 * tfheW (q.1.1.getD 0 []).length) % tfheW (q.1.1.getD 0 []).length) % tfheQ (q.1.1.getD 0 []).length) % tfheQ (q.1.1.getD 0 []).length
          else 0)
        encR (encList encNat) := by
      refine ComputableInPolyTime.mapWithInput hRN1 ?_
      have hSj := polyBitsGetD (d := false) (hS1.comp (ComputableInPolyTime.fst encR encUnary)) (ComputableInPolyTime.snd _ _)
      exact ComputableInPolyTime.ite' hSj (hnegMod.comp (ComputableInPolyTime.fst encR encUnary)) (ComputableInPolyTime.const 0)
    have hrep0 : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ => List.replicate (tfheRingN (q.1.1.getD 0 []).length) 0)
        encR (encList encNat) := by
      have h1 : ComputableInPolyTime (fun k : ℕ => List.replicate k (0 : ℕ)) encUnary (encList encNat) := by fun_prop
      exact h1.comp hN1
    have hshift := ComputableInPolyTime.ite' hsi (ComputableInPolyTime.ite' hside0 hbr0 hbr1) hrep0
    simpa only [Function.comp_apply, decide_eq_true_eq] using computableInPolyTime_polyAddList hN1 hQ1 hbase hshift
  have hkskB : ComputableInPolyTime (fun p : List Bits × List Bool =>
      kgKskBs (p.1.getD 0 []).length (kgSBits (p.1.getD 0 []).length p.2)
        (kgRLWEBits (p.1.getD 0 []).length p.2) (kgKskARows (p.1.getD 0 []).length p.2)
        (kgKskEs (p.1.getD 0 []).length p.2)) encIn (encList encNat) := by
    unfold kgKskBs
    have hRksk : ComputableInPolyTime (fun p : List Bits × List Bool => List.range (tfheRingN (p.1.getD 0 []).length * tfheW (p.1.getD 0 []).length)) encIn (encList encUnary) := by fun_prop
    refine ComputableInPolyTime.mapWithInput hRksk ?_
    let encR := encPair encIn encUnary
    have hn1 := hn.comp (ComputableInPolyTime.fst encIn encUnary)
    have hW1 := hW.comp (ComputableInPolyTime.fst encIn encUnary)
    have hQ1 := hQ.comp (ComputableInPolyTime.fst encIn encUnary)
    have hs1 := hsBits.comp (ComputableInPolyTime.fst encIn encUnary)
    have hS1 := hSBits.comp (ComputableInPolyTime.fst encIn encUnary)
    have hkskA1 := hkskA.comp (ComputableInPolyTime.fst encIn encUnary)
    have hkskE1 := hkskE.comp (ComputableInPolyTime.fst encIn encUnary)
    have hr : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ => q.2) encR encUnary := ComputableInPolyTime.snd _ _
    have hj := polyUnaryDiv hr hW1
    have hk := polyUnaryMod hr hW1
    have haR : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ => (kgKskARows (q.1.1.getD 0 []).length q.1.2).getD q.2 []) encR (encList encNat) := by fun_prop
    have hdot := computableInPolyTime_lweDotList hn1 hQ1 (fun q => hQ_pos q.1) haR hs1
    have heR : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ => (kgKskEs (q.1.1.getD 0 []).length q.1.2).getD q.2 0) encR encNat := by fun_prop
    have hSj := polyBitsGetD (d := false) hS1 hj
    have hpowMod : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ => 2 ^ (q.2 % tfheW (q.1.1.getD 0 []).length) % tfheQ (q.1.1.getD 0 []).length) encR encNat :=
      .of_tidy (ComputableTidilyInPolyTime.binary_mod' (ComputableInPolyTime.binary_two_pow.comp hk).tidy hQ1.tidy)
    have hshift := ComputableInPolyTime.ite' hSj hpowMod (ComputableInPolyTime.const 0)
    exact .of_tidy (ComputableTidilyInPolyTime.binary_mod'
      (ComputableInPolyTime.binary_add' (ComputableInPolyTime.binary_add' hdot heR) hshift).tidy hQ1.tidy)
  have hpkRows : ComputableInPolyTime (fun p : List Bits × List Bool => tfhePkRows (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have huAdd' : ComputableInPolyTime (fun q : ℕ × ℕ => q.1 + q.2) (encPair encUnary encUnary) encUnary := by fun_prop
  have huMul' : ComputableInPolyTime (fun q : ℕ × ℕ => q.1 * q.2) (encPair encUnary encUnary) encUnary := by fun_prop
  have h2η' : ComputableInPolyTime (fun p : List Bits × List Bool => 2 * tfheEta (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have hbkN' := huMul'.comp (hbkRows.prod hN)
  have hoff_kskE :=
    huAdd'.comp ((huAdd'.comp ((huAdd'.comp ((huAdd'.comp (hn.prod hN)).prod (huMul'.comp (hbkN'.prod hW)))).prod (huMul'.comp (hbkN'.prod h2η')))).prod (huMul'.comp ((huMul'.comp (hkskRows.prod hn)).prod hW)))
  have hoff_pkA := huAdd'.comp (hoff_kskE.prod (huMul'.comp (hkskRows.prod h2η')))
  have hpkA : ComputableInPolyTime (fun p : List Bits × List Bool => kgPkARows (p.1.getD 0 []).length p.2) encIn (encList (encList encNat)) := by
    unfold kgPkARows
    have hcnt := huMul'.comp (hpkRows.prod hn)
    have hlen := huMul'.comp (hcnt.prod hW)
    exact polyChunkRows hpkRows hn (computableInPolyTime_decodeFixedNatList hcnt hW (polyBitsTake (polyBitsDrop hcoins hoff_pkA) hlen))
  have hpkE : ComputableInPolyTime (fun p : List Bits × List Bool => kgPkEs (p.1.getD 0 []).length p.2) encIn (encList encNat) := by
    unfold kgPkEs
    have hoff_pkE := huAdd'.comp (hoff_pkA.prod (huMul'.comp ((huMul'.comp (hpkRows.prod hn)).prod hW)))
    have hlen := huMul'.comp (hpkRows.prod h2η')
    exact polySampleCbdList hpkRows hη hQ (polyBitsTake (polyBitsDrop hcoins hoff_pkE) hlen)
  have hpkB : ComputableInPolyTime (fun p : List Bits × List Bool =>
      kgPkBs (p.1.getD 0 []).length (kgSBits (p.1.getD 0 []).length p.2)
        (kgPkARows (p.1.getD 0 []).length p.2) (kgPkEs (p.1.getD 0 []).length p.2)) encIn (encList encNat) := by
    unfold kgPkBs
    have hRpk : ComputableInPolyTime (fun p : List Bits × List Bool => List.range (tfhePkRows (p.1.getD 0 []).length)) encIn (encList encUnary) := by fun_prop
    refine ComputableInPolyTime.mapWithInput hRpk ?_
    let encR := encPair encIn encUnary
    have hn1 := hn.comp (ComputableInPolyTime.fst encIn encUnary)
    have hQ1 := hQ.comp (ComputableInPolyTime.fst encIn encUnary)
    have hs1 := hsBits.comp (ComputableInPolyTime.fst encIn encUnary)
    have hpkA1 := hpkA.comp (ComputableInPolyTime.fst encIn encUnary)
    have hpkE1 := hpkE.comp (ComputableInPolyTime.fst encIn encUnary)
    have hr : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ => q.2) encR encUnary := ComputableInPolyTime.snd _ _
    have haR : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ => (kgPkARows (q.1.1.getD 0 []).length q.1.2).getD q.2 []) encR (encList encNat) := by fun_prop
    have hdot := computableInPolyTime_lweDotList hn1 hQ1 (fun q => hQ_pos q.1) haR hs1
    have heR : ComputableInPolyTime (fun q : (List Bits × List Bool) × ℕ => (kgPkEs (q.1.1.getD 0 []).length q.1.2).getD q.2 0) encR encNat := by fun_prop
    exact .of_tidy (ComputableTidilyInPolyTime.binary_mod' (ComputableInPolyTime.binary_add' hdot heR).tidy hQ1.tidy)
  have hpkBits : ComputableInPolyTime (fun p : List Bits × List Bool => kgPkBits (p.1.getD 0 []).length p.2) encIn encBits := by
    unfold kgPkBits
    exact computableInPolyTime_fixedNatList hW
      (ComputableInPolyTime.listAppend' (polyListFlatten hpkA) hpkB)
  have hevkBits : ComputableInPolyTime (fun p : List Bits × List Bool => kgEvkBits (p.1.getD 0 []).length p.2) encIn encBits := by
    unfold kgEvkBits
    exact computableInPolyTime_fixedNatList hW
      (ComputableInPolyTime.listAppend'
        (ComputableInPolyTime.listAppend'
          (ComputableInPolyTime.listAppend' (polyListFlatten hbkA) (polyListFlatten hbkB))
          (polyListFlatten hkskA))
        hkskB)
  exact ComputableInPolyTime.cons' hpkBits (ComputableInPolyTime.cons' hsBits (polySingleton hevkBits))

set_option maxHeartbeats 800000 in
theorem computableInPolyTime_encFn :
    ComputableInPolyTime (fun p : List Bits × List Bool => encFn p.1 p.2)
      (encPair (encList encBits) encBits) (encList encBits) := by
  unfold encFn
  let encIn := encPair (encList encBits) encBits
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun p : List Bits × List Bool => p.1.getD 0 []) encIn encBits)
  have hpkBits : ComputableInPolyTime (fun p : List Bits × List Bool => p.1.getD 1 []) encIn encBits := by fun_prop
  have hmsgBits : ComputableInPolyTime (fun p : List Bits × List Bool => p.1.getD 2 []) encIn encBits := by fun_prop
  have hcoins : ComputableInPolyTime (fun p : List Bits × List Bool => p.2) encIn encBits := ComputableInPolyTime.snd _ _
  have hn : ComputableInPolyTime (fun p : List Bits × List Bool => tfheN (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have hW : ComputableInPolyTime (fun p : List Bits × List Bool => tfheW (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have hQ : ComputableInPolyTime (fun p : List Bits × List Bool => tfheQ (p.1.getD 0 []).length) encIn encNat := by fun_prop
  have hΔ : ComputableInPolyTime (fun p : List Bits × List Bool => tfheDelta (p.1.getD 0 []).length) encIn encNat := by fun_prop
  have hpkRows : ComputableInPolyTime (fun p : List Bits × List Bool => tfhePkRows (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have hQ_pos : ∀ p : List Bits × List Bool, 0 < tfheQ (p.1.getD 0 []).length := fun _ => by unfold tfheQ; positivity
  have htot : ComputableInPolyTime (fun p : List Bits × List Bool => tfhePkRows (p.1.getD 0 []).length * (tfheN (p.1.getD 0 []).length + 1)) encIn encUnary := by fun_prop
  have hpkn : ComputableInPolyTime (fun p : List Bits × List Bool => tfhePkRows (p.1.getD 0 []).length * tfheN (p.1.getD 0 []).length) encIn encUnary := by fun_prop
  have hpkFlat := computableInPolyTime_decodeFixedNatList htot hW hpkBits
  have hpkA := polyChunkRows hpkRows hn (polyListTake hpkFlat hpkn)
  have hpkB := polyListTake (polyListDrop hpkFlat hpkn) hpkRows
  have hRpk : ComputableInPolyTime (fun p : List Bits × List Bool => List.range (tfhePkRows (p.1.getD 0 []).length)) encIn (encList encUnary) := by fun_prop
  have hrowsA : ComputableInPolyTime (fun p : List Bits × List Bool =>
      (List.range (tfhePkRows (p.1.getD 0 []).length)).map fun r =>
        if p.2.getD r false then
          (chunkRows (tfhePkRows (p.1.getD 0 []).length) (tfheN (p.1.getD 0 []).length)
            ((decodeFixedNatList (tfhePkRows (p.1.getD 0 []).length * (tfheN (p.1.getD 0 []).length + 1))
              (tfheW (p.1.getD 0 []).length) (p.1.getD 1 [])).take
              (tfhePkRows (p.1.getD 0 []).length * tfheN (p.1.getD 0 []).length))).getD r []
        else []) encIn (encList (encList encNat)) := by
    refine ComputableInPolyTime.mapWithInput hRpk ?_
    let encR := encPair encIn encUnary
    have hcond := polyBitsGetD (d := false) (hcoins.comp (ComputableInPolyTime.fst encIn encUnary)) (ComputableInPolyTime.snd encIn encUnary)
    have hpkA1 := hpkA.comp (ComputableInPolyTime.fst encIn encUnary)
    have hget : ComputableInPolyTime (fun z : List (List ℕ) × ℕ => z.1.getD z.2 []) (encPair (encList (encList encNat)) encUnary) (encList encNat) := by fun_prop
    exact ComputableInPolyTime.ite' hcond (hget.comp (hpkA1.prod (ComputableInPolyTime.snd encIn encUnary))) (ComputableInPolyTime.const (encIn := encR) [])
  have hrowsB : ComputableInPolyTime (fun p : List Bits × List Bool =>
      (List.range (tfhePkRows (p.1.getD 0 []).length)).map fun r =>
        if p.2.getD r false then
          [(((decodeFixedNatList (tfhePkRows (p.1.getD 0 []).length * (tfheN (p.1.getD 0 []).length + 1))
              (tfheW (p.1.getD 0 []).length) (p.1.getD 1 [])).drop
              (tfhePkRows (p.1.getD 0 []).length * tfheN (p.1.getD 0 []).length)).take
              (tfhePkRows (p.1.getD 0 []).length)).getD r 0]
        else []) encIn (encList (encList encNat)) := by
    refine ComputableInPolyTime.mapWithInput hRpk ?_
    let encR := encPair encIn encUnary
    have hcond := polyBitsGetD (d := false) (hcoins.comp (ComputableInPolyTime.fst encIn encUnary)) (ComputableInPolyTime.snd encIn encUnary)
    have hpkB1 := hpkB.comp (ComputableInPolyTime.fst encIn encUnary)
    have hget : ComputableInPolyTime (fun z : List ℕ × ℕ => z.1.getD z.2 0) (encPair (encList encNat) encUnary) encNat := by fun_prop
    have hval := hget.comp (hpkB1.prod (ComputableInPolyTime.snd encIn encUnary))
    have hsing : ComputableInPolyTime (fun x : (List Bits × List Bool) × ℕ => [((((decodeFixedNatList (tfhePkRows (x.1.1.getD 0 []).length * (tfheN (x.1.1.getD 0 []).length + 1))
              (tfheW (x.1.1.getD 0 []).length) (x.1.1.getD 1 [])).drop
              (tfhePkRows (x.1.1.getD 0 []).length * tfheN (x.1.1.getD 0 []).length)).take
              (tfhePkRows (x.1.1.getD 0 []).length)).getD x.2 0)]) encR (encList encNat) :=
      polySingleton hval
    exact ComputableInPolyTime.ite' hcond hsing (ComputableInPolyTime.const (encIn := encR) [])
  have ha := computableInPolyTime_polySumList hn hQ hQ_pos hrowsA
  have hbSum := computableInPolyTime_polySumList (ComputableInPolyTime.const 1) hQ hQ_pos hrowsB
  have hb0 := (by fun_prop : ComputableInPolyTime (fun xs : List ℕ => xs.getD 0 0) (encList encNat) encNat).comp hbSum
  have hμ := polyBitsGetD (d := false) hmsgBits (ComputableInPolyTime.const 0)
  have hshift := ComputableInPolyTime.ite' hμ hΔ (ComputableInPolyTime.binary_sub' hQ hΔ)
  have hb : ComputableInPolyTime _ encIn encNat :=
    .of_tidy (ComputableTidilyInPolyTime.binary_mod' (ComputableInPolyTime.binary_add' hb0 hshift).tidy hQ.tidy)
  exact polySingleton (computableInPolyTime_fixedNatList hW (ComputableInPolyTime.listAppend' ha (polySingleton hb)))

theorem computableInPolyTime_decFn :
    ComputableInPolyTime decFn (encList encBits) (encList encBits) := by
  unfold decFn
  let encIn := encList encBits
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun args : List Bits => args.getD 0 []) encIn encBits)
  have hskBits : ComputableInPolyTime (fun args : List Bits => args.getD 1 []) encIn encBits := by fun_prop
  have hctBits : ComputableInPolyTime (fun args : List Bits => args.getD 2 []) encIn encBits := by fun_prop
  have hn : ComputableInPolyTime (fun args : List Bits => tfheN (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hn1 : ComputableInPolyTime (fun args : List Bits => tfheN (args.getD 0 []).length + 1) encIn encUnary := by fun_prop
  have hW : ComputableInPolyTime (fun args : List Bits => tfheW (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hQ : ComputableInPolyTime (fun args : List Bits => tfheQ (args.getD 0 []).length) encIn encNat := by fun_prop
  have hQ_pos : ∀ args : List Bits, 0 < tfheQ (args.getD 0 []).length := fun _ => by unfold tfheQ; positivity
  have hcoeffs := computableInPolyTime_decodeFixedNatList hn1 hW hctBits
  have ha := polyListTake hcoeffs hn
  have hb : ComputableInPolyTime (fun args : List Bits => (decodeFixedNatList (tfheN (args.getD 0 []).length + 1)
      (tfheW (args.getD 0 []).length) (args.getD 2 [])).getD (tfheN (args.getD 0 []).length) 0) encIn encNat := by fun_prop
  have hdot := computableInPolyTime_lweDotList hn hQ hQ_pos ha hskBits
  have hphase : ComputableInPolyTime _ encIn encNat :=
    .of_tidy (ComputableTidilyInPolyTime.binary_mod'
      (ComputableInPolyTime.binary_sub' (ComputableInPolyTime.binary_add' hb hQ) hdot).tidy hQ.tidy)
  have hhalf := ComputableInPolyTime.binary_div' hQ (ComputableInPolyTime.const 2)
  have hlt : ComputableInPolyTime (fun q : ℕ × ℕ => decide (q.1 < q.2)) (encPair encNat encNat) encBool := by fun_prop
  have hbit : ComputableInPolyTime
      (fun args : List Bits => decide (((decodeFixedNatList (tfheN (args.getD 0 []).length + 1)
        (tfheW (args.getD 0 []).length) (args.getD 2 [])).getD (tfheN (args.getD 0 []).length) 0 +
        tfheQ (args.getD 0 []).length - lweDotList (tfheN (args.getD 0 []).length)
          (tfheQ (args.getD 0 []).length) ((decodeFixedNatList (tfheN (args.getD 0 []).length + 1)
            (tfheW (args.getD 0 []).length) (args.getD 2 [])).take (tfheN (args.getD 0 []).length))
          (args.getD 1 [])) % tfheQ (args.getD 0 []).length < tfheQ (args.getD 0 []).length / 2))
      encIn encBool := hlt.comp (hphase.prod hhalf)
  have hbits : ComputableInPolyTime (fun args : List Bits => [decide (((decodeFixedNatList (tfheN (args.getD 0 []).length + 1)
        (tfheW (args.getD 0 []).length) (args.getD 2 [])).getD (tfheN (args.getD 0 []).length) 0 +
        tfheQ (args.getD 0 []).length - lweDotList (tfheN (args.getD 0 []).length)
          (tfheQ (args.getD 0 []).length) ((decodeFixedNatList (tfheN (args.getD 0 []).length + 1)
            (tfheW (args.getD 0 []).length) (args.getD 2 [])).take (tfheN (args.getD 0 []).length))
          (args.getD 1 [])) % tfheQ (args.getD 0 []).length < tfheQ (args.getD 0 []).length / 2)])
      encIn encBits :=
    .of_tidy (ComputableTidilyInPolyTime.listToBits.comp (polySingleton hbit).tidy)
  exact polySingleton hbits

set_option maxHeartbeats 800000 in
/-- Polynomial-time blind rotation for independent operands. The fold invariant only
requires a normalized initial accumulator, with no constraint on its provenance. -/
private theorem polyBlindRotate {rowsA rowsB : List Bits → List (List ℕ)}
    {masks : List Bits → List ℕ} {initial : List Bits → List ℕ × List ℕ}
    (hbkA : ComputableInPolyTime rowsA (encList encBits) (encList (encList encNat)))
    (hbkB : ComputableInPolyTime rowsB (encList encBits) (encList (encList encNat)))
    (haTildes : ComputableInPolyTime masks (encList encBits) (encList encUnary))
    (hinitAcc : ComputableInPolyTime initial (encList encBits)
      (encPair (encList encNat) (encList encNat)))
    (valid : ∀ args : List Bits, let κ := (args.getD 0 []).length;
                     (initial args).1.length = tfheRingN κ ∧
                     (initial args).2.length = tfheRingN κ ∧
                     (∀ x ∈ (initial args).1, x < tfheQ κ) ∧
                     (∀ x ∈ (initial args).2, x < tfheQ κ)) :
    ComputableInPolyTime (fun args : List Bits =>
      let κ := (args.getD 0 []).length
      blindRotateList (tfheN κ) (tfheRingN κ) (tfheQ κ) (tfheW κ)
        (rowsA args) (rowsB args) (masks args) (initial args))
      (encList encBits) (encPair (encList encNat) (encList encNat)) := by
  let encIn := encList encBits
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun args : List Bits => args.getD 0 []) encIn encBits)
  have hW := computableInPolyTime_tfheW hκ
  -- Compile `blindRotateList` via `ComputableInPolyTime.foldl` over `List (ℕ × (ℕ × (List (List ℕ) × List (List ℕ))))`
  -- carrying `(κ, aTilde_i, bkA_i, bkB_i)` per step!
  let StepElem := (ℕ × ℕ) × (List (List ℕ) × List (List ℕ))
  let encElem : StepElem ↪ List Bool :=
    encPair (encPair encUnary encUnary) (encPair (encList (encList encNat)) (encList (encList encNat)))
  let AccTy := List ℕ × List ℕ
  let encAcc : AccTy ↪ List Bool := encPair (encList encNat) (encList encNat)
  let stepFn (acc : AccTy) (elem : StepElem) : AccTy :=
    cmuxStepList (tfheRingN elem.1.1) (tfheQ elem.1.1) (tfheW elem.1.1) elem.2.1 elem.2.2 elem.1.2 acc
  let stepList (args : List Bits) : List StepElem :=
    let κ := (args.getD 0 []).length
    let n := tfheN κ
    let W := tfheW κ
    let aTildes := masks args
    let bkA := rowsA args
    let bkB := rowsB args
    (List.range n).map fun i =>
      let off := i * (2 * W)
      ((κ, aTildes.getD i 0), ((bkA.drop off).take (2 * W), (bkB.drop off).take (2 * W)))
  have hstepList_pt : ComputableInPolyTime stepList encIn (encList encElem) := by
    have hRn : ComputableInPolyTime (fun args : List Bits => List.range (tfheN (args.getD 0 []).length)) encIn (encList encUnary) := by fun_prop
    refine ComputableInPolyTime.mapWithInput hRn ?_
    let encR := encPair encIn encUnary
    have hκ1 := hκ.comp (ComputableInPolyTime.fst encIn encUnary)
    have hW1 := hW.comp (ComputableInPolyTime.fst encIn encUnary)
    have haT1 := haTildes.comp (ComputableInPolyTime.fst encIn encUnary)
    have hbkA1 := hbkA.comp (ComputableInPolyTime.fst encIn encUnary)
    have hbkB1 := hbkB.comp (ComputableInPolyTime.fst encIn encUnary)
    have hi : ComputableInPolyTime (fun p : List Bits × ℕ => p.2) encR encUnary := ComputableInPolyTime.snd _ _
    have h2W : ComputableInPolyTime (fun p : List Bits × ℕ => 2 * tfheW (p.1.getD 0 []).length) encR encUnary := by fun_prop
    have hoff : ComputableInPolyTime (fun p : List Bits × ℕ => p.2 * (2 * tfheW (p.1.getD 0 []).length)) encR encUnary := by fun_prop
    have haTi : ComputableInPolyTime (fun p : List Bits × ℕ => _ ) encR encUnary :=
      (by fun_prop : ComputableInPolyTime (fun q : List ℕ × ℕ => q.1.getD q.2 0) (encPair (encList encUnary) encUnary) encUnary).comp (haT1.prod hi)
    have hsliceA := polyListTake (polyListDrop hbkA1 hoff) h2W
    have hsliceB := polyListTake (polyListDrop hbkB1 hoff) h2W
    exact (hκ1.prod haTi).prod (hsliceA.prod hsliceB)
  have hstepFn_pt : ComputableInPolyTime (fun p : AccTy × StepElem => stepFn p.1 p.2)
      (encPair encAcc encElem) encAcc := by
    let encP := encPair encAcc encElem
    have hκp : ComputableInPolyTime (fun p : AccTy × StepElem => p.2.1.1) encP encUnary :=
      (ComputableInPolyTime.fst _ _).comp ((ComputableInPolyTime.fst _ _).comp (ComputableInPolyTime.snd _ _))
    have haTp : ComputableInPolyTime (fun p : AccTy × StepElem => p.2.1.2) encP encUnary :=
      (ComputableInPolyTime.snd _ _).comp ((ComputableInPolyTime.fst _ _).comp (ComputableInPolyTime.snd _ _))
    have hbkAp : ComputableInPolyTime (fun p : AccTy × StepElem => p.2.2.1) encP (encList (encList encNat)) :=
      (ComputableInPolyTime.fst _ _).comp ((ComputableInPolyTime.snd _ _).comp (ComputableInPolyTime.snd _ _))
    have hbkBp : ComputableInPolyTime (fun p : AccTy × StepElem => p.2.2.2) encP (encList (encList encNat)) :=
      (ComputableInPolyTime.snd _ _).comp ((ComputableInPolyTime.snd _ _).comp (ComputableInPolyTime.snd _ _))
    have hNp : ComputableInPolyTime (fun p : AccTy × StepElem => tfheRingN p.2.1.1) encP encUnary :=
      computableInPolyTime_tfheRingN hκp
    have hQp : ComputableInPolyTime (fun p : AccTy × StepElem => tfheQ p.2.1.1) encP encNat :=
      computableInPolyTime_tfheQ hκp
    have hWp : ComputableInPolyTime (fun p : AccTy × StepElem => tfheW p.2.1.1) encP encUnary :=
      computableInPolyTime_tfheW hκp
    exact polyCmuxStepList hNp hQp (fun _ => by unfold tfheQ; positivity) hWp hbkAp hbkBp haTp
      (ComputableInPolyTime.fst _ _)
  -- Polynomial size bound for intermediate `foldl` states
  have hlist_poly : ∃ cL eL : ℕ, ∀ args : List Bits,
      (encList encElem (stepList args)).length ≤ cL * ((encIn args).length + 1) ^ eL := by
    obtain ⟨cL, eL, kL, SL, _, tmL, htmL⟩ :=
      Turing.MultiTapeTM.Internal.NormalForm.polyTime hstepList_pt
    refine ⟨cL, eL, fun args => ?_⟩
    obtain ⟨ws', emitted, ⟨_, hemit⟩, p, hhead, hlast, htime, _⟩ :=
      htmL args (encIn args) (fun _ => []) [] ⟨rfl, rfl⟩
    have hle : ∀ (i : ℕ) (hi : i < p.length + 1),
        (p.toFun ⟨i, hi⟩).output.length ≤ (p.toFun ⟨0, Nat.zero_lt_succ _⟩).output.length + i := by
      intro i; induction i with
      | zero => intro _; simp
      | succ i ih =>
        intro hi
        have hstep := p.step ⟨i, by omega⟩
        change match (p.toFun ⟨i, by omega⟩).state with
          | none => p.toFun ⟨i + 1, hi⟩ = p.toFun ⟨i, by omega⟩
          | some q =>
            ∃ action, tmL.Tr q (p.toFun ⟨i, by omega⟩).inputSymbol (p.toFun ⟨i, by omega⟩).workTapeSymbols action ∧
              p.toFun ⟨i + 1, hi⟩ = action.apply (p.toFun ⟨i, by omega⟩) at hstep
        have h1 : (p.toFun ⟨i + 1, hi⟩).output.length ≤ (p.toFun ⟨i, by omega⟩).output.length + 1 := by
          cases hs : (p.toFun ⟨i, by omega⟩).state with
          | none => rw [hs] at hstep; rw [hstep]; omega
          | some q =>
            rw [hs] at hstep
            obtain ⟨action, _, heq⟩ := hstep
            rw [heq]; simp only [Turing.Action.apply, List.length_append]
            cases action.output <;> simp
        exact h1.trans (by have := ih (by omega); omega)
    have hfin := hle p.length (Nat.lt_succ_self _)
    change p.last.output.length ≤ p.head.output.length + p.length at hfin
    rw [hhead, hlast, hemit] at hfin
    simp only [wordsCfg, List.nil_append, List.length_nil, zero_add] at hfin
    exact hfin.trans htime
  obtain ⟨cL, eL, hL_bd⟩ := hlist_poly
  let Lbd (len : ℕ) : ℕ := 10000 * (len + 2) ^ 4 + 4 * cL * (len + 1) ^ eL + 100
  have hL_poly : Cslib.PolynomiallyBounded Lbd := by
    let K := 10000 * 3 ^ 4 + 4 * cL * 2 ^ eL + 100
    refine ⟨max 4 eL + 1, Filter.eventually_atTop.mpr ⟨max K 1, fun n hn => ?_⟩⟩
    dsimp only [Lbd]
    have hn1 : 1 ≤ n := le_trans (le_max_right K 1) hn
    have hnK : K ≤ n := le_trans (le_max_left K 1) hn
    have h2 : n + 2 ≤ 3 * n := by omega
    have h1 : n + 1 ≤ 2 * n := by omega
    have hp4 : (n + 2) ^ 4 ≤ 3 ^ 4 * n ^ 4 := by
      calc (n + 2) ^ 4 ≤ (3 * n) ^ 4 := Nat.pow_le_pow_left h2 4
        _ = 3 ^ 4 * n ^ 4 := mul_pow _ _ _
    have hpe : (n + 1) ^ eL ≤ 2 ^ eL * n ^ eL := by
      calc (n + 1) ^ eL ≤ (2 * n) ^ eL := Nat.pow_le_pow_left h1 eL
        _ = 2 ^ eL * n ^ eL := mul_pow _ _ _
    have h4m : n ^ 4 ≤ n ^ max 4 eL := Nat.pow_le_pow_right hn1 (le_max_left _ _)
    have hem : n ^ eL ≤ n ^ max 4 eL := Nat.pow_le_pow_right hn1 (le_max_right _ _)
    have h0m : 1 ≤ n ^ max 4 eL := Nat.one_le_pow _ _ hn1
    have ht1 : 10000 * (n + 2) ^ 4 ≤ 10000 * 3 ^ 4 * n ^ max 4 eL := by
      calc 10000 * (n + 2) ^ 4 ≤ 10000 * (3 ^ 4 * n ^ 4) := Nat.mul_le_mul_left 10000 hp4
        _ = 10000 * 3 ^ 4 * n ^ 4 := by ring
        _ ≤ _ := Nat.mul_le_mul_left _ h4m
    have ht2 : 4 * cL * (n + 1) ^ eL ≤ 4 * cL * 2 ^ eL * n ^ max 4 eL := by
      calc 4 * cL * (n + 1) ^ eL ≤ 4 * cL * (2 ^ eL * n ^ eL) := Nat.mul_le_mul_left _ hpe
        _ = 4 * cL * 2 ^ eL * n ^ eL := by ring
        _ ≤ _ := Nat.mul_le_mul_left _ hem
    have ht3 : 100 ≤ 100 * n ^ max 4 eL := Nat.le_mul_of_pos_right 100 h0m
    calc 10000 * (n + 2) ^ 4 + 4 * cL * (n + 1) ^ eL + 100
        ≤ 10000 * 3 ^ 4 * n ^ max 4 eL + 4 * cL * 2 ^ eL * n ^ max 4 eL + 100 * n ^ max 4 eL := by omega
      _ = K * n ^ max 4 eL := by dsimp [K]; ring
      _ ≤ n * n ^ max 4 eL := Nat.mul_le_mul_right _ hnK
      _ = n ^ (max 4 eL + 1) := by rw [pow_succ, mul_comm]
  have hκ_le_enc : ∀ args : List Bits, (args.getD 0 []).length ≤ (encIn args).length := fun args => by
    cases args with
    | nil => simp
    | cons w ws =>
      change w.length ≤ (frame w ++ encList encBits ws).length
      rw [List.length_append]
      have hf : ∀ u : List Bool, u.length ≤ (frame u).length := fun u => by
        induction u with | nil => simp [frame] | cons _ _ ih => simp [frame]; omega
      exact (hf w).trans (Nat.le_add_right _ _)
  have hacc_enc_le : ∀ (κ : ℕ) (acc : AccTy),
      acc.1.length = tfheRingN κ → acc.2.length = tfheRingN κ →
      (∀ x ∈ acc.1, x < tfheQ κ) → (∀ x ∈ acc.2, x < tfheQ κ) →
      (encAcc acc).length ≤ 3000 * (κ + 1) ^ 2 := by
    intro κ acc h1 h2 hlt1 hlt2
    have hlist_le : ∀ (xs : List ℕ), xs.length = tfheRingN κ → (∀ x ∈ xs, x < tfheQ κ) →
        (encList encNat xs).length ≤ tfheRingN κ * (2 * tfheW κ + 1) := by
      intro xs hlen hlt
      rw [length_encList]
      have hsum : ∀ (l : List ℕ), (∀ x ∈ l, x < tfheQ κ) →
          (l.map fun a => 2 * (encNat a).length + 1).sum ≤ l.length * (2 * tfheW κ + 1) := by
        intro l; induction l with
        | nil => intro _; simp
        | cons x xs ih =>
          intro hxl
          simp only [List.map_cons, List.sum_cons, List.length_cons]
          have hmul : (xs.length + 1) * (2 * tfheW κ + 1) = (2 * tfheW κ + 1) + xs.length * (2 * tfheW κ + 1) := by ring
          have hx : (encNat x).length ≤ tfheW κ := by
            have hsz : (encNat x).length = x.bits.length := rfl
            rw [hsz, Nat.size_eq_bits_len]
            exact Nat.size_le.mpr (hxl x (by simp))
          have hxs := ih (fun y hy => hxl y (by simp [hy]))
          omega
      simpa [hlen] using hsum xs hlt
    have hl1 := hlist_le acc.1 h1 hlt1
    have hl2 := hlist_le acc.2 h2 hlt2
    have hN := tfheRingN_le κ
    have hsz : Nat.size (κ + 1) ≤ κ + 1 := Nat.size_le.mpr Nat.lt_two_pow_self
    have hW : tfheW κ ≤ 22 * (κ + 1) := by unfold tfheW; omega
    have hN' : tfheRingN κ ≤ 16 * (κ + 1) := by omega
    have h2W1 : 2 * tfheW κ + 1 ≤ 45 * (κ + 1) := by omega
    have hprod : tfheRingN κ * (2 * tfheW κ + 1) ≤ 720 * (κ + 1) ^ 2 := by
      have := Nat.mul_le_mul hN' h2W1
      linarith [show 16 * (κ + 1) * (45 * (κ + 1)) = 720 * (κ + 1) ^ 2 by ring]
    have h1sq : 1 ≤ (κ + 1) ^ 2 := Nat.one_le_pow 2 _ (Nat.succ_pos κ)
    change (encPair (encList encNat) (encList encNat) acc).length ≤ _
    rw [length_encPair]
    omega
  have hacc_inv : ∀ (args : List Bits) (i : ℕ),
      let κ := (args.getD 0 []).length
      let Q := tfheQ κ
      let N := tfheRingN κ
      let init := initial args
      let acc := ((stepList args).take i).foldl stepFn init
      acc.1.length = N ∧ acc.2.length = N ∧ (∀ x ∈ acc.1, x < Q) ∧ (∀ x ∈ acc.2, x < Q) := by
    intro args i
    have hQpos : 0 < tfheQ (args.getD 0 []).length := by unfold tfheQ; positivity
    let init := initial args
    have hinit := valid args
    have hpres : ∀ (l : List StepElem),
        (∀ e ∈ l, e.1.1 = (args.getD 0 []).length) →
        ∀ (a : AccTy),
          a.1.length = tfheRingN (args.getD 0 []).length ∧
          a.2.length = tfheRingN (args.getD 0 []).length ∧
          (∀ x ∈ a.1, x < tfheQ (args.getD 0 []).length) ∧
          (∀ x ∈ a.2, x < tfheQ (args.getD 0 []).length) →
          let r := l.foldl stepFn a
          r.1.length = tfheRingN (args.getD 0 []).length ∧
          r.2.length = tfheRingN (args.getD 0 []).length ∧
          (∀ x ∈ r.1, x < tfheQ (args.getD 0 []).length) ∧
          (∀ x ∈ r.2, x < tfheQ (args.getD 0 []).length) := by
      intro l; induction l with
      | nil => intro _ a ha; exact ha
      | cons e es ih =>
        intro hel a _
        have he : e.1.1 = (args.getD 0 []).length := hel e (by simp)
        refine ih (fun y hy => hel y (by simp [hy])) (stepFn a e) ?_
        have hstep_ok : ∀ (acc' : AccTy) (e' : StepElem), e'.1.1 = (args.getD 0 []).length →
            (stepFn acc' e').1.length = tfheRingN (args.getD 0 []).length ∧
            (stepFn acc' e').2.length = tfheRingN (args.getD 0 []).length ∧
            (∀ x ∈ (stepFn acc' e').1, x < tfheQ (args.getD 0 []).length) ∧
            (∀ x ∈ (stepFn acc' e').2, x < tfheQ (args.getD 0 []).length) := by
          intro acc' e' he'
          dsimp only [stepFn]
          rw [he']
          unfold cmuxStepList
          exact ⟨length_polyAddList _ _ _ _, length_polyAddList _ _ _ _,
            fun x hx => mem_polyAddList_lt hQpos _ _ hx,
            fun x hx => mem_polyAddList_lt hQpos _ _ hx⟩
        exact hstep_ok a e he
    refine hpres ((stepList args).take i) (fun e he => ?_) init hinit
    have hmem := List.mem_of_mem_take he
    simp only [stepList, List.mem_map, List.mem_range] at hmem
    obtain ⟨_, _, rfl⟩ := hmem; rfl
  have hlen_elem_le : ∀ (xs : List StepElem) (i : ℕ) (hi : i < xs.length),
      (encElem xs[i]).length ≤ (encList encElem xs).length := by
    intro xs; induction xs with
    | nil => intro i hi; simp at hi
    | cons x xs ih =>
      intro i hi
      cases i with
      | zero =>
        change (encElem x).length ≤ (frame (encElem x) ++ encList encElem xs).length
        rw [List.length_append]
        have hf : ∀ u : List Bool, u.length ≤ (frame u).length := fun u => by
          induction u with | nil => simp [frame] | cons _ _ ihu => simp [frame]; omega
        exact (hf (encElem x)).trans (Nat.le_add_right _ _)
      | succ i =>
        change (encElem (xs[i]'(by simpa using hi))).length ≤ (frame (encElem x) ++ encList encElem xs).length
        rw [List.length_append]
        exact (ih i (by simpa using hi)).trans (Nat.le_add_left _ _)
  have hlen_drop_le : ∀ (xs : List StepElem) (i : ℕ),
      (encList encElem (xs.drop i)).length ≤ (encList encElem xs).length := by
    intro xs; induction xs with
    | nil => intro i; simp
    | cons x xs ih =>
      intro i; cases i with
      | zero => simp
      | succ i =>
        simp only [List.drop_succ_cons]
        change (encList encElem (xs.drop i)).length ≤ (frame (encElem x) ++ encList encElem xs).length
        rw [List.length_append]
        exact (ih i).trans (Nat.le_add_left _ _)
  have hbr_fold : ComputableInPolyTime
      (fun args : List Bits =>
        let κ := (args.getD 0 []).length
        let init := initial args
        (stepList args).foldl stepFn init) encIn encAcc := by
    refine ComputableInPolyTime.foldl
      (encA := encElem) (encB := encAcc) (encL := encList encElem)
      (encBA := encPair encAcc encElem)
      (encS := encPair (encList encElem) encAcc)
      (encO := encOption (encPair (encList encElem) encAcc))
      hstepList_pt hinitAcc hstepFn_pt hL_poly ?_ ?_ ?_
    · intro args
      have h1 : (stepList args).length = tfheN (args.getD 0 []).length := by simp [stepList]
      have hκ := hκ_le_enc args
      rw [h1]; unfold tfheN; dsimp only [Lbd]
      have hpow : (encIn args).length + 2 ≤ ((encIn args).length + 2) ^ 4 :=
        Nat.le_self_pow (by decide) _
      omega
    · intro args i hi
      obtain ⟨h1, h2, h3, h4⟩ := hacc_inv args i
      have ha_le := hacc_enc_le (args.getD 0 []).length _ h1 h2 h3 h4
      have he_le := (hlen_elem_le (stepList args) i hi).trans (hL_bd args)
      have hκ := hκ_le_enc args
      have hsq : ((args.getD 0 []).length + 1) ^ 2 ≤ ((encIn args).length + 2) ^ 4 := by
        calc ((args.getD 0 []).length + 1) ^ 2
            ≤ ((encIn args).length + 2) ^ 2 := Nat.pow_le_pow_left (by omega) 2
          _ ≤ ((encIn args).length + 2) ^ 4 := Nat.pow_le_pow_right (by omega) (by decide)
      change (encPair encAcc encElem _).length ≤ _
      rw [length_encPair]; dsimp only [Lbd]
      have h1' : 2 * (3000 * ((args.getD 0 []).length + 1) ^ 2) ≤ 6000 * ((encIn args).length + 2) ^ 4 := by
        nlinarith
      have h2' : 2 * (cL * ((encIn args).length + 1) ^ eL) ≤ 4 * cL * ((encIn args).length + 1) ^ eL := by
        nlinarith
      omega
    · intro args i _
      obtain ⟨h1, h2, h3, h4⟩ := hacc_inv args i
      have ha_le := hacc_enc_le (args.getD 0 []).length _ h1 h2 h3 h4
      have hd_le := (hlen_drop_le (stepList args) i).trans (hL_bd args)
      have hκ := hκ_le_enc args
      have hsq : ((args.getD 0 []).length + 1) ^ 2 ≤ ((encIn args).length + 2) ^ 4 := by
        calc ((args.getD 0 []).length + 1) ^ 2
            ≤ ((encIn args).length + 2) ^ 2 := Nat.pow_le_pow_left (by omega) 2
          _ ≤ ((encIn args).length + 2) ^ 4 := Nat.pow_le_pow_right (by omega) (by decide)
      change (encPair (encList encElem) encAcc _).length ≤ _
      rw [length_encPair]; dsimp only [Lbd]
      have h1' : 2 * (3000 * ((args.getD 0 []).length + 1) ^ 2) ≤ 6000 * ((encIn args).length + 2) ^ 4 := by
        nlinarith
      have h2' : 2 * (cL * ((encIn args).length + 1) ^ eL) ≤ 4 * cL * ((encIn args).length + 1) ^ eL := by
        nlinarith
      omega
  convert hbr_fold using 1
  funext args
  unfold blindRotateList
  dsimp only [stepList]
  rw [List.foldl_map]

/-- Unary index, packed BK masks and bodies, two packed accumulator polynomials,
then one unary rotation exponent per LWE coordinate. -/
def rotationFn (args : List Bits) :=
  let κ := (args.getD 0 []).length
  let N := tfheRingN κ
  let W := tfheW κ
  let R := tfheN κ * (2 * W)
  let rows := fun i => chunkRows R N (decodeFixedNatList (R * N) W (args.getD i []))
  let acc := fun i => decodeFixedNatList N W (args.getD i [])
  blindRotateList (tfheN κ) N (tfheQ κ) W (rows 1) (rows 2)
    ((args.drop 5).map List.length) (acc 3, acc 4)

private theorem polyRotationFn : ComputableInPolyTime rotationFn (encList encBits)
    (encPair (encList encNat) (encList encNat)) := by
  let encIn := encList encBits
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun args : List Bits => args.getD 0 []) encIn encBits)
  have hN := computableInPolyTime_tfheRingN hκ
  have hW := computableInPolyTime_tfheW hκ
  have hR : ComputableInPolyTime (fun args : List Bits =>
      tfheN (args.getD 0 []).length * (2 * tfheW (args.getD 0 []).length)) encIn encUnary := by fun_prop
  have hRN : ComputableInPolyTime (fun args : List Bits =>
      tfheN (args.getD 0 []).length * (2 * tfheW (args.getD 0 []).length) *
      tfheRingN (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hget (i : ℕ) : ComputableInPolyTime (fun args : List Bits => args.getD i []) encIn encBits := by fun_prop
  have rows (i : ℕ) := polyChunkRows hR hN (computableInPolyTime_decodeFixedNatList hRN hW (hget i))
  have acc (i : ℕ) := computableInPolyTime_decodeFixedNatList hN hW (hget i)
  have masks : ComputableInPolyTime (fun args : List Bits => (args.drop 5).map List.length)
      encIn (encList encUnary) := by
    refine ComputableInPolyTime.mapWithInput (polyListDrop
      (by fun_prop : ComputableInPolyTime (fun a : List Bits => a) encIn encIn)
      (ComputableInPolyTime.const 5)) ?_
    exact polyBitsLen (ComputableInPolyTime.snd _ _)
  refine polyBlindRotate (rows 1) (rows 2) masks ((acc 3).prod (acc 4)) ?_
  intro args
  refine ⟨length_decodeFixedNatList .., length_decodeFixedNatList .., ?_, ?_⟩
  all_goals
    intro x hx
    simp only [decodeFixedNatList, List.mem_map, BitString.listRows, List.mem_range] at hx
    obtain ⟨row, ⟨i, _, rfl⟩, rfl⟩ := hx
    exact (BitString.binaryValue_lt_two_pow _).trans_le
      (Nat.pow_le_pow_right (by decide) (by unfold BitString.listRow; exact List.length_take_le _ _))

set_option maxHeartbeats 800000 in
theorem computableInPolyTime_evalFn :
    ComputableInPolyTime evalFn (encList encBits) (encList encBits) := by
  let encIn := encList encBits
  have hκ := polyBitsLen (by fun_prop : ComputableInPolyTime (fun args : List Bits => args.getD 0 []) encIn encBits)
  have hn : ComputableInPolyTime (fun args : List Bits => tfheN (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hn1 : ComputableInPolyTime (fun args : List Bits => tfheN (args.getD 0 []).length + 1) encIn encUnary := by fun_prop
  have hN : ComputableInPolyTime (fun args : List Bits => tfheRingN (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hW : ComputableInPolyTime (fun args : List Bits => tfheW (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hQ : ComputableInPolyTime (fun args : List Bits => tfheQ (args.getD 0 []).length) encIn encNat := by fun_prop
  have hΔ : ComputableInPolyTime (fun args : List Bits => tfheDelta (args.getD 0 []).length) encIn encNat := by fun_prop
  have hQ_pos : ∀ args : List Bits, 0 < tfheQ (args.getD 0 []).length := fun _ => by unfold tfheQ; positivity
  have hevkBits : ComputableInPolyTime (fun args : List Bits => args.getD 1 []) encIn encBits := by fun_prop
  have hct1Bits : ComputableInPolyTime (fun args : List Bits => args.getD 3 []) encIn encBits := by fun_prop
  have hct2Bits : ComputableInPolyTime (fun args : List Bits => args.getD 4 []) encIn encBits := by fun_prop
  have hct1 := computableInPolyTime_decodeFixedNatList hn1 hW hct1Bits
  have hct2 := computableInPolyTime_decodeFixedNatList hn1 hW hct2Bits
  have haIn : ComputableInPolyTime (fun args : List Bits =>
      let κ := (args.getD 0 []).length
      let Q := tfheQ κ
      let ct1 := decodeFixedNatList (tfheN κ + 1) (tfheW κ) (args.getD 3 [])
      let ct2 := decodeFixedNatList (tfheN κ + 1) (tfheW κ) (args.getD 4 [])
      (List.range (tfheN κ)).map fun i => (2 * Q - ct1.getD i 0 % Q - ct2.getD i 0 % Q) % Q)
      encIn (encList encNat) := by
    have hRn : ComputableInPolyTime (fun args : List Bits => List.range (tfheN (args.getD 0 []).length)) encIn (encList encUnary) := by fun_prop
    refine ComputableInPolyTime.mapWithInput hRn ?_
    let encR := encPair encIn encUnary
    have hQ1 := hQ.comp (ComputableInPolyTime.fst encIn encUnary)
    have hc1 := hct1.comp (ComputableInPolyTime.fst encIn encUnary)
    have hc2 := hct2.comp (ComputableInPolyTime.fst encIn encUnary)
    have hv1 : ComputableInPolyTime (fun p : List Bits × ℕ => (decodeFixedNatList (tfheN (p.1.getD 0 []).length + 1) (tfheW (p.1.getD 0 []).length) (p.1.getD 3 [])).getD p.2 0) encR encNat := by fun_prop
    have hv2 : ComputableInPolyTime (fun p : List Bits × ℕ => (decodeFixedNatList (tfheN (p.1.getD 0 []).length + 1) (tfheW (p.1.getD 0 []).length) (p.1.getD 4 [])).getD p.2 0) encR encNat := by fun_prop
    have hm1 : ComputableInPolyTime _ encR encNat := .of_tidy (ComputableTidilyInPolyTime.binary_mod' hv1.tidy hQ1.tidy)
    have hm2 : ComputableInPolyTime _ encR encNat := .of_tidy (ComputableTidilyInPolyTime.binary_mod' hv2.tidy hQ1.tidy)
    have h2Q := ComputableInPolyTime.binary_mul' (ComputableInPolyTime.const 2) hQ1
    exact .of_tidy (ComputableTidilyInPolyTime.binary_mod'
      (ComputableInPolyTime.binary_sub' (ComputableInPolyTime.binary_sub' h2Q hm1) hm2).tidy hQ1.tidy)
  have hbIn : ComputableInPolyTime (fun args : List Bits =>
      let κ := (args.getD 0 []).length
      let Q := tfheQ κ
      let ct1 := decodeFixedNatList (tfheN κ + 1) (tfheW κ) (args.getD 3 [])
      let ct2 := decodeFixedNatList (tfheN κ + 1) (tfheW κ) (args.getD 4 [])
      (5 * tfheDelta κ + 2 * Q - ct1.getD (tfheN κ) 0 % Q - ct2.getD (tfheN κ) 0 % Q) % Q)
      encIn encNat := by
    have hv1 : ComputableInPolyTime (fun args : List Bits => (decodeFixedNatList (tfheN (args.getD 0 []).length + 1) (tfheW (args.getD 0 []).length) (args.getD 3 [])).getD (tfheN (args.getD 0 []).length) 0) encIn encNat := by fun_prop
    have hv2 : ComputableInPolyTime (fun args : List Bits => (decodeFixedNatList (tfheN (args.getD 0 []).length + 1) (tfheW (args.getD 0 []).length) (args.getD 4 [])).getD (tfheN (args.getD 0 []).length) 0) encIn encNat := by fun_prop
    have hm1 : ComputableInPolyTime _ encIn encNat := .of_tidy (ComputableTidilyInPolyTime.binary_mod' hv1.tidy hQ.tidy)
    have hm2 : ComputableInPolyTime _ encIn encNat := .of_tidy (ComputableTidilyInPolyTime.binary_mod' hv2.tidy hQ.tidy)
    have hbase := ComputableInPolyTime.binary_add'
      (ComputableInPolyTime.binary_mul' (ComputableInPolyTime.const 5) hΔ)
      (ComputableInPolyTime.binary_mul' (ComputableInPolyTime.const 2) hQ)
    exact .of_tidy (ComputableTidilyInPolyTime.binary_mod'
      (ComputableInPolyTime.binary_sub' (ComputableInPolyTime.binary_sub' hbase hm1) hm2).tidy hQ.tidy)
  have haTildes : ComputableInPolyTime (fun args : List Bits =>
      let κ := (args.getD 0 []).length
      let Q := tfheQ κ
      let ct1 := decodeFixedNatList (tfheN κ + 1) (tfheW κ) (args.getD 3 [])
      let ct2 := decodeFixedNatList (tfheN κ + 1) (tfheW κ) (args.getD 4 [])
      ((List.range (tfheN κ)).map fun i => (2 * Q - ct1.getD i 0 % Q - ct2.getD i 0 % Q) % Q).map
        (modSwitchNat Q (tfheRingN κ))) encIn (encList encUnary) := by
    refine ComputableInPolyTime.mapWithInput haIn ?_
    exact computableInPolyTime_modSwitchNat (hQ.comp (ComputableInPolyTime.fst encIn encNat))
      (hN.comp (ComputableInPolyTime.fst encIn encNat)) (ComputableInPolyTime.snd encIn encNat)
  have hbTilde := computableInPolyTime_modSwitchNat hQ hN hbIn
  have hnegD : ComputableInPolyTime (fun args : List Bits => (tfheQ (args.getD 0 []).length - tfheDelta (args.getD 0 []).length) % tfheQ (args.getD 0 []).length) encIn encNat :=
    .of_tidy (ComputableTidilyInPolyTime.binary_mod' (ComputableInPolyTime.binary_sub' hQ hΔ).tidy hQ.tidy)
  have hrepNat : ComputableInPolyTime (fun p : ℕ × ℕ => List.replicate p.1 p.2) (encPair encUnary encNat) (encList encNat) := by fun_prop
  have htestPoly := hrepNat.comp (hN.prod hnegD)
  have hzeroN := hrepNat.comp (hN.prod (ComputableInPolyTime.const 0))
  have hrotExp : ComputableInPolyTime (fun args : List Bits =>
      2 * tfheRingN (args.getD 0 []).length -
        modSwitchNat (tfheQ (args.getD 0 []).length) (tfheRingN (args.getD 0 []).length)
          ((5 * tfheDelta (args.getD 0 []).length + 2 * tfheQ (args.getD 0 []).length -
            (decodeFixedNatList (tfheN (args.getD 0 []).length + 1) (tfheW (args.getD 0 []).length) (args.getD 3 [])).getD (tfheN (args.getD 0 []).length) 0 % tfheQ (args.getD 0 []).length -
            (decodeFixedNatList (tfheN (args.getD 0 []).length + 1) (tfheW (args.getD 0 []).length) (args.getD 4 [])).getD (tfheN (args.getD 0 []).length) 0 % tfheQ (args.getD 0 []).length) % tfheQ (args.getD 0 []).length))
      encIn encUnary :=
    (by fun_prop : ComputableInPolyTime (fun q : ℕ × ℕ => 2 * q.1 - q.2) (encPair encUnary encUnary) encUnary).comp
      (hN.prod hbTilde)
  have hinitAcc : ComputableInPolyTime (fun args : List Bits =>
      let κ := (args.getD 0 []).length
      let Q := tfheQ κ
      let N := tfheRingN κ
      let ct1 := decodeFixedNatList (tfheN κ + 1) (tfheW κ) (args.getD 3 [])
      let ct2 := decodeFixedNatList (tfheN κ + 1) (tfheW κ) (args.getD 4 [])
      let bTilde := modSwitchNat Q N ((5 * tfheDelta κ + 2 * Q - ct1.getD (tfheN κ) 0 % Q - ct2.getD (tfheN κ) 0 % Q) % Q)
      (List.replicate N 0, polyRotateList N Q (2 * N - bTilde) (List.replicate N ((Q - tfheDelta κ) % Q))))
      encIn (encPair (encList encNat) (encList encNat)) :=
    hzeroN.prod (computableInPolyTime_polyRotateList hN hQ hrotExp htestPoly)
  have hbkRows : ComputableInPolyTime (fun args : List Bits => tfheN (args.getD 0 []).length * (2 * tfheW (args.getD 0 []).length)) encIn encUnary := by fun_prop
  have hkskRows : ComputableInPolyTime (fun args : List Bits => tfheRingN (args.getD 0 []).length * tfheW (args.getD 0 []).length) encIn encUnary := by fun_prop
  have htotEvk : ComputableInPolyTime (fun args : List Bits =>
      2 * (tfheN (args.getD 0 []).length * (2 * tfheW (args.getD 0 []).length)) * tfheRingN (args.getD 0 []).length +
      tfheRingN (args.getD 0 []).length * tfheW (args.getD 0 []).length * (tfheN (args.getD 0 []).length + 1)) encIn encUnary := by fun_prop
  have hevkFlat := computableInPolyTime_decodeFixedNatList htotEvk hW hevkBits
  have hbkSize : ComputableInPolyTime (fun args : List Bits => tfheN (args.getD 0 []).length * (2 * tfheW (args.getD 0 []).length) * tfheRingN (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hkskASize : ComputableInPolyTime (fun args : List Bits => tfheRingN (args.getD 0 []).length * tfheW (args.getD 0 []).length * tfheN (args.getD 0 []).length) encIn encUnary := by fun_prop
  have hbkA := polyChunkRows hbkRows hN (polyListTake hevkFlat hbkSize)
  have hrest1 := polyListDrop hevkFlat hbkSize
  have hbkB := polyChunkRows hbkRows hN (polyListTake hrest1 hbkSize)
  have hrest2 := polyListDrop hrest1 hbkSize
  have hkskA := polyChunkRows hkskRows hn (polyListTake hrest2 hkskASize)
  have hkskB := polyListTake (polyListDrop hrest2 hkskASize) hkskRows
  have hbr := polyBlindRotate hbkA hbkB haTildes hinitAcc (fun args =>
    ⟨by simp, by simp,
     fun x hx => by rw [List.mem_replicate] at hx; have := hQ_pos args; omega,
     fun x hx => mem_polyRotateList_lt (hQ_pos args) _ hx⟩)
  have hext := computableInPolyTime_sampleExtractList hN hQ
    ((ComputableInPolyTime.fst _ _).comp hbr) ((ComputableInPolyTime.snd _ _).comp hbr)
  have hextA := (ComputableInPolyTime.fst (encList encNat) encNat).comp hext
  have hextB := (ComputableInPolyTime.snd (encList encNat) encNat).comp hext
  -- Compile `lweKeySwitchList` via `lweKeySwitchList_eq_polySumList`
  have hks : ComputableInPolyTime (fun args : List Bits =>
      let κ := (args.getD 0 []).length
      let n := tfheN κ
      let N := tfheRingN κ
      let W := tfheW κ
      let Q := tfheQ κ
      let bkRows := n * (2 * W)
      let kskRows := N * W
      let ct1 := decodeFixedNatList (n + 1) W (args.getD 3 [])
      let ct2 := decodeFixedNatList (n + 1) W (args.getD 4 [])
      let aTildes := ((List.range n).map fun i => (2 * Q - ct1.getD i 0 % Q - ct2.getD i 0 % Q) % Q).map
        (modSwitchNat Q N)
      let bTilde := modSwitchNat Q N ((5 * tfheDelta κ + 2 * Q - ct1.getD n 0 % Q - ct2.getD n 0 % Q) % Q)
      let initAcc := (List.replicate N 0, polyRotateList N Q (2 * N - bTilde) (List.replicate N ((Q - tfheDelta κ) % Q)))
      let evkFlat := decodeFixedNatList (2 * bkRows * N + kskRows * (n + 1)) W (args.getD 1 [])
      let bkA := chunkRows bkRows N (evkFlat.take (bkRows * N))
      let rest1 := evkFlat.drop (bkRows * N)
      let bkB := chunkRows bkRows N (rest1.take (bkRows * N))
      let rest2 := rest1.drop (bkRows * N)
      let kskA := chunkRows kskRows n (rest2.take (kskRows * n))
      let kskB := (rest2.drop (kskRows * n)).take kskRows
      let br := blindRotateList n N Q W bkA bkB aTildes initAcc
      let ext := sampleExtractList N Q br.1 br.2
      lweKeySwitchList n N Q W kskA kskB ext.1 ext.2) encIn (encPair (encList encNat) encNat) := by
    have hRksk : ComputableInPolyTime (fun args : List Bits => List.range (tfheRingN (args.getD 0 []).length * tfheW (args.getD 0 []).length)) encIn (encList encUnary) := by fun_prop
    have hzn := hrepNat.comp (hn.prod (ComputableInPolyTime.const 0))
    have hrowsA : ComputableInPolyTime
        (fun args : List Bits =>
          let κ := (args.getD 0 []).length
          let n := tfheN κ
          let N := tfheRingN κ
          let W := tfheW κ
          let Q := tfheQ κ
          let bkRows := n * (2 * W)
          let kskRows := N * W
          let ct1 := decodeFixedNatList (n + 1) W (args.getD 3 [])
          let ct2 := decodeFixedNatList (n + 1) W (args.getD 4 [])
          let aTildes := ((List.range n).map fun i => (2 * Q - ct1.getD i 0 % Q - ct2.getD i 0 % Q) % Q).map (modSwitchNat Q N)
          let bTilde := modSwitchNat Q N ((5 * tfheDelta κ + 2 * Q - ct1.getD n 0 % Q - ct2.getD n 0 % Q) % Q)
          let initAcc := (List.replicate N 0, polyRotateList N Q (2 * N - bTilde) (List.replicate N ((Q - tfheDelta κ) % Q)))
          let evkFlat := decodeFixedNatList (2 * bkRows * N + kskRows * (n + 1)) W (args.getD 1 [])
          let bkA := chunkRows bkRows N (evkFlat.take (bkRows * N))
          let rest1 := evkFlat.drop (bkRows * N)
          let bkB := chunkRows bkRows N (rest1.take (bkRows * N))
          let rest2 := rest1.drop (bkRows * N)
          let kskA := chunkRows kskRows n (rest2.take (kskRows * n))
          let br := blindRotateList n N Q W bkA bkB aTildes initAcc
          let ext := sampleExtractList N Q br.1 br.2
          (List.range (N * W)).map fun idx =>
            let j := idx / W
            let k := idx % W
            if (ext.1.getD j 0 / 2 ^ k) % 2 = 1 then kskA.getD idx (List.replicate n 0) else List.replicate n 0)
        encIn (encList (encList encNat)) := by
      refine ComputableInPolyTime.mapWithInput hRksk ?_
      let encR := encPair encIn encUnary
      have hW1 := hW.comp (ComputableInPolyTime.fst encIn encUnary)
      have hextA1 := hextA.comp (ComputableInPolyTime.fst encIn encUnary)
      have hkskA1 := hkskA.comp (ComputableInPolyTime.fst encIn encUnary)
      have hzn1 := hzn.comp (ComputableInPolyTime.fst encIn encUnary)
      have hidx : ComputableInPolyTime (fun p : List Bits × ℕ => p.2) encR encUnary := ComputableInPolyTime.snd _ _
      have hj := polyUnaryDiv hidx hW1
      have hk := polyUnaryMod hidx hW1
      have haj :=
        (by fun_prop : ComputableInPolyTime (fun q : List ℕ × ℕ => q.1.getD q.2 0) (encPair (encList encNat) encUnary) encNat).comp (hextA1.prod hj)
      have hbit :=
        ComputableInPolyTime.of_tidy (ComputableTidilyInPolyTime.binary_mod'
          (ComputableInPolyTime.binary_div' haj (ComputableInPolyTime.binary_two_pow.comp hk)).tidy
          (ComputableTidilyInPolyTime.const 2))
      have hcond := (by fun_prop : ComputableInPolyTime (fun x : ℕ => decide (x = 1)) encNat encBool).comp hbit
      have hka0 :=
        (by fun_prop : ComputableInPolyTime (fun q : List (List ℕ) × ℕ => q.1.getD q.2 [])
          (encPair (encList (encList encNat)) encUnary) (encList encNat)).comp (hkskA1.prod hidx)
      have hkaIn :=
        (by fun_prop : ComputableInPolyTime (fun q : List (List ℕ) × ℕ => decide (q.2 < q.1.length))
          (encPair (encList (encList encNat)) encUnary) encBool).comp (hkskA1.prod hidx)
      have hgetD_ite : ∀ (l : List (List ℕ)) (i : ℕ) (d : List ℕ),
          (if i < l.length then l.getD i [] else d) = l.getD i d := fun l i d => by
        by_cases h : i < l.length <;> simp [h]
      simpa only [Function.comp_apply, decide_eq_true_eq, hgetD_ite] using
        ComputableInPolyTime.ite' hcond (ComputableInPolyTime.ite' hkaIn hka0 hzn1) hzn1
    have hrowsB : ComputableInPolyTime
        (fun args : List Bits =>
          let κ := (args.getD 0 []).length
          let n := tfheN κ
          let N := tfheRingN κ
          let W := tfheW κ
          let Q := tfheQ κ
          let bkRows := n * (2 * W)
          let kskRows := N * W
          let ct1 := decodeFixedNatList (n + 1) W (args.getD 3 [])
          let ct2 := decodeFixedNatList (n + 1) W (args.getD 4 [])
          let aTildes := ((List.range n).map fun i => (2 * Q - ct1.getD i 0 % Q - ct2.getD i 0 % Q) % Q).map (modSwitchNat Q N)
          let bTilde := modSwitchNat Q N ((5 * tfheDelta κ + 2 * Q - ct1.getD n 0 % Q - ct2.getD n 0 % Q) % Q)
          let initAcc := (List.replicate N 0, polyRotateList N Q (2 * N - bTilde) (List.replicate N ((Q - tfheDelta κ) % Q)))
          let evkFlat := decodeFixedNatList (2 * bkRows * N + kskRows * (n + 1)) W (args.getD 1 [])
          let bkA := chunkRows bkRows N (evkFlat.take (bkRows * N))
          let rest1 := evkFlat.drop (bkRows * N)
          let bkB := chunkRows bkRows N (rest1.take (bkRows * N))
          let rest2 := rest1.drop (bkRows * N)
          let kskB := (rest2.drop (kskRows * n)).take kskRows
          let br := blindRotateList n N Q W bkA bkB aTildes initAcc
          let ext := sampleExtractList N Q br.1 br.2
          (List.range (N * W)).map fun idx =>
            let j := idx / W
            let k := idx % W
            if (ext.1.getD j 0 / 2 ^ k) % 2 = 1 then [kskB.getD idx 0] else [0])
        encIn (encList (encList encNat)) := by
      refine ComputableInPolyTime.mapWithInput hRksk ?_
      let encR := encPair encIn encUnary
      have hW1 := hW.comp (ComputableInPolyTime.fst encIn encUnary)
      have hextA1 := hextA.comp (ComputableInPolyTime.fst encIn encUnary)
      have hkskB1 := hkskB.comp (ComputableInPolyTime.fst encIn encUnary)
      have hidx : ComputableInPolyTime (fun p : List Bits × ℕ => p.2) encR encUnary := ComputableInPolyTime.snd _ _
      have hj := polyUnaryDiv hidx hW1
      have hk := polyUnaryMod hidx hW1
      have haj :=
        (by fun_prop : ComputableInPolyTime (fun q : List ℕ × ℕ => q.1.getD q.2 0) (encPair (encList encNat) encUnary) encNat).comp (hextA1.prod hj)
      have hbit :=
        ComputableInPolyTime.of_tidy (ComputableTidilyInPolyTime.binary_mod'
          (ComputableInPolyTime.binary_div' haj (ComputableInPolyTime.binary_two_pow.comp hk)).tidy
          (ComputableTidilyInPolyTime.const 2))
      have hcond := (by fun_prop : ComputableInPolyTime (fun x : ℕ => decide (x = 1)) encNat encBool).comp hbit
      have hkb :=
        (by fun_prop : ComputableInPolyTime (fun q : List ℕ × ℕ => q.1.getD q.2 0) (encPair (encList encNat) encUnary) encNat).comp (hkskB1.prod hidx)
      simpa only [Function.comp_apply, decide_eq_true_eq] using ComputableInPolyTime.ite' hcond (polySingleton hkb) (ComputableInPolyTime.const [0])
    have hksA := computableInPolyTime_polySubList hn hQ hzn (computableInPolyTime_polySumList hn hQ hQ_pos hrowsA)
    have hsumB := computableInPolyTime_polySumList (ComputableInPolyTime.const 1) hQ hQ_pos hrowsB
    have hsumB0 :=
      (by fun_prop : ComputableInPolyTime (fun xs : List ℕ => xs.getD 0 0) (encList encNat) encNat).comp hsumB
    have hbMod :=
      ComputableInPolyTime.of_tidy (ComputableTidilyInPolyTime.binary_mod' hextB.tidy hQ.tidy)
    have hksB :=
      ComputableInPolyTime.of_tidy (ComputableTidilyInPolyTime.binary_mod'
        (ComputableInPolyTime.binary_sub' (ComputableInPolyTime.binary_add' hbMod hQ) hsumB0).tidy hQ.tidy)
    convert hksA.prod hksB using 1
    funext args
    exact lweKeySwitchList_eq_polySumList (hQ_pos args) _ _ _ _
  have hks1 := (ComputableInPolyTime.fst (encList encNat) encNat).comp hks
  have hks2 := (ComputableInPolyTime.snd (encList encNat) encNat).comp hks
  exact polySingleton (computableInPolyTime_fixedNatList hW (ComputableInPolyTime.listAppend' hks1 (polySingleton hks2)))

/-! ## 4. Input bounds, compiled `SigabaNeo.Impl`, and exact run lemmas -/

/-- Uniform polynomial upper bound on encoded input length of all four TFHE stages at `κ`. -/
def tfheInputBound (κ : ℕ) : ℕ :=
  10 ^ 7 * (κ + 1) ^ 4

private theorem length_encodeTuple_sum (xs : List Bits) :
    (encodeTuple xs).length = (xs.map fun w => 2 * w.length + 1).sum := by
  induction xs with
  | nil => rfl
  | cons w ws ih =>
    have hc : encodeTuple (w :: ws) = frame w ++ encodeTuple ws := rfl
    rw [hc, List.length_append, ih]
    have hf : ∀ u : List Bool, (frame u).length = 2 * u.length + 1 := fun u => by
      induction u with | nil => rfl | cons _ _ ihu => simp [frame, ihu]; omega
    simp [hf]

private theorem tfheW_le (κ : ℕ) : tfheW κ ≤ 22 * (κ + 1) := by
  unfold tfheW
  have := Nat.size_le.mpr (Nat.lt_two_pow_self (n := κ + 1)); omega

theorem bits_tfhePK_length {κ : ℕ} (pk : TfhePK κ) :
    (bits pk).length = tfhePkRows κ * (tfheN κ + 1) * tfheW κ := by
  have hb : bits pk = fixedNatList (tfheW κ) (pkCoeffs pk) := by
    unfold HasBits.bits; rfl
  rw [hb, length_fixedNatList, pkCoeffs_length]

theorem bits_tfheSK_length {κ : ℕ} (sk : TfheSK κ) : (bits sk).length = tfheN κ := by
  change (List.ofFn sk.s).length = tfheN κ; simp

theorem bits_tfheCT_length {κ : ℕ} (ct : TfheCT κ) : (bits ct).length = (tfheN κ + 1) * tfheW κ := by
  change (fixedNatList (tfheW κ) ((List.ofFn fun i => (ct.a i).val) ++ [ct.b.val])).length = _
  rw [length_fixedNatList, List.length_append, List.length_ofFn, List.length_singleton]

theorem bits_tfheEvk_length {κ : ℕ} (evk : TfheEvk κ) :
    (bits evk).length =
      (2 * (tfheN κ * (2 * tfheW κ)) * tfheRingN κ + tfheRingN κ * tfheW κ * (tfheN κ + 1)) * tfheW κ := by
  have hb : bits evk = fixedNatList (tfheW κ) (evkCoeffs evk) := by
    unfold HasBits.bits; rfl
  rw [hb, length_fixedNatList, evkCoeffs_length]

theorem keyGen_inLen_le (κ : ℕ) :
    (encodeTuple [bits (unary κ)]).length ≤ tfheInputBound κ := by
  rw [length_encodeTuple_sum]
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
    bits_unary, List.length_replicate, tfheInputBound]
  have h1 : κ + 1 ≤ (κ + 1) ^ 4 := Nat.le_self_pow (by decide) _
  omega

theorem enc_inLen_le (κ : ℕ) (pk : TfhePK κ) (μ : Bool) :
    (encodeTuple [bits (unary κ), bits pk, bits μ]).length ≤ tfheInputBound κ := by
  rw [length_encodeTuple_sum]
  have hμ : (bits μ).length = 1 := rfl
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
    bits_unary, List.length_replicate, bits_tfhePK_length, hμ, tfheInputBound]
  have hW : tfheW κ ≤ 22 * (κ + 1) := tfheW_le κ
  have hn1 : tfheN κ + 1 ≤ 2 * (κ + 1) := by unfold tfheN; omega
  have h1 : 1 ≤ κ + 1 := Nat.succ_pos κ
  have hp1 : κ + 1 ≤ (κ + 1) ^ 4 := Nat.le_self_pow (by decide) _
  have hpkRows : tfhePkRows κ ≤ 46 * (κ + 1) ^ 2 := by
    unfold tfhePkRows
    have hmul : (tfheN κ + 1) * tfheW κ ≤ 2 * (κ + 1) * (22 * (κ + 1)) := Nat.mul_le_mul hn1 hW
    have hlin : 2 * κ + 2 ≤ 2 * (κ + 1) ^ 2 := by nlinarith
    nlinarith
  have hpkLen : tfhePkRows κ * (tfheN κ + 1) * tfheW κ ≤ 2024 * (κ + 1) ^ 4 := by
    calc tfhePkRows κ * (tfheN κ + 1) * tfheW κ
        ≤ (46 * (κ + 1) ^ 2) * (2 * (κ + 1)) * (22 * (κ + 1)) :=
          Nat.mul_le_mul (Nat.mul_le_mul hpkRows hn1) hW
      _ = 2024 * (κ + 1) ^ 4 := by ring
  omega

theorem eval_inLen_le (κ : ℕ) (evk : TfheEvk κ) (g : Unit) (ct1 ct2 : TfheCT κ) :
    (encodeTuple [bits (unary κ), bits evk, bits g, bits ct1, bits ct2]).length ≤ tfheInputBound κ := by
  rw [length_encodeTuple_sum]
  have hg : (bits g).length = 0 := rfl
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
    bits_unary, List.length_replicate, bits_tfheEvk_length, bits_tfheCT_length, hg, tfheInputBound]
  have hN : tfheRingN κ ≤ 16 * (κ + 1) := by have := tfheRingN_le κ; omega
  have hW : tfheW κ ≤ 22 * (κ + 1) := tfheW_le κ
  have hn : tfheN κ = κ + 1 := rfl
  have h1 : 1 ≤ κ + 1 := Nat.succ_pos κ
  have hp1 : κ + 1 ≤ (κ + 1) ^ 4 := Nat.le_self_pow (by decide) _
  have hp2 : (κ + 1) ^ 2 ≤ (κ + 1) ^ 4 := Nat.pow_le_pow_right h1 (by decide)
  have hNW : tfheRingN κ * tfheW κ ≤ 352 * (κ + 1) ^ 2 := by
    have := Nat.mul_le_mul hN hW; linarith [show 16 * (κ + 1) * (22 * (κ + 1)) = 352 * (κ + 1) ^ 2 by ring]
  have hct : (tfheN κ + 1) * tfheW κ ≤ 44 * (κ + 1) ^ 2 := by
    have hn2 : tfheN κ + 1 ≤ 2 * (κ + 1) := by omega
    have := Nat.mul_le_mul hn2 hW; linarith [show 2 * (κ + 1) * (22 * (κ + 1)) = 44 * (κ + 1) ^ 2 by ring]
  have hterm1 : 2 * (tfheN κ * (2 * tfheW κ)) * tfheRingN κ ≤ 1408 * (κ + 1) ^ 3 := by
    have h2 : 2 * (tfheN κ * (2 * tfheW κ)) * tfheRingN κ = 4 * tfheN κ * (tfheRingN κ * tfheW κ) := by ring
    rw [h2, hn]
    calc 4 * (κ + 1) * (tfheRingN κ * tfheW κ)
        ≤ 4 * (κ + 1) * (352 * (κ + 1) ^ 2) := Nat.mul_le_mul_left _ hNW
      _ = 1408 * (κ + 1) ^ 3 := by ring
  have hterm2 : tfheRingN κ * tfheW κ * (tfheN κ + 1) ≤ 704 * (κ + 1) ^ 3 := by
    have hn2 : tfheN κ + 1 ≤ 2 * (κ + 1) := by omega
    calc tfheRingN κ * tfheW κ * (tfheN κ + 1)
        ≤ 352 * (κ + 1) ^ 2 * (2 * (κ + 1)) := Nat.mul_le_mul hNW hn2
      _ = 704 * (κ + 1) ^ 3 := by ring
  have hevk : (2 * (tfheN κ * (2 * tfheW κ)) * tfheRingN κ + tfheRingN κ * tfheW κ * (tfheN κ + 1)) * tfheW κ ≤
      46464 * (κ + 1) ^ 4 := by
    have hsum : 2 * (tfheN κ * (2 * tfheW κ)) * tfheRingN κ + tfheRingN κ * tfheW κ * (tfheN κ + 1) ≤
        2112 * (κ + 1) ^ 3 := by omega
    calc _ ≤ 2112 * (κ + 1) ^ 3 * (22 * (κ + 1)) := Nat.mul_le_mul hsum hW
      _ = 46464 * (κ + 1) ^ 4 := by ring
  omega

theorem dec_inLen_le (κ : ℕ) (sk : TfheSK κ) (ct : TfheCT κ) :
    (encodeTuple [bits (unary κ), bits sk, bits ct]).length ≤ tfheInputBound κ := by
  rw [length_encodeTuple_sum]
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
    bits_unary, List.length_replicate, bits_tfheSK_length, bits_tfheCT_length, tfheInputBound]
  have hW := tfheW_le κ
  have h1 : 1 ≤ κ + 1 := Nat.succ_pos κ
  have hp1 : κ + 1 ≤ (κ + 1) ^ 4 := Nat.le_self_pow (by decide) _
  have hp2 : (κ + 1) ^ 2 ≤ (κ + 1) ^ 4 := Nat.pow_le_pow_right h1 (by decide)
  have hct : (tfheN κ + 1) * tfheW κ ≤ 44 * (κ + 1) ^ 2 := by
    have hn2 : tfheN κ + 1 ≤ 2 * (κ + 1) := by unfold tfheN; omega
    have := Nat.mul_le_mul hn2 hW; linarith [show 2 * (κ + 1) * (22 * (κ + 1)) = 44 * (κ + 1) ^ 2 by ring]
  have hn : tfheN κ = κ + 1 := rfl
  omega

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

/-- Tight polynomial clock schedule dominating `c * (tfheInputBound κ + 1)^e` of exact degree `4 * e + 1`. -/
def tfheClock (c e κ : ℕ) : ℕ :=
  c * (tfheInputBound κ + 1) ^ e + (κ + 1) ^ (4 * e + 1)

theorem tfheClock_ge {c e κ L : ℕ} (hL : L ≤ tfheInputBound κ) :
    c * (L + 1) ^ e ≤ tfheClock c e κ := by
  unfold tfheClock
  exact le_trans (Nat.mul_le_mul_left c (Nat.pow_le_pow_left (Nat.add_le_add_right hL 1) e))
    (Nat.le_add_right _ _)

noncomputable def tfheMachine (κ : ℕ) : PublicKeyFHE.Alg → Machine 0
  | .KeyGen => Machine.ofPTM keyGenPkg.ptm (tfheClock keyGenPkg.c keyGenPkg.e κ)
  | .Enc    => Machine.ofPTM encPkg.ptm    (tfheClock encPkg.c    encPkg.e    κ)
  | .Eval   => Machine.ofPTM evalPkg.ptm   (tfheClock evalPkg.c   evalPkg.e   κ)
  | .Dec    => Machine.ofPTM decPkg.ptm    (tfheClock decPkg.c    decPkg.e    κ)

/-- The public-key bootstrapped CGGI TFHE `SigabaNeo.Impl` family. -/
noncomputable def tfheImpl (κ : ℕ) : Impl PublicKeyFHE.sig 0 where
  machine := tfheMachine κ
  deterministic a hdet := by
    cases a
    · simp [PublicKeyFHE.sig] at hdet
    · simp [PublicKeyFHE.sig] at hdet
    · exact evalPkg.det _
    · exact decPkg.det _

/-- Stage compiler connecting the TFHE `LatticeIR + tfhe.blind_rotation` design to `tfheImpl`. -/
noncomputable def irCompiler :
    StageCompiler (spec := tfheOpSpec) (stageIn := stageIn) (stageOut := stageOut)
      PublicKeyFHE.sig 0 where
  compileDesign _design _opTM := tfheImpl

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

/-- Coefficient-major KSK row selection and modular accumulation consuming the digit-major
`bitDecompPoly N W aExt` output of `opcode .gadgetDecompose`: row `r = j * W + k` is included iff
digit `k = r % W` of coefficient `j = r / W` equals `1`. -/
def rowSelectSumFn (n q N W : ℕ) (kskRows digits : List (List ℕ)) : List ℕ :=
  polySumList n q
    ((List.range (N * W)).map fun r =>
      if (digits.getD (r % W) []).getD (r / W) 0 == 1 then kskRows.getD r [] else [])

theorem rowSelectSumFn_bitDecompPoly (n q N W : ℕ) (kskRows : List (List ℕ)) (aExt : List ℕ) :
    rowSelectSumFn n q N W kskRows (bitDecompPoly N W aExt) =
      polySumList n q
        ((List.range (N * W)).map fun idx =>
          let j := idx / W
          let k := idx % W
          if (aExt.getD j 0 / 2 ^ k) % 2 = 1 then kskRows.getD idx [] else []) := by
  unfold rowSelectSumFn bitDecompPoly
  congr 1
  apply List.map_congr_left
  intro idx hidx
  rw [List.mem_range] at hidx
  have hW : 0 < W := by
    by_contra h
    have h0 : W = 0 := by omega
    subst h0
    simp at hidx
  have hk : idx % W < W := Nat.mod_lt idx hW
  have hj : idx / W < N := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
  have h1 : (((List.range W).map fun k =>
      (List.range N).map fun j => (aExt.getD j 0 / 2 ^ k) % 2).getD (idx % W) []) =
      (List.range N).map fun j => (aExt.getD j 0 / 2 ^ (idx % W)) % 2 := by
    rw [List.getD_eq_getElem _ _ (by simp [hk])]
    simp
  have h2 : (((List.range N).map fun j => (aExt.getD j 0 / 2 ^ (idx % W)) % 2).getD (idx / W) 0) =
      (aExt.getD (idx / W) 0 / 2 ^ (idx % W)) % 2 := by
    rw [List.getD_eq_getElem _ _ (by simp [hj])]
    simp
  rw [h1, h2]
  simp only [beq_iff_eq]

/-- Regression check matching `lweKeySwitchList` coefficient-major row order (`idx = j * W + k`):
for `N = W = 2`, `aExt = [2, 0]`, digit `k = 1` of coeff `j = 0` selects KSK row `0 * 2 + 1 = 1`. -/
theorem rowSelectSumFn_bitDecompPoly_example :
    rowSelectSumFn 2 16 2 2 [[1, 0], [2, 0], [4, 0], [8, 0]] (bitDecompPoly 2 2 [2, 0]) =
      [2, 0] := by decide

noncomputable section

private abbrev vec := encList encNat
private abbrev dims := encPair encUnary encUnary
private abbrev binaryArgs := encPair dims (encPair vec vec)

def opcode : TfheOp → Kernel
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
  | .uniformIntervalSample => rand encUnary encBits (fun n => n) (fun x => x.2)
      (by fun_prop) (by fun_prop)
  | .matrixNegate => det (encPair (encPair encUnary encNat) vec) vec
      (fun x => polySubList x.1.1 x.1.2 [] x.2) (by fun_prop)
  | .gadgetDecompose => det (encPair dims vec) (encList vec)
      (fun x => bitDecompPoly x.1.1 x.1.2 x.2) (by apply polyBitDecompPoly <;> fun_prop)
  | .modulusSwitch =>
      let encArg := encPair (encPair encNat encUnary) vec
      det encArg (encList encUnary)
        (fun x => x.2.map (modSwitchNat x.1.1 x.1.2))
        (by
          refine ComputableInPolyTime.mapWithInput (by fun_prop) ?_
          exact computableInPolyTime_modSwitchNat
            (by fun_prop) (by fun_prop) (ComputableInPolyTime.snd encArg encNat))
  | .innerProduct =>
      let encArg := encPair dims (encPair vec encBits)
      det encArg encNat
        (fun x => lweDotList x.1.1 (2 ^ x.1.2) x.2.1 x.2.2)
        (by
          apply computableInPolyTime_lweDotList
          · fun_prop
          · exact ComputableInPolyTime.binary_two_pow.comp (by fun_prop)
          · intro; positivity
          all_goals fun_prop)
  | .batchInnerProduct =>
      let encArg := encPair dims (encPair (encList vec) encBits)
      det encArg vec
        (fun x => x.2.1.map (fun a => lweDotList x.1.1 (2 ^ x.1.2) a x.2.2))
        (by
          refine ComputableInPolyTime.mapWithInput (by fun_prop) ?_
          apply computableInPolyTime_lweDotList
          · fun_prop
          · exact ComputableInPolyTime.binary_two_pow.comp (by fun_prop)
          · intro; positivity
          · exact ComputableInPolyTime.snd encArg vec
          · fun_prop)
  | .rowSelectSum =>
      let encArg := encPair (encPair dims dims) (encPair (encList vec) (encList vec))
      det encArg vec
        (fun x => rowSelectSumFn x.1.1.1 (2 ^ x.1.1.2) x.1.2.1 x.1.2.2 x.2.1 x.2.2)
        (by
          unfold rowSelectSumFn
          have hN : ComputableInPolyTime (fun x : ((ℕ × ℕ) × (ℕ × ℕ)) × (List (List ℕ) × List (List ℕ)) => x.1.1.1) encArg encUnary := by fun_prop
          have hQ : ComputableInPolyTime (fun x : ((ℕ × ℕ) × (ℕ × ℕ)) × (List (List ℕ) × List (List ℕ)) => 2 ^ x.1.1.2) encArg encNat :=
            ComputableInPolyTime.binary_two_pow.comp (by fun_prop)
          have hNW : ComputableInPolyTime (fun x : ((ℕ × ℕ) × (ℕ × ℕ)) × (List (List ℕ) × List (List ℕ)) => x.1.2.1 * x.1.2.2) encArg encUnary := by fun_prop
          have hR : ComputableInPolyTime (fun x : ((ℕ × ℕ) × (ℕ × ℕ)) × (List (List ℕ) × List (List ℕ)) => List.range (x.1.2.1 * x.1.2.2)) encArg (encList encUnary) := by fun_prop
          have hrows : ComputableInPolyTime
              (fun x : ((ℕ × ℕ) × (ℕ × ℕ)) × (List (List ℕ) × List (List ℕ)) =>
                (List.range (x.1.2.1 * x.1.2.2)).map fun r =>
                  if (x.2.2.getD (r % x.1.2.2) []).getD (r / x.1.2.2) 0 == 1 then x.2.1.getD r [] else [])
              encArg (encList vec) := by
            refine ComputableInPolyTime.mapWithInput hR ?_
            have hcond : ComputableInPolyTime
                (fun p : (((ℕ × ℕ) × (ℕ × ℕ)) × (List (List ℕ) × List (List ℕ))) × ℕ =>
                  ((p.1.2.2.getD (p.2 % p.1.1.2.2) []).getD (p.2 / p.1.1.2.2) 0 == 1))
                (encPair encArg encUnary) encBool := by fun_prop
            exact ComputableInPolyTime.ite' hcond (by fun_prop) (ComputableInPolyTime.const [])
          exact computableInPolyTime_polySumList hN hQ (fun _ => by positivity) hrows)
  | .multiplyMonomial => det (encPair (encPair encUnary encNat) (encPair encUnary vec)) vec
      (fun x => polyRotateList x.1.1 x.1.2 x.2.1 x.2.2) (by fun_prop)
  | .extractCoefficient => det (encPair encUnary vec) encNat
      (fun x => x.2.getD x.1 0) (by fun_prop)
  | .liftToConstPoly => det encNat vec (fun x => [x]) (by apply polySingleton; fun_prop)
  | .thresholdDecode => det (encPair encNat encNat) encBool
      (fun x => decide (x.1 < x.2)) (by fun_prop)
  | .packPolyCoeffs => det (encPair encBool (encPair encNat encNat)) encNat
      (fun x => if x.1 then x.2.1 else x.2.2) (by apply ComputableInPolyTime.ite' <;> fun_prop)
  | .transpose => det (encPair (encPair encUnary encNat) vec) vec
      (fun x => (sampleExtractList x.1.1 x.1.2 x.2 []).1) (by
        apply (ComputableInPolyTime.fst vec encNat).comp
        apply computableInPolyTime_sampleExtractList <;> fun_prop)
  | .slice => det (encPair encUnary vec) vec (fun x => x.2.take x.1)
      (by apply polyListTake <;> fun_prop)
  | .blindRotation => det (encList encBits) (encPair vec vec)
      rotationFn polyRotationFn
  | _ => det encBits encBits (fun _ => []) (ComputableInPolyTime.const [])

/-- The unreferenced opcodes use an empty response. -/
def opTable (o : TfheOp) : ℕ → Machine 0 := (opcode o).machine

theorem opTable_spec (o : TfheOp) (n : ℕ) (x : (opcode o).Input)
    (h : ((opcode o).encode x).length ≤ n) :
    (opTable o n).run ((opcode o).encode x) = (opcode o).law x :=
  (opcode o).run n x h

end

/-- Stage 1 submission bridge returning the independently verified monolithic TFHE TM family
`tfheImpl`. Structural graph compilation lives in `LatticeIR.Compiler`; end-to-end
whole-schedule refinement between `design` + `opTable` and `tfheImpl` is deferred to Stage 2. -/
noncomputable def compiledImpl : ℕ → Impl PublicKeyFHE.sig 0 :=
  LatticeIR.compileWith design irCompiler opTable

theorem compiledImpl_eq : compiledImpl = tfheImpl := rfl

theorem tfheImpl_run_keyGen (κ : ℕ) :
    (tfheImpl κ).run .KeyGen (bits (unary κ)) [] =
      (BitString.uniformList (keyGenCoins κ)).map
        (fun r => keyGenFn [bits (unary κ)] r) := by
  simp only [Impl.run, tfheImpl, tfheMachine]
  have hrun := keyGenPkg.run_eq (tfheClock keyGenPkg.c keyGenPkg.e κ) [bits (unary κ)]
    (tfheClock_ge (keyGen_inLen_le κ))
  have hlen : ([bits (unary κ)].getD 0 []).length = κ := by simp [bits_unary]
  rw [hlen] at hrun
  rw [hrun, PMF.map_comp]
  congr 1; funext r
  have h2 : (PublicKeyFHE.sig .KeyGen).outputs.length = (keyGenFn [bits (unary κ)] r).length := by
    simp only [PublicKeyFHE.sig, keyGenFn, List.length_cons, List.length_nil]
  rw [Function.comp_apply, h2, decodeTuple_encodeTuple]

theorem tfheImpl_run_enc (κ : ℕ) (pk : TfhePK κ) (μ : Bool) :
    (tfheImpl κ).run .Enc (bits (unary κ)) [bits pk, bits μ] =
      (BitString.uniformList (encCoins κ)).map
        (fun r => encFn [bits (unary κ), bits pk, bits μ] r) := by
  simp only [Impl.run, tfheImpl, tfheMachine]
  have hrun := encPkg.run_eq (tfheClock encPkg.c encPkg.e κ) [bits (unary κ), bits pk, bits μ]
    (tfheClock_ge (enc_inLen_le κ pk μ))
  have hlen : ([bits (unary κ), bits pk, bits μ].getD 0 []).length = κ := by simp [bits_unary]
  rw [hlen] at hrun
  rw [hrun, PMF.map_comp]
  congr 1; funext r
  have h1 : (PublicKeyFHE.sig .Enc).outputs.length = (encFn [bits (unary κ), bits pk, bits μ] r).length := rfl
  rw [Function.comp_apply, h1, decodeTuple_encodeTuple]

theorem tfheImpl_run_eval (κ : ℕ) (evk : TfheEvk κ) (g : Unit) (ct1 ct2 : TfheCT κ) :
    (tfheImpl κ).run .Eval (bits (unary κ)) [bits evk, bits g, bits ct1, bits ct2] =
      PMF.pure (evalFn [bits (unary κ), bits evk, bits g, bits ct1, bits ct2]) := by
  simp only [Impl.run, tfheImpl, tfheMachine]
  have hrun := evalPkg.run_eq (tfheClock evalPkg.c evalPkg.e κ)
    [bits (unary κ), bits evk, bits g, bits ct1, bits ct2]
    (tfheClock_ge (eval_inLen_le κ evk g ct1 ct2))
  rw [hrun, PMF.pure_map]
  have h1 : (PublicKeyFHE.sig .Eval).outputs.length =
      (evalFn [bits (unary κ), bits evk, bits g, bits ct1, bits ct2]).length := rfl
  rw [h1, decodeTuple_encodeTuple]

theorem tfheImpl_run_dec (κ : ℕ) (sk : TfheSK κ) (ct : TfheCT κ) :
    (tfheImpl κ).run .Dec (bits (unary κ)) [bits sk, bits ct] =
      PMF.pure (decFn [bits (unary κ), bits sk, bits ct]) := by
  simp only [Impl.run, tfheImpl, tfheMachine]
  have hrun := decPkg.run_eq (tfheClock decPkg.c decPkg.e κ)
    [bits (unary κ), bits sk, bits ct]
    (tfheClock_ge (dec_inLen_le κ sk ct))
  rw [hrun, PMF.pure_map]
  have h1 : (PublicKeyFHE.sig .Dec).outputs.length =
      (decFn [bits (unary κ), bits sk, bits ct]).length := rfl
  rw [h1, decodeTuple_encodeTuple]

end Tfhe
