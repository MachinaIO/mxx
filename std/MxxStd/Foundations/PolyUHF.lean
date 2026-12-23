import MxxStd.Foundations.PolyUHF.Machine
import MxxStd.Machines.ExecutionWords
import MxxStd.Lattices.ProgAlgo.Mersenne.Residue
import MxxStd.Machines.Prog.AbsBound
import Mathlib.NumberTheory.LucasLehmer

/-!
# Polynomial universal and pairwise unpredictable hashing

The two problems fill the parameter slot of `EpsUHF` and `EpsPUF` with growing
families. At every positive index κ, a digest and a message block are each one
element of GF(2^κ). Messages have zero to κ whole blocks. At index zero we
use GF(2) and admit only the empty message.

`Binary.hashIs` connects the compiled machines to the field operations.
`Binary.eps_negligible` proves the bounds used by the games are negligible.
`Binary.tight_cost` accounts for the full parameter encoding and the machine
description. Neither submission needs a hardness assumption or an oracle.
-/

namespace SigabaNeo.Foundations.PolyUHF

sigaba problem UniversalHash : EpsUHF where
  p := Binary.params false
  implementation := ?
  cost H := ?

private theorem universal_props (I : ℕ → OracleImpl Oracle.none.ops) :
    UniversalHash.prop .DigestWellFormed Oracle.none (Binary.impl EpsUHF.sig false) I ∧
    UniversalHash.prop .Universal Oracle.none (Binary.impl EpsUHF.sig false) I := by
  have h := Binary.hashIs (sig := EpsUHF.sig) EpsUHF.Alg.H rfl false
  constructor
  · intro κ
    exact UHF.wellFormed_game (h κ) (fun t ↦ t.length ≠ Binary.width κ)
      (fun k m _ _ bad ↦ bad (Binary.hash_length _ _ _)) _ rfl
  · intro κ
    rw [Binary.eps_real, Bool.toNat_false, Nat.add_zero]
    exact UHF.universal_game (h κ) κ
      (fun _ _ hm hn hne ↦ Binary.collisions (n := Binary.width κ) (ℓ := κ) hm hn hne) _ rfl

sigaba submission PolynomialHash : UniversalHash where
  implementation := Binary.impl EpsUHF.sig false
  cost
    H := growth(κ ^ 6)
  DigestWellFormed assumes nothing
  Universal assumes nothing
  proof
    DigestWellFormed := fun _ I _ ↦ (universal_props I).1
    Universal := fun _ I _ ↦ (universal_props I).2
    cost H := Binary.tight_cost false

sigaba problem PairwiseHash : EpsPUF where
  p := Binary.params true
  implementation := ?
  cost H := ?

private theorem pairwise_props (I : ℕ → OracleImpl Oracle.none.ops) :
    PairwiseHash.prop .DigestWellFormed Oracle.none (Binary.impl EpsPUF.sig true) I ∧
    PairwiseHash.prop .PairwiseUnpredictable Oracle.none (Binary.impl EpsPUF.sig true) I := by
  have h := Binary.hashIs (sig := EpsPUF.sig) EpsPUF.Alg.H rfl true
  constructor
  · intro κ
    exact UHF.wellFormed_game (h κ) (fun t ↦ t.length ≠ Binary.width κ)
      (fun k m _ _ bad ↦ bad (Binary.hash_length _ _ _)) _ rfl
  · intro κ
    have he : ((Binary.params true κ).eps : ℝ) =
        ((2 ^ Binary.width κ * (κ + 1) : ℕ) : ℝ) / 2 ^ (2 * Binary.width κ) := by
      rw [Binary.eps_real, Bool.toNat_true, two_mul, pow_add]
      push_cast
      field_simp
    rw [he]
    exact UHF.puf_game (h κ) (2 ^ Binary.width κ * (κ + 1))
      (fun _ hm f ↦ Binary.predictions (n := Binary.width κ) (ℓ := κ) hm f) _ rfl

sigaba submission PolynomialPUF : PairwiseHash where
  implementation := Binary.impl EpsPUF.sig true
  cost
    H := growth(κ ^ 6)
  DigestWellFormed assumes nothing
  PairwiseUnpredictable assumes nothing
  proof
    DigestWellFormed := fun _ I _ ↦ (pairwise_props I).1
    PairwiseUnpredictable := fun _ I _ ↦ (pairwise_props I).2
    cost H := Binary.tight_cost true

/-!
## Reusable implementations modulo a Mersenne prime

Boneh–Shoup (v0.6): `H_poly` of Section 7.2.1 ((7.3), Lemma 7.2, p. 256), an `ε`-UHF, and
`H'_xpoly` of Section 7.6.2 ((7.33), Lemma 7.11, p. 276), an `ε`-PUF, as explicit machines with an
explicit cost, implementing the primitives `EpsUHF` and `EpsPUF` of `SigabaNeoStd.Foundations.UHF`. The
mathematics (the hash functions on words and the counting bounds) is in
`SigabaNeoStd.Foundations.PolyHash`. The generic theorems `epsUHF_spec` and
`epsPUF_spec` remain available for a fixed choice of modulus and block count.

**Field.** `Z_q` with `q = 2^K − 1` a Mersenne prime (hypothesis of the two theorems;
`prime_mersenne127`: `K = 127` qualifies). A residue is a `K`-bit word read by `decM K`
(`val w mod q`); the machine computes with the one's-complement arithmetic of the library
(`addMW`: addition with end-around carry, `mulMW`: shift-and-add multiplication), on which every
`K`-bit word is a residue, and outputs the canonical word `encM K` of the result.

**Parameters.** `uhfParams K ℓ`: keys `{0,1}^K`, messages of `v · (K − 1)` bits for `0 ≤ v ≤ ℓ`
(`v` blocks of `K − 1` bits, each read as a residue below `2^{K−1} < q`), digests `{0,1}^K`,
`ε = (ℓ + 1)/2^K`. `pufParams K ℓ`: the same with keys `{0,1}^{2K}` (`k₁ ++ k₂`) and
`ε = (ℓ + 3)/2^K`. The book's `ε` are `ℓ/q` and `(ℓ + 1)/q` for keys uniform in `Z_q`; the key
space is `{0,1}^K` here and the residue `0` has two words, which costs `1/2^K` (UHF) and `2/2^K`
(PUF) (see `SigabaNeoStd.Foundations.PolyHash`).

**Machine** (`hashMachine puf n`, `puf = false`: `H_poly`, `puf = true`: `H'_xpoly`): the framed
tape program `hashProg puf` on 31 tapes, compiled by `FramedKit.machineC` with the clock `clock puf n`.
On `encodeTuple [pw, k, m]` it

1. reads `pw` (and drops it), `k` and `m` with the frame reader `unfrP` (`read_run`);
2. (`puf`) splits the `2K`-bit key into `k₁ = k.take K` and `k₂ = k.drop K` (`splitP_run`: a
   loop dropping two bits of a copy of `k` and one of `k₂` per round, then `k₁` by a digitwise
   copy into a `K`-bit template);
3. builds the templates `0^K`, `1^{K−1}` and the block mask `1^{K−1}0` (`initP_run`) and
   `t = 1` (`oneP_run`);
4. **Horner's rule** (`loopP_run`, `stepP_run`, `stepA_iter`): for each block `a` of `K − 1` bits
   of `m`, `t ← t · k + a` (`mulMB`, `addMP` of the library; the block is `m` masked by
   `1^{K−1}0`, then `K − 1` bits of `m` are dropped);
5. (`puf`) `t ← t · k₁ + k₂` (`epiP_true_run`);
6. replaces the all-ones word (the second word of `0`) by `0^K` (`canonP_run`, `canonW_eq`), so
   that the output is `encM K t`;
7. frames `t` (`frP`).

`hashProg_run_uhf`, `hashProg_run_puf`: the output tape holds `encodeTuple [hashW K k m]`,
`encodeTuple [pufW K k m]`. `hash_uhf`, `hash_puf`: `H(k, m)` of the implementations is the point
mass at `hashW K k m`, `pufW K k m` for keys of the right length and messages.

**Registry.** No assumption: the submissions have no premises.

**Cost.** Steps 2–6 are certified by the library's abstract interpreter (`check`, by kernel
evaluation; every tape bounded by the top size `M`, so each loop is charged `M` rounds): `preP`
takes at most `(2M + 3)(6M + 19)` steps (`H'_xpoly`; `7 (2M + 3)` for `H_poly`) and `mainP` at most
`(2M + 3)(22M³ + 90M² + 116M + 50)` (`H'_xpoly`; `(2M + 3)(22M³ + 68M² + 51M + 8)` for `H_poly`).
With `n` the input length (`inLen p L = 2|pw| + 2·keyLen + 2L + 3`, `L = ℓ(K − 1)`) and
`M = 8n + 1`, `clock puf n = (2n + 2) + bodyT puf n + (2(3(8n + 1) + 1) + 2)` (`bodyT`: the frame
readers, the steps above, the framer), a polynomial of degree 4 in `n`. The description length
is `descLenP false = 6 · 10885 · 3^31 · 142` and `descLenP true = 6 · 19848 · 3^31 · 143`
(`hashProg` has 10881, 19844 states). The cost of each implementation is exactly
`N puf p L = clock puf (inLen p L) + descLenP puf` (`hashMachine_cost` and `Trace.full_machineC`).
The uniform bound charges every loop the top size. Horner's rule itself takes `O(ℓ K²)` sweeps.
-/

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Tape.Sym SigabaNeo.Lattices.Algo
open scoped Prog

/-! ### Digit operations -/
/-- Digitwise copy of the second operand (a missing digit reads `0`). -/
def takeYOp : DigitOp := fun _ y c => (y, c)
/-- Digitwise AND. -/
def andOp : DigitOp := fun x y c => (x && y, c)
/-- Every digit `1`. -/
def onesOp : DigitOp := fun _ _ c => (true, c)
/-- Digit `i`: some digit `j ≥ i` of the word is `0` (the carry runs from the last digit). -/
def zseenOp : DigitOp := fun x _ c => (c || !x, c || !x)

theorem carryOp_onesOp (xs ys : List Bool) : (carryOp onesOp xs ys).2 = List.replicate xs.length true := by
  induction xs generalizing ys with
  | nil => rfl
  | cons x xs ih => simp [carryOp, onesOp, ih, List.replicate_succ]

theorem carryOp_takeYOp (xs ys : List Bool) :
    (carryOp takeYOp xs ys).2 = ys.take xs.length ++ List.replicate (xs.length - ys.length) false := by
  induction xs generalizing ys with
  | nil => simp
  | cons x xs ih =>
    cases ys with
    | nil => simp [carryOp, takeYOp, ih, List.replicate_succ]
    | cons y ys => simp [carryOp, takeYOp, ih]

theorem carryOp_andOp_mask (ys : List Bool) : ∀ n, n ≤ ys.length →
    (carryOp andOp (List.replicate n true ++ [false]) ys).2 = ys.take n ++ [false] := by
  induction ys with
  | nil => intro n hn; cases n with
    | zero => simp [carryOp, andOp]
    | succ n => simp at hn
  | cons y ys ih => intro n hn; cases n with
    | zero => simp [carryOp, andOp]
    | succ n => simp [carryOp, andOp, List.replicate_succ] at hn ⊢; exact ih n hn

theorem carryOp_zseenOp_fst (xs ys : List Bool) : (carryOp zseenOp xs ys).1 = xs.any (fun b => !b) := by
  induction xs generalizing ys with
  | nil => rfl
  | cons x xs ih => simp [carryOp, zseenOp, ih, Bool.or_comm]

theorem hd_carryOp_zseenOp (xs : List Bool) : hd (carryOp zseenOp xs xs).2 = xs.any (fun b => !b) := by
  cases xs with
  | nil => rfl
  | cons x xs => simp [carryOp, zseenOp, hd, carryOp_zseenOp_fst, Bool.or_comm]



/-! ### The tape programs -/

/-- Drop the first bit of a tape. -/
def tl (i : Fin 31) : Prog 31 := prim (.tail i)
/-- A digitwise primitive. -/
def car (f : DigitOp) (i j : Fin 31) : Prog 31 := prim (.carry f i j)

/-- The tapes of `mulMB`: `t2 := t · key`. -/
def uMul : Fin 18 → Fin 31 := ![10, 1, 2, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
/-- The tapes of `addMP`: `t2 := t + blk`. -/
def uAdd : Fin 12 → Fin 31 := ![10, 1, 9, 16, 17, 18, 19, 20, 21, 22, 23, 24]
/-- The tapes of `addMP`: `t2 := t + k2`. -/
def uAdd2 : Fin 12 → Fin 31 := ![10, 1, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24]
theorem uMul_inj : Function.Injective uMul := by decide
theorem uAdd_inj : Function.Injective uAdd := by decide
theorem uAdd2_inj : Function.Injective uAdd2 := by decide

/-- Split the key `k` (tape `2`, `2K` bits) into `k.take K` (tape `2`) and `k.drop K` (tape `14`). -/
def splitP : Prog 31 :=
  cp 14 2 ⨾ cp 15 2 ⨾ forN 12 2 (ifBlank 15 (nop 15) (tl 15 ⨾ tl 15 ⨾ tl 14)) ⨾ clr 15 ⨾
  cp 6 14 ⨾ setZero 6 ⨾ cp 10 6 ⨾ car takeYOp 10 2 ⨾ cp 2 10 ⨾ clr 10 ⨾ clr 6
/-- The templates `0^K` (tape `6`), `1^{K−1}0` (tape `7`), `1^{K−1}` (tape `8`). -/
def initP : Prog 31 := cp 6 2 ⨾ setZero 6 ⨾ cp 8 2 ⨾ car onesOp 8 8 ⨾ tl 8 ⨾ cp 7 6 ⨾ car takeYOp 7 8
/-- The preparation: (`puf`) split the key, then the templates. -/
def preP (puf : Bool) : Prog 31 := if puf then splitP ⨾ initP else initP
/-- `t := 1` (tape `1`, the word `1 0^{K−1}`). -/
def oneP : Prog 31 := cp 1 6 ⨾ tl 1 ⨾ prim (.cons 1 true)
/-- One Horner step: `t := t · k + a`, `a` the next block of `K − 1` bits of the message. -/
def stepP : Prog 31 :=
  map uMul mulMB ⨾ cp 1 10 ⨾ clr 10 ⨾ cp 9 7 ⨾ car andOp 9 3 ⨾ forN 12 8 (tl 3) ⨾
  map uAdd addMP ⨾ cp 1 10 ⨾ clr 10 ⨾ clr 9
/-- Horner's rule: `|m|` rounds, each a step while the message is not consumed. -/
def loopP : Prog 31 := forN 11 3 (ifBlank 3 (nop 3) stepP)
/-- The epilogue: (`puf`) `t := t · k₁ + k₂`. -/
def epiP (puf : Bool) : Prog 31 :=
  if puf then map uMul mulMB ⨾ cp 1 10 ⨾ clr 10 ⨾ map uAdd2 addMP ⨾ cp 1 10 ⨾ clr 10 else nop 1
/-- Canonicalize `t`: the all-ones word becomes `0^K`. -/
def canonP : Prog 31 := cp 13 1 ⨾ car zseenOp 13 13 ⨾ ifBit 13 (nop 1) (setZero 1) ⨾ clr 13
/-- Horner's rule, the epilogue, the canonicalization. -/
def mainP (puf : Bool) : Prog 31 := loopP ⨾ epiP puf ⨾ canonP

/-! ### Stores -/

/-- The tapes the program uses (all others blank): `t` 1, `key` 2, `ms` 3, `z` 6, `mask` 7,
`tb` 8, `blk` 9, `t2` 10, `cnt` 11, `c` 12, `w` 13, `k2` 14, `e` 15. -/
structure Regs where
  t : List Bool
  key : List Bool
  ms : List Bool
  z : List Bool
  mask : List Bool
  tb : List Bool
  blk : List Bool
  t2 : List Bool
  cnt : List Bool
  c : List Bool
  w : List Bool
  k2 : List Bool
  e : List Bool

/-- The store of the registers. -/
def Regs.st (r : Regs) : Store 31 := fun i =>
  match i.val with
  | 1 => r.t | 2 => r.key | 3 => r.ms | 6 => r.z | 7 => r.mask | 8 => r.tb | 9 => r.blk
  | 10 => r.t2 | 11 => r.cnt | 12 => r.c | 13 => r.w | 14 => r.k2 | 15 => r.e | _ => []

/-- The registers holding a key, a message and a second key. -/
def Regs.start (key ms k2 : List Bool) : Regs :=
  ⟨[], key, ms, [], [], [], [], [], [], [], [], k2, []⟩

/-- The registers of the Horner loop: accumulator `t`, remaining message `ms`. -/
def Regs.horner (t key ms : List Bool) (K : ℕ) (k2 : List Bool) : Regs :=
  ⟨t, key, ms, List.replicate K false, List.replicate (K - 1) true ++ [false],
    List.replicate (K - 1) true, [], [], [], [], [], k2, []⟩

theorem initP_run (key ms k2 : List Bool) (K : ℕ) (hK : key.length = K) (hK1 : 1 ≤ K) :
    run initP (Regs.start key ms k2).st = (Regs.horner [] key ms K k2).st := by
  have h1 : K - (K - 1) = 1 := by omega
  simp only [initP, run_seq, run_setZero, tl, car, run_prim, Prim.apply]
  funext i
  fin_cases i <;> simp [Regs.st, Regs.start, Regs.horner, carryOp_onesOp, carryOp_takeYOp, hK, h1]

/-- One round of the halving loop: drop two bits of the counter word `e`, one of `k₂`. -/
def halfStep : List Bool × List Bool → List Bool × List Bool
  | (e, k2) => if e = [] then (e, k2) else (e.tail.tail, k2.tail)

theorem halfStep_iter : ∀ (j : ℕ) (e k2 : List Bool), e.length = 2 * j → ∀ n, j ≤ n →
    halfStep^[n] (e, k2) = ([], k2.drop j)
  | 0, e, k2, he, n, _ => by
    rw [mul_zero, List.length_eq_zero_iff] at he
    subst he
    rw [List.drop_zero]
    exact Function.iterate_fixed (by simp [halfStep]) n
  | j + 1, e, k2, he, n, hn => by
    obtain ⟨n, rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
    rw [Function.iterate_succ_apply]
    have hne : e ≠ [] := by intro h; rw [h] at he; simp at he
    rw [show halfStep (e, k2) = (e.tail.tail, k2.tail) by simp [halfStep, hne],
      halfStep_iter j e.tail.tail k2.tail (by simp; omega) n (by omega), List.drop_tail]

theorem splitP_run (key ms : List Bool) (K : ℕ) (hK : key.length = 2 * K) :
    run splitP (Regs.start key ms []).st = (Regs.start (key.take K) ms (key.drop K)).st := by
  let G : List Bool × List Bool → Store 31 := fun a =>
    Regs.st ⟨[], key, ms, [], [], [], [], [], [], [], [], a.2, a.1⟩
  have hstep : ∀ a w, run (ifBlank 15 (nop 15) (tl 15 ⨾ tl 15 ⨾ tl 14))
      (Function.update (G a) 12 w) = Function.update (G (halfStep a)) 12 w := by
    rintro ⟨e, k2⟩ w
    by_cases he : e = []
    · subst he
      rw [run_ifBlank, if_pos (by simp [G, Regs.st]), run_nop]
      simp [halfStep]
    · rw [run_ifBlank, if_neg (by simpa [G, Regs.st] using he)]
      simp only [run_seq, tl, run_tail, halfStep, if_neg he]
      funext i
      fin_cases i <;> simp [G, Regs.st, Function.update_apply]
  have hA : run (cp 15 2) (run (cp 14 2) (Regs.start key ms []).st) = G (key, key) := by
    funext i; fin_cases i <;> simp [G, Regs.st, Regs.start, Function.update_apply]
  have hB : run (forN 12 2 (ifBlank 15 (nop 15) (tl 15 ⨾ tl 15 ⨾ tl 14))) (G (key, key)) =
      G ([], key.drop K) := by
    rw [run_forN 12 2 _ G halfStep hstep (key, key) (G (key, key)) rfl]
    have hl : (G (key, key) 2).length = 2 * K := by simp [G, Regs.st, hK]
    rw [hl, halfStep_iter K key key hK (2 * K) (by omega)]
    funext i; fin_cases i <;> simp [G, Regs.st, Function.update_apply]
  have hz : K - 2 * K = 0 := by omega
  have hm : min K (2 * K) = K := by omega
  have hs : 2 * K - K = K := by omega
  simp only [splitP, run_seq]
  rw [hA, hB]
  simp only [run_setZero, car, run_prim, Prim.apply, run_copy]
  funext i
  fin_cases i <;> simp [G, Regs.st, Regs.start, Function.update_apply, carryOp_takeYOp, hK, hz, hm, hs]

theorem oneP_run (key ms k2 : List Bool) (K : ℕ) :
    run oneP (Regs.horner [] key ms K k2).st =
      (Regs.horner (true :: List.replicate (K - 1) false) key ms K k2).st := by
  simp only [oneP, run_seq, run_copy, tl, run_tail, run_prim, Prim.apply]
  funext i
  fin_cases i <;> simp [Regs.st, Regs.horner, Function.update_apply, List.tail_replicate]

theorem tail_iter : ∀ (n : ℕ) (l : List Bool), List.tail^[n] l = l.drop n
  | 0, l => rfl
  | n + 1, l => by rw [Function.iterate_succ_apply, tail_iter n, List.drop_tail]

/-- One round of the Horner loop on (accumulator, remaining message). -/
def stepA (key : List Bool) (K : ℕ) : List Bool × List Bool → List Bool × List Bool
  | (t, ms) => if ms = [] then (t, ms) else
      (addMW (mulMW t key) (carryOp andOp (List.replicate (K - 1) true ++ [false]) ms).2,
        ms.drop (K - 1))

theorem stepP_run (t key ms k2 w : List Bool) (K : ℕ) (ht : t.length = K) (hK1 : 1 ≤ K) :
    run stepP (Function.update (Regs.horner t key ms K k2).st 11 w) =
      Function.update (Regs.horner
        (addMW (mulMW t key) (carryOp andOp (List.replicate (K - 1) true ++ [false]) ms).2)
        key (ms.drop (K - 1)) K k2).st 11 w := by
  set blk := (carryOp andOp (List.replicate (K - 1) true ++ [false]) ms).2 with hblk
  have hbl : blk.length = K := by rw [hblk, length_carryOp]; simp; omega
  simp only [stepP, run_seq]
  rw [run_mulMB_map uMul_inj _ (by
    intro i hi; fin_cases i <;> simp_all [uMul, Regs.st, Regs.horner, Function.update_apply])]
  let S1 : Store 31 := Function.update (Regs.st ⟨mulMW t key, key, ms, List.replicate K false,
    List.replicate (K - 1) true ++ [false], List.replicate (K - 1) true, blk, [], [], [], [], k2,
    []⟩) 11 w
  have h1 : run (car andOp 9 3) (run (cp 9 7) (run (clr 10) (run (cp 1 10)
      (Function.update (Function.update (Regs.horner t key ms K k2).st 11 w) (uMul 0)
        (mulMW (Function.update (Regs.horner t key ms K k2).st 11 w (uMul 1))
          (Function.update (Regs.horner t key ms K k2).st 11 w (uMul 2))))))) = S1 := by
    simp only [car, run_prim, Prim.apply, run_copy]
    funext i
    fin_cases i <;> simp [S1, uMul, Regs.st, Regs.horner, Function.update_apply, hblk]
  rw [h1]
  let S2 : Store 31 := Function.update (Regs.st ⟨mulMW t key, key, ms.drop (K - 1),
    List.replicate K false, List.replicate (K - 1) true ++ [false], List.replicate (K - 1) true,
    blk, [], [], [], [], k2, []⟩) 11 w
  have h2 : run (forN 12 8 (tl 3)) S1 = S2 := by
    rw [run_forN 12 8 (tl 3) (fun l => Function.update S1 3 l) List.tail
      (fun l v => by
        simp only [tl, run_tail]
        funext i
        fin_cases i <;> simp [Function.update_apply])
      (S1 3) S1 (by simp)]
    have h8 : (S1 8).length = K - 1 := by simp [S1, Regs.st]
    rw [h8, tail_iter]
    funext i
    fin_cases i <;> simp [S1, S2, Regs.st, Function.update_apply]
  have hs2 : ∀ i : Fin 12, 3 ≤ i.val → S2 (uAdd i) = [] := by
    intro i hi
    fin_cases i <;> simp [uAdd, S2, Regs.st, Function.update_apply] at hi ⊢
  have hl2 : (S2 (uAdd 1)).length = (S2 (uAdd 2)).length := by
    simp [uAdd, S2, Regs.st, Function.update_apply, ht, hbl]
  rw [h2, run_addMP_map uAdd_inj S2 hs2 hl2]
  have e1 : uAdd 0 = 10 := rfl
  have e2 : uAdd 1 = 1 := rfl
  have e3 : uAdd 2 = 9 := rfl
  rw [e1, e2, e3]
  simp only [run_copy, run_prim, Prim.apply]
  funext i
  fin_cases i <;> simp [S2, Regs.st, Regs.horner, Function.update_apply]

theorem length_stepA (key : List Bool) (K : ℕ) (a : List Bool × List Bool)
    (ha : a.1.length = K) : (stepA key K a).1.length = K := by
  obtain ⟨t, ms⟩ := a
  simp only [stepA]
  split_ifs
  · exact ha
  · simpa using ha

theorem loopP_run (t key ms k2 : List Bool) (K : ℕ) (ht : t.length = K) (hK1 : 1 ≤ K) :
    run loopP (Regs.horner t key ms K k2).st =
      (Regs.horner ((stepA key K)^[ms.length] (t, ms)).1 key
        ((stepA key K)^[ms.length] (t, ms)).2 K k2).st := by
  let G : List Bool × List Bool → Store 31 := fun a => (Regs.horner a.1 key a.2 K k2).st
  have hstep : ∀ a w, a.1.length = K → run (ifBlank 3 (nop 3) stepP)
      (Function.update (G a) 11 w) = Function.update (G (stepA key K a)) 11 w := by
    rintro ⟨t, ms⟩ w ha
    by_cases hm : ms = []
    · subst hm
      rw [run_ifBlank, if_pos (by simp [G, Regs.st, Regs.horner]), run_nop]
      simp [stepA]
    · rw [run_ifBlank, if_neg (by simpa [G, Regs.st, Regs.horner] using hm)]
      simp only [stepA, if_neg hm, G]
      exact stepP_run t key ms k2 w K ha hK1
  rw [loopP, run_forN_inv 11 3 _ G (stepA key K) (fun a => a.1.length = K) hstep
    (fun a ha => length_stepA key K a ha) (t, ms) ht (G (t, ms)) rfl]
  have h3 : (G (t, ms) 3) = ms := rfl
  rw [h3]
  funext i
  fin_cases i <;> simp [G, Regs.st, Regs.horner, Function.update_apply]

theorem decM_append_false (K : ℕ) (l : List Bool) : decM K (l ++ [false]) = decM K l := by
  simp [decM, val_append]

/-- **The Horner loop on words**: on a message of `v` blocks it ends with the message consumed and
the accumulator `foldl (· x + ·) (decM t)` over the residues of the blocks. -/
theorem stepA_iter (key : List Bool) (K : ℕ) (hK : 2 ≤ K) (hkey : key.length = K) :
    ∀ (v : ℕ) (ms t : List Bool), ms.length = v * (K - 1) → t.length = K → ∀ n, v ≤ n →
      ((stepA key K)^[n] (t, ms)).2 = [] ∧ ((stepA key K)^[n] (t, ms)).1.length = K ∧
        decM K ((stepA key K)^[n] (t, ms)).1 =
          ((PolyHash.blocks (K - 1) v ms).map fun w => (val w : ZMod (2 ^ K - 1))).foldl
            (fun a r => a * decM K key + r) (decM K t)
  | 0, ms, t, hms, ht, n, _ => by
    rw [zero_mul, List.length_eq_zero_iff] at hms
    subst hms
    rw [Function.iterate_fixed (by simp [stepA]) n]
    exact ⟨rfl, ht, by simp [PolyHash.blocks]⟩
  | v + 1, ms, t, hms, ht, n, hn => by
    obtain ⟨n, rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
    rw [Function.iterate_succ_apply]
    have hne : ms ≠ [] := by
      intro h; rw [h] at hms; simp at hms; omega
    have hle : K - 1 ≤ ms.length := by rw [hms]; nlinarith
    have hs : stepA key K (t, ms) = (addMW (mulMW t key) (ms.take (K - 1) ++ [false]),
        ms.drop (K - 1)) := by
      simp only [stepA, if_neg hne, carryOp_andOp_mask ms (K - 1) hle]
    rw [hs]
    have ht1 : (addMW (mulMW t key) (ms.take (K - 1) ++ [false])).length = K := by simpa using ht
    obtain ⟨h1, h2, h3⟩ := stepA_iter key K hK hkey v (ms.drop (K - 1)) _
      (by rw [List.length_drop, hms, Nat.succ_mul]; omega) ht1 n (by omega)
    refine ⟨h1, h2, ?_⟩
    rw [h3, decM_addMW (by simpa using ht) (by simp; omega), decM_mulMW ht hkey,
      decM_append_false]
    simp [PolyHash.blocks, decM]

theorem epiP_false_run (r : Regs) : run (epiP false) r.st = r.st := by
  simp [epiP]

theorem epiP_true_run (t key k2 : List Bool) (K : ℕ) (ht : t.length = K) (hk2 : k2.length = K) :
    run (epiP true) (Regs.horner t key [] K k2).st =
      (Regs.horner (addMW (mulMW t key) k2) key [] K k2).st := by
  simp only [epiP, if_true, run_seq]
  rw [run_mulMB_map uMul_inj _ (by
    intro i hi; fin_cases i <;> simp [uMul, Regs.st, Regs.horner, Function.update_apply] at hi ⊢)]
  let S1 : Store 31 := (Regs.horner (mulMW t key) key [] K k2).st
  have h1 : run (clr 10) (run (cp 1 10) (Function.update (Regs.horner t key [] K k2).st (uMul 0)
      (mulMW ((Regs.horner t key [] K k2).st (uMul 1)) ((Regs.horner t key [] K k2).st (uMul 2)))))
      = S1 := by
    simp only [run_copy, run_prim, Prim.apply]
    funext i
    fin_cases i <;> simp [S1, uMul, Regs.st, Regs.horner, Function.update_apply]
  rw [h1, run_addMP_map uAdd2_inj _ (by
    intro i hi; fin_cases i <;> simp [uAdd2, S1, Regs.st, Regs.horner, Function.update_apply] at hi ⊢)
    (by simp [uAdd2, S1, Regs.st, Regs.horner, ht, hk2])]
  simp only [run_copy, run_prim, Prim.apply]
  funext i
  fin_cases i <;> simp [S1, uAdd2, Regs.st, Regs.horner, Function.update_apply]

/-- The canonical word of a residue word: the all-ones word (a second word of `0`) becomes the
all-zeros word. -/
def canonW (t : List Bool) : List Bool :=
  if hd (carryOp zseenOp t t).2 = true then t else List.replicate t.length false

theorem canonP_run (r : Regs) :
    run canonP r.st = Regs.st ⟨canonW r.t, r.key, r.ms, r.z, r.mask, r.tb, r.blk, r.t2, r.cnt, r.c,
      [], r.k2, r.e⟩ := by
  simp only [canonP, run_seq, car, run_prim, Prim.apply, run_ifBit]
  split_ifs with h
  · simp only [run_nop, canonW]
    rw [if_pos (by simpa [Regs.st, Function.update_apply] using h)]
    funext i
    fin_cases i <;> simp [Regs.st, Function.update_apply]
  · simp only [run_setZero, canonW]
    rw [if_neg (by simpa [Regs.st, Function.update_apply] using h)]
    funext i
    fin_cases i <;> simp [Regs.st, Function.update_apply]

theorem val_replicate_true (K : ℕ) : val (List.replicate K true) = 2 ^ K - 1 := by
  induction K with
  | zero => rfl
  | succ K ih =>
    simp only [List.replicate_succ, val_cons, ih, Bool.toNat_true, pow_succ]
    have : 1 ≤ 2 ^ K := Nat.one_le_two_pow
    omega

theorem toBits_zero : ∀ K : ℕ, toBits K 0 = List.replicate K false
  | 0 => rfl
  | K + 1 => by simp [toBits, toBits_zero K, List.replicate_succ]

theorem canonW_eq {K : ℕ} (hK : 0 < K) {t : List Bool} (ht : t.length = K) :
    canonW t = encM K (decM K t) := by
  have hne : NeZero (2 ^ K - 1) := ⟨by have := Nat.one_lt_two_pow (n := K) (by omega); omega⟩
  unfold canonW
  rw [hd_carryOp_zseenOp]
  by_cases h : t.any (fun b => !b) = true
  · rw [if_pos h]
    -- `t` has a zero bit, so its value is below `2^K − 1`
    have hlt : val t < 2 ^ K - 1 := by
      have h1 := val_lt t
      rw [ht] at h1
      have h2 : val t ≠ 2 ^ K - 1 := by
        intro he
        have : t = List.replicate K true := eq_of_val_eq (by simp [ht])
          (by rw [he, val_replicate_true])
        rw [this] at h
        simp at h
      omega
    rw [encM, decM, ZMod.val_natCast, Nat.mod_eq_of_lt hlt, ← ht, toBits_val]
  · rw [if_neg h]
    have hall : t = List.replicate K true := by
      rw [← ht]
      apply List.eq_replicate_iff.mpr
      refine ⟨rfl, fun b hb => ?_⟩
      by_contra hb'
      apply h
      rw [List.any_eq_true]
      exact ⟨b, hb, by simpa using hb'⟩
    rw [hall, decM, val_replicate_true, ZMod.natCast_self, encM, ZMod.val_zero]
    simp only [List.length_replicate]
    exact (toBits_zero K).symm

/-! ### The framed program -/

def eK : Fin 4 ↪ Fin 31 := ⟨![0, 1, 4, 5], by decide⟩
def eKey : Fin 4 ↪ Fin 31 := ⟨![0, 2, 4, 5], by decide⟩
def eMsg : Fin 4 ↪ Fin 31 := ⟨![0, 3, 4, 5], by decide⟩
def eF : Fin 3 ↪ Fin 31 := ⟨![1, 4, 5], by decide⟩

/-- **The program of `H`** (`puf = false`: `H_poly`; `puf = true`: `H'_xpoly`). -/
def hashProg (puf : Bool) : XProg 31 :=
  .seq (.frame eK (.prog Prog.unfrP)) <|
  .seq (.prog (.prim (.clear 1))) <|
  .seq (.frame eKey (.prog Prog.unfrP)) <|
  .seq (.frame eMsg (.prog Prog.unfrP)) <|
  .seq (.prog (preP puf)) <|
  .seq (.prog oneP) <|
  .seq (.prog (mainP puf)) <|
  .frame eF (.prog Prog.frP)

theorem read_run (pw k m : List Bool) :
    run (XProg.flat (.frame eMsg (.prog Prog.unfrP)))
      (run (XProg.flat (.frame eKey (.prog Prog.unfrP)))
        (run (.prim (.clear 1))
          (run (XProg.flat (.frame eK (.prog Prog.unfrP)))
            (inputStore 0 (encodeTuple [pw, k, m]))))) = (Regs.start k m []).st := by
  have hK : Function.Injective (eK : Fin 4 → Fin 31) := eK.injective
  have hKy : Function.Injective (eKey : Fin 4 → Fin 31) := eKey.injective
  have hM : Function.Injective (eMsg : Fin 4 → Fin 31) := eMsg.injective
  have eK0 : eK 0 = 0 := rfl
  have eK1 : eK 1 = 1 := rfl
  have eK2 : eK 2 = 4 := rfl
  have eK3 : eK 3 = 5 := rfl
  have eKy0 : eKey 0 = 0 := rfl
  have eKy1 : eKey 1 = 2 := rfl
  have eKy2 : eKey 2 = 4 := rfl
  have eKy3 : eKey 3 = 5 := rfl
  have eM0 : eMsg 0 = 0 := rfl
  have eM1 : eMsg 1 = 3 := rfl
  have eM2 : eMsg 2 = 4 := rfl
  have eM3 : eMsg 3 = 5 := rfl
  simp only [XProg.flat]
  set s0 := inputStore (0 : Fin 31) (encodeTuple [pw, k, m]) with hs0
  have r1 := FramedKit.run_map_unfrP hK s0 pw (encodeTuple [k, m])
    (by rw [eK0, hs0, inputStore]; simp [Prog.encodeTuple_cons])
    (by rw [eK3, hs0, inputStore]; simp)
  rw [r1, eK0, eK1, eK2, run_prim]
  set s1 := Prim.apply (.clear 1) (Function.update (Function.update (Function.update s0 0
    (encodeTuple [k, m])) 1 (s0 1 ++ pw)) 4 []) with hs1
  have r2 := FramedKit.run_map_unfrP hKy s1 k (encodeTuple [m])
    (by rw [eKy0, hs1]; simp [Prim.apply, Prog.encodeTuple_cons])
    (by rw [eKy3, hs1, hs0, inputStore]; simp [Prim.apply])
  rw [r2, eKy0, eKy1, eKy2]
  set s2 := Function.update (Function.update (Function.update s1 0 (encodeTuple [m])) 2
    (s1 2 ++ k)) 4 [] with hs2
  have r3 := FramedKit.run_map_unfrP hM s2 m []
    (by rw [eM0, hs2]; simp [Prog.encodeTuple_single])
    (by rw [eM3, hs2, hs1, hs0, inputStore]; simp [Prim.apply])
  rw [r3, eM0, eM1, eM2, hs2, hs1, hs0]
  funext i
  fin_cases i <;> simp [inputStore, Prim.apply, Regs.st, Regs.start, Function.update_apply]

theorem decM_one (K : ℕ) : decM K (true :: List.replicate (K - 1) false) = 1 := by
  have : val (List.replicate (K - 1) false) = 0 := val_zeroW _
  simp [decM, this]

theorem flat_hashProg (puf : Bool) (s : Store 31) :
    run (XProg.flat (hashProg puf)) s =
      run (XProg.flat (.frame eF (.prog Prog.frP))) (run (mainP puf) (run oneP (run (preP puf)
        (run (XProg.flat (.frame eMsg (.prog Prog.unfrP)))
          (run (XProg.flat (.frame eKey (.prog Prog.unfrP)))
            (run (.prim (.clear 1))
              (run (XProg.flat (.frame eK (.prog Prog.unfrP))) s))))))) := rfl

theorem frame_run (r : Regs) :
    run (XProg.flat (.frame eF (.prog Prog.frP))) r.st 1 = encodeTuple [r.t] := by
  have hF : Function.Injective (eF : Fin 3 → Fin 31) := eF.injective
  have h := FramedKit.run_map_frP hF r.st (by show r.st 5 = []; rfl)
  have e0 : eF 0 = 1 := rfl
  have e1 : eF 1 = 4 := rfl
  rw [e0, e1] at h
  show run (Prog.map eF Prog.frP) r.st 1 = _
  rw [h, Prog.encodeTuple_single]
  simp [Function.update_apply]
  rfl

/-- The accumulator after the Horner loop and the epilogue, on the key `key` (`K` bits). -/
theorem main_run (puf : Bool) (key m k2 : List Bool) (K : ℕ) (hK : 2 ≤ K) (hkey : key.length = K)
    (hk2 : puf = true → k2.length = K) (v : ℕ) (hm : m.length = v * (K - 1)) :
    run (XProg.flat (.frame eF (.prog Prog.frP))) (run (mainP puf)
        (Regs.horner (true :: List.replicate (K - 1) false) key m K k2).st) 1 =
      encodeTuple [encM K (if puf then
        PolyHash.horner (decM K key) (PolyHash.msgRes K m) * decM K key + decM K k2
        else PolyHash.horner (decM K key) (PolyHash.msgRes K m))] := by
  have hone : (true :: List.replicate (K - 1) false).length = K := by simp; omega
  obtain ⟨h1, h2, h3⟩ := stepA_iter key K hK hkey v m _ hm hone m.length
    (by rw [hm]; exact Nat.le_mul_of_pos_right _ (by omega))
  set tL := ((stepA key K)^[m.length] (true :: List.replicate (K - 1) false, m)).1 with htL
  have hres : decM K tL = PolyHash.horner (decM K key) (PolyHash.msgRes K m) := by
    rw [h3, decM_one, PolyHash.horner, PolyHash.msgRes, hm, Nat.mul_div_cancel _ (by omega)]
  simp only [mainP, run_seq]
  rw [loopP_run _ _ _ _ _ hone (by omega), h1]
  cases puf
  · rw [epiP_false_run, canonP_run _, frame_run]
    simp only [Regs.horner, ← htL, canonW_eq (by omega) h2, hres]
    rfl
  · rw [epiP_true_run _ _ _ _ h2 (hk2 rfl), canonP_run _, frame_run]
    simp only [Regs.horner, ← htL]
    have hl : (addMW (mulMW tL key) k2).length = K := by simpa using h2
    simp only [Regs.horner, canonW_eq (by omega) hl]
    rw [decM_addMW (by simpa using h2) (hk2 rfl), decM_mulMW h2 hkey, hres]
    rfl

/-- **The program of `H_poly` computes `hashW`.** -/
theorem hashProg_run_uhf (K : ℕ) (hK : 2 ≤ K) (pw k m : List Bool) (hk : k.length = K) (v : ℕ)
    (hm : m.length = v * (K - 1)) :
    run (XProg.flat (hashProg false)) (inputStore 0 (encodeTuple [pw, k, m])) 1 =
      encodeTuple [PolyHash.hashW K k m] := by
  rw [flat_hashProg, read_run, show preP false = initP from rfl, initP_run k m [] K hk (by omega),
    oneP_run _ _ _ _, main_run false k m [] K hK hk (by simp) v hm]
  rfl

/-- **The program of `H'_xpoly` computes `pufW`.** -/
theorem hashProg_run_puf (K : ℕ) (hK : 2 ≤ K) (pw k m : List Bool) (hk : k.length = 2 * K)
    (v : ℕ) (hm : m.length = v * (K - 1)) :
    run (XProg.flat (hashProg true)) (inputStore 0 (encodeTuple [pw, k, m])) 1 =
      encodeTuple [PolyHash.pufW K k m] := by
  have h1 : (k.take K).length = K := by simp; omega
  have h2 : (k.drop K).length = K := by simp; omega
  rw [flat_hashProg, read_run, show preP true = splitP ⨾ initP from rfl, run_seq,
    splitP_run k m K hk, initP_run (k.take K) m (k.drop K) K h1 (by omega),
    oneP_run _ _ _ _, main_run true (k.take K) m (k.drop K) K hK h1 (fun _ => h2) v hm]
  simp only [if_true, PolyHash.pufW, mul_comm]

/-! ### Bounds -/

/-- Every tape at most the top size. -/
def σT : Asg := List.replicate 31 pTop

/-- The sweeps of `preP` from tapes at most `M` long. -/
def wPre (puf : Bool) : Poly := if puf then [([], 19), ([1], 6)] else [([], 7)]
/-- The sweeps of `mainP` from tapes at most `M` long. -/
def wMain (puf : Bool) : Poly :=
  if puf then [([], 50), ([1], 116), ([2], 90), ([3], 22)] else [([], 8), ([1], 51), ([2], 68), ([3], 22)]

theorem check_preP (puf : Bool) : check 8 (preP puf) σT [] (wPre puf) = true := by
  cases puf <;> decide +kernel
theorem check_mainP (puf : Bool) : check 8 (mainP puf) σT [] (wMain puf) = true := by
  cases puf <;> decide +kernel

theorem pEval_wPre (puf : Bool) (M : ℕ) :
    pEval [M] (wPre puf) = if puf then 6 * M + 19 else 7 := by
  cases puf <;> simp [wPre, pEval, mEval] <;> ring

theorem pEval_wMain (puf : Bool) (M : ℕ) :
    pEval [M] (wMain puf) = if puf then 22 * M ^ 3 + 90 * M ^ 2 + 116 * M + 50
      else 22 * M ^ 3 + 68 * M ^ 2 + 51 * M + 8 := by
  cases puf <;> simp [wMain, pEval, mEval] <;> ring

/-- A program certified at the top size is uniformly bounded. -/
theorem xubp_of_check {p : Prog 31} {w : Poly} (h : check 8 p σT [] w = true) (M : ℕ) :
    FramedKit.XUBP (.prog p) M ((2 * M + 3) * pEval [M] w) M := by
  intro ℓ hℓ
  have hb : ℓ ≤ bnd [M] σT := by
    intro t
    have : pEval [M] (aGet σT t.val) = M := by
      have ht : aGet σT t.val = pTop := by
        rw [aGet, σT, List.getD_eq_getElem?_getD, List.getElem?_replicate, if_pos t.isLt]
        rfl
      rw [ht]; exact pEval_of_isTop rfl [M]
    exact (hℓ t).trans (le_of_eq this.symm)
  obtain ⟨-, h2, h3⟩ := bounds_of_check h [M] hb (fun t => hℓ t)
  exact ⟨h3, h2⟩

/-- The sweeps of `preP` from tapes at most `M` long, in closed form. -/
def wPreN (puf : Bool) (M : ℕ) : ℕ := if puf then 6 * M + 19 else 7
/-- The sweeps of `mainP` from tapes at most `M` long, in closed form. -/
def wMainN (puf : Bool) (M : ℕ) : ℕ :=
  if puf then 22 * M ^ 3 + 90 * M ^ 2 + 116 * M + 50 else 22 * M ^ 3 + 68 * M ^ 2 + 51 * M + 8

/-- The steps of the program body on inputs at most `n` long (tapes at most `8n` after reading). -/
def bodyT (puf : Bool) (n : ℕ) : ℕ :=
  Prog.unfrT n + (2 * (2 * n + 1) + 3) + Prog.unfrT (2 * n) + Prog.unfrT (4 * n) +
    (2 * (8 * n) + 3) * wPreN puf (8 * n) + 3 * (2 * (8 * n + 1) + 3) +
    (2 * (8 * n + 1) + 3) * wMainN puf (8 * n + 1) + Prog.frT (8 * n + 1)

/-- **The clock** of the machine on inputs at most `n` long. -/
def clock (puf : Bool) (n : ℕ) : ℕ := (2 * n + 2) + bodyT puf n + (2 * (3 * (8 * n + 1) + 1) + 2)

theorem oneP_ubp (M : ℕ) : Prog.UBP oneP M (3 * (2 * (M + 1) + 3)) (M + 1) := by
  have h := (Prog.ubp_prim0 (k := 31) (.copy 1 6) rfl M).seq
    ((Prog.ubp_prim0 (k := 31) (.tail 1) rfl M).seq (Prog.ubp_prim (k := 31) (.cons 1 true) M))
  exact h.mono (by omega) le_rfl

theorem hashProg_xubp (puf : Bool) (n : ℕ) :
    FramedKit.XUBP (hashProg puf) n (bodyT puf n) (3 * (8 * n + 1) + 1) := by
  have h1 := FramedKit.xubp_frame eK (FramedKit.xubp_prog (Prog.ubp_unfrP n)) (by omega)
  have h2 := FramedKit.xubp_prog (k := 31) (Prog.ubp_prim0 (.clear 1) rfl (2 * n))
  have h3 := FramedKit.xubp_frame eKey (FramedKit.xubp_prog (Prog.ubp_unfrP (2 * n))) (by omega)
  have h4 := FramedKit.xubp_frame eMsg (FramedKit.xubp_prog (Prog.ubp_unfrP (2 * (2 * n)))) (by omega)
  have h5 := xubp_of_check (check_preP puf) (2 * (2 * (2 * n)))
  have h6 := FramedKit.xubp_prog (oneP_ubp (2 * (2 * (2 * n))))
  have h7 := xubp_of_check (check_mainP puf) (2 * (2 * (2 * n)) + 1)
  have h8 := FramedKit.xubp_frame eF (FramedKit.xubp_prog (Prog.ubp_frP (2 * (2 * (2 * n)) + 1))) (by omega)
  have h := h1.seq (h2.seq (h3.seq (h4.seq (h5.seq (h6.seq (h7.seq h8))))))
  refine h.mono (le_of_eq ?_) (le_of_eq (by ring))
  rw [pEval_wPre, pEval_wMain]
  simp only [bodyT, wPreN, wMainN]
  ring_nf

theorem totalTime_le_clock (puf : Bool) (n : ℕ) :
    XProg.totalTimeT (hashProg puf) 0 1 n ≤ clock puf n :=
  FramedKit.totalTimeT_le (hashProg_xubp puf n) 0 1

/-! ### The machine and the implementations -/

theorem hashProg_wf (puf : Bool) : (hashProg puf).WF :=
  ⟨Prog.wf_unfrP, trivial, Prog.wf_unfrP, Prog.wf_unfrP,
    wf_of_wfB (by cases puf <;> decide +kernel), wf_of_wfB (by decide +kernel),
    wf_of_wfB (by cases puf <;> decide +kernel), Prog.wf_frP⟩

theorem hashProg_coinFree (puf : Bool) : (hashProg puf).CoinFree := by
  cases puf <;> exact rfl

/-- The machine of `H`: `hashProg puf` with the clock `clock puf n`, input on tape `0`, output on
tape `1`. -/
noncomputable def hashMachine (puf : Bool) (n : ℕ) : Machine :=
  FramedKit.machineC (hashProg puf) 0 1 (clock puf n)

theorem hashMachine_run (puf : Bool) (n : ℕ) (x : List Bool) (hx : x.length ≤ n) :
    (hashMachine puf n).run x = PMF.pure (run (XProg.flat (hashProg puf)) (inputStore 0 x) 1) := by
  rw [hashMachine, FramedKit.run_machineC _ (hashProg_wf puf) 0 1 (totalTime_le_clock puf n) x hx,
    FramedKit.law_eq_run_flat_of_coinFree _ (hashProg_coinFree puf), PMF.pure_map]

theorem hashMachine_deterministic (puf : Bool) (n : ℕ) : (hashMachine puf n).Deterministic :=
  FramedKit.deterministic_machineC _ (hashProg_coinFree puf) 0 1 _

/-- The parameters of `H_poly`: keys of `K` bits, messages of `v (K − 1)` bits for `v ≤ ℓ`,
digests of `K` bits, `ε = (ℓ + 1)/2^K`. -/
def uhfParams (K ℓ : ℕ) : UHF.BoundParams :=
  { keyLen := K, msgLens := PolyHash.msgLens K ℓ, digestLen := K, eps := ((ℓ : ℚ) + 1) / 2 ^ K }

/-- The parameters of `H'_xpoly`: keys of `2K` bits, messages of `v (K − 1)` bits for `v ≤ ℓ`,
digests of `K` bits, `ε = (ℓ + 3)/2^K`. -/
def pufParams (K ℓ : ℕ) : UHF.BoundParams :=
  { keyLen := 2 * K, msgLens := PolyHash.msgLens K ℓ, digestLen := K,
    eps := ((ℓ : ℚ) + 3) / 2 ^ K }

/-- The longest input `encodeTuple [pw, k, m]` at the parameters `p`, messages at most `L` bits. -/
def inLen (p : UHF.BoundParams) (L : ℕ) : ℕ :=
  2 * (UHF.boundParamsWord p).length + 2 * p.keyLen + 2 * L + 3

/-- The implementation, for any signature of `H`: every algorithm is
`hashMachine puf (inLen p L)`. -/
noncomputable def impl {Alg : Type} (sig : Alg → AlgSig) (puf : Bool) (p : UHF.BoundParams)
    (L : ℕ) : Impl sig where
  machine _ := hashMachine puf (inLen p L)
  deterministic _ _ := hashMachine_deterministic puf _

/-- The implementation of `H_poly` at `(K, ℓ)`. -/
noncomputable def uhfImpl (K ℓ : ℕ) : Impl EpsUHF.sig :=
  impl EpsUHF.sig false (uhfParams K ℓ) (ℓ * (K - 1))

/-- The implementation of `H'_xpoly` at `(K, ℓ)`. -/
noncomputable def pufImpl (K ℓ : ℕ) : Impl EpsPUF.sig :=
  impl EpsPUF.sig true (pufParams K ℓ) (ℓ * (K - 1))

theorem length_input (pw k m : List Bool) :
    (encodeTuple [pw, k, m]).length = 2 * pw.length + 2 * k.length + 2 * m.length + 3 := by
  simp only [Prog.encodeTuple_cons, Prog.encodeTuple_nil, List.length_append, Prog.length_frame,
    List.length_nil]
  ring

theorem run_impl {Alg : Type} {sig : Alg → AlgSig} (hsig : ∀ a, (sig a).outputs.length = 1)
    (puf : Bool) (p : UHF.BoundParams) (L : ℕ) (a : Alg) (k m : List Bool)
    (hk : k.length = p.keyLen) (hm : m.length ≤ L) :
    (impl sig puf p L).run a (UHF.boundParamsWord p) [k, m] =
      PMF.pure (decodeTuple 1 (run (XProg.flat (hashProg puf))
        (inputStore 0 (encodeTuple [UHF.boundParamsWord p, k, m])) 1)) := by
  have hx : (encodeTuple [UHF.boundParamsWord p, k, m]).length ≤ inLen p L := by
    rw [length_input, inLen, hk]; omega
  simp only [Impl.run, impl, hashMachine_run _ _ _ hx, PMF.pure_map, hsig]

/-- **`H(k, m)` of `H_poly`** is the point mass at `hashW K k m`. -/
theorem hash_uhf (K ℓ : ℕ) (hK : 2 ≤ K) (k m : List Bool) (hk : k.length = K)
    (hm : UHF.IsMsg (PolyHash.msgLens K ℓ) m) :
    (uhfImpl K ℓ).run .H (UHF.boundParamsWord (uhfParams K ℓ)) [k, m] =
      PMF.pure [PolyHash.hashW K k m] := by
  obtain ⟨v, hv, hlen⟩ := (PolyHash.isMsg_iff hK m).mp hm
  rw [uhfImpl, run_impl (fun a => by cases a; rfl) false _ _ _ k m hk
      (by rw [hlen]; exact Nat.mul_le_mul_right _ hv),
    hashProg_run_uhf K hK _ k m hk v hlen,
    show (1 : ℕ) = [PolyHash.hashW K k m].length from rfl, decodeTuple_encodeTuple]

/-- **`H(k, m)` of `H'_xpoly`** is the point mass at `pufW K k m`. -/
theorem hash_puf (K ℓ : ℕ) (hK : 2 ≤ K) (k m : List Bool) (hk : k.length = 2 * K)
    (hm : UHF.IsMsg (PolyHash.msgLens K ℓ) m) :
    (pufImpl K ℓ).run .H (UHF.boundParamsWord (pufParams K ℓ)) [k, m] =
      PMF.pure [PolyHash.pufW K k m] := by
  obtain ⟨v, hv, hlen⟩ := (PolyHash.isMsg_iff hK m).mp hm
  rw [pufImpl, run_impl (fun a => by cases a; rfl) true _ _ _ k m hk
      (by rw [hlen]; exact Nat.mul_le_mul_right _ hv),
    hashProg_run_puf K hK _ k m hk v hlen,
    show (1 : ℕ) = [PolyHash.pufW K k m].length from rfl, decodeTuple_encodeTuple]

/-! ### Cost -/

/-- The description length of the machine. -/
def descLenP (puf : Bool) : ℕ :=
  6 * ((hashProg puf).size + 4) * 3 ^ 31 * 3 ^ 0 * Machine.entryBits 31 ((hashProg puf).size + 4) 0

/-- **The explicit cost bound**: the clock on the longest input plus the description length. -/
def N (puf : Bool) (p : UHF.BoundParams) (L : ℕ) : ℕ := clock puf (inLen p L) + descLenP puf

/-- The machine's clock plus its description length is `N`. -/
theorem hashMachine_cost (puf : Bool) (p : UHF.BoundParams) (L : ℕ) :
    (hashMachine puf (inLen p L)).time + (hashMachine puf (inLen p L)).descLen = N puf p L := by
  rw [← Machine.cost, hashMachine, FramedKit.cost_machineC]
  rfl

theorem hashProg_size_false : (hashProg false).size = 10881 := by decide +kernel
theorem hashProg_size_true : (hashProg true).size = 19844 := by decide +kernel

theorem size_10885 : Nat.size 10885 = 14 := by
  apply le_antisymm
  · rw [Nat.size_le]; norm_num
  · exact Nat.succ_le_of_lt (Nat.lt_size.mpr (by norm_num))

theorem size_19848 : Nat.size 19848 = 15 := by
  apply le_antisymm
  · rw [Nat.size_le]; norm_num
  · exact Nat.succ_le_of_lt (Nat.lt_size.mpr (by norm_num))

/-- The description length of the machine of `H_poly`: `6 · 10885 · 3^31 · 142`. -/
theorem descLenP_false : descLenP false = 6 * 10885 * 3 ^ 31 * 142 := by
  rw [descLenP, hashProg_size_false, Machine.entryBits, size_10885, Nat.size_zero]; norm_num

/-- The description length of the machine of `H'_xpoly`: `6 · 19848 · 3^31 · 143`. -/
theorem descLenP_true : descLenP true = 6 * 19848 * 3 ^ 31 * 143 := by
  rw [descLenP, hashProg_size_true, Machine.entryBits, size_19848, Nat.size_zero]; norm_num

/-! ### Submissions -/

/-- `H_poly` as an `ε`-UHF at `(K, ℓ)`: no oracles, no premises, a bounded cost (`N false`). -/
noncomputable def uhfSubmission (R : Registry) (K ℓ : ℕ) :
    Submission (EpsUHF (fun _ => uhfParams K ℓ) []) R where
  uses := []
  impl _ := uhfImpl K ℓ
  deps _ := []
  cost _ := ⊥

/-- `H'_xpoly` as an `ε`-PUF at `(K, ℓ)`: no oracles, no premises, a bounded cost (`N true`). -/
noncomputable def pufSubmission (R : Registry) (K ℓ : ℕ) :
    Submission (EpsPUF (fun _ => pufParams K ℓ) []) R where
  uses := []
  impl _ := pufImpl K ℓ
  deps _ := []
  cost _ := ⊥

/-- A Mersenne prime: `2^127 − 1` (Lucas–Lehmer). -/
theorem prime_mersenne127 : (2 ^ 127 - 1).Prime :=
  lucas_lehmer_sufficiency 127 (by norm_num) (by norm_num)

/-- `2 ≤ K` when `2^K − 1` is prime. -/
theorem two_le_of_prime {K : ℕ} (hp : (2 ^ K - 1).Prime) : 2 ≤ K := by
  by_contra h
  interval_cases K
  · exact Nat.not_prime_zero hp
  · exact Nat.not_prime_one hp

/-! ### Sanity -/

/-- The message spaces contain the empty message and the one-block messages. -/
theorem msgLens_mem (K ℓ : ℕ) (h : 1 ≤ ℓ) : 0 ∈ PolyHash.msgLens K ℓ ∧ K - 1 ∈ PolyHash.msgLens K ℓ :=
  ⟨Finset.mem_image.mpr ⟨0, by simp, by simp⟩, Finset.mem_image.mpr ⟨1, by simp; omega, by simp⟩⟩

/-- The bounds are below `1` as soon as `ℓ + 3 < 2^K` (e.g. `K = 127`, `ℓ < 2^127 − 3`). -/
theorem eps_lt_one (K ℓ : ℕ) (h : ℓ + 3 < 2 ^ K) :
    (uhfParams K ℓ).eps < 1 ∧ (pufParams K ℓ).eps < 1 := by
  have hpos : (0 : ℚ) < 2 ^ K := by positivity
  have h' : ((ℓ : ℚ) + 3) < 2 ^ K := by exact_mod_cast h
  refine ⟨?_, ?_⟩
  · show ((ℓ : ℚ) + 1) / 2 ^ K < 1
    rw [div_lt_one hpos]; linarith
  · show ((ℓ : ℚ) + 3) / 2 ^ K < 1
    rw [div_lt_one hpos]; exact h'

/-! ### The two theorems -/

/-- `ε = (ℓ + c)/2^K` as a real number. -/
theorem eps_cast (K ℓ c : ℕ) :
    (((ℓ + c : ℕ) : ℝ) / 2 ^ K) = ((((ℓ : ℚ) + c) / 2 ^ K : ℚ) : ℝ) := by
  push_cast; ring

/-- `ε = (ℓ + 3)/2^K` from the count `2^K (ℓ + 3)` of keys of `2K` bits. -/
theorem eps_puf (K ℓ : ℕ) :
    ((2 ^ K * (ℓ + 3) : ℕ) : ℝ) / 2 ^ (2 * K) = ((((ℓ : ℚ) + 3) / 2 ^ K : ℚ) : ℝ) := by
  push_cast
  rw [pow_mul, show ((2 : ℝ) ^ 2) ^ K = 2 ^ K * 2 ^ K by rw [← mul_pow]; norm_num]
  field_simp

/-- **`H_poly` is an `ε`-UHF** (Boneh–Shoup, Lemma 7.2) at `(K, ℓ)` when `2^K − 1` is prime: no
premises, a bounded cost (`N false`), for every registry. -/
theorem epsUHF_spec (R : Registry) (K ℓ : ℕ) (hp : (2 ^ K - 1).Prime) :
    Spec (EpsUHF (fun _ => uhfParams K ℓ) []) R (uhfSubmission R K ℓ) := by
  have : Fact (2 ^ K - 1).Prime := ⟨hp⟩
  have hK := two_le_of_prime hp
  have hH : UHF.HashIs K (PolyHash.msgLens K ℓ)
      (fun k m => DSL.AlgCall.ofImpl (uhfImpl K ℓ) EpsUHF.Alg.H
        (UHF.boundParamsWord (uhfParams K ℓ)) [k, m])
      (PolyHash.hashW K) := fun k m hk hm => hash_uhf K ℓ hK k m hk hm
  refine ⟨fun i _ I _ => ?_, fun a => ?_⟩
  · cases i
    · exact fun κ => UHF.wellFormed_game hH (fun t => t.length ≠ K)
        (fun k m _ _ h => h (length_encM _ _)) _ rfl
    · exact fun n A hA => (UHF.universal_game hH (ℓ + 1) (fun m₀ m₁ h₀ h₁ hne =>
        PolyHash.card_hashW_collision_le hK h₀ h₁ hne) _ rfl A hA).trans (le_of_eq (eps_cast K ℓ 1))
  · have hc : (uhfSubmission R K ℓ).algCost a = fun _ => N false (uhfParams K ℓ) (ℓ * (K - 1)) :=
      funext fun κ => ((Trace.full_machineC (hashProg false) 0 1 (clock false _)).cost _).trans
        (hashMachine_cost false _ _)
    rw [hc]
    apply CostRate.constant
    simp only [N, clock]
    omega

/-- **`H'_xpoly` is an `ε`-PUF** (Boneh–Shoup, Lemma 7.11) at `(K, ℓ)` when `2^K − 1` is prime:
no premises, a bounded cost (`N true`), for every registry. -/
theorem epsPUF_spec (R : Registry) (K ℓ : ℕ) (hp : (2 ^ K - 1).Prime) :
    Spec (EpsPUF (fun _ => pufParams K ℓ) []) R (pufSubmission R K ℓ) := by
  have : Fact (2 ^ K - 1).Prime := ⟨hp⟩
  have hK := two_le_of_prime hp
  have hH : UHF.HashIs (2 * K) (PolyHash.msgLens K ℓ)
      (fun k m => DSL.AlgCall.ofImpl (pufImpl K ℓ) EpsPUF.Alg.H
        (UHF.boundParamsWord (pufParams K ℓ)) [k, m])
      (PolyHash.pufW K) := fun k m hk hm => hash_puf K ℓ hK k m hk hm
  refine ⟨fun i _ I _ => ?_, fun a => ?_⟩
  · cases i
    · exact fun κ => UHF.wellFormed_game hH (fun t => t.length ≠ K)
        (fun k m _ _ h => h (length_encM _ _)) _ rfl
    · exact fun n A hA => (UHF.puf_game hH (2 ^ K * (ℓ + 3)) (fun m₀ h₀ f =>
        PolyHash.card_pufW_win_le hK h₀ f) _ rfl A hA).trans (le_of_eq (eps_puf K ℓ))
  · have hc : (pufSubmission R K ℓ).algCost a = fun _ => N true (pufParams K ℓ) (ℓ * (K - 1)) :=
      funext fun κ => ((Trace.full_machineC (hashProg true) 0 1 (clock true _)).cost _).trans
        (hashMachine_cost true _ _)
    rw [hc]
    apply CostRate.constant
    simp only [N, clock]
    omega

end SigabaNeo.Foundations.PolyUHF
