import LHDecoder
import LHStepInput
import LHPick2

/-!
# A refresh decoder's destination key column

A decoder column scope samples the four blocks of its object's root key (component tags `0..3`),
stacks them per key component (`concatRows`), selects the object component, slices one column and
reduces it to its own modulus. Row `a` of the result is column `col` of `rootKey … a k`.
-/

set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut RefreshTopProof.Gen

/-- **The destination key column** of a decoder column scope. -/
theorem key_slice {q n C : Nat} (hn : 0 < n) {model : HashModel} {key : ByteArray} {tag : Blob}
    {pre : List HashTagComponent} {domain sel : Int} {k : Fin 2} (hsel : sel = (k : Nat))
    {col : Nat} (hcol : col < C)
    {w0 w2 w1 w3 : ExactMatrix q n 1 C} {r0 r1 : ExactMatrix q n (1 + 1) C} {s : ExactMatrix q n (1 + 1) C}
    {c : ExactMatrix q n 2 1} {d : ExactMatrix q n 2 1}
    (h0 : hashSample model tag (pre ++ [.bytes wDomain, .u64Le domain, .bytes wComponent, .u64Le 0]) key w0)
    (h2 : hashSample model tag (pre ++ [.bytes wDomain, .u64Le domain, .bytes wComponent, .u64Le 2]) key w2)
    (hr0 : concatRows w0 w2 r0)
    (h1 : hashSample model tag (pre ++ [.bytes wDomain, .u64Le domain, .bytes wComponent, .u64Le 1]) key w1)
    (h3 : hashSample model tag (pre ++ [.bytes wDomain, .u64Le domain, .bytes wComponent, .u64Le 3]) key w3)
    (hr1 : concatRows w1 w3 r1)
    (hs : select sel [r0, r1] s)
    (hc : sliceMatrix s 0 2 (col : Int) (1 + (col : Int)) c) (hd : modulusReduceRuns c d) :
    ∀ a : Fin 2, MxxExponentLut.rowOf d a = RefreshTopProof.Gen.colOf (rootKey model key tag pre domain a k) ⟨col, hcol⟩ := by
  intro a
  have hdc : d = c := modulusReduce_same' hn hd
  subst hdc
  obtain ⟨p, hp, hsp⟩ := hs
  obtain ⟨-, -, -, -, -, -, -, -, hcell⟩ := hc
  have hpk : (p : Nat) = (k : Nat) := by
    have := hp.trans hsel
    exact_mod_cast this
  funext r x
  have hr : r = 0 := Subsingleton.elim _ _
  have hx : x = 0 := Subsingleton.elim _ _
  subst hr hx
  simp only [MxxExponentLut.rowOf, RefreshTopProof.Gen.colOf]
  rw [hcell a 0 (by simp) (by simp; omega), hsp]
  simp only [concatRows] at hr0 hr1
  rw [hashSample_eq h0] at hr0
  rw [hashSample_eq h2] at hr0
  rw [hashSample_eq h1] at hr1
  rw [hashSample_eq h3] at hr1
  obtain ⟨pv, hpv⟩ := p
  obtain ⟨kv, hkv⟩ := k
  simp only at hpk
  subst hpk
  obtain ⟨av, hav⟩ := a
  have hc' : ((col : Int).toNat + (0 : Fin 1).val) = col := by simp
  interval_cases pv <;> interval_cases av <;>
    simp [List.get, hr0, hr1, rootKey, hc']

end LHProof
