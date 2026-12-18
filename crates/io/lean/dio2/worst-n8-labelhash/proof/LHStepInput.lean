import Stage_evaluate
import LHSite
import LHFinal

/-!
# The step input of the label-hash evaluation

The rows of a step input `S_i` (`crates/io/DIO2-SPEC.md` section 5) are encodings under the step
mask `(s_i, 1)` whose keys are the root keys of step domain `i`, sampled from the root hash key
(`step::root_key`): `rns-bgg/root-input/dio2/<object>` with an optional member, then the domain
and the key component, and `rns-bgg/root-lut-a` with the automorphism index for the helpers.
-/

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

/-- `rns-bgg/root-input/dio2/one-private` -/
def tagOnePrivate : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]

/-- `rns-bgg/root-input/dio2/state` -/
def tagState : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 115, 116, 97, 116, 101]

/-- `rns-bgg/root-input/dio2/label-0` -/
def tagLabel : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]

/-- `rns-bgg/root-input/dio2/chain` -/
def tagChain : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 99, 104, 97, 105, 110]

/-- `rns-bgg/root-lut-a` -/
def tagHelper : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]

/-- `domain` -/
def wDomain : Blob := [100, 111, 109, 97, 105, 110]

/-- `component` -/
def wComponent : Blob := [99, 111, 109, 112, 111, 110, 101, 110, 116]

/-- `member` -/
def wMember : Blob := [109, 101, 109, 98, 101, 114]

/-- The root key of a step-input object: the four components sampled from the root hash key. -/
noncomputable def rootKey {q n c : Nat} (model : HashModel) (key : ByteArray) (tag : Blob)
    (pre : List HashTagComponent) (domain : Int) : Fin 2 → Fin 2 → ExactMatrix q n 1 c :=
  ![![model.sample q n 1 c key (completeHashTag tag
        (pre ++ [.bytes wDomain, .u64Le domain, .bytes wComponent, .u64Le 0])),
      model.sample q n 1 c key (completeHashTag tag
        (pre ++ [.bytes wDomain, .u64Le domain, .bytes wComponent, .u64Le 1]))],
    ![model.sample q n 1 c key (completeHashTag tag
        (pre ++ [.bytes wDomain, .u64Le domain, .bytes wComponent, .u64Le 2])),
      model.sample q n 1 c key (completeHashTag tag
        (pre ++ [.bytes wDomain, .u64Le domain, .bytes wComponent, .u64Le 3]))]]

/-- The substitution `X ↦ X^k` of the helper of automorphism `k` (the identity for an even `k`). -/
noncomputable abbrev helperMask {n : Nat} (k : Nat) (sm : ErrorPoly n) : ErrorPoly n := substT k sm

/-- **A step input** `S_i` of step domain `domain` (`DIO2-SPEC.md` section 5): every row an
encoding under the mask `(sm, 1)` with the root key of its object, with error at most `B`.
`ONEPRIV` targets `(t, 1) G`, `STATE` the state monomial `X^(2 z) (t, 1) G`, the label members
their clear payloads `a_r (s, 1) G`, `ONEPUB` (label member `v`) `(s, 1) G`, the helper of
automorphism `2 k + 1` `(σ(s), 1) G`, and the hint is `s B + e_b` for the anchor `B`. -/
structure StepInput {q c v h : Nat} (model : HashModel) (key : ByteArray) (domain : Int)
    (G : ExactMatrix q 8 1 c) (sm tp : ErrorPoly 8) (z : Nat) (B : Nat)
    (priv : Fin 2 → ExactMatrix q 8 1 c) (state : Fin 2 → ExactMatrix q 8 1 c)
    (label : Fin v → Fin 2 → ExactMatrix q 8 1 c) (labelPayload : Fin v → ErrorPoly 8)
    (pub : Fin 2 → ExactMatrix q 8 1 c) (helper : Fin 8 → Fin 2 → ExactMatrix q 8 1 c)
    (anchor : Fin 2 → ExactMatrix q 8 1 h) (hint : ExactMatrix q 8 1 h) : Prop where
  priv : Rel sm (rootKey model key tagOnePrivate [] domain)
    (fun j ↦ reducePoly q 8 (unitPair tp j) • G) priv B
  state : Rel sm (rootKey model key tagState [] domain)
    (fun j ↦ reducePoly q 8 (Xe (2 * z) * unitPair tp j) • G) state B
  label : ∀ r : Fin v, Rel sm (rootKey model key tagLabel [.bytes wMember, .integer r] domain)
    (fun j ↦ reducePoly q 8 (labelPayload r * unitPair sm j) • G) (label r) B
  labelMonomial : ∀ r : Fin v, ∃ e : Nat, e < 16 ∧ labelPayload r = Xe e
  pub : Rel sm (rootKey model key tagLabel [.bytes wMember, .integer v] domain)
    (fun j ↦ reducePoly q 8 (unitPair sm j) • G) pub B
  helper : ∀ k : Fin 8, Rel sm (rootKey model key tagHelper [.integer (2 * k + 1)] domain)
    (fun j ↦ reducePoly q 8 (unitPair (helperMask (2 * k + 1) sm) j) • G) (helper k) B
  hint : ∃ eb : ErrorMatrix 8 1 h, CoeffBound eb B ∧
    hint = Mxx.ExponentLut.Refresh.maskPart (reducePoly q 8 sm) anchor + reduceMatrix q 8 1 h eb

/-- The helper hypotheses of a LUT (`hhelp` of the generated LUT theorems): branch `i` reads the
helper member `sel i` of the step input, of automorphism `index i = 2 sel i + 1`. -/
theorem StepInput.helper_at {q c v h : Nat} {model : HashModel} {key : ByteArray} {domain : Int}
    {G : ExactMatrix q 8 1 c} {sm tp : ErrorPoly 8} {z B : Nat}
    {priv state : Fin 2 → ExactMatrix q 8 1 c} {label : Fin v → Fin 2 → ExactMatrix q 8 1 c}
    {labelPayload : Fin v → ErrorPoly 8} {pub : Fin 2 → ExactMatrix q 8 1 c}
    {helper : Fin 8 → Fin 2 → ExactMatrix q 8 1 c} {anchor : Fin 2 → ExactMatrix q 8 1 h}
    {hint : ExactMatrix q 8 1 h}
    (S : StepInput model key domain G sm tp z B priv state label labelPayload pub helper anchor hint)
    {W : Nat} (index sel : Nat → Int) (hidx : ∀ i, i < W → index i = 2 * sel i + 1)
    (hodd : ∀ i, i < W → Odd (index i).toNat) :
    ∀ i (hi : i < W) (pos : Fin 8), ((pos : Nat) : Int) = sel i →
      Rel sm (rootKey model key tagHelper [.integer (index i)] domain)
        (fun j ↦ reducePoly q 8 (unitPair (substitution (index i).toNat (hodd i hi) sm) j) • G)
        (helper pos) B := by
  intro i hi pos hpos
  have h := S.helper pos
  have e : index i = 2 * ((pos : Nat) : Int) + 1 := by rw [hidx i hi, ← hpos]
  have e' : (index i).toNat = 2 * (pos : Nat) + 1 := by rw [e]; omega
  have hs : substitution (index i).toNat (hodd i hi) sm = helperMask (2 * (pos : Nat) + 1) sm := by
    rw [helperMask, ← substT_eq (hodd i hi), e']
  rw [hs, e]
  simpa using h

end LHProof
