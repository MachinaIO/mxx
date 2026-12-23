import MxxStd.Examples.PKEBit
import MxxStd.Examples.RegevPKE.Arithmetic
import CslibFrontier.Probability.PMF.Bind

/-!
# A single seed query

Both programs leave the requested seed in register 3, in addition to the
framed request with its explicit response limit on register 1. The unconsumed
part of the input stays on register 4.
-/

namespace SigabaNeo.Examples.RegevPKE.Code
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Lattices SigabaNeo.Lattices.Algo
open Cslib Cslib.Probability Matrix
open scoped SigabaNeo.Tape.Prog
open Turing

def request (κ L : ℕ) : Program :=
  prim (.copy 5 3) ⨾ writeFixed 5 1 κ ⨾ writeTail 1 (List.replicate L true)

def keyPre (κ L : ℕ) : Program :=
  drawMany 3 7 (fun b ↦ [b]) κ ⨾ request κ L

def encPre (κ L : ℕ) : Program :=
  dropN (2*κ+1) 4 ⨾ readFixed 4 3 κ ⨾ request κ L

def staged (L : ℕ) (x ρ : List Bool) : Mem :=
  Function.update (Function.update (inputStore 4 x) 3 ρ) 1
    (MultiTapeTM.frame ρ ++ List.replicate L true)

def answered (L : ℕ) (x ρ a : List Bool) : Mem :=
  Function.update (staged L x ρ) 0 a

theorem clean_input (x : List Bool) : Clean (inputStore 4 x) := by
  intro j hj
  have h : j ≠ 4 := by intro e; subst j; exact absurd hj (by decide)
  simp [inputStore, h]

theorem clean_answered (L : ℕ) (x ρ a : List Bool) : Clean (answered L x ρ a) :=
  (((clean_input x).update (i := 3) (by decide) _).update (i := 1) (by decide) _).update
    (by decide) _

variable {κ L : ℕ} {x ρ : List Bool}

theorem checked_request : (request κ L).Checked 0 :=
  .seq (.prim _) (.seq (.writeFixed ..) (.writeTail ..))

theorem checked_keyPre : (keyPre κ L).Checked 0 :=
  .seq (.drawMany ..) checked_request

theorem checked_encPre : (encPre κ L).Checked 0 :=
  .seq (.dropN ..) (.seq (.readFixed ..) checked_request)

theorem law_request (x : List Bool) (h : ρ.length = κ) :
    (request κ L).law (Function.update (inputStore 4 x) 3 ρ) = PMF.pure (staged L x ρ) := by
  rw [request, law_seq_pure (law_prim ..), law_seq_pure (law_writeFixed (by decide) _
    (by simp [Prim.apply, h])), law_writeTail]
  simp [staged, inputStore, Prim.apply]
  congr 1
  funext i
  by_cases hi : i = 5
  · subst i; simp
  · simp [Function.update_apply, hi]

theorem law_keyPre (κ L : ℕ) (x : List Bool) :
    (keyPre κ L).law (inputStore 4 x) =
      (BitString.uniformList κ).map (staged L x) := by
  rw [keyPre, law_seq, law_fairBits (by decide) _ _ (by simp [inputStore]), PMF.bind_map]
  change _ = (BitString.uniformList κ).bind _
  apply PMF.bind_congr_on_support
  intro ρ h
  have h3 : (inputStore (4 : TapeId) x) 3 = [] := rfl
  simp only [Function.comp_apply, h3, List.nil_append]
  exact law_request x (BitString.length_of_mem_support_uniformList h)

def seedOf (κ : ℕ) (x : List Bool) := field κ (x.drop (2*κ+1))
def restOf (κ : ℕ) (x : List Bool) := (x.drop (2*κ+1)).drop (2*κ)

theorem law_encPre (κ L : ℕ) (x : List Bool) :
    (encPre κ L).law (inputStore 4 x) =
      PMF.pure (staged L (restOf κ x) (seedOf κ x)) := by
  rw [encPre, law_seq_pure (law_dropN ..), law_seq_pure (law_readFixed (by decide) ..)]
  have e : (seedOf κ x).length = κ := length_field ..
  simpa [inputStore, restOf, seedOf] using (law_request (L := L) (restOf κ x) e)

def encInput (κ : ℕ) (ρ : List Bool) {m K : ℕ} (b : Vec m K) (μ : Bool) :=
  encodeTuple [input κ, publicKey ρ b, [μ]]

def encRest {m K : ℕ} (b : Vec m K) (μ : Bool) :=
  MultiTapeTM.frame (vector b) ++ MultiTapeTM.frame [μ]

theorem enc_fields {m K : ℕ} (hρ : ρ.length = κ) (b : Vec m K) (μ : Bool) :
    seedOf κ (encInput κ ρ b μ) = ρ ∧ restOf κ (encInput κ ρ b μ) = encRest b μ := by
  have len : (MultiTapeTM.frame (input κ)).length = 2*κ+1 := by
    simp [input]
  have eq : (encInput κ ρ b μ).drop (2*κ+1) = payload ρ ++ encRest b μ := by
    rw [encInput, encodeTuple_cons, List.drop_left' len, encodeTuple_cons, encodeTuple_single,
      publicKey, frame_append, List.append_assoc]
    rfl
  unfold seedOf restOf
  rw [eq]
  constructor
  · rw [← hρ, field_payload]
  · rw [List.drop_left' (by rw [payload_length, hρ])]

end SigabaNeo.Examples.RegevPKE.Code
