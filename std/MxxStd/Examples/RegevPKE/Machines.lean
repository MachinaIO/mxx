import MxxStd.Examples.RegevPKE.MachineBounds
import MxxStd.Machines.SingleQuery
import MxxStd.Machines.Prog.FramedKit

/-!
# Three clocked machines

The stateful laws in this file keep the complete state returned by the
external oracle. They apply to any state type. Key generation can start from
a history that already contains the chosen seed.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.Tape Code
open Turing

abbrev ArrayA (κ : ℕ) := Mat (rows κ) (dim κ) (width κ)
abbrev Secret (κ : ℕ) := Vec (dim κ) (width κ)
abbrev Product (κ : ℕ) := Vec (rows κ) (width κ)
abbrev Pair (κ : ℕ) := Public (rows κ) (dim κ) (width κ)
abbrev CT (κ : ℕ) := Cipher (dim κ) (width κ)
abbrev Seed := Coins
abbrev Hash (σ : Type) := Fin 2 × List Bool → StateT σ PMF (List Bool)

def ports : Fin 3 ↪ Fin 84 := Fin.castLEEmb (by decide)

def keyPlan (κ : ℕ) : SingleQuery 84 2 where
  op := 0
  ports := ports
  input := 4
  output := 6
  key := 3
  cap := 2*κ+1
  width := κ
  limit := matrixBits κ
  extra := keySweeps (rows κ) (dim κ) (width κ) (noise κ)
  before := keyPre κ (matrixBits κ)
  after := keyPost κ (rows κ) (dim κ) (width κ) (noise κ)

def encBound (κ : ℕ) := 2*κ+1 + (2*(κ+rows κ*width κ)+1 + 3)

def encPlan (κ : ℕ) : SingleQuery 84 2 where
  op := 0
  ports := ports
  input := 4
  output := 6
  key := 3
  cap := encBound κ
  width := κ
  limit := matrixBits κ
  extra := encSweeps (rows κ) (dim κ) (width κ)
  before := encPre κ (matrixBits κ)
  after := encPost (rows κ) (dim κ) (width κ)

theorem valid_key (κ : ℕ) : (keyPlan κ).Valid := by
  refine ⟨checked_keyPre, checked_keyPost.wf, sweep_key, ?_⟩
  intro x s hs
  change s ∈ ((keyPre κ (matrixBits κ)).law (inputStore 4 (x.take (2*κ+1+1)))).support at hs
  rw [law_keyPre, PMF.mem_support_map_iff] at hs
  obtain ⟨ρ,hρ,rfl⟩ := hs
  exact ⟨BitString.length_of_mem_support_uniformList hρ,rfl,rfl,rfl⟩

theorem valid_enc (κ : ℕ) : (encPlan κ).Valid := by
  refine ⟨checked_encPre, checked_encPost.wf, sweep_enc, ?_⟩
  intro x s hs
  change s ∈ ((encPre κ (matrixBits κ)).law (inputStore 4 (x.take (encBound κ+1)))).support at hs
  rw [law_encPre, PMF.support_pure, Set.mem_singleton_iff] at hs
  subst s
  exact ⟨Prog.length_field _ _,rfl,rfl,rfl⟩

def decBound (κ : ℕ) :=
  2*κ+1 + (2*(dim κ*width κ)+1 + (2*(dim κ*width κ + width κ)+1))

def decCode (κ : ℕ) := decP κ (dim κ) (width κ)
def decClock (κ : ℕ) :=
  let n := decBound κ
  let z := (decCode κ).size
  2*n+2 + (z + decSweeps (dim κ) (width κ)) * (2*(n+z)+5) + (2*(n+z)+2)

noncomputable def decoder (κ : ℕ) : Machine :=
  FramedKit.machineC (.prog (decCode κ)) 4 6 (decClock κ)

/-- The primitive's signature is independent of the oracle. The implementation
has both channels in the allowed model and only uses channel zero. -/
noncomputable def impl : Implementation := fun κ ↦
  { machine := fun a ↦ match a with
      | .KeyGen => (keyPlan κ).machine
      | .Enc => (encPlan κ).machine
      | .Dec => (decoder κ).liftOps 2
    deterministic := fun a h ↦ by
      cases a
      · exact absurd h (by decide)
      · exact absurd h (by decide)
      · exact Machine.deterministic_liftOps _ _
          (FramedKit.deterministic_machineC _ (XProg.coinFree_prog deterministic_decP) _ _ _) }

variable {σ : Type} {κ : ℕ} (H : Hash σ) (st : σ)

theorem run_key (G : Seed κ → PMF (ArrayA κ × σ))
    (hG : ∀ ρ, H (0,List.ofFn ρ) st = (G ρ).map fun r ↦ (matrix r.1, r.2)) :
    ((impl κ).machine .KeyGen).runWith H (encodeTuple [input κ]) st =
      (unif (Seed κ)).bind fun ρ ↦
        (G ρ).bind fun r ↦
          (keyLaw (List.ofFn ρ) r.1 (noise κ)).map (fun w ↦ (w,r.2)) := by
  change (keyPlan κ).machine.runWith H _ st = _
  rw [SingleQuery.run _ (valid_key κ)]
  simp only [keyPlan, SingleQuery.start, law_keyPre, BitString.uniformList, PMF.bind_map,
    Function.comp_def]
  congr 1
  funext ρ
  have tk : (List.ofFn ρ).take κ = List.ofFn ρ := List.take_of_length_le (by simp)
  have h3 (x : List Bool) : staged (matrixBits κ) x (List.ofFn ρ) 3 = List.ofFn ρ := rfl
  rw [h3,tk,hG,PMF.bind_map]
  congr 1
  funext r
  have len : (matrix r.1).length = matrixBits κ := matrix_length _
  rw [Function.comp_apply, List.take_of_length_le len.le]
  exact congrArg (PMF.map (fun w ↦ (w,r.2))) (law_keyPost _ (List.length_ofFn) r.1 _)

theorem run_enc (ρ : Seed κ) (A : ArrayA κ) (b : Product κ) (μ : Bool)
    (st' : σ) (hit : H (0,List.ofFn ρ) st = PMF.pure (matrix A,st')) :
    ((impl κ).machine .Enc).runWith H (encInput κ (List.ofFn ρ) b μ) st =
      (encLaw (A,b) μ).map (fun w ↦ (w,st')) := by
  have len : (encInput κ (List.ofFn ρ) b μ).length ≤ encBound κ + 1 := by
    simp only [encInput, Prog.encodeTuple_cons, Prog.encodeTuple_nil, List.length_append,
      Prog.length_frame, publicKey, List.length_ofFn, vector_length, input, DSL.bits_unary,
      List.length_replicate, List.length_cons, List.length_nil, encBound]
    omega
  change (encPlan κ).machine.runWith H _ st = _
  rw [SingleQuery.run _ (valid_enc κ)]
  obtain ⟨hρ,hr⟩ := enc_fields (List.length_ofFn (f := ρ)) b μ
  simp only [encPlan, SingleQuery.start, List.take_of_length_le len, law_encPre, hρ,hr,
    PMF.pure_bind]
  have h3 : staged (matrixBits κ) (encRest b μ) (List.ofFn ρ) 3 = List.ofFn ρ := rfl
  have lenA : (matrix A).length = matrixBits κ := matrix_length _
  rw [h3,List.take_of_length_le (by simp),hit,PMF.pure_bind, List.take_of_length_le lenA.le]
  exact congrArg (PMF.map (fun w ↦ (w,st'))) (law_encPost _ _ A b μ)

theorem run_dec (x : Secret κ) (c : CT κ) :
    ((impl κ).machine .Dec).runWith H (decInput κ x c) st =
      PMF.pure (encodeTuple [[decrypt x c]],st) := by
  have len : (decInput κ x c).length ≤ decBound κ := by
    simp only [decInput, Prog.encodeTuple_cons, Prog.encodeTuple_nil, List.length_append,
      Prog.length_frame, ciphertext_length, vector_length, input, DSL.bits_unary,
      List.length_replicate, List.length_nil, decBound]
    omega
  have hc : (decCode κ).Checked 7 := checked_decP
  have clk := FramedKit.totalTimeT_le (FramedKit.xubp_prog
    (sweep_dec (κ := κ) (n := dim κ) (K := width κ) (decBound κ))) 4 6
  change ((decoder κ).liftOps 2).runWith H _ _ = _
  rw [Machine.runWith_liftOps, decoder, FramedKit.run_machineC (T := decClock κ) (.prog (decCode κ)) hc.wf _ _ clk _ len,
    XProg.law_prog, decCode, law_decP (le_trans (by decide) (width_ge κ)), PMF.pure_map]

end SigabaNeo.Examples.RegevPKE
