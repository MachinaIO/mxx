import MxxStd.Examples.RegevPKE.Parse
import MxxStd.Examples.RegevPKE.Storage

/-! # Sampling a fresh seed and initializing the inlined state from the LWE input -/

namespace SigabaNeo.Examples.RegevPKE.Loader
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Lattices SigabaNeo.Lattices.RingLWEWord
open Cslib Cslib.Probability
open Turing.MultiTapeTM (frame)
open scoped SigabaNeo.Tape.Prog

variable {m n K : ℕ}

variable {κ : ℕ}

def packP (κ : ℕ) : Prog 13 :=
  prim (.tail 2) ⨾ prim (.clear 6) ⨾ appendP 6 2 (matrixBits κ) ⨾
  putW 0 [false] ⨾ prim (.clear 1) ⨾ drawMany 0 1 (fun b ↦ [b]) κ ⨾
  appendP 0 2 (rows κ*width κ) ⨾ appendP 0 6 (matrixBits κ)

def prepareP (κ : ℕ) : Prog 13 :=
  parseP (width κ) (matrixBits κ + rows κ * width κ) ⨾ packP κ

theorem checked_prepare (κ : ℕ) : (prepareP κ).Checked 2 :=
  .seq (checked_parse ..) (.seq (.prim _) (.seq (.prim _) (.seq (.appendP ..)
    (.seq (.putW ..) (.seq (.prim _) (.seq (.drawMany ..)
      (.seq (.appendP ..) (.appendP ..))))))))

theorem law_pack (p : Pair κ) (s : Store 13)
    (hs : s 2 = true :: (matrix p.1 ++ vector p.2)) :
    ((packP κ).law s).map (fun t ↦ t 0) =
      (unif (Seed κ)).map (fun ρ ↦ Handler.encode ρ p {}) := by
  have ha : (matrix p.1).length = matrixBits κ := matrix_length _
  rw [packP,law_seq_pure (law_prim ..),law_seq_pure (law_prim ..),
    law_seq_pure (law_appendP (by decide) ..),law_seq_pure (law_putW ..),
    law_seq_pure (law_prim ..),law_seq,law_fairBits (by decide) _ _ (by simp [Prim.apply]),
    BitString.uniformList,PMF.bind_map,PMF.bind_map,PMF.map_bind]
  conv => rhs; rw [PMF.map]
  congr 1
  funext ρ
  simp only [Function.comp_apply,law_seq_pure (law_appendP (by decide : (0:Fin 13) ≠ 2) ..),
    law_appendP (by decide : (0:Fin 13) ≠ 6),PMF.pure_map]
  simp [Prim.apply,hs,List.take_left' ha,List.drop_left' ha,List.take_of_length_le ha.le,
    List.take_of_length_le (vector_length p.2).le,Handler.encode_initial]

def inputBound (κ : ℕ) := maxInput (rows κ) (dim κ) (width κ)

noncomputable def prepare (κ : ℕ) : Machine :=
  (XProg.prog (prepareP κ)).toMachineT 0 0 (inputBound κ)

theorem run_prepare (p : Pair κ) :
    (prepare κ).run (instanceWord p) = (unif (Seed κ)).map (fun ρ ↦ Handler.encode ρ p {}) := by
  rw [prepare,XProg.run_toMachineT (.prog (prepareP κ)) (checked_prepare κ).wf
    0 0 (inputBound κ) _ (length_input p),
    XProg.law_prog,prepareP,law_seq_pure (law_parse ..)]
  exact law_pack p _ (parsed_input p)

end SigabaNeo.Examples.RegevPKE.Loader
