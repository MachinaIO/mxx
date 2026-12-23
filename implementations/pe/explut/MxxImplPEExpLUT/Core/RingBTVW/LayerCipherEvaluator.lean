import MxxImplPEExpLUT.Core.RingBTVW.LayerGateSum
import SigabaNeoStd.Lattices.ProgAlgo.SimJoint

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo.Tape.ValVM Matrix Fresh PE.BranchingProgram
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape

/-- The encoded state of a ciphertext wire carries its evaluated public matrix, its
evaluated ciphertext row, and its ring value in the tape evaluator's field order. -/
def cipherWire {N K k r : ℕ} (u : Matrix (Fin r) (Fin 2 × Fin k) (Rq N K) ×
    Matrix (Fin 1) (Fin 2 × Fin k) (Rq N K) × Rq N K) : List Bool :=
  jointW (simWords N K k r 1 u)

/-- Correctness of joint-word NAND evaluation at every output wire. -/
theorem cipherWire_eval {N K k r : ℕ} {ι : Type*}
    {Γ : GadgetMatrix (Rq N K) (Fin r) (Fin 2 × Fin k)} (g : GadgetW N K k r Γ)
    (A : ι → Matrix (Fin r) (Fin 2 × Fin k) (Rq N K))
    (C : ι → Matrix (Fin 1) (Fin 2 × Fin k) (Rq N K)) (x : ι → Rq N K)
    (p : SLP ι) (w : Wire ι) :
    SLP.valueOf (fun i => cipherWire (A i,C i,x i)) (simOneW N K k 1 g.gad)
        (simStepJW N K k r 1 g.gad g.ginv) p w =
      cipherWire (slpPK Γ A p w, slpEnc Γ A x C p w, SLP.eval x p w) := by
  have swap := SLP.valueOf_map (fun i => (A i,C i,x i)) (Γ.G,0,1) (simStep Γ)
    (fun i => (A i,x i,C i)) (Γ.G,1,0) (encStep Γ)
    (fun u => (u.1,u.2.2,u.2.1)) (fun _ => rfl) rfl (fun _ _ => rfl) p w
  have row : (simRun Γ A C x p w).2.1 = slpEnc Γ A x C p w :=
    congrArg (fun u => u.2.2) swap
  have state : simRun Γ A C x p w = (slpPK Γ A p w, slpEnc Γ A x C p w, SLP.eval x p w) :=
    Prod.ext (simRun_fst ..) (Prod.ext row (simRun_snd_snd ..))
  unfold cipherWire
  change SLP.valueOf (fun i => jointW (colsW N K k r (A i), colsW N K k 1 (C i),
    (ringEnc N K).enc (x i))) _ _ p w = _
  rw [simValueOf_joint (by simp [g.gad_eq,colsW,length_matW,lenA]) g.ginv _ _ _
    (fun i => by simp [colsW,length_matW,lenA]) (fun i => by simp [colsW,length_matW,lenA])]
  rw [slpSimRunW_enc g, state]

def readBottom (N K k : ℕ) (wire : List Bool) :=
  concatN (1*(2*k)) fun j => rget N K (2*k+j) wire

theorem readBottom_enc {N K k : ℕ} (M : Matrix (Fin 2) (Fresh.Col k) (Rq N K)) :
    readBottom N K k (colsW N K k 2 M) = rowW N K k (Fresh.botRow M) := by
  apply concatN_eq_matW
  intro j hj
  have h : j < 2*k := by simpa using hj
  have e := rget_matW' (M.submatrix id (colE k)) (1 : Fin 2) (⟨j,h⟩ : Fin (2*k))
  simpa [colsW,Fresh.botRow,Nat.mod_eq_of_lt h] using e

end AdvancedEncryption.RingBTVW.LayerProgram
