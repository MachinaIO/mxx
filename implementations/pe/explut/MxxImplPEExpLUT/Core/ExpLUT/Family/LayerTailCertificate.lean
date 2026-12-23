import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerBlockCertificate

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape Tape.Prog Tape.Sym Prog EncW EncTight

def layerVariable : Poly := [([0,0,0,0,0,0,1],1)]
def tailRegisters := tailLayout layerVariable
def innerRegisters := aSet tailRegisters 39 layerVariable

set_option maxRecDepth 200000
set_option maxHeartbeats 30000000

theorem inner_restores : restores cinBody innerRegisters = true := by decide +kernel
theorem inner_sweeps : pDegree blockWeights (sweepWork cinBody innerRegisters) ≤ 14 := by decide +kernel

theorem bottom_restores : restores cinbotP tailRegisters = true := by decide +kernel
theorem bottom_sweeps : pDegree blockWeights (sweepWork cinbotP tailRegisters) ≤ 11 := by decide +kernel

theorem constant_restores : restores c0P tailRegisters = true := by decide +kernel
theorem constant_sweeps : pDegree blockWeights (sweepWork c0P tailRegisters) ≤ 10 := by decide +kernel

theorem message_restores : restores cmP tailRegisters = true := by decide +kernel
theorem message_sweeps : pDegree blockWeights (sweepWork cmP tailRegisters) ≤ 8 := by decide +kernel

def innerWork := pAdd (pC 1) (pAdd (pMul layerVariable (pAdd (sweepWork cinBody innerRegisters) (pC 2))) (pC 1))

theorem cin_layout (ρ : List ℕ) :
    TB cinP ρ tailRegisters tailRegisters ((2*top ρ+3)*pEval ρ innerWork) := by
  have body : Sound cinBody innerRegisters innerRegisters (sweepWork cinBody innerRegisters) := by
    intro r k u hu l hi ht
    have c := block_layout inner_restores r k u hu l hi ht
    exact ⟨c.1,c.2.2⟩
  have loop := Sound.loop (39 : Fin 104) (show cinBody.NoGrow from rfl) body
    (by decide +kernel : aLe innerRegisters innerRegisters = true) (σ := innerRegisters) (fun _ _ => le_rfl)
  have cpOK : absPrim (Prim.copy (39 : Fin 104) 35) tailRegisters = some innerRegisters := by decide +kernel
  have all := Sound.seq (show (cp (39 : Fin 104) 35).NoGrow from rfl) (Sound.prim cpOK) loop
  intro k u hu l hi ht
  have h := all ρ k u hu l hi ht
  have out := lenBoundT_le_const _ ((show cinP.NoGrow from rfl).map u) ht
  refine ⟨fun j => ?_,out,h.2⟩
  by_cases hj : j = 39
  · subst j
    exact (out (u 39)).trans (pEval_of_isTop (by decide : isTop (aGet tailRegisters 39) = true) ρ).ge
  · have b := h.1 j
    change _ ≤ bnd ρ (aSet tailRegisters (39 : Fin 104).val layerVariable) j at b
    simpa only [cinP,forN,bnd_aSet_apply,if_neg hj] using b

end AdvancedEncryption.ExpLUT.LayerFamily
