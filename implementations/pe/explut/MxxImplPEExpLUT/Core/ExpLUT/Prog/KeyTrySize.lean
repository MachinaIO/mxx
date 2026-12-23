import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyDigitsSize
import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyCorrectionSize
import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyAcceptSize

namespace AdvancedEncryption.ExpLUT.Prog
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Tape SigabaNeo.Tape.MVM Cslib
set_option backward.isDefEq.respectTransparency false
set_option backward.isDefEq.respectTransparency.types false

structure TrySizeInputs (D : Dims) (S : ℕ) : Prop extends PublicSizeInputs D S where
  trap : (Enum.list (α := Wb D × Fin D.K)).length ≤ S
  digits : (Enum.list (α := ZIdx (setting D).τ (setting D).E.W)).length ≤ S
  output : (Enum.list (α := KColt D)).length ≤ S
  assembly : (Enum.list (α := AssemblySource D)).length ≤ S

noncomputable def proposalBudget (D : Dims) (layers : ℕ) (S : ℕ) : ℕ :=
  keyDigitsBudget D layers S + S * (correctionCoordBudget D S + 1) +
    S * (3 * S * (D.N * D.K) + 6) + 8

theorem weight_proposalKeyC (D : Dims) (layers : ℕ) (S : ℕ) (h : TrySizeInputs D S) :
    codeWeight (proposalKeyC D layers) ≤ proposalBudget D layers S := by
  have hd := weight_keyDigitsC D layers S h.toPublicSizeInputs
  have hc := weight_correctionAppendC D S h.trap h.digits h.candidate Enum.list
  have hc' := Nat.mul_le_mul_right (correctionCoordBudget D S + 1) h.candidate
  have ha := weight_assembleC D
  have ha' := Nat.mul_le_mul h.output
    (Nat.add_le_add_right (Nat.mul_le_mul_right (D.N * D.K)
      (Nat.mul_le_mul_left 3 h.assembly)) 6)
  simp only [proposalKeyC, proposalC, correctionC, codeWeight, proposalBudget]
  omega

noncomputable def tryBudget (D : Dims) (layers : ℕ) (S B : ℕ) : ℕ :=
  proposalBudget D layers S + D.K + 3 * D.N + 3 * B + 3 * (D.K - B) +
    3 * S + 3 * codecSize (keyEnc D) + 119

theorem weight_tryKeyC (D : Dims) (layers : ℕ) (S B r : ℕ) (h : TrySizeInputs D S) :
    codeWeight (tryKeyC D layers B r) ≤ tryBudget D layers S B := by
  have hp := weight_proposalKeyC D layers S h
  have ha := weight_acceptC D B r
  have hc := h.candidate
  simp only [tryKeyC, codeWeight, tryBudget]
  omega

theorem size_tryKeyC (D : Dims) (layers : ℕ) (S B r : ℕ) (h : TrySizeInputs D S) :
    (compile (tryKeyC D layers B r)).size ≤ 100000 * tryBudget D layers S B :=
  (size_compile_weight _).trans (Nat.mul_le_mul_left _ (weight_tryKeyC D layers S B r h))

theorem weight_candidateC (D : Dims) (B : ℕ) :
    codeWeight (candidateC D B) ≤
      3 * B + 3 * (D.K - B) + 3 * D.N + 4 * (D.N * D.K) + 3 * nPI D + 120 := by
  have ht := weight_templateOpsC (candidateInitOps D B)
  simp only [candidateInitOps, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    TemplateWord.weightBound, length_encRM] at ht
  have hd : codeWeight decQC ≤ 100 := by decide
  simp only [candidateC, candidateInitC, bitsC, codeWeight, candidateInitOps]
  omega

noncomputable def candidateTryBudget (D : Dims) (layers : ℕ) (S B : ℕ) : ℕ :=
  tryBudget D layers S B + 3 * B + 3 * (D.K - B) + 3 * D.N +
    4 * (D.N * D.K) + 3 * nPI D + 120

theorem size_candidateTryC (D : Dims) (layers : ℕ) (S B r : ℕ) (h : TrySizeInputs D S) :
    (compile (candidateTryC D layers B r)).size ≤ 100000 * candidateTryBudget D layers S B := by
  apply (size_compile_weight _).trans
  apply Nat.mul_le_mul_left
  have hc := weight_candidateC D B
  have ht := weight_tryKeyC D layers S B r h
  simp only [candidateTryC, codeWeight, candidateTryBudget]
  omega

end AdvancedEncryption.ExpLUT.Prog
