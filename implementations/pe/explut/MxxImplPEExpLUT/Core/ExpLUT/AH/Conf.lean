import MxxImplPEExpLUT.Core.ExpLUT.AH.Assembly
import MxxImplPEExpLUT.Core.ExpLUT.AH.Sim
import MxxImplPEExpLUT.Core.ExpLUT.Params.Noise
/-! Coefficient box coverage for the key sampler. -/

set_option linter.unusedSectionVars false

namespace AdvancedEncryption.ExpLUT.Prog

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices Matrix Cslib Cslib.Probability
open AdvancedEncryption.PE AdvancedEncryption.PE.BranchingProgram AdvancedEncryption.ExpLUT.Params
open scoped ENNReal

theorem two_le_Kc : 2 ≤ Kc := by rw [Kc_def]; norm_num

/-- **The concrete dimensions** (package P). -/
def Dc : Dims where
  e := en
  K := Kc
  b := bc
  mb := mbar
  hK := two_le_Kc
  hb := bc_le_Kc
  h2 := h2c
  hlt := hltc

instance : Nonempty (Wb Dc) := ⟨⟨0, by show 0 < mbar; rw [mbar_def]; positivity⟩⟩

/-- **Box coverage**: the small box shifted by any family with coefficients within `B` stays in
the big box. -/
def KbCover {D : Dims} (kb : KeyBoxes D) (B : ℕ) : Prop :=
  ∀ x ∈ kb.Small, ∀ s : PIdx (Wb D) (Jh D) D.K (2 ^ D.b) → Rg D, (∀ p, cnorm (s p) ≤ B) →
    x + s ∈ kb.Big

end AdvancedEncryption.ExpLUT.Prog
