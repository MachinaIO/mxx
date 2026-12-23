import MxxImplPEExpLUT.Core.ExpLUT.AH.RedConst
import MxxImplPEExpLUT.Core.ExpLUT.AH.RedSecret
import MxxImplPEExpLUT.Core.ExpLUT.Prog.RedDecode
/-! Instantiate the reduction components with the raw-secret decoder. -/

set_option linter.unusedSectionVars false

namespace AdvancedEncryption.ExpLUT.Prog

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Tape Cslib Cslib.Probability
open AdvancedEncryption.PE AdvancedEncryption.PE.BranchingProgram AdvancedEncryption.PE.Generic
open SigabaNeo.Lattices.RingLWEWord (encLen)

variable (D : Dims) (kb : KeyBoxes D) (L : ℕ)

/-- The state words of instance words. -/
def IWR (w : List Bool) : Prop := ∃ i : CInst D, w = dwR D (enc D i)

/-- The length of the state words. -/
noncomputable def WR : ℕ := 1 + 2 * (rowsD D * (D.N * D.K))

/-- **The components of the reduction with the raw secret**: the five programs on `R + 2` tapes
(`setupP`: state word and attribute to `rawEnc` of a `rawSetup` sample, …) and their length
bounds, key queries cut at `L`. -/
structure RawComps (impl : Impl sig) (χfl : PMF (Rg D)) where
  /-- The scratch tapes. -/
  R : ℕ
  /-- The admissible raw secrets. -/
  Ok : RawSec D → Prop
  /-- The components. -/
  cs : Comps R (w8Codes (rawEnc D)) (spS D kb L (rawF D) (rawSetup D χfl) impl χfl
    (instR D [])) (setupR D (rawSetup D χfl) (instR D)) (IWR D) Ok
  /-- Their bounds. -/
  cb : CompBoundsP cs L (WR D)

variable {D kb L}

/-- **The `RedComps` of raw components**, with the decoder `decR D n` for instance words of at
most `n ≥ encLen rows N K` bits. -/
noncomputable def RawComps.toRedComps {impl : Impl sig} {χfl : PMF (Rg D)}
    (rc : RawComps D kb L impl χfl) (n : ℕ) (hn : encLen (rowsD D) D.N D.K ≤ n) :
    RedComps D kb L impl χfl where
  R := rc.R
  Sig := RawSec D
  f := rawF D
  setupS := rawSetup D χfl
  map_setupS i x := map_rawSetup D χfl i x
  nS := _
  senc := rawEnc D
  IW := IWR D
  Ok := rc.Ok
  W := WR D
  instOf := instR D
  cs := rc.cs
  cb := rc.cb
  P := decR D n
  dw := dwR D
  run_P i := run_decR D n hn i
  instOf_dw i := instR_dwR D i
  iw i := ⟨⟨i, rfl⟩, le_of_eq (length_dwR_enc D i), by rw [head_dwR_enc]; simp⟩
  La := (mpkEnc D).len + (skEnc D).len + (ctEnc D).len
  pubL := by omega
  keyL := by omega
  chalL := by omega

end AdvancedEncryption.ExpLUT.Prog
