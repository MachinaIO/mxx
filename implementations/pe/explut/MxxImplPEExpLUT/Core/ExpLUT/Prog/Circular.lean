import MxxImplPEExpLUT.Core.ExpLUT.Prog.Words
import SigabaNeoStd.Lattices.Estimator.CircularMersenne

/-! # The circular Ring-LWE instance induced by ExpLUT dimensions -/

namespace AdvancedEncryption.ExpLUT.Prog

open SigabaNeo.Lattices SigabaNeo.Lattices.Estimator.CircularMersenne

/-- The helpers in the order of the key rows: `j ↦ (j / 2, j % 2)` (`finProdFinEquiv`). -/
def jhE (D : Dims) : Fin (D.b * 2) ≃ Jh D := finProdFinEquiv.symm

/-- The automorphism indices of the helpers, in the order of `jhE`. -/
noncomputable def jList (D : Dims) : List ℕ :=
  List.ofFn fun j : Fin (D.b * 2) => (setting D).idx (je D (jhE D j))

/-- The plain samples: the columns of `B` (`m̄ + K`), `d`, the second gadget halves of the helpers
(`K · 2b`). -/
def mCirc (D : Dims) : ℕ := D.mb + D.K + 1 + D.K * (D.b * 2)

/-- **The circular Ring-LWE parameters of the reduction.** -/
noncomputable def circParamsD (D : Dims) : CircularRingLWE.Params :=
  circParams D.N D.K (mCirc D) (by have := D.hK; omega) (jList D) D.K

end AdvancedEncryption.ExpLUT.Prog
