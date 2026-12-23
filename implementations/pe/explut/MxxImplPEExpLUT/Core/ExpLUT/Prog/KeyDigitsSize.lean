import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyPublicSize

namespace AdvancedEncryption.ExpLUT.Prog
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Tape SigabaNeo.Tape.MVM Cslib
set_option backward.isDefEq.respectTransparency false
set_option backward.isDefEq.respectTransparency.types false

theorem weight_targetC (D : Dims) (layers : ℕ) : codeWeight (targetC D layers) ≤
    3 * mpkDOffset D layers + 3 * (((setting D).E.W - 1) * (D.N * D.K)) + 8 := by
  have hh := weight_natC 2 rB1 (mpkDOffset D layers)
  have ht := weight_natC 2 rB1 (((setting D).E.W - 1) * (D.N * D.K))
  simp only [targetC, targetHeadC, codeWeight]
  omega

noncomputable def keyDigitsBudget (D : Dims) (layers : ℕ) (S : ℕ) : ℕ :=
  2 ^ D.b * (publicRowBudget D S + 1) + 3 * mpkDOffset D layers +
    3 * (((setting D).E.W - 1) * (D.N * D.K)) + 3 * (setting D).E.W + 3 * D.K + 113

theorem weight_keyDigitsC (D : Dims) (layers : ℕ) (S : ℕ) (h : PublicSizeInputs D S) :
    codeWeight (keyDigitsC D layers) ≤ keyDigitsBudget D layers S := by
  have hp := weight_publicRowsAppendC D S h Enum.list
  have hl : (Enum.list (α := Fin (setting D).E.W)).length = 2 ^ D.b := len_fin _
  rw [hl] at hp
  have ht := weight_targetC D layers
  have hw := weight_natC rQc rB1 (setting D).E.W
  have hk := weight_natC rQk rB1 D.K
  have hd : codeWeight decRowsC ≤ 100 := by decide
  simp only [keyDigitsC, publicRowsC, codeWeight, keyDigitsBudget]
  omega

theorem size_keyDigitsC (D : Dims) (layers : ℕ) (S : ℕ) (h : PublicSizeInputs D S) :
    (compile (keyDigitsC D layers)).size ≤ 100000 * keyDigitsBudget D layers S :=
  (size_compile_weight _).trans (Nat.mul_le_mul_left _ (weight_keyDigitsC D layers S h))

end AdvancedEncryption.ExpLUT.Prog
