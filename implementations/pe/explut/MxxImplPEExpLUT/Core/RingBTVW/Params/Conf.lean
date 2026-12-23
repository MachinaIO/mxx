import MxxImplPEExpLUT.Core.RingBTVW.ImplCorrect
import MxxImplPEExpLUT.Core.RingBTVW.ParamSupport
import MxxImplPEExpLUT.Core.RingBTVW.KeyBoxes
import MxxImplPEExpLUT.Core.RingBTVW.Params.Sizes

/-! Box widths and sampler configuration used by the low-level key machines. -/

namespace AdvancedEncryption.RingBTVW.Params

set_option maxRecDepth 100000

open SigabaNeo SigabaNeo.Lattices Matrix AdvancedEncryption.RingBTVW.Fresh Cslib
open AdvancedEncryption.PE AdvancedEncryption.PE.BranchingProgram AdvancedEncryption.PE.Gates
open AdvancedEncryption.PE.Gates.BPCircuit AdvancedEncryption.PE.Gates.BPWord
open AdvancedEncryption.RingBTVW.Concrete (pow_mul_le' pow_le_pow')
open scoped ENNReal

/-- The error law: centered binomial of width `16`. -/
noncomputable def χp : PMF (ZMod (2 ^ Kp)) :=
  SigabaNeo.Lattices.ModuleLWE.coeffLaw (2 ^ Kp) (SigabaNeo.Lattices.SecretDist.cbd 16)

/-- The radius of the small box. -/
noncomputable def Sp : ℕ := 2 ^ (Bp - 1) - 1 - τp

theorem hBp : 2 ^ Bp ≤ 2 ^ Kp := pow_le_pow' (by rw [Bp_def, Kp_def]; norm_num)

theorem one_le_Bp : 1 ≤ Bp := by rw [Bp_def]; norm_num

/-- `2 τ + 2 ≤ 2^{B−1}`. -/
theorem hτM : 2 * τp + 2 ≤ 2 ^ (Bp - 1) := by
  have h1 : 2 * τp + 2 ≤ 2 ^ (Eτ + 2) := by
    unfold τp
    rw [pow_add]
    have : 1 ≤ 2 ^ Eτ := Nat.one_le_two_pow
    omega
  exact h1.trans (pow_le_pow' (by rw [Eτ_def, Bp_def]; norm_num))

/-- The box arithmetic, with the large numbers as variables. -/
theorem box_arith (M τ : ℕ) (h : 2 * τ + 2 ≤ M) :
    M - 1 - 2 * τ ≤ M - 1 ∧ M - 1 - τ + τ ≤ M - 1 ∧ M - 1 - 2 * τ + τ ≤ M - 1 - τ ∧
      1 ≤ M - 1 - τ ∧ M - 1 - τ ≤ M := by
  omega

theorem Sp_le : Sp ≤ 2 ^ (Bp - 1) := (box_arith _ _ hτM).2.2.2.2

/-- A column of the gadget. -/
def c₀p : Col kp := (0, ⟨0, Nat.succ_pos _⟩)

/-- The binary decomposition of a ring element. -/
noncomputable def decp (u : Rg Np Kp) : Col kp → Rg Np Kp := fun c =>
  (Sdw (N := Np) hkp).Γ₁.ginv (Matrix.of fun _ _ => u) c c₀p

/-- The number of coins of the big box. -/
noncomputable def mBp : ℕ := (dp + (1 + (2 * kp + 2 * kp))) * Np * Bp

theorem card_coefP :
    Fintype.card (Coef dp (TrapCol kp) Np) = (dp + (1 + (2 * kp + 2 * kp))) * Np := by
  rw [Fintype.card_prod, Fintype.card_sum, Fintype.card_fin, Fintype.card_fin, Fintype.card_sum,
    Fintype.card_sum, Fintype.card_fin, card_colP]

theorem hmBp : Fintype.card (Coef dp (TrapCol kp) Np) * Bp = mBp := by rw [card_coefP]; rfl

/-- **The parameters.** -/
noncomputable def confP : Conf Np Kp kp where
  hN := Np_pos
  d := dp
  χc := χp
  mχ := 16 + 16
  hχ := BitLaw.cbd 16
  w := wP
  mB := mBp
  emb := keyEmb Bp hBp mBp hmBp
  Small := keyBall (2 ^ Kp) dp (TrapCol kp) Np Sp
  dec := decp
  L := bpLen

end AdvancedEncryption.RingBTVW.Params
