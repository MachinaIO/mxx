import MxxImplPEExpLUT.Core.RingBTVW.IdealViews
import MxxImplPEExpLUT.Core.RingBTVW.LayerGameBridge
import MxxImplPEExpLUT.Core.RingBTVW.LayerHybridLoss
import MxxImplPEExpLUT.Core.RingBTVW.Security

namespace AdvancedEncryption.RingBTVW.LayerProgram.Hybrids

open SigabaNeo SigabaNeo.Lattices Matrix Fresh Family Cslib Cslib.Probability PE.BranchingProgram
open scoped ENNReal

set_option maxRecDepth 10000
set_option maxHeartbeats 1400000

variable {S : ℕ} (hS : 0 < S) (t : ℕ)
local notation "n" => (t+1)
local notation "m" => (parameterIndex S n)
local notation "cfg" => (config m (predicateBound S n))
local notation "ringS" => (ringAt m n)
local notation "cols" => Fin (Conf.d cfg)
local notation "digitsK" => (digits m)
local notation "PubKey" => MPK ringS cols (TrapCol digitsK)
local notation "Cipher" => Ciphertext ringS cols (TrapCol digitsK)
local notation "noise" => (polyOf (N := degree m) (Conf.χc cfg))
local notation "flood" => (Encryption.flood (digit_capacity m) cfg n)
local notation "rest" => (Encryption.rest (digit_capacity m) cfg n)
local notation "trap" => (PMF.map (toB₁ ringS) (inst3Real (k := digitsK) noise))
local instance : Nonempty cols := ⟨⟨0,Nat.two_pow_pos _⟩⟩
local instance : DecidableEq (ringS).ctBits.Index :=
  inferInstanceAs (DecidableEq (Fin 2 × Col digitsK × Fin digitsK × Fin (degree m)))

/-- `H0`: the real `(mpk, ct₀)`. -/
noncomputable def V0 (x : (Growing.Attribute n)) : PMF (PubKey × Cipher) :=
  realGame (Wd := cols) (flood) (noise) (inputBits x) false

/-- `H1`: `B_j = B₀ W_j + ψ_j G̲`. -/
noncomputable def V1 (x : (Growing.Attribute n)) : PMF (PubKey × Cipher) :=
  viewW (trap) (PMF.uniformOfFintype _) (rest) (flood) (inputBits x) false
    (realCj (inputBits x))

/-- `H2`: flooded encodings. -/
noncomputable def V2 (x : (Growing.Attribute n)) : PMF (PubKey × Cipher) :=
  viewW (trap) (PMF.uniformOfFintype _) (rest) (flood) (inputBits x) false
    floodCj

/-- The view of hybrid 3 for the Ring-LWE pair `(a, b)`. -/
noncomputable def F3 (x : (Growing.Attribute n))
    (ab : Matrix (Fin 1) (Col digitsK) (Rg (degree m) (modulusBits m)) × Matrix (Fin 1) (Col digitsK) (Rg (degree m) (modulusBits m))) :
    PMF (PubKey × Cipher) :=
  viewW (PMF.pure (toB₁ (ringS) ab)) (PMF.uniformOfFintype _) (rest)
    (flood) (inputBits x) false floodCj

/-- `H3`: `B₁` uniform. -/
noncomputable def V3 (x : (Growing.Attribute n)) : PMF (PubKey × Cipher) :=
  viewW lawB₁u (PMF.uniformOfFintype _) (rest) (flood) (inputBits x) false floodCj

/-- The view of hybrid 5 for the normal-form instance. -/
noncomputable def F5 (x : (Growing.Attribute n)) (i : Pub (cols) (Rg (degree m) (modulusBits m)) digitsK × Pub (cols) (Rg (degree m) (modulusBits m)) digitsK) :
    PMF (PubKey × Cipher) :=
  reduction5 (S := ringS) lawRmBin (flood) (inputBits x) false i

/-- `H5`: the ciphertext's `(c₀, c₁, κ)` uniform. -/
noncomputable def V5 (x : (Growing.Attribute n)) : PMF (PubKey × Cipher) :=
  h5View (Wd := cols) lawB₁u (flood) (inputBits x) false

/-- `H6`: the final view. -/
noncomputable def V6 (x : (Growing.Attribute n)) : PMF (PubKey × Cipher) :=
  finalView (Wd := cols) lawB₁u (flood) (inputBits x) false

theorem V0_close (x : (Growing.Attribute n)) : CloseTo (V0 (S := S) t x) (V1 (S := S) t x) (delta1 (ringS) (cols)) := by
  have h := (hybrid1 (Wd := cols) (trap) (PMF.uniformOfFintype _)
    (lawCoins (rest) (flood)) (inputBits x) false).symm
  unfold V0 V1 realGame
  have w := viewW_real_eq (S := ringS) (Wd := cols) trap (PMF.uniformOfFintype _) rest flood (inputBits x) false
  convert h using 2 <;> first | exact w | rfl

theorem V1_close {ε : ℝ≥0∞}
    (hflood : ∀ v ∈ (rest).support, ∀ w : JC (ringS) → (cols → Bool),
      CloseTo ((flood).map fun e j => e j + v.2.1 * wMat w j) (flood) ε)
    (x : (Growing.Attribute n)) : CloseTo (V1 (S := S) t x) (V2 (S := S) t x) ε :=
  (hybrid4 (trap) (PMF.uniformOfFintype _) (rest) (flood) (inputBits x) false
    hflood).symm

theorem V2_eq (x : (Growing.Attribute n)) : V2 (S := S) t x = (inst3Real (k := digitsK) (noise)).bind (F3 (S := S) t x) := by
  unfold V2
  refine (viewW_bind_B₁ (S := ringS) (Wd := cols) (rest) (flood)
    _ _ (inputBits x) false floodCj).trans ?_
  rw [PMF.bind_map]
  rfl

theorem V3_eq (x : (Growing.Attribute n)) : V3 (S := S) t x = inst3Unif.bind (F3 (S := S) t x) := by
  unfold V3
  refine (viewW_bind_B₁ (S := ringS) (Wd := cols) (rest) (flood)
    lawB₁u _ (inputBits x) false floodCj).trans ?_
  rw [← inst3Unif_map (S := ringS), PMF.bind_map]
  rfl

theorem V3_eq' (x : (Growing.Attribute n)) : V3 (S := S) t x = (nfReal (noise)).bind (F5 (S := S) t x) :=
  real5_eq _ _ _ _ _

theorem V5_eq (x : (Growing.Attribute n)) : V5 (S := S) t x = nfUnif.bind (F5 (S := S) t x) :=
  (unif5_eq _ _ _).symm

theorem V5_close (x : (Growing.Attribute n)) : CloseTo (V5 (S := S) t x) (V6 (S := S) t x) (delta6 (ringS) (cols)) :=
  hybrid6 _ _ _ _


/-- `I0`: the ideal view, with the real public key and the simulator's uniform ciphertext. -/
noncomputable def VI0 (_ : (Growing.Attribute n)) : PMF (PubKey × Cipher) :=
  idealView (S := ringS) (Wd := cols) (trap)

/-- `I1`: `B_j = B₀ W_j + ψ_j G̲` for an internal encryption of `x`. -/
noncomputable def VI1 (x : (Growing.Attribute n)) : PMF (PubKey × Cipher) :=
  hybI1 (trap) (PMF.uniformOfFintype _) (encryptionCoins m n (predicateBound S n)) (inputBits x)

/-- The view of the ideal side's Ring-LWE step for the pair `(a, b)`. -/
noncomputable def FI (x : (Growing.Attribute n))
    (ab : Matrix (Fin 1) (Col digitsK) (Rg (degree m) (modulusBits m)) × Matrix (Fin 1) (Col digitsK) (Rg (degree m) (modulusBits m))) :
    PMF (PubKey × Cipher) :=
  hybI1 (PMF.pure (toB₁ (ringS) ab)) (PMF.uniformOfFintype _) (encryptionCoins m n (predicateBound S n)) (inputBits x)

/-- `I2`: `B₁` uniform. -/
noncomputable def VI2 (x : (Growing.Attribute n)) : PMF (PubKey × Cipher) :=
  hybI1 lawB₁u (PMF.uniformOfFintype _) (encryptionCoins m n (predicateBound S n)) (inputBits x)

theorem VI1_close (x : (Growing.Attribute n)) :
    CloseTo (VI0 (S := S) t x) (VI1 (S := S) t x) (delta1 (ringS) (cols)) :=
  (hybridI1 (S := ringS) (Wd := cols) (trap) (encryptionCoins m n (predicateBound S n)) (inputBits x)).symm

theorem VI1_eq (x : (Growing.Attribute n)) : VI1 (S := S) t x = (inst3Real (k := digitsK) (noise)).bind (FI (S := S) t x) := by
  unfold VI1
  refine (hybI1_bind_B₁ (S := ringS) (Wd := cols) _ _ _ (inputBits x)).trans ?_
  rw [PMF.bind_map]
  rfl

theorem VI2_eq (x : (Growing.Attribute n)) : VI2 (S := S) t x = inst3Unif.bind (FI (S := S) t x) := by
  unfold VI2
  refine (hybI1_bind_B₁ (S := ringS) (Wd := cols) lawB₁u _ _ (inputBits x)).trans ?_
  rw [← inst3Unif_map (S := ringS), PMF.bind_map]
  rfl

theorem VI2_close (x : (Growing.Attribute n)) :
    CloseTo (VI2 (S := S) t x) (V6 (S := S) t x) (delta1 (ringS) (cols)) := by
  have h := hybridI1 (S := ringS) (Wd := cols) lawB₁u (encryptionCoins m n (predicateBound S n)) (inputBits x)
  rw [idealView_eq_final lawB₁u (flood) (inputBits x) false] at h
  exact h


theorem setup_public :
    ((setupKeys m n (predicateBound S n)).map Prod.fst) = mpkU ringS cols (TrapCol digitsK) trap := by
  unfold setupKeys setupLaw mpkU inst3Real
  simp only [PMF.monad_bind_eq_bind,PMF.monad_pure_eq_pure,PMF.map_bind,PMF.pure_map,
    PMF.bind_bind,PMF.pure_bind]
  iterate 4 refine congrArg (PMF.bind _) (funext fun _ => ?_)
  simp only [trapRow_eq_toB₁]
  congr 1

theorem real_eq (x : Growing.Attribute n) : realJoint S t x = V0 (S := S) t x := by
  unfold realJoint
  rw [setup_public]
  unfold mpkU V0 realGame realView
  simp only [PMF.monad_bind_eq_bind,PMF.monad_pure_eq_pure]
  iterate 4 (refine (PMF.bind_bind ..).trans ?_; refine congrArg (PMF.bind _) (funext fun _ => ?_))
  refine (PMF.pure_bind ..).trans ?_
  rfl

theorem ideal_eq (x : Growing.Attribute n) : idealJoint S t x = VI0 (S := S) t x := by
  unfold idealJoint
  rw [setup_public]
  rfl

end AdvancedEncryption.RingBTVW.LayerProgram.Hybrids
