import MxxPrimitives.PECore.ExpLUT.Family.LayerParameters
import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyBoxW

/-! Sampling boxes for the growing ExpLUT key and the resulting abort probability. -/
namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Lattices Prog Cslib Cslib.Probability Matrix
open scoped ENNReal

def acceptRadius (b n : ℕ) := 2^(boxBits b n-1)-1-2^shiftBits b n

theorem key_bounds (b n : ℕ) : 2^boxBits b n ≤ (dimensions b n).q := by
  have hu := base_le b n
  have hk : boxBits b n < modulusBits b n := by unfold boxBits modulusBits; nlinarith
  have hp := Nat.pow_lt_pow_right (a := 2) (by decide) hk
  change _ ≤ 2^modulusBits b n - 1
  omega

noncomputable irreducible_def keyBox (b n : ℕ) : KeyBoxes (dimensions b n) :=
  kbOf (dimensions b n) (boxBits b n) (key_bounds b n) (acceptRadius b n)

theorem box_room (b n : ℕ) : 2*2^shiftBits b n + 2 ≤ 2^(boxBits b n-1) := by
  have hu := base_le b n
  have h := Params.pow_le_pow' (show shiftBits b n+3 ≤ boxBits b n-1 by
    unfold shiftBits boxBits; have : 1 ≤ (unitSize b n)^2 := Nat.one_le_pow _ _ (by omega); omega)
  rw [pow_add] at h
  have := Nat.one_le_two_pow (n := shiftBits b n)
  omega

theorem cover (b n : ℕ) : KbCover (keyBox b n) (2^shiftBits b n) :=
  kbCover_of_eq _ (keyBox_def b n) (by have := base_le b n; unfold boxBits; nlinarith)
    _ (sub_add_le_of (box_room b n))

private theorem abort_product (b n : ℕ) :
    Fintype.card (PIdxD (dimensions b n)) * (dimensions b n).N * (4*2^shiftBits b n+1) * 2^n ≤ 2^boxBits b n := by
  let D := dimensions b n
  have hp : Fintype.card (PIdxD D) ≤ Fintype.card (KCol (Wb D) (Jh D) D.K (2^b)) := by
    simp only [PIdxD,PIdx,KCol,BCol,Fintype.card_sum,Fintype.card_prod,Fintype.card_fin]
    change 2^b * _ + _ ≤ 2^b * (_ + _) + _
    gcongr
    all_goals first | exact Nat.le_add_right .. | exact le_rfl
  have h4 : 4*2^shiftBits b n+1 ≤ 2^(shiftBits b n+3) := by
    have := Nat.one_le_two_pow (n := shiftBits b n)
    rw [pow_add]; omega
  apply (Params.pow_mul_le' (Params.pow_mul_le' (Params.pow_mul_le' (hp.trans (key_columns_upper b n))
    (ring_upper b n) rfl) h4 rfl) (le_refl (2^n)) rfl).trans (Params.pow_le_pow' ?_)
  have hu := base_le b n
  have hn : n+1 ≤ unitSize b n := Nat.le_mul_of_pos_left _ (by omega)
  unfold shiftBits boxBits
  nlinarith [Nat.le_self_pow (by decide : 2 ≠ 0) (unitSize b n)]

noncomputable irreducible_def inner (b n : ℕ) : Finset (PIdxD (dimensions b n) → Rg (dimensions b n)) := famBall (dimensions b n).q (dimensions b n).N (PIdxD (dimensions b n))
  (2 ^ (boxBits b n - 1) - 1 - 2 * 2^shiftBits b n)

theorem abort (b n : ℕ) {Pos : Type} [Fintype Pos] [DecidableEq Pos] (mpk : MPK (setting (dimensions b n)) (Wb (dimensions b n)) (Jh (dimensions b n)) Pos) (F : BP Pos)
    (T : (ZIdx (dimensions b n).K (2^(dimensions b n).b) → Rg (dimensions b n)) → PIdxD (dimensions b n) → Rg (dimensions b n))
    (ht : ∀ y p, cnorm (T (gadDec (S := setting (dimensions b n)) y) p) ≤ 2^shiftBits b n) :
    keyLaw (S := setting (dimensions b n)) (keyBox b n).Big (keyBox b n).Small (keyBox b n).hBig gadDec
      (helperMap (dimensions b n)) mpk F T none ≤ ((2 : ℝ≥0∞)^n)⁻¹ := by
  have hB := key_bounds b n
  have h1 : 1 ≤ boxBits b n := by have := base_le b n; unfold boxBits; nlinarith
  have big : (keyBox b n).Big = famBig (dimensions b n).q (dimensions b n).N (PIdxD (dimensions b n)) (boxBits b n) hB := by
    rw [keyBox_def]; exact kbOf_Big _ _ _ _
  have small : (keyBox b n).Small = famBall (dimensions b n).q (dimensions b n).N (PIdxD (dimensions b n)) (acceptRadius b n) := by
    rw [keyBox_def]; rfl
  have hs : inner b n ⊆ (keyBox b n).Big :=
    @subset_of_eq (dimensions b n).q (dimensions b n).N _ (PIdxD (dimensions b n)) _ _ (inner b n) (keyBox b n).Big _ (boxBits b n) hB (inner_def b n) big h1 (by exact Nat.sub_le _ _)
  have hr := box_room b n
  have hin : ∀ z ∈ inner b n, ∀ y, z - T (gadDec (S := setting (dimensions b n)) y) ∈ (keyBox b n).Small := by
    intro z hz y
    exact @sub_mem_of_eq (dimensions b n).q (dimensions b n).N _ (PIdxD (dimensions b n)) _ _ (inner b n) (keyBox b n).Small (acceptRadius b n) _ (2^shiftBits b n) (inner_def b n) small (by unfold acceptRadius; omega) _ (ht y) z hz
  refine (keyLaw_none_le (S := setting (dimensions b n)) (keyBox b n).Big (keyBox b n).Small (keyBox b n).hBig gadDec (helperMap (dimensions b n)) mpk F T (inner b n) hs hin).trans ?_
  have h4 : 4 * 2^shiftBits b n + 1 ≤ 2^boxBits b n := by
    have h := Params.pow_le_pow' (show shiftBits b n+3 ≤ boxBits b n by have := base_le b n; unfold shiftBits boxBits; nlinarith)
    rw [pow_add] at h
    have := Nat.one_le_two_pow (n := shiftBits b n)
    omega
  exact @abort_of_eq (dimensions b n).q (dimensions b n).N _ (PIdxD (dimensions b n)) _ _ (inner b n) (keyBox b n).Big (boxBits b n) (2^shiftBits b n) n hB (inner_def b n) big h1 h4 (abort_product b n)

end AdvancedEncryption.ExpLUT.LayerFamily
