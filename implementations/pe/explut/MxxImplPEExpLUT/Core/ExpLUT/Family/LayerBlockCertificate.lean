import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerRowCost
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerRegisters

/-! Symbolic sweep bounds for the repeated arithmetic blocks. -/
namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape Tape.Prog Tape.Sym Prog EncW EncTight
open Tape.Prog.SpecT

def sweepWork {k} (p : Tape.Prog k) (σ : Asg) := ((absRun 8 p σ).getD ([],[])).2

/-- Registers bounded by the ambient tape bound are covered by the no-growth property.
For each other register, compare the output and input polynomials coefficientwise. -/
def restores {k} (p : Tape.Prog k) (σ : Asg) : Bool :=
  match absRun 8 p σ with
  | none => false
  | some (reg, _) => (List.range k).all fun i =>
      isTop (aGet σ i) || pLe (aGet reg i) (aGet σ i)

theorem block_layout {k} {p : Tape.Prog k} {σ : Asg} (hr : restores p σ = true) (ρ : List ℕ) :
    TB p ρ σ σ ((2 * top ρ + 3) * pEval ρ (sweepWork p σ)) := by
  unfold restores at hr
  cases h : absRun 8 p σ with
  | none => simp [h] at hr
  | some z =>
    obtain ⟨reg,w⟩ := z
    simp only [h] at hr
    intro j u hu l hi ht
    have res := absRun_sound 8 p h ρ j u hu l hi ht
    have out := lenBoundT_le_const _ ((noGrow_of_absRun 8 p h).map u) ht
    refine ⟨fun i => ?_, out, by simpa only [sweepWork,h,Option.getD_some] using res.2⟩
    have ok := List.all_eq_true.mp hr i.val (List.mem_range.mpr i.isLt)
    rcases Bool.or_eq_true_iff.mp ok with H | H
    · exact (out (u i)).trans (pEval_of_isTop H ρ).ge
    · exact (res.1 i).trans (pEval_le_of_pLe ρ H)

/-- The literal widths of a round are independent of the family index. -/
theorem round_layout {k} {ρ : List ℕ} {σ : Asg} {T W : ℕ} {blk : Tape.Prog k}
    (hblk : TB blk ρ σ σ T) (a b : Fin k) (wa wb : List Bool)
    (ha : wa.length ≤ bnd ρ σ a) (hb : wb.length ≤ bnd ρ σ b)
    (hA : wa.length ≤ W) (hB : wb.length ≤ W) (hM : W ≤ top ρ) :
    TB (.seq (putW a wa) (.seq (putW b wb) (.seq blk (.seq (clr a) (clr b))))) ρ σ σ
      (T + 2 * ((W+1) * (2 * (top ρ + (W+1)) + 5)) + 2 * (2 * top ρ + 3)) := by
  have put (i : Fin k) (w : List Bool) (hw : w.length ≤ W) (hi : w.length ≤ bnd ρ σ i) :
      TB (putW i w) ρ σ σ ((W+1) * (2 * (top ρ + (W+1)) + 5)) := by
    apply (TB.putW i w ρ σ (hw.trans hM)).mono (fun _ => le_rfl)
    · intro j
      rw [bnd_aSet_apply]
      split_ifs with h
      · subst j; simpa using hi
      · exact le_rfl
    · gcongr
  have clear (i : Fin k) : TB (clr i) ρ σ σ (2 * top ρ + 3) :=
    (TB.clr i ρ σ).mono (fun _ => le_rfl)
      (fun j => by rw [bnd_aSet_apply]; split_ifs <;> simp) le_rfl
  exact ((put a wa hA ha).seq ((put b wb hB hb).seq (hblk.seq ((clear a).seq (clear b))))).mono
    (fun _ => le_rfl) (fun _ => le_rfl) (by omega)


def blockWeights : List ℕ := [11,2,2,2,0,4,1]

set_option maxRecDepth 200000
set_option maxHeartbeats 24000000

theorem helper_restores : restores hBlkP σHE = true := by decide +kernel
theorem helper_sweeps : pDegree blockWeights (sweepWork hBlkP σHE) ≤ 10 := by decide +kernel

theorem aut_restores : restores autBlkP σAE = true := by decide +kernel
theorem aut_sweeps : pDegree blockWeights (sweepWork autBlkP σAE) ≤ 14 := by decide +kernel

end AdvancedEncryption.ExpLUT.LayerFamily
