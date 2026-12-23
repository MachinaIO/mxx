import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionCorrectionClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyBoxClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.SamplerClock
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog
open QueueClock
attribute [local irreducible] PolyCost
set_option maxRecDepth 8192

private abbrev dim (b t : ℕ) := dimensions b (t+1)

private theorem cols (D : Dims) :
    (Enum.list (α := KColt D)).length = nPI D + 2^D.b*D.K ∧
    (Enum.list (α := AssemblySource D)).length = (Enum.list (α := KColt D)).length := by
  simp only [nPI,KColt,KCol,BCol,AssemblySource,PIdxD,PIdx,ZIdx,Prog.len_sum,Enum.length_prod,len_fin]
  simp only [show (setting D).τ = D.K from rfl, show (setting D).E.W = 2^D.b from rfl]
  constructor <;> ring

private theorem colCount (b : ℕ) : PolyCost (fun t => (Enum.list (α := KColt (dim b t))).length) 4 := by
  obtain ⟨_,hk,_,_⟩ := dimBounds b
  simp only [(cols _).1]
  exact (key_coordinate_upper b).succIndex.add ((PolyCost.const (2^b)).mul hk.succIndex)

theorem assembly_stage (b : ℕ) : Stage (fun t => assembleC (dim b t)) := by
  classical
  obtain ⟨hn,hk,_,_⟩ := dimBounds b
  let D := dim b
  unfold assembleC saveQueueC
  apply Stage.seq (certified (Certificate.stable (.cp 0 18) (by decide)) (by decide))
  apply Stage.seq (certified (Certificate.append 0 17) (by decide))
  refine Stage.seq ?_ (certified (Certificate.stable (.cp 19 4) (by decide)) (by decide))
  apply gather _ ⟨4,(colCount b).mono fun t => (List.length_map _).le⟩
    ⟨_,(colCount b).mul (hn.succIndex.mul hk.succIndex)⟩
  intro t j hj
  obtain ⟨x,_,rfl⟩ := List.mem_map.mp hj
  apply Nat.mul_le_mul_right
  rw [← (cols (D t)).2]
  exact (@Enum.index_lt (AssemblySource (D t)) _
    (@instDecidableEqSum _ _ (fun x y => Classical.propDecidable (x = y)) inferInstance)
    (assemblySelection (D t) x)).le

private def eqTest (d a b : Fin 64) : Certificate (.eqb d a b) :=
  Certificate.straight _ (by unfold compile; split <;> exact True.intro)

private def box : Certificate boxFamilyC := by
  unfold boxFamilyC boxQueueC boxBodyC ballTestC tstC tstBody
  repeat' first
    | exact Certificate.stable _ (by decide +kernel)
    | exact eqTest _ _ _
    | exact Certificate.append _ _
    | refine Certificate.seq ?_ ?_ ?_
    | refine Certificate.rep _ ?_ ?_
    | decide +kernel

private theorem Stage.branch {p q : ℕ → Code} (r : Fin 64) (hp : Stage p) (hq : Stage q) :
    Stage (fun t => .ifb r (p t) (q t)) := by
  intro v a width unit
  obtain ⟨⟨_,tp⟩,⟨_,sp⟩,up⟩ := hp v width unit
  obtain ⟨⟨_,tq⟩,⟨_,sq⟩,uq⟩ := hq v width unit
  refine ⟨⟨_,(tp.max tq).add (PolyCost.const 1)⟩,⟨_,(sp.max sq).mono ?_⟩,
    fun t => max_le (up t) (uq t)⟩
  intro t
  exact Finset.sup_le fun i _ => max_le_max (le_supB _ i) (le_supB _ i)

theorem acceptance_stage (b : ℕ) :
    let D := dim b
    Stage (fun t => acceptC (D t) (boxBits b (t+1)) (acceptRadius b (t+1))) := by
  intro D
  obtain ⟨hn,hk,_,hb⟩ := dimBounds b
  have radius : Stage (fun t => radiusC (D t).N (D t).K (acceptRadius b (t+1))) := by
    intro v a fit unit
    obtain ⟨_,_,time,space⟩ := key_radius_resources hn.succIndex hk.succIndex _ v fit unit
    exact ⟨⟨_,time⟩,⟨_,space⟩,fun t => (XProg.lenBoundT_of_preserves _ _
      (preserves_compile _ _ (radiusC_frame _ _ _ _ (by decide))) _).le.trans (unit t)⟩
  have reject := literal 19 (by decide) ⟨_,(colCount b).mul (hn.succIndex.mul hk.succIndex)⟩
  have init := Stage.seq radius (Stage.seq (literal rTBk (by decide) ⟨_,hb.succIndex⟩)
    (Stage.seq (literal rTKB (by decide) ⟨_,hk.succIndex.sub (fun t => boxBits b (t+1))⟩)
    (Stage.seq (certified (Certificate.stable (.cp rQa 18) (by decide)) (by decide))
    (literal rQc (by decide) ⟨_,(key_coordinate_upper b).succIndex⟩))))
  exact Stage.seq init (Stage.seq (certified box (by decide +kernel))
    (Stage.branch rTx (certified (Certificate.stable .nop (by decide)) (by decide)) reject))

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.SamplerClock
