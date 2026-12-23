import MxxImplPEExpLUT.Core.RingBTVW.ReductionMachine
import MxxImplPEExpLUT.Core.RingBTVW.Prog.Post
import MxxImplPEExpLUT.Core.Utils.Game.Assembly
import MxxImplPEExpLUT.Core.Utils.Game.HandlersP
import SigabaNeoStd.Machines.Inline.InitPerQuery
import SigabaNeoStd.Machines.Compose.GuardCost
import SigabaNeoStd.Machines.Compose.LinCost

namespace AdvancedEncryption.PE.Generic
open SigabaNeo SigabaNeo.Tape SigabaNeo.Inline Cslib Cslib.Probability

/-- The compiled oracle interaction and postprocessor implement the observation law. -/
theorem runCompiledOracle {U : PE.Universe} {σ : Type} {m : ℕ}
    (sp : PE.Generic.Spec U σ) (A : Machine 3) (H : Fin 3 → Routine (m+3))
    (w input : List Bool) (enc : List Bool × GState U σ → List Bool)
    (inv : List Bool × GState U σ → Prop) (cap q₀ q₁ L : ℕ) (post : Machine)
    (init : inv (w,{})) (encoding : enc (w,{}) = w)
    (fits : ∀ s, inv s → (enc s).length ≤ cap)
    (handled : HandlesP A H (oracleW sp (fun _ => sp.setup)) enc inv q₀ q₁ L)
    (finish : ∀ (o : List Bool) s, o.length ≤ A.time → inv s → post.run (pairOut o (enc s)) =
      PMF.pure (postG (obs (o,s.2)))) :
    ((A.inlineOracleInit H input cap (q₀+q₁*3) L).andThenLin post).run w =
      ((A.runWith (oracle sp) input {}).map obs).map (postG (U := U)) := by
  let orc := oracleW sp (fun _ => sp.setup)
  have simulated := Machine.run_inlineOracleInitP A H input orc enc inv cap q₀ q₁ L
    handled fits (w,{}) init w encoding
  rw [Machine.run_andThenLin,simulated,PMF.bind_map]
  let prog := A.machine.runOracle A.time input
  have lift := ProbOracleComp.runWith_map_state (oracle sp) orc (fun s => (w,s))
    (fun q s => rfl) prog ({} : GState U σ)
  change ((A.runWith (oracle sp) input {}).map (fun r => (r.1,(w,r.2)))) = A.runWith orc input (w,{}) at lift
  rw [← lift,PMF.bind_map,PMF.map_comp,← PMF.bind_pure_comp]
  apply PMF.bind_congr_on_support
  intro r hr
  have hr' : (r.1,(w,r.2)) ∈ (A.runWith orc input (w,{})).support := by
    rw [← lift,PMF.mem_support_map_iff]
    exact ⟨r,hr,rfl⟩
  obtain ⟨length,h⟩ := A.runWith_support_inv orc inv
    (fun o b s hb hs v hv => (handled.inv o b s hb hs v hv).1) input _ init _ hr'
  exact finish _ _ length h

theorem guardedObservation_accept {U : PE.Universe} (D : Machine)
    (o : List Bool × Option U.Attr × Option U.Msg × Bool) :
    D.guardK (PE.Generic.postG (U := U) o) [true] = PE.Generic.guardedOutput (U := U) D o true := by
  cases h : o.2.2.2
  · simp only [PE.Generic.postG,PE.Generic.guardedOutput,h,Bool.false_eq_true,ite_false,Machine.guardK_true]
    rw [PMF.map_apply,tsum_eq_single [true]]
    · simp
    · intro w hw; simp [hw]
  · simp [PE.Generic.postG,PE.Generic.guardedOutput,h]

end AdvancedEncryption.PE.Generic
