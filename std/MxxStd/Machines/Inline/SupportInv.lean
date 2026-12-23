import MxxStd.Machines.Inline.InitMain

/-!
# Bounds along the run of an oracle machine

`Machine.runWith_support_inv`: the output of `A` has at most `A.time` bits, and an oracle that
keeps an invariant on queries of at most `A.time` bits keeps it along the run.
-/

namespace SigabaNeo

open Cslib Turing MultiTapeMachine

open Turing MultiTapeMachine in
/-- **The final outputs and states of a run**: `A`'s output has at most `A.time` bits, and an
oracle keeping `InvS` on queries of at most `A.time` bits keeps it along the run. -/
theorem Machine.runWith_support_inv {ops : ℕ} {σ : Type} (A : Machine ops)
    (oracle : Fin ops × List Bool → StateT σ PMF (List Bool)) (InvS : σ → Prop)
    (hinv : ∀ o b s, b.length ≤ A.time → InvS s → ∀ r ∈ (oracle (o, b) s).support, InvS r.2)
    (x : List Bool) (s₀ : σ) (hs₀ : InvS s₀) :
    ∀ r ∈ (A.runWith oracle x s₀).support, r.1.length ≤ A.time ∧ InvS r.2 := by
  intro r hr
  unfold Machine.runWith at hr
  rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map] at hr
  obtain ⟨⟨c, s⟩, hcs, rfl⟩ := (PMF.mem_support_map_iff _ _ _).mp hr
  refine ⟨?_, ?_⟩
  · have := MultiTapePTM.length_output_le_of_mem_support_runOracleConfigFrom A.machine oracle
      A.time _ s₀ hcs
    simpa [MultiTapeMachine.initialConfig] using this
  · exact Inline.lawA_inv A.machine oracle InvS A.time hinv A.time _ s₀ hs₀
      (fun o => by simp [MultiTapeMachine.initialConfig]) (c, s) hcs

end SigabaNeo
