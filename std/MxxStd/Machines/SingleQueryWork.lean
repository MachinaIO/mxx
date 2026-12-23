import MxxStd.Machines.ExecutionPrefix
import MxxStd.Machines.SingleQuery

/-! # A single-query path that includes both compiled programs -/

namespace SigabaNeo.Tape
open Cslib Turing MultiTapeMachine MultiTapePTM

namespace SingleQuery
open Trace
variable {k ops : ℕ} (p : SingleQuery k ops)

/-- Use any reply within the limit. We omit the cost of loading, the query phase,
the reply price and emission, so this lower bound holds for every price function. -/
theorem work_le (h : p.Valid) (c : Fin ops × List Bool → ℕ) (x r : List Bool)
    (hr : r.length ≤ p.limit) :
    min p.clock (p.before.work 0 (p.start x) + p.after.work 0
      (Function.update (p.before.run (p.start x)) (p.ports 0) r)) ≤ p.machine.pathCost c := by
  let s := p.before.run (p.start x)
  let t := Function.update s (p.ports 0) r
  have hl : Words (ofDeterministic (loadBTM p.input p.cap) : MultiTapePTM k Bool _ Empty)
      x (fun _ => []) (p.start x) 0 := by
    intro ch hc
    have hp := spends_det (loadBTM p.input p.cap)
      (wordsCfg x (some (loadBTM p.input p.cap).q₀) (fun _ => []) []) ch (l := 0)
      (n := 2 * min x.length (p.cap+1)+2) (Nat.zero_le _) (by exact nofun)
    rw [loadBTM_runFrom _ _ _ _ rfl] at hp
    exact ⟨_,hc,hp⟩
  have hf := (hl.seq (p.before.work_path h.first.wf x (p.start x))).lift (Fin ops)
  obtain ⟨_,h0,h1,h2⟩ := h.request x s (Prog.run_mem p.before (p.start x))
  have hq := Trace.query p.op true p.ports x s (s p.key) p.limit h0 h1 h2 r hr
  have hb : Prefix (liftClosed (O := Fin ops) p.back) x t (p.after.work 0 t) := by
    intro ch _
    obtain ⟨d,hd⟩ := ((p.after.work_path h.second x t).prefix.left
      (ofDeterministic (emitTM p.output))) isEmptyElim isEmptyElim
    exact ⟨_,hd.lift ch⟩
  have hw := (hf.seq hq).continueWith hb
  rw [Nat.zero_add] at hw
  exact hw.pathCost p.clock c

end SingleQuery
end SigabaNeo.Tape
