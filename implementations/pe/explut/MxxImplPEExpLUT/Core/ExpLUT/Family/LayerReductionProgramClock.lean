import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionProposalClock
import SigabaNeoStd.Machines.Prog.BoundedLoops

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
set_option maxRecDepth 16000
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

/-- Resources of a compiled family on its supplied tape widths. -/
def ProgramResources {k} (p : ℕ → XProg k) (v : ℕ → Fin k → ℕ) :=
  ∃ d w, PolyCost (fun t => (p t).timeBoundT (v t)) d ∧
    PolyCost (fun t => supB ((p t).lenBoundT (v t))) w

namespace ProgramResources
abbrev output {k} (p : ℕ → XProg k) (v : ℕ → Fin k → ℕ) := fun t => (p t).lenBoundT (v t)
abbrev project {k m} (e : Fin k ↪ Fin m) (v : ℕ → Fin m → ℕ) := fun t i => v t (e i)
theorem projected {e : Fin k ↪ Fin m} {v : ℕ → Fin m → ℕ} {a}
    (h : PolyCost (fun t => supB (v t)) a) : PolyCost (fun t => supB (project e v t)) a :=
  h.mono fun t => Finset.sup_le fun i _ => le_supB _ (e i)
theorem seq {p q : ℕ → XProg k} {v} (a : ProgramResources p v) (b : ProgramResources q (output p v)) :
    ProgramResources (fun t => (p t).seq (q t)) v := by
  obtain ⟨_,_,t,_⟩ := a
  obtain ⟨_,_,u,w⟩ := b
  exact ⟨_,_,t.add u,w⟩
theorem frame (e : Fin k ↪ Fin m) {p : ℕ → XProg k} {v : ℕ → Fin m → ℕ} {a}
    (fit : PolyCost (fun t => supB (v t)) a) (h : ProgramResources p (project e v)) :
    ProgramResources (fun t => .frame e (p t)) v := by
  obtain ⟨_,_,clock,space⟩ := h
  refine ⟨_,_,clock,(fit.max space).mono fun t => Finset.sup_le fun j _ => ?_⟩
  rcases embedF_cases e (v t) ((p t).lenBoundT (project e v t)) j with ⟨_,eq⟩|⟨i,_,eq⟩
  · exact eq.le.trans ((le_supB _ _).trans (Nat.le_max_left ..))
  · exact eq.le.trans ((le_supB _ _).trans (Nat.le_max_right ..))
theorem frame_output (e : Fin k ↪ Fin m) (p : ℕ → XProg k) (v : ℕ → Fin m → ℕ) :
    project e (output (fun t => XProg.frame e (p t)) v) = output p (project e v) := by
  funext t i
  exact embedF_apply_self ..
theorem space {p : ℕ → XProg k} {v} (h : ProgramResources p v) :
    ∃ d, PolyCost (fun t => supB (output p v t)) d := by
  obtain ⟨_,_,_,w⟩ := h
  exact ⟨_,w⟩
theorem loops {d a b} {p : ℕ → Tape.Prog k} (h : ∀ t, (p t).BoundedLoops d)
    (size : PolyCost (fun t => (p t).size) a) {v} (fit : PolyCost (fun t => supB (v t)) b) :
    ProgramResources (fun t => .prog (p t)) v :=
  ⟨_,_,Tape.Prog.BoundedLoops.family p h size v fit⟩
theorem fixed (p : Tape.Prog k) (free : p.LoopFree) {v : ℕ → Fin k → ℕ} {a}
    (fit : PolyCost (fun t => supB (v t)) a) : ProgramResources (fun _ => .prog p) v :=
  loops (fun _ => Tape.Prog.BoundedLoops.straight (d := 0) free) (PolyCost.const p.size) fit
end ProgramResources

private theorem four_resources (p q c z : ℕ → XProg k) (v : ℕ → Fin k → ℕ) {a d w}
    (pre : PolyCost (fun t => ((p t).seq ((q t).seq (c t))).timeBoundT (v t)) a)
    (tail : PolyCost (fun t => (z t).timeBoundT (((p t).seq ((q t).seq (c t))).lenBoundT (v t))) d)
    (out : PolyCost (fun t => supB ((z t).lenBoundT (((p t).seq ((q t).seq (c t))).lenBoundT (v t)))) w) :
    ProgramResources (fun t => (p t).seq ((q t).seq ((c t).seq (z t)))) v := by
  refine ⟨_,_,(pre.add tail).mono (fun t => ?_),out⟩
  simp only [XProg.timeBoundT,XProg.lenBoundT,Nat.add_assoc,le_refl]

private theorem compiled_seq (p q : Code) : compile (.seq p q) = (compile p).seq (compile q) := rfl

attribute [local irreducible] compile evalKeyInput candidateC KeyMachine.sampleP simTryKeyC dimensions PolyCost

theorem evaluatedKey_resources (S : ℕ) (v : ℕ → Fin 105 → ℕ) {a}
    (fit : PolyCost (fun t => supB (v t)) a) :
    let b := address S
    let D t := dimensions b (t+1)
    ProgramResources (fun t => evaluatedKey (D t) S t (boxBits b (t+1)) (acceptRadius b (t+1))) v := by
  intro b D
  let p t := compile (evalKeyInput (D t) S t)
  let q t := KeyMachine.sampleP (keyCoinCount b (t+1))
  let c t := compile (candidateC (D t) (boxBits b (t+1)))
  let z t := simTryKeyC (D t) (t+1) (uC (D t)) (boxBits b (t+1)) (acceptRadius b (t+1))
  let entry t := (p t).seq ((q t).seq (c t))
  obtain ⟨⟨_,pre⟩,⟨_,width⟩,unit⟩ := SamplerClock.proposal_entry_resources S v fit
  obtain ⟨⟨_,tail⟩,⟨_,out⟩,_⟩ := SamplerClock.proposal_stage b (ProgramResources.output entry v) width unit
  simp only [evaluatedKey,keySampler,compiled_seq]
  exact four_resources p q c (fun t => compile (z t)) v pre tail out

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
