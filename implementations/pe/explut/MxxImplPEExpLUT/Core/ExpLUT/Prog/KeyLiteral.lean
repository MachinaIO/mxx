import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyTryVM

namespace AdvancedEncryption.ExpLUT.Prog
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Tape SigabaNeo.Tape.MVM Cslib
open SigabaNeo.Lattices.Algo (encRM encM)

/-- Append a fixed bit word using true on5 and false on rB1. -/
def emitBitsC (dst : Fin 64) : List Bool → Code
  | [] => .nop
  | b :: bs => .seq (.app dst (if b then 5 else rB1)) (emitBitsC dst bs)

theorem emitBitsC_frame (dst r : Fin 64) (hr : r ≠ dst) :
    ∀ bs, (emitBitsC dst bs).writes r = false
  | [] => rfl
  | b :: bs => by simp [emitBitsC, Code.writes, emitBitsC_frame dst r hr bs, Ne.symm hr]

theorem wf_emitBitsC (dst : Fin 64) : ∀ bs, (emitBitsC dst bs).WFc
  | [] => trivial
  | _ :: bs => ⟨trivial, wf_emitBitsC dst bs⟩

theorem exec_emitBitsC {N K : ℕ} (dst : Fin 64) (h5 : dst ≠ 5) (hb : dst ≠ rB1) :
    ∀ (bs : List Bool) (w : St), w 5 = [true] → w rB1 = [false] →
    exec N K (emitBitsC dst bs) w = Function.update w dst (w dst ++ bs)
  | [], w, _, _ => by simp [emitBitsC]
  | b :: bs, w, ht, hf => by
    rw [emitBitsC, exec_seq, exec_emitBitsC dst h5 hb bs _
      (by simpa [exec_app, h5.symm] using ht) (by simpa [exec_app, hb.symm] using hf)]
    cases b <;> simp [exec_app, ht, hf, List.append_assoc]

end AdvancedEncryption.ExpLUT.Prog
