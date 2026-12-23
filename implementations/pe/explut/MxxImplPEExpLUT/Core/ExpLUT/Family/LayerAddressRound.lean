import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherEvaluator
import SigabaNeoStd.Machines.Prog.Lookup

/-! Physical address rounds of the ciphertext evaluator. The LUT enumeration visits
public addresses, so the address and bit index specialize the tape program. -/

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM SigabaNeo.Lattices
  AdvancedEncryption.ExpLUT.Prog Matrix

variable (D : Dims)

/-- Install the selector only for a set bit. The low register bank is shared by
all rounds, including when the address width exceeds the number of registers. -/
noncomputable def addressRound (j b : ℕ) : Tape.Prog 247 :=
  if j.testBit b then
    .seq (Tape.Prog.putW (tWd 20) (List.replicate (κD D b) false)) (XProg.flat (compile roundC))
  else .prim (.copy 0 0)

private theorem selector_input {w : St} {A c Hf Hi hf hi Aa ca}
    (h : RoundIn D w A c Hf Hi hf hi Aa ca) (v : List Bool) :
    RoundIn D (Function.update w 20 v) A c Hf Hi hf hi Aa ca := by
  have ec : EC D (Function.update w 20 v) :=
    ⟨consts_update h.ec.c 20 (by decide) _, by simpa using h.ec.mat, by simpa using h.ec.vk,
     by simpa using h.ec.r6, by simpa using h.ec.r8, by simpa using h.ec.r9,
     by simpa using h.ec.r10, by simpa using h.ec.r76⟩
  exact ⟨ec, by simpa using h.A, by simpa using h.c, by simpa using h.Hf,
    by simpa using h.Hi, by simpa using h.hf, by simpa using h.hi,
    by simpa using h.Aaut, by simpa using h.caut⟩

/-- One executable round returns the two components of the next address prefix.
Its caller provides the cryptographic operands. The program installs the selector. -/
theorem addressRound_run (P : AutPub (setting D)) (data : AutData (setting D))
    (x : Matrix (Fin 2) (Col D.K) (Rg D) × (Col D.K → Rg D)) (j b : ℕ) (w : St)
    (h : RoundIn D w (bitRounds P data x j b).1 (bitRounds P data x j b).2
      (P.Hf b) (P.Hi b) (data.hf b) (data.hi b) (P.Aaut b) (data.caut b)) :
    ∃ w', (addressRound D j b).run (enc D.N D.K w) = enc D.N D.K w' ∧
      (∃ ms, w' 120 = ms.flatten ∧ RepM D ms (bitRounds P data x j (b+1)).1) ∧
      (∃ vs, w' 121 = vs.flatten ∧ RepV D vs (bitRounds P data x j (b+1)).2) ∧
      (∀ k : Fin 200, k ≠ 20 → (k.val < 80 ∨ 140 ≤ k.val ∨ (122 ≤ k.val ∧ k.val < 128)) →
        w' k = w k) := by
  cases hb : j.testBit b with
  | false =>
    exact ⟨w, by simp [addressRound,hb], by simpa [bitRounds,hb] using h.A,
      by simpa [bitRounds,hb] using h.c, fun _ _ _ => rfl⟩
  | true =>
    let v := List.replicate (κD D b) false
    let u := Function.update w 20 v
    have hu : (u 20).length = κD D b := by simp [u,v]
    obtain ⟨⟨ms,am,hm⟩,⟨vs,av,hv⟩,frame⟩ := exec_roundC b u hu (selector_input D h v)
    refine ⟨exec D.N D.K roundC u, ?_, ⟨ms,am,?_⟩, ⟨vs,av,?_⟩, ?_⟩
    · simp only [addressRound,hb,ite_true,Tape.Prog.run_seq,Tape.Prog.run_putW]
      rw [update_tWd,run_flat_compile D.N_pos D.K_pos]
    · simpa only [bitRounds,hb,ite_true,autStep] using
        hm.congr (fun a c => roundPK_eq b _ _ _ a c)
    · simpa only [bitRounds,hb,ite_true,autStep] using
        hv.congr (fun c => roundCT_eq b _ _ _ _ _ _ _ c)
    · intro k hk hf
      exact (frame k hf).trans (Function.update_of_ne hk ..)

end AdvancedEncryption.ExpLUT.LayerFamily
