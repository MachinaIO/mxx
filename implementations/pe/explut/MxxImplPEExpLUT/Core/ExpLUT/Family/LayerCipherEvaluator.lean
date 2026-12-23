import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyEval
import MxxImplPEExpLUT.Core.ExpLUT.Prog.DecRoundT

namespace AdvancedEncryption.ExpLUT.LayerFamily

open PE.BranchingProgram SigabaNeo.Lattices SigabaNeo.Lattices.Algo.NegaG Prog Matrix

variable (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))

private abbrev CipherState := Matrix (Fin 2) (Col D.K) (Rg D) × (Col D.K → Rg D)

/-- One traversal of the layers computes both inputs to the final decryption dot
product. Each LUT address contributes the public and ciphertext parts of the same round. -/
noncomputable def cipherPrefix
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) : ℕ → CipherState D
  | 0 => (mpk.A0,ct.c0)
  | i+1 =>
    let prev := cipherPrefix mpk ct i
    let pos : Fin (t+1) := ⟨i%(t+1), Nat.mod_lt _ (by omega)⟩
    let pp := evalPub (helperMap D) mpk
    let data := evalData (helperMap D) mpk ct
    let A := mulPK (setting D) prev.1 (pp.Ain pos)
    let C := mulCT (setting D) prev.1 (data.Cin pos) (data.cin pos) prev.2
    ∑ j ∈ Finset.range (2^D.b),
      let round := bitRounds pp.aut data.aut (A,C) j D.b
      let α := coefficients D hS F i ((aut D.N (gD D))^[j] (xInvG (ZMod D.q) D.N))
      (smulPK (setting D) α round.1, smulCT (setting D) α round.2)

/-- The compiled conditional round advances the public and ciphertext components of the
LUT address together. Register 170 holds the address bit and register 20 selects its
automorphism. The same program runs at every address width. -/
theorem compiled_address_bit (P : AutPub (setting D)) (data : AutData (setting D))
    (x : CipherState D) (j b : ℕ) (w : SigabaNeo.Tape.RingVM.St)
    (selector : (w 20).length = κD D b)
    (bit : SigabaNeo.Tape.hd (w 170) = j.testBit b)
    (inputs : RoundIn D w (bitRounds P data x j b).1 (bitRounds P data x j b).2
      (P.Hf b) (P.Hi b) (data.hf b) (data.hi b) (P.Aaut b) (data.caut b)) :
    let code := SigabaNeo.Tape.RingVM.Code.ifb 170 roundC .nop
    ∃ w', (SigabaNeo.Tape.RingVM.compile code).law (SigabaNeo.Tape.RingVM.enc D.N D.K w) =
      PMF.pure (SigabaNeo.Tape.RingVM.enc D.N D.K w') ∧
      (∃ ms, w' 120 = ms.flatten ∧ RepM D ms (bitRounds P data x j (b+1)).1) ∧
      (∃ vs, w' 121 = vs.flatten ∧ RepV D vs (bitRounds P data x j (b+1)).2) ∧ RFr w w' := by
  intro code
  refine ⟨_, SigabaNeo.Tape.RingVM.law_compile D.N_pos D.K_pos code w, ?_⟩
  cases hb : j.testBit b with
  | false =>
    simpa only [code, SigabaNeo.Tape.RingVM.exec, bit, bitRounds, hb, Bool.false_eq_true,
      if_false] using And.intro inputs.A (And.intro inputs.c (show RFr w w from fun _ _ => rfl))
  | true =>
    obtain ⟨⟨ms, am, hm⟩, ⟨vs, av, hv⟩, frame⟩ := exec_roundC b w selector inputs
    simp only [code, SigabaNeo.Tape.RingVM.exec, bit, hb, bitRounds, if_true]
    exact ⟨⟨ms, am, hm.congr fun a c => roundPK_eq b _ _ _ a c⟩,
      ⟨vs, av, hv.congr fun c => roundCT_eq b _ _ _ _ _ _ _ c⟩, frame⟩

theorem cipherPrefix_eq (hb : D.b = address S)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) :
    ∀ i ≤ t+1, cipherPrefix D hS F mpk ct i =
      (evalPKAt (GrowingBP.program hS F) (evalPub (helperMap D) mpk) i,
       evalCTAt (GrowingBP.program hS F) (evalPub (helperMap D) mpk) (evalData (helperMap D) mpk ct) i)
  | 0, _ => rfl
  | i+1, hi => by
    let pp := evalPub (helperMap D) mpk
    let data := evalData (helperMap D) mpk ct
    let f := GrowingBP.program hS F
    let A := mulPK (setting D) (evalPKAt f pp i) (pp.Ain (f.read i))
    let C := mulCT (setting D) (evalPKAt f pp i) (data.Cin (f.read i)) (data.cin (f.read i))
      (evalCTAt f pp data i)
    have prev := cipherPrefix_eq hb mpk ct i (by omega)
    rw [cipherPrefix,prev]
    apply Prod.ext
    · rw [Prod.fst_sum]
      change _ = lutPK pp.aut (f.coefs (setting D) i) A
      rw [ExpLUT.lutPK_eq pp.aut _ A data.aut C]
      exact Finset.sum_congr rfl fun j _ => by
        dsimp only [f]
        rw [coefs_eq D hS F hb (by omega : i < t+1) j]
        rfl
    · rw [Prod.snd_sum]
      change _ = lutCT pp.aut (f.coefs (setting D) i) A data.aut C
      rw [ExpLUT.lutCT_eq]
      exact Finset.sum_congr rfl fun j _ => by
        dsimp only [f]
        rw [coefs_eq D hS F hb (by omega : i < t+1) j]
        rfl

/-- The final accumulator contains the scheme's key matrix and evaluated ciphertext row. -/
theorem cipherPrefix_result (hb : D.b = address S)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) :
    cipherPrefix D hS F mpk ct (t+1) =
      (keyPK (helperMap D) mpk (GrowingBP.program hS F),
       evalCiphertext (helperMap D) mpk (GrowingBP.program hS F) ct) :=
  cipherPrefix_eq D hS F hb mpk ct _ le_rfl

end AdvancedEncryption.ExpLUT.LayerFamily
