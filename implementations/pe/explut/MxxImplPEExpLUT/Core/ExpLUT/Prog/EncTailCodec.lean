import MxxImplPEExpLUT.Core.ExpLUT.Prog.LayerTailCodec

/-! # All four encryption-tail phases composed on the actual tape store -/

namespace AdvancedEncryption.ExpLUT.Prog.EncW

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Lattices.Algo.NegaG SigabaNeo.Tape SigabaNeo.Tape.Prog Matrix
open PE.BranchingProgram

variable (D : Dims)

/-- Data and semantic templates at the entrance to the encryption tail. -/
abbrev TailInput (S : Store 104) (mpk : MPKt D) (x : Attribute w8) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) Pos) := Layer.TailInput (layers := 15) D wSt S mpk x μ r

/-- The last four fields in their final ciphertext serialization order. -/
noncomputable def tailWord (ct : CTt D) : List Bool :=
  (FixedEnc.fun (α := Pos) (vecE D (Col D.K))).enc ct.cinBot ++
    (FixedEnc.fun (α := Pos) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.cin ++
      (vecE D (Col D.K)).enc ct.c0 ++ wd D ct.cm

/-- Append a block while retaining the original register length when capacity suffices. -/
def shiftAppend (out word : List Bool) : List Bool := (out ++ word).drop word.length

theorem shiftAppend_comp (out a b : List Bool) (ha : a.length ≤ out.length) :
    shiftAppend (shiftAppend out a) b = shiftAppend out (a ++ b) :=
  Layer.shiftAppend_comp out a b ha

/-- The composed executable tail produces the concatenation of the scheme's four final fields. -/
theorem run_tailP_word (S : Store 104) (h : TailOK D.K D.N S)
    (mpk : MPKt D) (x : Attribute w8) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) Pos) (d : TailInput D S mpk x μ r)
    (hN : 2 ≤ D.N) (hw : wSt * 128 ≤ 2 * D.N)
    (hbot : 16 * ((D.K + D.K) * (D.N * D.K)) ≤ (S 0).length)
    (hdig : 16 * ((D.K + D.K + (D.K + D.K)) *
      (D.K * ((D.K + D.K) * (D.N * D.K)))) ≤ (S 0).length)
    (hout : (tailWord D (encrypt (helperMap D) wSt (half D) mpk (attrN x) (msgR D μ) r)).length ≤
      (S 0).length) :
    (tailP.run S) 0 = (S 0 ++ tailWord D
      (encrypt (helperMap D) wSt (half D) mpk (attrN x) (msgR D μ) r)).drop
        (tailWord D (encrypt (helperMap D) wSt (half D) mpk (attrN x) (msgR D μ) r)).length :=
  Layer.run_tailP_word (layers := 15) D wSt S h mpk x μ r d hN hw hbot hdig hout

/-- Ciphertext fields already written before entering the tail. -/
noncomputable def prefixWord (ct : CTt D) : List Bool :=
  (vecE D (BCol (Wb D) D.K)).enc ct.b ++
    (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc ct.h ++
      (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.caut

/-- The full ciphertext codec splits at the entrance to the tail. -/
theorem ctEnc_prefix_tail (ct : CTt D) :
    (ctEnc D).enc ct = prefixWord D ct ++ tailWord D ct :=
  Layer.ctEnc_prefix_tail (layers := 15) D ct

end AdvancedEncryption.ExpLUT.Prog.EncW
