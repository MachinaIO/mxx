import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherMultiply
import SigabaNeoStd.Machines.Prog.FlatCertificates
import SigabaNeoStd.Lattices.ProgAlgo.Mersenne.VMWF

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM AdvancedEncryption.ExpLUT.Prog

private theorem compile_properties (code : Code) (h : loopOkB code = true) :
    (compile code).flat.WF ∧ (compile code).flat.CoinFree :=
  ⟨XProg.wf_flat _ (wf_compile _ h), XProg.coinFree_flat _ (coinFree_compile _)⟩

set_option maxRecDepth 10000 in
private theorem round_properties : (compile roundC).flat.WF ∧ (compile roundC).flat.CoinFree :=
  compile_properties _ (by decide)

private theorem rounds_properties (D : Dims) (j : ℕ) : ∀ b,
    (rounds D j b).WF ∧ (rounds D j b).CoinFree
  | 0 => ⟨trivial,rfl⟩
  | b+1 => by
    apply Tape.Prog.wf_coinFree_seq (rounds_properties D j b)
    apply Tape.Prog.wf_coinFree_seq (compile_properties loadOperands rfl)
    unfold addressRound
    split
    · exact Tape.Prog.wf_coinFree_seq ⟨Tape.Prog.wf_putW ..,Tape.Prog.coinFree_putW ..⟩ round_properties
    · exact ⟨trivial,rfl⟩

theorem evalAddress_properties (D : Dims) (j : ℕ) :
    (evalAddress D j).WF ∧ (evalAddress D j).CoinFree :=
  Tape.Prog.wf_coinFree_seq (compile_properties rewind rfl) (rounds_properties D j D.b)

end AdvancedEncryption.ExpLUT.LayerFamily.Address
