import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherWords
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerAddressProgram

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM AdvancedEncryption.ExpLUT.Prog
open AdvancedEncryption.PE.TapeBanks
open Tape.Prog (wf_coinFree_seq wf_coinFree_map)

private abbrev Good {k : ℕ} (p : Tape.Prog k) := p.WF ∧ p.CoinFree

private theorem left {a b : ℕ} {p : Tape.Prog a} (h : Good p) : Good (first b p) :=
  wf_coinFree_map _ (Fin.castAdd_injective a b) h

private theorem right {a b : ℕ} {p : Tape.Prog b} (h : Good p) : Good (second a p) :=
  wf_coinFree_map _ (fun x y e => Fin.ext (by simpa using congrArg Fin.val e)) h

private theorem compiled (code : Code) (ok : loopOkB code = true) : Good (compile code).flat :=
  ⟨XProg.wf_flat _ (wf_compile _ ok), XProg.coinFree_flat _ (coinFree_compile _)⟩

private theorem sequence_ok (cs : List Code) (ok : ∀ c ∈ cs, loopOkB c = true) : loopOkB (ofList cs) = true := by
  induction cs with
  | nil => rfl
  | cons c cs ih => exact Bool.and_eq_true_iff.mpr ⟨ok _ (by simp),ih (fun x hx => ok x (by simp [hx]))⟩

private theorem mul_ok (i : ℕ) : loopOkB (mulC i) = true := by
  have drops (a b : Fin 200) : ∀ n, loopOkB (dropsC a b n) = true
 := by
    intro n
    induction n with
    | zero => rfl
    | succ n ih => exact Bool.and_eq_true_iff.mpr ⟨ih,rfl⟩
  have seg (a b c d : Fin 200) : loopOkB (segC a b c d i) = true := by
    simp only [segC,ofList,loopOkB,drops,Bool.and_self]
  apply sequence_ok
  intro c hc
  simp only [List.mem_cons,List.not_mem_nil,or_false] at hc
  rcases hc with h|h|h|h|h|h|h|h|h|h|h|h <;> subst c <;> first | apply seg | rfl

set_option maxRecDepth 20000 in
private theorem coefficient_ok (D : Dims) (bits t i j : ℕ) : Good (coefficientProgram D bits t i j) := by
  unfold coefficientProgram
  apply wf_coinFree_seq ⟨setTapes_wf ..,setTapes_det ..⟩
  split <;> exact ⟨XProg.wf_flat _ (MVM.wf_compile _ (by repeat' constructor)),XProg.coinFree_flat _ rfl⟩

set_option maxRecDepth 20000 in
private theorem add_ok (D : Dims) (bits t i j : ℕ) : Good (addAddress D bits t i j) := by
  apply wf_coinFree_seq (left (wf_coinFree_seq (compiled seedAddress rfl) (evalAddress_properties D j)))
  apply wf_coinFree_seq (p := Tape.Prog.prim _) ⟨trivial,rfl⟩
  apply wf_coinFree_seq (right (coefficient_ok ..))
  exact wf_coinFree_seq (p := Tape.Prog.prim _) ⟨trivial,rfl⟩ (left (compiled accumulate (by decide)))

private theorem sum_ok (D : Dims) (bits t i : ℕ) : ∀ count, Good (addressSum D bits t i count)
  | 0 => ⟨trivial,rfl⟩
  | n+1 => wf_coinFree_seq (sum_ok D bits t i n) (add_ok ..)

private theorem traversal_ok (D : Dims) (bits t : ℕ) : ∀ n, Good (traverse D bits t n)
  | 0 => ⟨trivial,rfl⟩
  | i+1 => wf_coinFree_seq (traversal_ok D bits t i)
      (wf_coinFree_seq (left (compiled _ (Bool.and_eq_true_iff.mpr ⟨mul_ok i,rfl⟩)))
        (wf_coinFree_seq (sum_ok ..) (left (compiled finishLayer rfl))))

set_option maxRecDepth 20000 in
theorem decryptWords_properties (D : Dims) (bits t : ℕ) :
    (decryptWords D bits t).WF ∧ (decryptWords D bits t).CoinFree := by
  apply wf_coinFree_seq (left (wf_coinFree_seq ⟨setTapes_wf ..,setTapes_det ..⟩ (compiled splitFields rfl)))
  exact wf_coinFree_seq (traversal_ok ..)
    (left (wf_coinFree_seq ⟨Tape.Prog.wf_putW ..,Tape.Prog.coinFree_putW ..⟩ (compiled finC (by decide))))

end AdvancedEncryption.ExpLUT.LayerFamily.Address
