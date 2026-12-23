import SigabaNeoStd.Machines.Prog.FlatCertificates
import MxxImplPEExpLUT.Core.RingBTVW.LayerEncryptionCore
import SigabaNeoStd.Machines.Prog.Templates

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape
open SigabaNeo.Tape.Prog PE.BranchingProgram RingBTVW.Prog Fresh

def bitTemplates (N K k n : ℕ) : Store 13 := fun i =>
  let entries := (n*8)*(2*(2*k))
  List.replicate (match i.val with
    | 0 => entries*(k*N) | 2 => K | 3 => N | 4 => N*K | 5 => entries
    | 6 => (k-K)*N | _ => 0) false

/-- Read the public GSW matrix field from tape one and emit the coefficient bits in
the index order used by the BGG register bank. -/
def cipherBitsProgram (N K k n : ℕ) : Tape.Prog 13 :=
  .seq (setTapes (bitTemplates N K k n) ((List.finRange 13).filter (· != 1))) coefBitsP

theorem cipherBitsProgram_fields {N K k n : ℕ} (hk : 2^K < 2^k) (hK : K ≤ k)
    (Ψ : Input n → Matrix (Fin 2) (Fresh.Col k) (Rq N K)) (s : Store 13) (rest : List Bool)
    (word : s 1 = (FixedEnc.fun (α := Input n) (matEnc (N := N) (K := K) (Fin 2) (Fresh.Col k))).enc Ψ ++ rest) :
    (cipherBitsProgram N K k n).run s 0 =
      (Enum.list (α := Input n × BI N k)).map fun j => coeffBool (Ψ j.1) j.2 := by
  let entries := Encryption.psiEntries Ψ
  let fixed := fun i : Fin 13 => if i = 1 then s 1 else bitTemplates N K k n i
  have init : (setTapes (bitTemplates N K k n) ((List.finRange 13).filter (· != 1))).run s = fixed := by
    rw [setTapes_run]
    funext i
    by_cases e : i = 1 <;> simp [fixed,e]
  have size := Encryption.len_psiEntries Ψ
  have hs : s 1 = entries.flatMap (ringEnc N K).enc ++ rest := word.trans (congrArg (· ++ rest) (Encryption.psiWord_eq Ψ))
  have e := eStepC_list hK entries (fixed 0) rest
  rw [cipherBitsProgram,run_seq,init,run_coefBitsP (N := N) (K := K) (P := (k-K)*N) fixed]
  · change ((eStepC N K ((k-K)*N))^[(fixed 5).length] (fixed 0,fixed 1)).1 = _
    have count : (fixed 5).length = entries.length := by simp [fixed,bitTemplates,entries,size]
    have zeros : (fixed 0).length = entries.length*(k*N) := by simp [fixed,bitTemplates,entries,size]
    rw [count,show fixed 1 = _ from hs,e,List.drop_left' zeros]
    exact Encryption.psiBits_eq hk Ψ
  · intro i hi
    obtain ⟨j,hj⟩ := Nat.exists_eq_add_of_le hi
    simp only [fixed,bitTemplates,hj,Nat.add_comm 7 j]
    simp [show i ≠ 1 from fun h => by subst i; omega]
  all_goals simp [fixed,bitTemplates]

theorem cipherBitsProgram_run {N K k n : ℕ} (hk : 2^K < 2^k) (hK : K ≤ k) (c : Conf N K k)
    (ct : Ciphertext (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k)) (s : Store 13)
    (word : s 1 = (Encryption.ciphertextCodec hk c n).enc ct) :
    (cipherBitsProgram N K k n).run s 0 =
      (Enum.list (α := Input n × BI N k)).map fun j => coeffBool (ct.Ψ j.1) j.2 := by
  exact cipherBitsProgram_fields hk hK ct.Ψ s _ word

theorem cipherBitsProgram_cert (N K k n : ℕ) :
    (cipherBitsProgram N K k n).WF ∧ (cipherBitsProgram N K k n).CoinFree :=
  wf_coinFree_seq ⟨setTapes_wf ..,setTapes_det ..⟩ ⟨wf_coefBitsP,rfl⟩

end AdvancedEncryption.RingBTVW.LayerProgram
