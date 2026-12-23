import MxxImplPEExpLUT.Core.RingBTVW.LayerCipherStore
import MxxImplPEExpLUT.Core.RingBTVW.LayerEncryptionCore

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Encode SigabaNeo.Tape
open SigabaNeo.Tape.ValVM SigabaNeo.Tape.Prog PE.BranchingProgram

def emitBits (i : Fin 256) : List Bool → Tape.Prog 256
  | [] => nop i
  | b :: bs => .seq (.prim (.snoc i b)) (emitBits i bs)

theorem emitBits_count (i : Fin 256) (bs : List Bool) :
    (emitBits i bs).LoopFree ∧ (emitBits i bs).pcount = bs.length+1 := by
  induction bs with
  | nil => exact ⟨trivial,rfl⟩
  | cons b bs ih =>
    refine ⟨⟨trivial,ih.1⟩,?_⟩
    simp only [emitBits,pcount,ih.2,List.length_cons]
    omega

theorem emitBits_run (i : Fin 256) (bs : List Bool) (s : Store 256) :
    (emitBits i bs).run s = Function.update s i (s i ++ bs) := by
  induction bs generalizing s with
  | nil => simp [emitBits]
  | cons b bs ih => simp [emitBits,ih,run_prim,Prim.apply,List.append_assoc]

/-- Stream each public GSW matrix from the ciphertext on tX0 into the register bank.
The auxiliary ciphertext row and scalar for this gate interpretation are zero. -/
def loadEntries (width : ℕ) (suffix : List Bool) : ℕ → Tape.Prog 256
  | 0 => nop tX0
  | m+1 => .seq (appendP (tWd GST) tX0 width)
      (.seq (emitBits (tWd GST) suffix) (loadEntries width suffix m))

theorem loadEntries_count (width : ℕ) (suffix : List Bool) (n : ℕ) :
    (loadEntries width suffix n).LoopFree ∧
      (loadEntries width suffix n).pcount = n*(2*width+suffix.length+2)+1 := by
  induction n with
  | zero => exact ⟨trivial,by simp [loadEntries,nop,pcount]⟩
  | succ n ih =>
    refine ⟨⟨loopFree_appendP ..,(emitBits_count ..).1,ih.1⟩,?_⟩
    simp only [loadEntries,pcount,pcount_appendP,(emitBits_count ..).2,ih.2,Nat.succ_mul]
    omega

private theorem loadEntries_run (width : ℕ) (suffix : List Bool) (entries : List (List Bool))
    (rest : List Bool) (s : Store 256) (size : ∀ w ∈ entries, w.length = width)
    (src : s tX0 = entries.flatten ++ rest) :
    (loadEntries width suffix entries.length).run s =
      Function.update (Function.update s (tWd GST)
        (s (tWd GST) ++ entries.flatMap (· ++ suffix))) tX0 rest := by
  have ne : tWd GST ≠ tX0 := by decide
  induction entries generalizing s with
  | nil => simp_all [loadEntries]
  | cons w ws ih =>
    have len := size w (by simp)
    have start : s tX0 = w ++ (ws.flatten ++ rest) := by simpa [List.append_assoc] using src
    rw [List.length_cons,loadEntries,run_seq,run_appendP ne,run_seq,emitBits_run,ih]
    · funext i
      by_cases h : i = tX0 <;> by_cases j : i = tWd GST <;>
        simp_all [List.append_assoc,List.take_left']
    · exact fun x hx => size x (by simp [hx])
    · simp [Function.update_of_ne ne.symm,start,← len]

def gswSuffix (N K k : ℕ) : List Bool :=
  colsW N K k 1 0 ++ (ringEnc N K).enc 0

def gswConstant (N K k : ℕ) := simOneW N K k 1 (gswGadW N K k)

def gswTemplate (S n N K : ℕ) : Store 256 :=
  let k := K+1
  let V := lenA N K k 2 + lenA N K k 1 + N*K
  ValVM.enc (cipherGateStore N K k 2 (gswGadW N K k)) V
    (wireTemplates S n N K (3+n*(S*1020)) V V (gswConstant N K k) [])

/-- Install the GSW templates, preserving the predicate stream and the bank just filled
from the ciphertext. -/
def gswLoader (S n N K : ℕ) : Tape.Prog 256 :=
  let k := K+1
  let one := gswConstant N K k
  let fixed := gswTemplate S n N K
  .seq (putW (tWd GST) one) <|
  .seq (loadEntries (lenA N K k 2) (gswSuffix N K k) (n*8)) <|
  .seq (emitBits (tWd GST) (List.replicate (operandWidth S n-n*8) one).flatten) <|
  .seq (tl (tWd GS)) (setTapes fixed ((List.finRange 256).filter fun i => i != tWd GS && i != tWd GST))

set_option backward.isDefEq.respectTransparency false in
theorem gswLoader_run {S t N K : ℕ} (exec : RegisterExecution S (t+1))
    (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (ct : Ciphertext (paramsAt (N := N) (t+1) hk) (Fin c.d) (TrapCol (K+1)))
    (s : Store 256) (word : s tX0 = (Encryption.ciphertextCodec hk c (t+1)).enc ct)
    (stream : s (tWd GS) = exec.word) :
    (gswLoader S (t+1) N K).run s = gswStore exec ct.Ψ := by
  let n := t+1
  let k := K+1
  let one := gswConstant N K k
  let V := lenA N K k 2 + lenA N K k 1 + N*K
  let entries := (List.finRange (n*8)).map fun i => colsW N K k 2 (ct.Ψ i)
  have size : ∀ w ∈ entries, w.length = lenA N K k 2 := by
    intro w hw
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hw
    simp [colsW,length_matW,lenA]
  have fields : ∃ rest, s tX0 = entries.flatten ++ rest := by
    rw [word]
    refine ⟨_, congrArg (· ++ _) ?_⟩
    change ((List.finRange (n*8)).map ct.Ψ).flatMap
      (matEnc (N := N) (K := K) (Fin 2) (Fresh.Col k)).enc = _
    simp [entries,List.flatMap_def,RingBTVW.Prog.matEnc_cols,Function.comp_def]
  obtain ⟨rest,src⟩ := fields
  have l : entries.length = n*8 := by
    unfold entries
    rw [List.length_map]
    exact List.length_finRange
  have ne : tWd GST ≠ tX0 := by decide
  have stream_ne : tWd GS ≠ tX0 := by decide
  have distinct : tWd GST ≠ tWd GS := by decide
  let base := Function.update s (tWd GST) one
  have load := loadEntries_run _ (gswSuffix N K k) entries rest base size
    (by simpa [base,Function.update_of_ne ne.symm] using src)
  rw [l] at load
  unfold gswLoader
  simp only [run_seq,run_putW]
  rw [show (loadEntries _ _ _).run _ = _ from load,emitBits_run,run_prim,setTapes_run]
  let fixed := ValVM.enc (cipherGateStore N K k 2 (gswGadW N K k)) V
    (wireTemplates S n N K (3+n*(S*1020)) V V one [])
  have bank : one ++ entries.flatMap (· ++ gswSuffix N K k) ++
      (List.replicate (operandWidth S n-n*8) one).flatten =
      (cipherBank S one (fun i => cipherWire (ct.Ψ i,
        (0 : Matrix (Fin 1) (Fresh.Col k) (Rq N K)), (0 : Rq N K)))).flatten := by
    simp [entries,cipherBank,cipherWire,jointW,simWords,gswSuffix,List.flatMap_def,List.append_assoc]
    rfl
  have ready : Function.update (Function.update fixed (tWd GST)
      (one ++ entries.flatMap (· ++ gswSuffix N K k) ++
        (List.replicate (operandWidth S n-n*8) one).flatten)) (tWd GS) exec.word.tail =
      gswStore exec ct.Ψ := by
    rw [bank]
    dsimp only [fixed]
    rw [update_tWd,update_tWd,← exec.length_pos (by omega)]
    rfl
  rw [← ready]
  funext i
  by_cases g : i = tWd GS <;> by_cases d : i = tWd GST <;>
    simp_all [Function.update_apply,Prim.apply,base,one,n,k,V,fixed,gswTemplate]

theorem emitBits_cert (i : Fin 256) : ∀ w, (emitBits i w).WF ∧ (emitBits i w).CoinFree
  | [] => ⟨trivial,rfl⟩
  | _ :: w => wf_coinFree_seq ⟨trivial,rfl⟩ (emitBits_cert i w)

private theorem entries_cert (width : ℕ) (suffix : List Bool) :
    ∀ m, (loadEntries width suffix m).WF ∧ (loadEntries width suffix m).CoinFree
  | 0 => ⟨trivial,rfl⟩
  | m+1 => wf_coinFree_seq ⟨wf_appendP ..,coinFree_appendP ..⟩
      (wf_coinFree_seq (emitBits_cert ..) (entries_cert width suffix m))

theorem gswLoader_cert (S n N K : ℕ) : (gswLoader S n N K).WF ∧ (gswLoader S n N K).CoinFree :=
  wf_coinFree_seq ⟨wf_putW ..,coinFree_putW ..⟩ (wf_coinFree_seq (entries_cert ..)
    (wf_coinFree_seq (emitBits_cert ..) (wf_coinFree_seq ⟨trivial,rfl⟩ ⟨setTapes_wf ..,setTapes_det ..⟩)))

end AdvancedEncryption.RingBTVW.LayerProgram
