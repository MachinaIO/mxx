import MxxImplPEExpLUT.Core.RingBTVW.LayerCipherRegisters
import SigabaNeoStd.Machines.Prog.Lookup

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape
open SigabaNeo.Tape.ValVM SigabaNeo.Tape.Prog PE.BranchingProgram

/-- Initial physical gate tapes for one ciphertext row and a one- or two-row public gadget. -/
def cipherGateStore (N K k r : ℕ) (gad : List Bool) : Store 132 := fun i =>
  let L := lenA N K k 1
  let fill := fun t => List.replicate t false
  if (22 ≤ i.val ∧ i.val < 86) ∨ 95 ≤ i.val then [] else
  match i.val with
  | 3 | 86 => fill K | 4 => fill N | 5 => fill (N*K) | 6 => fill r
  | 7 | 8 | 9 => fill (2*k) | 10 | 11 | 12 => fill 1
  | 13 => fill (lenA N K k r) | 14 => fill L | 15 => fill (lenA N K k r+L+N*K)
  | 16 => fill (r*(2*k)*N) | 17 | 87 => fill (2*k*N)
  | 19 => gad | 20 => zeroW L | 21 => oneW N K
  | 88 => fill k | 89 => fill (2*k*(2*k*(N*K)))
  | 90 | 91 => if r = 2 then fill L else []
  | 93 | 94 => if r = 2 then fill (k*L) else []
  | _ => []

private theorem cipher_pre {N K k r : ℕ} {gad : List Bool} {G : Store 48 → Prop}
    (g : G (cipherGateStore N K k r gad ∘ vG)) :
    SimPre N K k r 1 gad G (cipherGateStore N K k r gad) := by
  constructor
  · intro i hi hj
    simp only [cipherGateStore,hi,hj,and_self,true_or,ite_true]
  all_goals first | exact g | rfl | exact List.length_replicate .. | simp [cipherGateStore]

private theorem vG_val (i : Fin 48) (hi : 2 ≤ i.val) : (vG i).val = 84+i.val := by
  revert i hi
  decide +kernel

theorem cipher_top_pre (N K k : ℕ) :
    SimPre N K k 1 1 (gadW N K k) (GPreTop N K k) (cipherGateStore N K k 1 (gadW N K k)) := by
  apply cipher_pre
  refine ⟨?_,?_,?_,?_,?_⟩
  · intro i hi _
    change cipherGateStore _ _ _ _ _ (vG i) = []
    unfold cipherGateStore
    rw [vG_val i (by omega)]
    by_cases lt : i.val < 11
    · interval_cases i.val <;> rfl
    · rw [ite_eq_left (Or.inr (by omega))]
  all_goals exact List.length_replicate ..

theorem cipher_gsw_pre (N K k : ℕ) :
    SimPre N K k 2 1 (gswGadW N K k) (GPreGsw N K k) (cipherGateStore N K k 2 (gswGadW N K k)) := by
  apply cipher_pre
  refine ⟨?_,rfl,?_,?_,?_,?_,?_,?_,?_,?_⟩
  · intro i hi _
    change cipherGateStore _ _ _ _ _ (vG i) = []
    unfold cipherGateStore
    rw [vG_val i (by omega)]
    rw [ite_eq_left (Or.inr (by omega))]
  all_goals first | exact List.length_replicate .. | simp [cipherGateStore,vG,lenA]

/-- The current register bank before any encrypted NAND has run. -/
def cipherBank {n : ℕ} (S : ℕ) (constant : List Bool) (input : Input n → List Bool) :=
  constant :: (List.finRange (n*8)).map input ++ List.replicate (operandWidth S n-n*8) constant

private def stored {S n : ℕ} (e : RegisterExecution S n)
    (N K V slot : ℕ) (one zero : List Bool) (bank : List (List Bool)) : St :=
  Function.update (Function.update (wireTemplates S n N K e.code.length V slot one zero)
    GST bank.flatten) GS (RP.rpW (operandWidth S n) e.code)

private theorem stored_registers {S n : ℕ} (e : RegisterExecution S n)
    (N K V slot : ℕ) (one zero constant : List Bool) (input : Input n → List Bool)
    (hc : constant.length = slot) (hi : ∀ j, (input j).length = slot) :
    let bank := cipherBank S constant input
    let w := stored e N K V slot one zero bank
    RegData slot (operandWidth S n) constant bank (rpSP e.code) w ∧
      w GST = bank.flatten ∧ w GS = (RP.rpW (operandWidth S n) e.code) ∧
      (w GCNT).length = e.code.length := by
  dsimp only
  refine ⟨⟨hc,?_,?_,bnd_rpSP e.fits _,?_,?_,?_,?_⟩,rfl,rfl,?_⟩
  · intro v hv
    simp only [cipherBank,List.cons_append,List.mem_cons,List.mem_append] at hv
    rcases hv with rfl | hv | hv
    · exact hc
    · obtain ⟨j,_,rfl⟩ := List.mem_map.mp hv
      exact hi j
    · rwa [List.eq_of_mem_replicate hv]
  · simp [cipherBank,operandWidth]; omega
  all_goals exact List.length_replicate ..

private theorem stored_context {S n : ℕ} (e : RegisterExecution S n)
    (N K V slot : ℕ) (one zero : List Bool) (ho : one.length = V) (hz : zero.length = V)
    (bank : List (List Bool)) : NCtx V K N one zero (stored e N K V slot one zero bank) := by
  constructor
  · constructor <;> first | exact ho | exact hz | exact List.length_replicate ..
  all_goals first | rfl | exact List.length_replicate ..

private abbrev gswV (N K k : ℕ) := lenA N K k 2 + lenA N K k 1 + N*K
private abbrev gswOne (N K k : ℕ) := simOneW N K k 1 (gswGadW N K k)
private abbrev gswInput {N K k n : ℕ} (psi : Input n → Matrix (Fin 2) (Fresh.Col k) (Rq N K)) :=
  fun i => cipherWire (psi i,(0 : Matrix (Fin 1) (Fresh.Col k) (Rq N K)),(0 : Rq N K))

/-- Initialize the GSW interpreter with a short-matrix row and a plaintext value
alongside each public input. -/
def gswJointStore {S n N K : ℕ} (e : RegisterExecution S n)
    (psi : Input n → Matrix (Fin 2) (Fresh.Col (K+1)) (Rq N K))
    (C : Input n → Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K)) (x : Input n → Rq N K) :=
  let V := gswV N K (K+1)
  let one := gswOne N K (K+1)
  ValVM.enc (cipherGateStore N K (K+1) 2 (gswGadW N K (K+1))) V
    (stored e N K V V one [] (cipherBank S one (fun i => cipherWire (psi i,C i,x i))))

theorem gswJointStore_eval {S n N K : ℕ} (e : RegisterExecution S n)
    (hk : 2^K < 2^(K+1)) (psi : Input n → Matrix (Fin 2) (Fresh.Col (K+1)) (Rq N K))
    (C : Input n → Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K)) (x : Input n → Rq N K) :
    let f := e.predicate
    let g := gswB N K (K+1) hk.le
    gswProgram.run (gswJointStore e psi C x) (tWd OUTW) =
      cipherWire (slpPK g psi f.1 f.2, slpEnc g psi x C f.1 f.2, SLP.eval x f.1 f.2) := by
  apply run_gsw_joint e hk psi C x _ (cipher_gsw_pre ..) (fun ⟨j,hj⟩ lt => by interval_cases j <;> rfl)
  apply stored_registers
  · have g := (gswGadgetW (N := N) hk.le).gad_eq
    change gswGadW N K (K+1) = _ at g
    simp [simOneW,length_jointW,g,colsW,length_matW,lenA,length_oneW]
  · intro i
    simp [cipherWire,simWords,length_jointW,colsW,length_matW,lenA,Encode.FixedEnc.length]

def gswStore {S n N K : ℕ} (e : RegisterExecution S n)
    (psi : Input n → Matrix (Fin 2) (Fresh.Col (K+1)) (Rq N K)) :=
  let k := K+1
  let V := gswV N K k
  let one := gswOne N K k
  ValVM.enc (cipherGateStore N K k 2 (gswGadW N K k)) V
    (stored e N K V V one [] (cipherBank S one (gswInput psi)))

theorem gswStore_eval {S n N K : ℕ} (e : RegisterExecution S n)
    (hk : 2^K < 2^(K+1))
    (psi : Input n → Matrix (Fin 2) (Fresh.Col (K+1)) (Rq N K)) :
    let k := K+1
    let pred := e.predicate
    let word := gswProgram.run (gswStore e psi) (tWd OUTW)
    (splitJ (lenA N K k 2) (lenA N K k 1) word).1 =
      colsW N K k 2 (evalMat (gswB N K k hk.le) psi (pred.1.circuit pred.2)) := by
  apply run_gsw_registers e hk psi _ (cipher_gsw_pre ..) (fun ⟨j,hj⟩ lt => by interval_cases j <;> rfl)
  apply stored_registers
  · have g := (gswGadgetW (N := N) hk.le).gad_eq
    change gswGadW N K (K+1) = _ at g
    simp [simOneW,length_jointW,g,colsW,length_matW,lenA,length_oneW]
  · intro i
    simp [cipherWire,simWords,length_jointW,colsW,length_matW,lenA,Encode.FixedEnc.length]

private abbrev bggV (N K k : ℕ) := lenA N K k 1 + lenA N K k 1 + N*K
private abbrev bggOneW (N K k : ℕ) := simOneW N K k 1 (gadW N K k)
private abbrev bggOp (N K k : ℕ) := simStepJW N K k 1 1 (gadW N K k) (ginvW N K k)

def bggStore {S n N K : ℕ} (e : RegisterExecution S n)
    (B C : Input n × BI N (K+1) → Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K))
    (x : Input n × BI N (K+1) → Rq N K) :=
  let k := K+1
  let V := bggV N K k
  let f := bggOp N K k
  let one := bggOneW N K k
  let slot := (Encode.Enum.list (α := BI N k)).length*V
  let input := fun i => bw fun b => cipherWire (B (i,b),C (i,b),x (i,b))
  ValVM.enc (cipherGateStore N K k 1 (gadW N K k)) V
    (stored e N K V slot one (fV V f one one) (cipherBank S (cstW V f N K one) input))

theorem bggStore_eval {S n N K : ℕ} (e : RegisterExecution S n)
    (hN : 0 < N) (hk : 2^K < 2^(K+1))
    (B C : Input n × BI N (K+1) → Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K))
    (x : Input n × BI N (K+1) → Rq N K) :
    let k := K+1
    let pred := e.predicate
    let P := fhatSLP (N := N) hk pred.1 pred.2
    let Γ := topBin N K k hk.le
    (bggProgram N K).run (bggStore e B C x) 0 =
      rowW N K k (∑ b : Fin 1 × Fresh.Col k × Fin k × Fin N, slpEnc Γ B x C P.1 (P.2 (0,b.2)) *
        Γ.ginv ((coeffBits N (2^K) k hk.le (Fin 1) (Fresh.Col k)).V b)) := by
  let k := K+1
  let V := bggV N K k
  let f := bggOp N K k
  let one := bggOneW N K k
  have ho : one.length = V := by simp [one,V,bggV,simOneW,length_jointW,length_gadW,lenA,length_oneW]
  have hz : (fV V f one one).length = V := (stepSpec_simTop N K k 1).len _ _ (by simp [V,bggV]) (by simp [V,bggV])
  let inp := fun (i : Input n) => bw fun b => cipherWire (B (i,b),C (i,b),x (i,b))
  have hi (i) : (inp i).length = (Encode.Enum.list (α := BI N k)).length*V := by
    apply length_bw
    intro b
    simp [V,bggV,k,cipherWire,simWords,length_jointW,colsW,length_matW,lenA,Encode.FixedEnc.length]
  have ready := stored_registers e N K V _ one (fV V f one one) (cstW V f N K one) inp
    (length_bw (constRepVV_len _ _ ho hz _)) hi
  apply run_cipher_bgg e hN hk B C x _ (cipher_top_pre ..) (fun ⟨j,hj⟩ lt => by interval_cases j <;> rfl)
  exact ⟨ready.1,stored_context e N K V _ one _ ho hz _,ready.2⟩

private theorem consecutiveBlocks (w : List Bool) (B start count : ℕ) :
    concatN count (fun j => block B (start+j) w) =
      (w.drop (start*B)).take (count*B) := by
  induction count with
  | zero => simp [concatN]
  | succ m ih =>
    rw [concatN,ih,Nat.succ_mul,List.take_add,List.drop_drop]
    simp [block,Nat.add_mul]

/-- Project the second matrix row out of the GSW joint word on its output tape. -/
def gswRowProgram (N K : ℕ) : Tape.Prog 256 :=
  let src := tWd OUTW
  let width := lenA N K (K+1) 1
  .seq gswProgram (.seq (tailsP src width) (.seq (clr 0) (appendP 0 src width)))

theorem gswRowProgram_run (N K : ℕ) (s : Store 256) :
    let k := K+1
    (gswRowProgram N K).run s 0 = readBottom N K k
      (splitJ (lenA N K k 2) (lenA N K k 1) (gswProgram.run s (tWd OUTW))).1 := by
  have ne : (0 : Fin 256) ≠ tWd OUTW := by decide
  dsimp only
  simp only [gswRowProgram,run_seq,run_tailsP,run_clear,run_appendP (show (0 : Fin 256) ≠ tWd OUTW from ne),
    Function.update_self,Function.update_of_ne ne,Function.update_of_ne ne.symm,List.nil_append]
  simp only [readBottom,rget,consecutiveBlocks,one_mul,splitJ,List.drop_take,List.take_take,lenA]
  congr 1
  ring_nf
  omega

/-- Combine the outputs of the two compiled register programs in ciphertext order. -/
def evaluatedRow (N K : ℕ) (bgg gsw : Store 256) :=
  let k := K+1
  matAddW N K (1*(2*k)) ((bggProgram N K).run bgg 0) ((gswRowProgram N K).run gsw 0)

set_option backward.isDefEq.respectTransparency false in
theorem evaluatedRow_enc {S n N K : ℕ} (e : RegisterExecution S n)
    (hN : 0 < N) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (pk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol (K+1)))
    (ct : Ciphertext (paramsAt (N := N) n hk) (Fin c.d) (TrapCol (K+1))) :
    let x := Fresh.bitsOf (paramsAt (N := N) n hk) ct.Ψ
    evaluatedRow N K (bggStore e pk.Bj ct.cj x) (gswStore e ct.Ψ) =
      rowW N K (K+1) (RingBTVW.evalCiphertext pk e.predicate ct) := by
  dsimp only [evaluatedRow]
  rw [gswRowProgram_run,bggStore_eval e hN hk pk.Bj ct.cj (Fresh.bitsOf (paramsAt n hk) ct.Ψ),
    gswStore_eval e hk ct.Ψ, readBottom_enc]
  unfold rowW
  rw [matAddW_enc]
  rfl

theorem gswRowProgram_cert (N K : ℕ) : (gswRowProgram N K).WF ∧ (gswRowProgram N K).CoinFree :=
  wf_coinFree_seq gswProgram_cert (wf_coinFree_seq ⟨wf_tailsP ..,coinFree_tailsP ..⟩
    (wf_coinFree_seq ⟨trivial,rfl⟩ ⟨wf_appendP ..,coinFree_appendP ..⟩))

end AdvancedEncryption.RingBTVW.LayerProgram
