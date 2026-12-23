import MxxImplPEExpLUT.Core.RingBTVW.LayerReadRegisters
import SigabaNeoStd.Machines.Prog.FlatCertificates
import MxxImplPEExpLUT.Core.RingBTVW.LayerCipherEvaluator
import SigabaNeoStd.Lattices.ProgAlgo.SimSLP
import SigabaNeoStd.Lattices.ProgAlgo.SimStepGT

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape
open SigabaNeo.Tape.ValVM SigabaNeo.Tape.Prog PE.BranchingProgram

open SigabaNeo.Tape.Sym SigabaNeo.Tape.Prog.SpecT SigabaNeo.Tape.Prog.StepT

/-- The gates evaluate a single ciphertext row alongside the public matrix. -/
private def gateParameters : List Poly := [pTop,pN,pK,pk,pC 1]

def cipherTopCert : StepCert (fun _ => True) (simStepP ginvTopP) :=
  ⟨σSt2,σStOut,cStep2,gateParameters,fun _ _ => xsound_simStepP _ trivial⟩

def cipherGswCert : StepCert (fun _ => True) (simStepP ginvGswP) :=
  ⟨σStG2,σStGOut,cStepG2,gateParameters,fun _ _ => xsound_simStepG _ trivial⟩

private abbrev gateWidth (N K k : ℕ) := lenA N K k 2 + lenA N K k 1 + N*K

private abbrev gateOne (N K k : ℕ) := simOneW N K k 1 (gswGadW N K k)

private def registerCode := rloopC (.gate RES IA IB)

def gswProgram : Tape.Prog 256 := XProg.flat (compileA cipherGswCert registerCode).toX

/-- Physical evaluation of the GSW part of decryption. The initialized register
store contains one joint word per attribute bit followed by the blank registers. -/
theorem run_gsw_joint {S n N K : ℕ} (e : RegisterExecution S n)
    (hk : 2^K < 2^(K+1))
    (psi : Input n → Matrix (Fin 2) (Fresh.Col (K+1)) (Rq N K))
    (C : Input n → Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K)) (x : Input n → Rq N K)
    (s : Store 132) (pre : SimPre N K (K+1) 2 1 (gswGadW N K (K+1)) (GPreGsw N K (K+1)) s)
    (empty : ∀ i : Fin 132, i.val < 3 → s i = []) (w : St)
    (ready : let k := K+1
     let one := gateOne N K k
     let V := gateWidth N K k
     let inp := fun i => cipherWire (psi i,C i,x i)
     let initial := one :: (List.finRange (n*8)).map inp ++ List.replicate (operandWidth S n - n*8) one
     RegData V (operandWidth S n) one initial (rpSP e.code) w ∧
       w GST = initial.flatten ∧ w GS = RP.rpW (operandWidth S n) e.code ∧
       (w GCNT).length = e.code.length) :
    let k := K+1
    let V := gateWidth N K k
    let pred := e.predicate
    let word := gswProgram.run (ValVM.enc s V w) (tWd OUTW)
    word = cipherWire (slpPK (gswB N K k hk.le) psi pred.1 pred.2,
      slpEnc (gswB N K k hk.le) psi x C pred.1 pred.2, SLP.eval x pred.1 pred.2) := by
  dsimp only at ready ⊢
  obtain ⟨store,init,stream,count⟩ := ready
  let st := stepSpec_simGsw N K (K+1) 1
  have step : VStep _ _ _ _ := ⟨st.noGrow,st.pre_upd,st.run_eq,st.len⟩
  obtain ⟨ins,last,dst⟩ := e.last
  have hlen : (gswGadW N K (K+1)).length = lenA N K (K+1) 2 := by
    rw [show gswGadW N K (K+1) = (gswGadgetW hk.le).gad from rfl,(gswGadgetW hk.le).gad_eq]
    simp [colsW,length_matW]
  have one : (gateOne N K (K+1)).length = gateWidth N K (K+1) := by
    rw [gateOne,simOneW,length_jointW,hlen,length_zeroW,length_oneW]
  rw [gswProgram,run_flat_compileA cipherGswCert step pre (empty 0 (by decide)) (empty 1 (by decide))
    (empty 2 (by decide)),enc_tWd,registerCode,
    outw_rloopC_gate st.len one (fun i => by simp [cipherWire,simWords,length_jointW,colsW,length_matW,
      Encode.FixedEnc.length]) e.code e.fits w store init stream count last,dst]
  exact cipherWire_eval (gswGadgetW hk.le) psi C x _ _

/-- Physical evaluation of the GSW part of decryption. The initialized register
store contains one joint word per attribute bit followed by the blank registers. -/
theorem run_gsw_registers {S n N K : ℕ} (e : RegisterExecution S n)
    (hk : 2^K < 2^(K+1))
    (psi : Input n → Matrix (Fin 2) (Fresh.Col (K+1)) (Rq N K))
    (s : Store 132) (pre : SimPre N K (K+1) 2 1 (gswGadW N K (K+1)) (GPreGsw N K (K+1)) s)
    (empty : ∀ i : Fin 132, i.val < 3 → s i = []) (w : St)
    (ready : let k := K+1
     let one := gateOne N K k
     let V := gateWidth N K k
     let inp := fun i => cipherWire (psi i,(0 : Matrix (Fin 1) (Fresh.Col k) (Rq N K)),(0 : Rq N K))
     let initial := one :: (List.finRange (n*8)).map inp ++ List.replicate (operandWidth S n - n*8) one
     RegData V (operandWidth S n) one initial (rpSP e.code) w ∧
       w GST = initial.flatten ∧ w GS = RP.rpW (operandWidth S n) e.code ∧
       (w GCNT).length = e.code.length) :
    let k := K+1
    let V := gateWidth N K k
    let pred := e.predicate
    let word := gswProgram.run (ValVM.enc s V w) (tWd OUTW)
    (splitJ (lenA N K k 2) (lenA N K k 1) word).1 =
      colsW N K k 2 (evalMat (gswB N K k hk.le) psi (pred.1.circuit pred.2)) := by
  dsimp only
  rw [run_gsw_joint e hk psi (fun _ => 0) (fun _ => 0) s pre empty w ready]
  unfold cipherWire
  rw [splitJ_jointW (by simp [simWords,colsW,length_matW]) (by simp [simWords,colsW,length_matW]),
    SLP.evalMat_circuit]
  rfl

private abbrev bggWidth (N K k : ℕ) := lenA N K k 1 + lenA N K k 1 + N*K
private abbrev bggOne (N K k : ℕ) := simOneW N K k 1 (gadW N K k)
private abbrev bggStep (N K k : ℕ) := simStepJW N K k 1 1 (gadW N K k) (ginvW N K k)

/-- The projection-sum tape program reads the ciphertext field of each register
record directly. Tape one can be fed from the NAND loop's output without repacking. -/
theorem run_cipher_sum {N K : ℕ} (hk : 2^K < 2^(K+1))
    (A C : BI N (K+1) → Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K))
    (x : BI N (K+1) → Rq N K) (s : Store 86)
    (rows : s 1 = bw (fun b => cipherWire (A b,C b,x b))) :
    (fieldBlock N K (bggWidth N K (K+1)) (publicRowBits N K)).run s 0 =
      rowW N K (K+1) (∑ b : Fin 1 × Fresh.Col (K+1) × Fin (K+1) × Fin N, C (0,b.2) *
        (topBin N K (K+1) hk.le).ginv ((coeffBits N (2^K) (K+1) hk.le (Fin 1) (Fresh.Col (K+1))).V b)) := by
  rw [fieldBlock_run,rows]
  apply sumField hk C (fun b => cipherWire (A b,C b,x b))
  · intro b
    simp [cipherWire,simWords,length_jointW,colsW,length_matW,bggWidth,lenA,Encode.FixedEnc.length]
  · simp [bggWidth,lenA,publicRowBits]
  · intro b
    let k := K+1
    have hA : (colsW N K k 1 (A b)).length = publicRowBits N K := by simp [colsW,length_matW,publicRowBits,k]
    have hC : (colsW N K k 1 (C b)).length = publicRowBits N K := by simp [colsW,length_matW,publicRowBits,k]
    change (((colsW N K k 1 (A b) ++ colsW N K k 1 (C b)) ++ _).drop _).take _ = _
    rw [List.append_assoc,← hA,List.drop_left,hA,← hC,List.take_left]
    rfl

/-- The BGG decryption stage executes the register stream and sums its evaluated rows. -/
def bggProgram (N K : ℕ) : Tape.Prog 256 :=
  .seq (XProg.flat (compileA cipherTopCert (rloopC nandC)).toX)
    (.map projectionPorts (fieldBlock N K (bggWidth N K (K+1)) (publicRowBits N K)))

/-- The joint ciphertext rows are evaluated by the compiled NAND register loop.
Each output includes the BGG ciphertext row used by the projection sum. -/
theorem run_cipher_bgg {S n N K : ℕ} (e : RegisterExecution S n)
    (hN : 0 < N) (hk : 2^K < 2^(K+1))
    (B C : Input n × BI N (K+1) → Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K))
    (x : Input n × BI N (K+1) → Rq N K)
    (s : Store 132) (pre : SimPre N K (K+1) 1 1 (gadW N K (K+1)) (GPreTop N K (K+1)) s)
    (empty : ∀ i : Fin 132, i.val < 3 → s i = []) (w : St)
    (ready : let k := K+1
     let one := bggOne N K k
     let V := bggWidth N K k
     let step := bggStep N K k
     let slot := cstW V step N K one
     let inp := fun i b => cipherWire (B (i,b),C (i,b),x (i,b))
     let initial := slot :: (List.finRange (n*8)).map (fun i => bw (inp i)) ++
       List.replicate (operandWidth S n - n*8) slot
     RegData ((Encode.Enum.list (α := BI N k)).length*V) (operandWidth S n) slot initial
       (rpSP e.code) w ∧ NCtx V K N one (fV V step one one) w ∧
       w GST = initial.flatten ∧ w GS = (RP.rpW (operandWidth S n) e.code) ∧
       (w GCNT).length = e.code.length) :
    let k := K+1
    let pred := e.predicate
    let P := fhatSLP (N := N) hk pred.1 pred.2
    let Γ := topBin N K k hk.le
    (bggProgram N K).run (ValVM.enc s (bggWidth N K k) w) 0 =
      rowW N K k (∑ b : Fin 1 × Fresh.Col k × Fin k × Fin N, slpEnc Γ B x C P.1 (P.2 (0,b.2)) *
        Γ.ginv ((coeffBits N (2^K) k hk.le (Fin 1) (Fresh.Col k)).V b)) := by
  dsimp only at ready ⊢
  rw [bggProgram,Tape.Prog.run_seq,Tape.Prog.run_map projectionPorts.injective,
    show (0 : Fin 256) = projectionPorts 0 from rfl,projectionPorts.injective.extend_apply]
  let pred := e.predicate
  let P := fhatSLP (N := N) hk pred.1 pred.2
  apply run_cipher_sum hk (fun b => slpPK (topBin N K (K+1) hk.le) B P.1 (P.2 b))
    (fun b => slpEnc (topBin N K (K+1) hk.le) B x C P.1 (P.2 b)) (fun b => SLP.eval x P.1 (P.2 b))
  change (XProg.flat _).run _ (tWd OUTW) = _
  obtain ⟨store,ctx,init,stream,count⟩ := ready
  let st := stepSpec_simTop N K (K+1) 1
  have step : VStep _ _ _ _ := ⟨st.noGrow,st.pre_upd,st.run_eq,st.len⟩
  let V := bggWidth N K (K+1)
  let one := bggOne N K (K+1)
  let f := bggStep N K (K+1)
  let inp := fun j => cipherWire (B j,C j,x j)
  have h₁ : one.length = V := by
    simp [one,V,bggWidth,simOneW,length_jointW,length_gadW,length_oneW]
  have hᵢ (j) : (inp j).length = V := by
    simp [V,bggWidth,lenA,inp,cipherWire,simWords,length_jointW,colsW,length_matW,Encode.FixedEnc.length]
  rw [run_flat_compileA cipherTopCert step pre (empty 0 (by decide)) (empty 1 (by decide))
    (empty 2 (by decide)),enc_tWd,
    eval_homomorphic e st.len hN one h₁ (fun i b => inp (i,b)) (fun i b => hᵢ _) w store ctx init stream count]
  congr 1
  funext b
  let p := e.predicate
  rw [← valueOf_fhatSLPL one (fV V f) inp _ _ _ _ p.1 p.2 b,valueOf_fV st.len inp one hᵢ h₁]
  dsimp only [P]
  rw [fhatSLP_eq_L hk]
  exact cipherWire_eval (topGadgetW hk.le) B C x _ _

theorem gswProgram_cert : gswProgram.WF ∧ gswProgram.CoinFree :=
  ⟨XProg.wf_flat _ (wf_compileA cipherGswCert (stepSpec_simGsw 1 1 1 1).wf _ (by decide +kernel)),rfl⟩

theorem bggProgram_cert (N K : ℕ) : (bggProgram N K).WF ∧ (bggProgram N K).CoinFree := by
  apply wf_coinFree_seq
  · exact ⟨XProg.wf_flat _ (wf_compileA cipherTopCert (stepSpec_simTop 1 1 1 1).wf _ (by decide +kernel)),rfl⟩
  · apply wf_coinFree_map projectionPorts projectionPorts.injective
    exact wf_coinFree_seq ⟨setTapes_wf ..,setTapes_det ..⟩ ⟨wf_keySumP,rfl⟩

end AdvancedEncryption.RingBTVW.LayerProgram
