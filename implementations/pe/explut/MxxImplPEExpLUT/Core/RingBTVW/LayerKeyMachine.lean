import MxxImplPEExpLUT.Core.RingBTVW.LayerKeyFront
import MxxImplPEExpLUT.Core.RingBTVW.LayerKeySample
import MxxImplPEExpLUT.Core.RingBTVW.LayerCorrect

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape
open XProg ValVM Matrix Fresh Family PE.BranchingProgram

def keyMatrixPorts := Fin.castLEEmb (by decide : 256 ≤ 257)
def keySamplePorts : Fin 101 ↪ Fin 257 :=
  ((Fin.castLEEmb (by decide : 101 ≤ 257)).trans (Equiv.swap (2 : Fin 257) 0).toEmbedding).trans
    (Equiv.swap (91 : Fin 257) 256).toEmbedding

private def ports (d : Fin 257) : Fin 4 → Fin 257 := ![255,d,251,252]

def keyFields : Tape.Prog 257 :=
  .seq (.map (ports 256) Tape.Prog.unfrP) <|
  .seq (.map (ports (keyMatrixPorts tX0)) Tape.Prog.unfrP) <|
  .seq (.map (ports (keyMatrixPorts (tWd GS))) Tape.Prog.unfrP) (.prim (.copy 256 (keyMatrixPorts tX0)))

private theorem fields_wf : keyFields.WF :=
  ⟨Tape.Prog.WF.map (by decide) Tape.Prog.wf_unfrP,Tape.Prog.WF.map (by decide) Tape.Prog.wf_unfrP,
    Tape.Prog.WF.map (by decide) Tape.Prog.wf_unfrP,trivial⟩

private def start (m b : List Bool) : Store 257 :=
  Function.update (Function.update (inputStore 256 m) (keyMatrixPorts tX0) m) (keyMatrixPorts (tWd GS)) b

private theorem fields_law (h m b : List Bool) :
    (XProg.prog keyFields).law (inputStore 255 (encodeTuple [h,m,b])) = PMF.pure (start m b) := by
  rw [law_prog,Tape.Prog.law_eq_run_of_coinFree _ (by rfl)]
  congr 1
  simp only [keyFields,Tape.Prog.run_seq]
  rw [FramedKit.run_map_unfrP (u := ports 256) (by decide) _ h (Turing.MultiTapeTM.frame m ++ (Turing.MultiTapeTM.frame b ++ []))
    (by simp [inputStore,ports,Tape.Prog.encodeTuple_cons,Tape.Prog.encodeTuple_nil]) (by rfl),
    FramedKit.run_map_unfrP (u := ports (keyMatrixPorts tX0)) (by decide) _ m (Turing.MultiTapeTM.frame b ++ []) (by rfl) (by rfl),
    FramedKit.run_map_unfrP (u := ports (keyMatrixPorts (tWd GS))) (by decide) _ b [] (by rfl) (by rfl)]
  funext i
  by_cases a : i = 256 <;> by_cases c : i = keyMatrixPorts tX0 <;> by_cases d : i = keyMatrixPorts (tWd GS) <;>
    by_cases f : i = 255 <;> by_cases g : i = 251 <;>
    simp_all [Tape.Prog.run,Prim.apply,start,inputStore,ports,keyMatrixPorts,tWd,tX0,GS,Function.update_apply]

private theorem scoped_start (m b : List Bool) :
    (fun i => start m b (keyMatrixPorts i)) = evaluatorInput m b := by
  funext i
  have hi : keyMatrixPorts i ≠ 256 := fun h => by have := congrArg Fin.val h; change i.val = 256 at this; omega
  simp [start,evaluatorInput,inputStore,Function.update_apply,hi]

private theorem backup (s : Store 257) (v : Store 256) : embedF keyMatrixPorts s v 256 = s 256 := by
  rcases embedF_cases keyMatrixPorts s v 256 with h | ⟨j,h,_⟩
  · exact h.2
  · have := congrArg Fin.val h
    change j.val = 256 at this
    omega

private def fr : Fin 3 → Fin 257 := ![keySamplePorts 0,5,6]

def keyFinish : Tape.Prog 257 :=
  .seq (.prim (.clear 6)) (.map fr Tape.Prog.frP)

private theorem finish_law (s : Store 257) :
    ((XProg.prog keyFinish).law s).map (fun v => v (keySamplePorts 0)) =
      PMF.pure (encodeTuple [s (keySamplePorts 0)]) := by
  rw [law_prog,Tape.Prog.law_eq_run_of_coinFree _ (by rfl),PMF.pure_map,keyFinish,Tape.Prog.run_seq,
    FramedKit.run_map_frP (u := fr) (by decide) _ (by rfl),Tape.Prog.encodeTuple_single]
  rfl

open SigabaNeo.Tape.Prog in
theorem keyFields_bounds (M : ℕ) : UBP keyFields M (10000*(M+1)^2) (8*M) := by
  have h := (ubp_map_unfrP (ports 256) M).seq <|
    (ubp_map_unfrP (ports (keyMatrixPorts tX0)) (2*M)).seq <|
    (ubp_map_unfrP (ports (keyMatrixPorts (tWd GS))) (2*(2*M))).seq
      (ubp_prim0 (.copy 256 (keyMatrixPorts tX0)) rfl _)
  exact h.mono (by unfold unfrT; nlinarith) (by omega)

open SigabaNeo.Tape.Prog in
theorem keyFinish_bounds (M : ℕ) : UBP keyFinish M (1000*(M+1)^2) (3*M+1) := by
  have h := (ubp_prim0 (.clear (6 : Fin 257)) rfl M).seq (ubp_map_frP fr M)
  exact h.mono (by unfold frT; nlinarith) le_rfl

private abbrev width {α : Type} {l : ℕ} (_ : FixedEnc α l) := l

noncomputable def keyBody {N K : ℕ} (S n : ℕ) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (cf : RingBTVW.Prog.KeyCfg) : XProg 257 :=
  .seq (.frame keyMatrixPorts (matrixProgram S n N K hk c.d)) <|
  .seq (.frame keySamplePorts (sampleProgram N K (K+1) c.d (width (publicCodec n hk c)) cf)) (.prog keyFinish)

/-- KeyGen on a register predicate: parse the three fields, save the master beyond
the matrix evaluator's frame, sample from its output row, and frame the secret key. -/
noncomputable def keyProgram {N K : ℕ} (S n : ℕ) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (cf : RingBTVW.Prog.KeyCfg) : XProg 257 :=
  .seq (.prog keyFields) (keyBody S n hk c cf)

theorem keyProgram_wf {N K : ℕ} (S n : ℕ) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (cf : RingBTVW.Prog.KeyCfg) : (keyProgram S n hk c cf).WF :=
  ⟨fields_wf,matrixProgram_wf ..,sampleProgram_wf ..,trivial,Tape.Prog.WF.map (by decide) Tape.Prog.wf_frP⟩

theorem keyProgram_law {S t N K : ℕ} (exec : RegisterExecution S (t+1))
    (hN : 0 < N) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1)) (cf : RingBTVW.Prog.KeyCfg) (hc : cf.Valid hk c)
    (pk : MPK (paramsAt (N := N) (t+1) hk) (Fin c.d) (TrapCol (K+1)))
    (e : Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K)) (r : Rq N K) (header : List Bool) :
    let input := encodeTuple [header,(masterCodec (t+1) hk c).enc (pk,e,r),exec.word]
    ((keyProgram S (t+1) hk c cf).law (inputStore 255 input)).map (fun s => s (keySamplePorts 0)) =
      (keyLaw c.Big c.Small c.hBig c.dec pk (realTrap (S := paramsAt (t+1) hk) (trapMat e r) (keyMatrix pk exec.predicate))).map
        (fun o => encodeTuple [(publicCodec (t+1) hk c).enc pk ++ (keyEnc c).enc (keyOfOutput o)]) := by
  intro input
  let m := (masterCodec (t+1) hk c).enc (pk,e,r)
  let b := exec.word
  let src := start m b
  let p := (matrixProgram S (t+1) N K hk c.d).law (evaluatorInput m b)
  let bf := keyMatrix pk exec.predicate
  let L := keyLaw c.Big c.Small c.hBig c.dec pk (realTrap (S := paramsAt (N := N) (t+1) hk) (trapMat e r) bf)
  let enc := fun o => (publicCodec (t+1) hk c).enc pk ++ (keyEnc c).enc (keyOfOutput o)
  have value := matrixProgram_law exec hN hk c pk e r
  change p.map (fun s => s 0) = PMF.pure (rowW N K (K+1) bf) at value
  rw [keyProgram,law_seq,fields_law,PMF.pure_bind,keyBody,law_seq,law_frame,scoped_start,PMF.map_bind,
    PMF.bind_map]
  change p.bind _ = L.map (fun o => encodeTuple [enc o])
  apply (Cslib.Probability.PMF.bind_congr_on_support p _ (fun _ => L.map (fun o => encodeTuple [enc o])) ?_).trans (PMF.bind_const ..)
  intro u hu
  have hu0 : u 0 = rowW N K (K+1) bf := by
    have h : u 0 ∈ (p.map (fun s => s 0)).support := (PMF.mem_support_map_iff ..).mpr ⟨u,hu,rfl⟩
    simpa [value] using h
  let s := embedF keyMatrixPorts src u
  have ms : s (keySamplePorts 91) = m := backup src u
  have mat : s (keySamplePorts 2) = rowW N K (K+1) bf := (embedF_apply_self keyMatrixPorts src u 0).trans hu0
  have sample := sampleProgram_law hk c cf hc pk e bf r (fun j => s (keySamplePorts j)) ms mat
  simp only [Function.comp_apply]
  rw [law_seq,law_frame,PMF.map_bind,PMF.bind_map]
  simp only [finish_law,Function.comp_def,embedF_apply_self]
  simpa only [PMF.map,PMF.bind_bind,PMF.pure_bind,Function.comp_def,enc,L,s,src,m,b] using congrArg (PMF.map (fun w => encodeTuple [w])) sample

def keyPredicatePorts : Fin 2 ↪ Fin 257 :=
  ⟨![keyMatrixPorts (tWd GS),1],by decide⟩

def prepareKey (S n : ℕ) : XProg 257 :=
  .seq (.prog (.prim (.copy 1 (keyMatrixPorts (tWd GS))))) (.frame keyPredicatePorts (KeyFront.fromPredicate S n))

private theorem prepare_law (S n : ℕ) (m w : List Bool) :
    (prepareKey S n).law (start m w) = PMF.pure (start m (KeyFront.registerWord S n w)) := by
  let r := KeyFront.registerWord S n w
  let s := Function.update (start m w) (1 : Fin 257) w
  have hports : (fun j => s (keyPredicatePorts j)) = ![w,w] := by
    funext j; fin_cases j <;> rfl
  have back : (![r,[]] : Store 2) = Function.update (Function.update (fun j => s (keyPredicatePorts j)) 0 r) 1 [] := by
    funext j; fin_cases j <;> rfl
  rw [prepareKey,law_seq,law_prim,PMF.pure_bind,law_frame]
  change PMF.map _ ((KeyFront.fromPredicate S n).law (fun j => s (keyPredicatePorts j))) = _
  rw [hports,KeyFront.fromPredicate_total,PMF.pure_map]
  congr 1
  change embedF keyPredicatePorts s ![r,[]] = start m r
  rw [back,RingBTVW.Prog.embedF_upd,RingBTVW.Prog.embedF_upd,RingBTVW.Prog.embedF_comp]
  change Function.update (Function.update s (keyMatrixPorts (tWd GS)) r) 1 [] = start m r
  funext i
  by_cases h : i = 1
  · subst i; rfl
  · by_cases e : i = keyMatrixPorts (tWd GS)
    · subst i; rfl
    · simp [s,start,Function.update_of_ne,h,e]

/-- Honest key generation accepts the same public predicate serialization as authorization. -/
noncomputable def publicKeyProgram {N K : ℕ} (S n : ℕ) (hk : 2^K < 2^(K+1))
    (c : Conf N K (K+1)) (cf : RingBTVW.Prog.KeyCfg) : XProg 257 :=
  .seq (.prog keyFields) (.seq (prepareKey S n) (keyBody S n hk c cf))

theorem publicKeyProgram_wf {N K : ℕ} (S n : ℕ) (hk : 2^K < 2^(K+1))
    (c : Conf N K (K+1)) (cf : RingBTVW.Prog.KeyCfg) : (publicKeyProgram S n hk c cf).WF :=
  ⟨fields_wf,⟨trivial,KeyFront.fromPredicate_wf ..⟩,(keyProgram_wf S n hk c cf).2⟩

noncomputable def keyInputBound (S : ℕ) (hS : 0 < S) (n : ℕ) : ℕ :=
  let m := parameterIndex S n
  let c := config m (predicateBound S n)
  let hk := digit_capacity m
  let header := PE.paramsWord (Growing.univ S hS n) (linearUseParams n)
  (2*header.length+1)+((2*width (masterCodec n hk c)+1)+(2*predicateBound S n+1))

noncomputable def publicKeyMachine (S : ℕ) (hS : 0 < S) (n : ℕ) : Machine :=
  let m := parameterIndex S n
  let c := config m (predicateBound S n)
  (publicKeyProgram S n (digit_capacity m) c (tryConfig m)).toMachineT 255 (keySamplePorts 0) (keyInputBound S hS n)

/-- On each compiled branching program the clocked public machine samples the framed
key distribution, including the rejected outcome. -/
theorem publicKeyMachine_law_word {S t : ℕ} (hS : 0 < S) (exec : RegisterExecution S (t+1))
    (w : List Bool) (hw : w.length ≤ predicateBound S (t+1))
    (same : KeyFront.registerWord S (t+1) w = exec.word) :
    let n := t+1
    let m := parameterIndex S n
    let c := config m (predicateBound S n)
    let hk := digit_capacity m
    let header := PE.paramsWord (Growing.univ S hS n) (linearUseParams n)
    ∀ pk e r, (publicKeyMachine S hS n).run
      (encodeTuple [header,(masterCodec n hk c).enc (pk,e,r),w]) =
      (keyLaw c.Big c.Small c.hBig c.dec pk (realTrap (S := paramsAt (t+1) hk) (trapMat e r) (keyMatrix pk exec.predicate))).map
        (fun o => encodeTuple [(publicCodec n hk c).enc pk ++ (keyEnc c).enc (keyOfOutput o)]) := by
  intro n m c hk header pk e r
  rw [publicKeyMachine,run_toMachineT _ (publicKeyProgram_wf S n hk c (tryConfig m))]
  · have body := keyProgram_law exec c.hN hk c (tryConfig m) (tryConfig_valid ..) pk e r header
    simp only [keyProgram,law_seq,fields_law,PMF.pure_bind] at body
    simp only [publicKeyProgram,law_seq,fields_law,PMF.pure_bind]
    rw [prepare_law, same,PMF.pure_bind]
    exact body
  · simp only [Tape.Prog.encodeTuple_cons,Tape.Prog.encodeTuple_nil,List.length_append,
      Tape.Prog.length_frame,List.length_nil,FixedEnc.length,keyInputBound,width,Nat.add_zero]
    dsimp only [header,m,n] at *
    omega


theorem publicKeyMachine_law {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1)) :
    let n := t+1
    let m := parameterIndex S n
    let c := config m (predicateBound S n)
    let hk := digit_capacity m
    let header := PE.paramsWord (Growing.univ S hS n) (linearUseParams n)
    ∀ pk e r, (publicKeyMachine S hS n).run
      (encodeTuple [header,(masterCodec n hk c).enc (pk,e,r),predicateWord hS F]) =
      (keyLawFromWord hk S n (predicateWord hS F) pk (trapMat e r) c.Big c.Small c.hBig c.dec).map
        (fun o => encodeTuple [(publicCodec n hk c).enc pk ++ (keyEnc c).enc (keyOfOutput o)]) := by
  dsimp only
  intro pk e r
  rw [keyLaw_predicateWord]
  exact publicKeyMachine_law_word hS (.compiled hS F) _ (predicateWord_bound hS F) (KeyFront.registerWord_compiled hS F) pk e r

end AdvancedEncryption.RingBTVW.LayerProgram
