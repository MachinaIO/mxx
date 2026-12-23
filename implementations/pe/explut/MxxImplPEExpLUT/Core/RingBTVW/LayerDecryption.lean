import MxxImplPEExpLUT.Core.RingBTVW.LayerDecryptFront
import MxxImplPEExpLUT.Core.RingBTVW.Prog.DecP

namespace AdvancedEncryption.RingBTVW.LayerProgram.Decryption

open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Tape.ValVM
open SigabaNeo.Lattices SigabaNeo.Lattices.Algo Fresh PE.BranchingProgram DecLayout

abbrev frontPorts := Fin.castLEEmb (by decide : 8 ≤ 796)

private def dynamicPorts : List (Fin 796) :=
  [0,bggPort tX0,bggPort (tWd GS),bggPort tX1,gswPort tX0,gswPort (tWd GS)]

/-- Copy the parser's outputs into the two circuit workspaces and install fixed templates. -/
def distribute (N K : ℕ) : Tape.Prog 796 :=
  .seq (cp (bggPort tX0) 2) <| .seq (cp (bggPort (tWd GS)) 1) <|
  .seq (cp (bggPort tX1) 3) <| .seq (cp (gswPort tX0) 3) <| .seq (cp (gswPort (tWd GS)) 1)
    (setTapes (initial N K) ((List.finRange 796).filter (fun i => !dynamicPorts.contains i)))

set_option maxRecDepth 12000 in
/-- The five copies and all template literals emitted by the input distribution program. -/
theorem distribute_count (N K : ℕ) :
    (distribute N K).LoopFree ∧ (distribute N K).pcount ≤ 796*(K+2*(K+1)*N+1)+6 := by
  let is := (List.finRange 796).filter (fun i => !dynamicPorts.contains i)
  have count := setTapes_count (initial N K) _ (initial_width N K) is
  have len : is.length ≤ 796 := (List.length_filter_le ..).trans_eq List.length_finRange
  have bound := Nat.mul_le_mul_right (K+2*(K+1)*N+1) len
  have free := setTapes_loopFree (initial N K) is
  constructor
  · change True ∧ True ∧ True ∧ True ∧ True ∧ (setTapes (initial N K) is).LoopFree
    exact ⟨trivial,trivial,trivial,trivial,trivial,free⟩
  change 1+(1+(1+(1+(1+(setTapes (initial N K) is).pcount)))) ≤ _
  omega

private theorem distribute_run (N K : ℕ) (pub key ct stream : List Bool) (s : Store 796)
    (front : s ∘ frontPorts = DecFront.fields pub key ct stream) :
    (distribute N K).run s = decryptFields N K pub key ct stream := by
  have a : s 0 = pub ++ key ++ ct := congrFun front 0
  have b : s 1 = stream := congrFun front 1
  have c : s 2 = pub := congrFun front 2
  have d : s 3 = ct := congrFun front 3
  rw [fields_layout]
  simp only [distribute,run_seq,run_copy,setTapes_run]
  funext i
  by_cases mem : i ∈ dynamicPorts
  · have notFixed : i ∉ ((List.finRange 796).filter (fun i => !dynamicPorts.contains i)) := by simp [mem]
    rw [if_neg notFixed]
    simp only [dynamicPorts,List.mem_cons,List.not_mem_nil,or_false] at mem
    rcases mem with h|h|h|h|h|h <;> subst i <;> simp +decide only [Function.update_apply,ite_true,ite_false,a,b,c,d]
  · have fixed : i ∈ ((List.finRange 796).filter (fun i => !dynamicPorts.contains i)) := by simp [mem]
    rw [if_pos fixed]
    simp only [dynamicPorts,List.mem_cons,List.not_mem_nil,or_false,not_or] at mem
    simp [Function.update_apply,mem.1,mem.2.1,mem.2.2.1,mem.2.2.2.1,mem.2.2.2.2.1,mem.2.2.2.2.2]

noncomputable abbrev publicWidth {N K k : ℕ} (n : ℕ) (hk : 2^K < 2^k) (c : Conf N K k) :=
  RingBTVW.Prog.fixLen (publicCodec n hk c)

/-- Run the decoder on the primitive's framed input, with the output bit on tape zero. -/
noncomputable def program {N K : ℕ} (S n : ℕ) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1)) : Tape.Prog 796 :=
  .seq (.map frontPorts (DecFront.program S n (publicWidth n hk c))) <|
  .seq (distribute N K) (decryptProgram S n N K c.d (RingBTVW.Prog.decFinB hk c n).flat)

theorem program_run_word {S t N K : ℕ} (exec : RegisterExecution S (t+1))
    (w : List Bool) (same : KeyFront.registerWord S (t+1) w = exec.word)
    (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1)) (hK : 2 ≤ K)
    (pk : MPK (paramsAt (N := N) (t+1) hk) (Fin c.d) (TrapCol (K+1)))
    (sk : SecretKey (Fin c.d) (TrapCol (K+1)) (R := Rg N K) (k := K+1))
    (ct : Ciphertext (paramsAt (N := N) (t+1) hk) (Fin c.d) (TrapCol (K+1))) (header : List Bool) :
    let n := t+1
    let pub := (publicCodec n hk c).enc pk
    let key := (keyEnc c).enc sk
    let cipher := (Encryption.ciphertextCodec hk c n).enc ct
    (program S n hk c).run (inputStore 7 (encodeTuple [header,pub ++ key,w,cipher])) 0 =
      encodeTuple [[decodeBit c.hN (RingBTVW.decryptRaw pk exec.predicate sk ct)]] := by
  intro n pub key cipher
  let word := encodeTuple [header,pub ++ key,w,cipher]
  have input : inputStore (7 : Fin 796) word ∘ frontPorts = inputStore 7 word := by
    funext i; fin_cases i <;> rfl
  rw [program,run_seq,run_map frontPorts.injective,input,
    show publicWidth n hk c = pub.length from (FixedEnc.length _ _).symm,
    DecFront.program_run_word, show KeyFront.registerWord S n w = _ from same,run_seq,distribute_run N K pub key cipher
      exec.word _ (extend_comp_of_inj frontPorts.injective ..)]
  exact RingBTVW.Prog.run_decryptFields exec hk c hK pk sk ct

theorem program_run {S t N K : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1)) (hK : 2 ≤ K)
    (pk : MPK (paramsAt (N := N) (t+1) hk) (Fin c.d) (TrapCol (K+1)))
    (sk : SecretKey (Fin c.d) (TrapCol (K+1)) (R := Rg N K) (k := K+1))
    (ct : Ciphertext (paramsAt (N := N) (t+1) hk) (Fin c.d) (TrapCol (K+1))) (header : List Bool) :
    let n := t+1
    let pub := (publicCodec n hk c).enc pk
    let key := (keyEnc c).enc sk
    let cipher := (Encryption.ciphertextCodec hk c n).enc ct
    (program S n hk c).run (inputStore 7 (encodeTuple [header,pub ++ key,predicateWord hS F,cipher])) 0 =
      encodeTuple [[decodeBit c.hN (RingBTVW.decryptRaw pk (registerPredicate hS F) sk ct)]] :=
  program_run_word (.compiled hS F) _ (KeyFront.registerWord_compiled hS F) hk c hK pk sk ct header

set_option maxRecDepth 8192 in
theorem program_cert {N K : ℕ} (S n : ℕ) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1)) :
    (program S n hk c).WF ∧ (program S n hk c).CoinFree := by
  apply wf_coinFree_seq (wf_coinFree_map frontPorts frontPorts.injective (DecFront.program_cert ..))
  apply wf_coinFree_seq
  · unfold distribute
    exact wf_coinFree_seq ⟨trivial,rfl⟩ (wf_coinFree_seq ⟨trivial,rfl⟩ (wf_coinFree_seq ⟨trivial,rfl⟩
      (wf_coinFree_seq ⟨trivial,rfl⟩ (wf_coinFree_seq ⟨trivial,rfl⟩ ⟨setTapes_wf ..,setTapes_det ..⟩))))
  · exact decryptProgram_cert _ _ _ _ _ _
      ⟨XProg.wf_flat _ RingBTVW.Prog.wf_decFinB,XProg.coinFree_flat _ RingBTVW.Prog.cfX_decFinB⟩

open Family

noncomputable def inputBound (S n : ℕ) (hS : 0 < S) :=
  let m := parameterIndex S n
  let hk := digit_capacity m
  let c := config m (predicateBound S n)
  let h := PE.paramsWord (Growing.univ S hS n) (linearUseParams n)
  let key := publicWidth n hk c + RingBTVW.Prog.fixLen (keyEnc c)
  let ct := RingBTVW.Prog.fixLen (Encryption.ciphertextCodec hk c n)
  (2*h.length+1) + ((2*key+1) + ((2*predicateBound S n+1) + (2*ct+1)))

noncomputable def machine (S n : ℕ) (hS : 0 < S) : Machine :=
  let m := parameterIndex S n
  let c := config m (predicateBound S n)
  (XProg.prog (program S n (digit_capacity m) c)).toMachineT 7 0 (inputBound S n hS)

/-- The quadratic cost of parsing the first field is part of the compiled Dec clock. -/
theorem input_clock_lower (S n : ℕ) (hS : 0 < S) :
    (inputBound S n hS)^2 ≤ (machine S n hS).time := by
  unfold machine
  change _ ≤ _ + XProg.timeBoundT (.prog (program ..)) _ + _
  apply le_trans _ (Nat.le_add_right ..)
  apply le_trans _ (Nat.le_add_left ..)
  change _ ≤ (Tape.Prog.map frontPorts (DecFront.program ..)).timeBoundT _ + _
  apply le_trans _ (Nat.le_add_right ..)
  let l := Tape.Prog.inputBound (7 : Fin 796) (inputBound S n hS)
  have atInput : l (frontPorts 7) = inputBound S n hS := by
    exact Function.update_self ..
  exact (congrArg (·^2) atInput).ge.trans (DecFront.program_clock_lower frontPorts S n _ l)

theorem deterministic (S n : ℕ) (hS : 0 < S) : (machine S n hS).Deterministic :=
  XProg.deterministic_toMachineT (.prog _) (XProg.coinFree_prog (program_cert ..).2) _ _ _

/-- The finite-clock deterministic decryption machine on the harness's four encoded fields. -/
theorem machine_law_word {S t : ℕ} (hS : 0 < S) (exec : RegisterExecution S (t+1))
    (w : List Bool) (hw : w.length ≤ predicateBound S (t+1))
    (same : KeyFront.registerWord S (t+1) w = exec.word) :
    let n := t+1
    let m := parameterIndex S n
    let c := config m (predicateBound S n)
    let hk := digit_capacity m
    let header := PE.paramsWord (Growing.univ S hS n) (linearUseParams n)
    ∀ pk sk ct, (machine S n hS).run (encodeTuple [header,(publicCodec n hk c).enc pk ++ (keyEnc c).enc sk,
      w,(Encryption.ciphertextCodec hk c n).enc ct]) =
      PMF.pure (encodeTuple [[decodeBit c.hN (RingBTVW.decryptRaw pk exec.predicate sk ct)]]) := by
  intro n m c hk header pk sk ct
  have two : 2 ≤ modulusBits m := by rw [modulusBits_eq]; have := scale_pos m; nlinarith
  rw [machine,XProg.run_toMachineT (.prog (program S n hk c)) (program_cert S n hk c).1]
  · rw [XProg.law_prog,law_eq_run_of_coinFree (program S n hk c) (program_cert S n hk c).2,PMF.pure_map]
    exact congrArg PMF.pure (program_run_word exec w same hk c two pk sk ct header)
  · simp only [inputBound,encodeTuple_cons,encodeTuple_nil,length_frame,List.length_append,
      List.length_nil,FixedEnc.length,publicWidth,RingBTVW.Prog.fixLen,Nat.add_zero]
    dsimp only [header,n,c,m,hk] at *
    omega

/-- Decryption evaluates the register program read from every bounded public predicate. -/
theorem machine_law_decoded {S t : ℕ} (hS : 0 < S)
    (w : List Bool) (hw : w.length ≤ predicateBound S (t+1)) :
    let n := t+1
    let m := parameterIndex S n
    let c := config m (predicateBound S n)
    let hk := digit_capacity m
    let header := PE.paramsWord (Growing.univ S hS n) (linearUseParams n)
    ∀ pk sk ct, (machine S n hS).run (encodeTuple [header,(publicCodec n hk c).enc pk ++ (keyEnc c).enc sk,
      w,(Encryption.ciphertextCodec hk c n).enc ct]) =
      PMF.pure (encodeTuple [[decodeBit c.hN (RingBTVW.decryptRaw pk (RegisterExecution.decoded S n w).predicate sk ct)]]) :=
  machine_law_word hS (.decoded S (t+1) w) w hw (KeyFront.registerWord_eq ..)

theorem machine_law {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1)) :
    let n := t+1
    let m := parameterIndex S n
    let c := config m (predicateBound S n)
    let hk := digit_capacity m
    let header := PE.paramsWord (Growing.univ S hS n) (linearUseParams n)
    ∀ pk sk ct, (machine S n hS).run (encodeTuple [header,(publicCodec n hk c).enc pk ++ (keyEnc c).enc sk,
      predicateWord hS F,(Encryption.ciphertextCodec hk c n).enc ct]) =
      PMF.pure (encodeTuple [[decodeBit c.hN (RingBTVW.decryptRaw pk (registerPredicate hS F) sk ct)]]) :=
  machine_law_word hS (.compiled hS F) _ (predicateWord_bound hS F) (KeyFront.registerWord_compiled hS F)

end AdvancedEncryption.RingBTVW.LayerProgram.Decryption
