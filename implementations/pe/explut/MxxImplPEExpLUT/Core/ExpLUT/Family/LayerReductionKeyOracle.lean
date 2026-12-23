import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionValidKey
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerTableCheck

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.KeyOracle
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape PE.TapeBanks PE.BranchingProgram AdvancedEncryption.ExpLUT.Prog

private def work : Fin 470 ↪ Fin 472 := ⟨Fin.castAdd 2,Fin.castAdd_injective ..⟩
abbrev resultPort := work ValidKey.resultPort

private noncomputable def check {S : ℕ} (hS : 0 < S) (t : ℕ) : Tape.Prog 472 :=
  (Tape.Prog.cp (Fin.natAdd 470 (0 : Fin 2)) (Fin.castAdd 2 (359 : Fin 470))).seq
    (second 470 ((Tape.Prog.prim (.cons (1 : Fin 2) true)).seq (TableFormat.checkTables hS t)))

noncomputable def program {S : ℕ} (hS : 0 < S) (t : ℕ) : XProg 472 :=
  .seq (.prog (check hS t)) (.ifBlank (Fin.natAdd 470 (1 : Fin 2)) (.prog (.prim (.clear resultPort)))
    (.frame work (ValidKey.program (dimensions (address S) (t+1)) S t)))

private theorem check_ok {S : ℕ} (hS : 0 < S) (t : ℕ) : Deterministic (check hS t) :=
  (Deterministic.prim _).seq (((Deterministic.prim _).seq
    ⟨(TableFormat.check_properties hS t).1,(TableFormat.check_properties hS t).2.1⟩).right _)

theorem wf {S : ℕ} (hS : 0 < S) (t : ℕ) : (program hS t).WF :=
  ⟨(check_ok hS t).1,trivial,ValidKey.wf ..⟩

/-- Only the raw sample and the adversary's current query are populated at entry. -/
abbrev input (raw query : List Bool) : Store 472 :=
  banks (banks (KeyMaterial.input raw query) (fun _ : Fin 107 => [])) (fun _ : Fin 2 => [])

theorem law (S t : ℕ) (hS : 0 < S) (s : Raw (dimensions (address S) (t+1)) (t+1))
    (i : CInst (dimensions (address S) (t+1))) (word : List Bool) :
    let D := dimensions (address S) (t+1)
    ((program hS t).law (input ((wordEnc D (t+1)).enc s) word)).map (fun out => out resultPort) =
      (rawSpec S t hS i).key s word := by
  classical
  intro D
  let raw := (wordEnc D (t+1)).enc s
  let l := banks (KeyMaterial.input raw word) (fun _ : Fin 107 => [])
  let rs := (TableFormat.checkTables hS t).run (![word,[true]] : Store 2)
  have start : (check hS t).run (input raw word) = banks l rs := by
    rw [check,Tape.Prog.run_seq,copy_to_second,second_run,Tape.Prog.run_seq,Tape.Prog.run_prim]
    change banks l ((TableFormat.checkTables hS t).run _) = banks l rs
    apply congrArg (fun v => banks l ((TableFormat.checkTables hS t).run v))
    funext j; fin_cases j <;> rfl
  have flag : rs 1 = if TableFormat.valid hS t word then [true] else [] :=
    TableFormat.check_tables_run hS t _
  rw [program,XProg.law_seq,XProg.law_prog,Tape.Prog.law_eq_run_of_coinFree _ (check_ok hS t).2,start,
    PMF.pure_bind,XProg.law_ifBlank]
  have lookup : banks l rs (Fin.natAdd 470 (1 : Fin 2)) = rs 1 := rfl
  rw [lookup,flag]
  by_cases ok : TableFormat.valid hS t word = true
  · obtain ⟨F,hw⟩ := (TableFormat.valid_iff hS t word).mp ok
    simp only [ok,ite_true,List.cons_ne_nil,ite_false,XProg.law_frame,PMF.map_comp]
    have proj : (fun j => banks l rs (work j)) = l := by funext; simp [work,banks]
    rw [proj]
    have get (st : Store 470) : embedF work (banks l rs) st resultPort = st ValidKey.resultPort :=
      embedF_apply_self ..
    simp only [Function.comp_def,get]
    subst word
    exact ValidKey.law S t hS F s i
  · have bad : ¬ ∃ F, predicateWord hS (t+1) F = word := fun h => ok ((TableFormat.valid_iff hS t word).mpr h)
    simp only [Bool.eq_false_iff.mpr ok,Bool.false_eq_true,ite_false,ite_true,XProg.law_prim,PMF.pure_map,Prim.apply,Function.update_self]
    change PMF.pure [] = (if h : ∃ F, predicateWord hS (t+1) F = word then _ else PMF.pure [])
    rw [dite_eq_right bad]

private def receive : Tape.Prog 472 :=
  (Tape.Prog.cp 359 1).seq (.prim (.clear 1))

private def send : Tape.Prog 472 :=
  (Tape.Prog.cp 0 resultPort).seq (setTapes (fun _ => []) ((List.finRange 472).filter (· ≠ 0)))

private theorem send_run (s : Store 472) : send.run s = io2 (R := 470) (s resultPort) [] [] := by
  rw [send,Tape.Prog.run_seq,Tape.Prog.run_copy,setTapes_run]
  funext j
  by_cases h : j = 0
  · subst j; simp [io2]
  · have hj : j.val ≠ 0 := fun e => h (Fin.ext e)
    simp [io2,h,hj]

private theorem receive_run (raw word : List Bool) :
    receive.run (io2 (R := 470) raw word []) = input raw word := by
  rw [receive,Tape.Prog.run_seq,Tape.Prog.run_copy,Tape.Prog.run_clear]
  funext j
  change Function.update (Function.update (io2 (R := 470) raw word []) 359 word) 1 [] j = _
  fin_cases j <;> rfl

/-- The key component at the adaptive handler interface. All scratch tapes are cleared. -/
noncomputable def handler {S : ℕ} (hS : 0 < S) (t : ℕ) : XProg 472 :=
  .seq (.prog receive) (.seq (program hS t) (.prog send))

private theorem port_width {R : ℕ} (pre post : Tape.Prog (R+2)) (body : XProg (R+2)) (l : Fin (R+2) → ℕ) :
    let last := (List.finRange (R+2)).filter (· ≠ 0)
    let p := XProg.seq (.prog pre) (.seq body (.prog (post.seq (setTapes (fun _ => []) last))))
    p.lenBoundT l ≤ io2 (R := R) (p.lenBoundT l 0) 0 0 := by
  intro last p
  change (setTapes (fun _ => []) last).lenBoundT _ ≤ io2 (R := R) ((setTapes (fun _ => []) last).lenBoundT _ 0) 0 0
  rw [setTapes_lengths]
  intro j
  by_cases h : j = 0
  · simp [h,io2,last]
  · simp [h,io2,last,show j.val ≠ 0 from fun e => h (Fin.ext e)]

/-- The final copy and cleanup reset every non-output tape in the length analysis. -/
theorem handler_width {S : ℕ} (hS : 0 < S) (t : ℕ) (l : Fin 472 → ℕ) :
    (handler hS t).lenBoundT l ≤ io2 (R := 470) ((handler hS t).lenBoundT l 0) 0 0 :=
  port_width (R := 470) receive (Tape.Prog.cp 0 resultPort) (program hS t) l

theorem handler_wf {S : ℕ} (hS : 0 < S) (t : ℕ) : (handler hS t).WF :=
  ⟨⟨trivial,trivial⟩,wf hS t,trivial,setTapes_wf ..⟩

theorem handler_law (S t : ℕ) (hS : 0 < S) (s : Raw (dimensions (address S) (t+1)) (t+1))
    (i : CInst (dimensions (address S) (t+1))) (word : List Bool) :
    let D := dimensions (address S) (t+1)
    (handler hS t).law (io2 (R := 470) ((wordEnc D (t+1)).enc s) word []) =
      ((rawSpec S t hS i).key s word).map (fun key => io2 (R := 470) key [] []) := by
  intro D
  have det : Deterministic send := (Deterministic.prim _).seq ⟨setTapes_wf ..,setTapes_det ..⟩
  rw [handler,XProg.law_seq,XProg.law_prog,Tape.Prog.law_eq_run_of_coinFree _ (by rfl),
    receive_run,PMF.pure_bind,XProg.law_seq,← law S t hS s i word,PMF.map_comp]
  apply congrArg (PMF.bind _)
  funext st
  exact (Tape.Prog.law_eq_run_of_coinFree send det.2 st).trans (congrArg PMF.pure (send_run st))

private theorem check_size {S : ℕ} (hS : 0 < S) : PolyCost (fun t => (check hS t).size) 1 := by
  apply Tape.Prog.polySize_of_pcount
  · intro t
    exact ⟨trivial,mapStraight _ _ ⟨trivial,(TableFormat.check_properties hS t).2.2⟩⟩
  · refine ⟨(check hS 1).pcount,fun t => ?_⟩
    simp only [check,second,Tape.Prog.cp,Tape.Prog.pcount,mapCount,TableFormat.check_count hS t,
      TableFormat.check_count hS 1,pow_one,Nat.one_mul]
    simp only [Nat.add_mul,Nat.mul_add,Nat.one_mul,Nat.mul_one]
    ring_nf; omega

/-- The complete adaptive key handler, including public reconstruction, private
packet generation, evaluation and malformed queries, has polynomially many states. -/
theorem handler_size {S : ℕ} (hS : 0 < S) :
    ∃ d, PolyCost (fun t => (handler hS t).size) d := by
  obtain ⟨_,material⟩ := KeyMaterial.size_degree S
  obtain ⟨_,valid⟩ := ValidKey.program_size S material
  have checked := check_size hS
  let k := PolyCost.const
  let total := (k receive.size).add ((checked.add (((k 36).add valid).add (k 1))).add (k send.size))
  refine ⟨_,total.mono fun t => ?_⟩
  simp only [handler,program,XProg.size_seq,XProg.size_ifBlank,XProg.size_frame,XProg.size_prog]
  exact le_rfl

section Clock

private theorem check_resources {S : ℕ} (hS : 0 < S) (v : ℕ → Fin 472 → ℕ) {a}
    (fit : PolyCost (fun t => supB (v t)) a) : ProgramResources (fun t => .prog (check hS t)) v :=
  ProgramResources.loops (fun t => Tape.Prog.BoundedLoops.straight (d := 0)
    (show (check hS t).LoopFree from ⟨trivial,mapStraight _ _ ⟨trivial,(TableFormat.check_properties hS t).2.2⟩⟩))
    (check_size hS) fit

private theorem branches (p q : ℕ → XProg 472) (input : ℕ → Fin 472 → ℕ)
    (hp : ProgramResources p input) (hq : ProgramResources q input) :
    ProgramResources (fun t => XProg.ifBlank (Fin.natAdd 470 (1 : Fin 2)) (p t) (q t)) input := by
  obtain ⟨_,_,tp,wp⟩ := hp
  obtain ⟨_,_,tq,wq⟩ := hq
  refine ⟨_,_,(tp.max tq).add (PolyCost.const 1),(wp.max wq).mono ?_⟩
  intro t
  exact Finset.sup_le fun i _ => max_le_max (le_supB _ _) (le_supB _ _)

attribute [local irreducible] check ValidKey.program dimensions PolyCost ProgramResources

set_option maxRecDepth 16000 in
private theorem program_resources {S : ℕ} (hS : 0 < S) (v : ℕ → Fin 472 → ℕ) {a}
    (fit : PolyCost (fun t => supB (v t)) a) : ProgramResources (program hS) v := by
  have verify := check_resources hS v fit
  let x := ProgramResources.output (fun t => XProg.prog (check hS t)) v
  obtain ⟨_,w⟩ := verify.space
  have good := ProgramResources.frame work w
    (ValidKey.program_resources S (ProgramResources.project work x) (ProgramResources.projected w))
  have bad := ProgramResources.fixed (.prim (.clear resultPort)) trivial w
  exact verify.seq (branches _ _ x bad good)

attribute [local irreducible] program

set_option maxRecDepth 16000 in

/-- Complete handler, including format validation and scratch cleanup. -/
theorem handler_resources {S : ℕ} (hS : 0 < S) (v : ℕ → Fin 472 → ℕ) {a}
    (fit : PolyCost (fun t => supB (v t)) a) : ProgramResources (handler hS) v := by
  have start := ProgramResources.fixed receive (And.intro trivial trivial) fit
  obtain ⟨_,first⟩ := start.space
  have run := program_resources hS _ first
  obtain ⟨_,width⟩ := run.space
  exact start.seq (run.seq (ProgramResources.fixed send (And.intro trivial (setTapes_loopFree ..)) width))

end Clock

private theorem send_width_le (y : Fin 472 → ℕ) : send.lenBoundT y 0 ≤ send.timeBoundT y := by
  simp only [send,Tape.Prog.lenBoundT,Tape.Prog.timeBoundT,Tape.Prog.cp,setTapes_lengths,
    Prim.lenT,Function.update_self,List.mem_filter,ne_eq,not_true_eq_false,decide_false,
    Bool.false_eq_true,and_false,ite_false]
  have := le_supB y resultPort
  omega

private theorem send_clock (p q : XProg 472) (l : Fin 472 → ℕ) :
    (p.seq (q.seq (.prog send))).lenBoundT l 0 ≤ (p.seq (q.seq (.prog send))).timeBoundT l := by
  exact (send_width_le (q.lenBoundT (p.lenBoundT l))).trans ((Nat.le_add_left _ _).trans (Nat.le_add_left _ _))

/-- The final copy of the response charges at least its width. -/
theorem answer_le_clock {S : ℕ} (hS : 0 < S) (t : ℕ) (l : Fin 472 → ℕ) :
    (handler hS t).lenBoundT l 0 ≤ (handler hS t).timeBoundT l :=
  send_clock (.prog receive) (program hS t) l

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.KeyOracle
