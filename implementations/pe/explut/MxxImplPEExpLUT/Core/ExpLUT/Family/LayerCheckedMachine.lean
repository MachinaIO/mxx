import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyCheck
import SigabaNeoStd.Machines.Prog.GuardLength

namespace AdvancedEncryption.ExpLUT.LayerFamily.TableFormat

open SigabaNeo SigabaNeo.Tape Tape.Prog PE.TapeBanks

private def left : Fin 105 ↪ Fin 109 := ⟨Fin.castAdd 4, Fin.castAdd_injective ..⟩
private def right := @Fin.natAdd 4 105
private theorem right_inj : Function.Injective right := by
  intro i j eq
  apply Fin.ext
  simpa [right] using congrArg Fin.val eq

private noncomputable def checkInput {S : ℕ} (hS : 0 < S) (t L : ℕ) : Tape.Prog 109 :=
  .seq (cp (right 0) (left 0)) (second 105 (inspect hS t L))

private noncomputable def checked {S : ℕ} (hS : 0 < S) (t L : ℕ) (p : XProg 105) : XProg 109 :=
  .seq (.prog (checkInput hS t L)) (.ifBlank (right 1) (.prog (clr (left 0))) (.frame left p))

noncomputable def checkedMachine {S : ℕ} (hS : 0 < S) (t L : ℕ) (p : XProg 105) : Machine :=
  (checked hS t L p).toMachineT (left 0) (left 0) (L+1)

theorem checked_fullClock {S : ℕ} (hS : 0 < S) (t L : ℕ) (p : XProg 105) :
    SigabaNeo.Tape.Trace.FullClock (checkedMachine hS t L p) :=
  XProg.full_toMachineT _ _ _ _

private theorem prefix_run {S : ℕ} (hS : 0 < S) (t L : ℕ) (x : List Bool) :
    (checkInput hS t L).run (inputStore (left 0) x) =
      banks (inputStore (0 : Fin 105) x) ((inspect hS t L).run (start x)) := by
  have split : inputStore (left 0) x = banks (inputStore 0 x : Store 105) (fun _ : Fin 4 => []) := by
    funext i
    refine Fin.addCases (m := 105) (n := 4) (fun j => ?_) (fun j => ?_) i
    · rw [show banks (inputStore (0 : Fin 105) x) (fun _ : Fin 4 => []) (Fin.castAdd 4 j) = inputStore 0 x j by simp [banks]]
      by_cases hj : j = 0
      · subst j; change inputStore (left 0) x (left 0) = inputStore (0 : Fin 105) x 0; simp [inputStore]
      · have hj' := (Fin.castAdd_injective 105 4).ne hj
        change Function.update (fun _ : Fin 109 => ([] : List Bool)) (Fin.castAdd 4 (0 : Fin 105)) x (Fin.castAdd 4 j) = Function.update (fun _ => []) 0 x j
        rw [Function.update_of_ne hj',Function.update_of_ne hj]
    · have hj : Fin.natAdd 105 j ≠ left 0 := by
        intro eq; have := congrArg Fin.val eq; simp [left] at this
      simp [banks,inputStore,hj,Fin.addCases_right]
  rw [split,checkInput,run_seq]
  change (second 105 _).run ((cp (Fin.natAdd 105 (0 : Fin 4)) (Fin.castAdd 4 (0 : Fin 105))).run _) = _
  rw [copy_to_second (0 : Fin 105) (0 : Fin 4),second_run]
  congr 2
  funext i
  fin_cases i <;> simp [inputStore,start]

theorem checked_run {S : ℕ} (hS : 0 < S) (t L : ℕ) (p : XProg 105) (hp : p.WF) (x : List Bool) :
    (checkedMachine hS t L p).run x =
      let y := x.take (L+1)
      if (inspect hS t L).run (start y) 1 = [] then PMF.pure []
      else (p.law (inputStore 0 y)).map (fun s => s 0) := by
  have wf : (checked hS t L p).WF := ⟨⟨trivial,(inspect_wf hS t L).map right_inj⟩,trivial,hp⟩
  have cf : (checkInput hS t L).CoinFree := by
    change (true && ((inspect hS t L).map right).coinFreeB) = true
    simpa only [CoinFree,Bool.true_and,coinFreeB_mapP] using inspect_coinFree hS t L
  have hlaw : ∀ z : List Bool,
      ((checked hS t L p).law (inputStore (left 0) z)).map (fun s => s (left 0)) =
        if (inspect hS t L).run (start z) 1 = [] then PMF.pure []
        else (p.law (inputStore 0 z)).map (fun s => s 0) := by
    intro z
    rw [checked,XProg.law_seq,XProg.law_prog,law_eq_run_of_coinFree _ cf,prefix_run,
      PMF.pure_bind,XProg.law_ifBlank]
    change PMF.map _ (if banks (inputStore (0 : Fin 105) z) ((inspect hS t L).run (start z)) (right 1) = []
      then _ else _) = _
    simp only [right,banks,Fin.addCases_right]
    by_cases h : (inspect hS t L).run (start z) 1 = []
    · simp [h,XProg.law_prim,clr,Prim.apply]
    · simp only [h,ite_false,XProg.law_frame,PMF.map_comp]
      simp only [left,banks,Fin.addCases_left,Function.Embedding.coeFn_mk]
      congr 1
  rw [checkedMachine, XProg.run_reject _ wf _ _ _ x (fun hgt => by
    rw [hlaw x, ite_eq_left (inspect_long hS t L x (by omega))])]
  rw [hlaw x]
  by_cases hle : x.length ≤ L
  · simp [List.take_of_length_le (hle.trans (Nat.le_succ L))]
  · have h1 := inspect_long hS t L x (by omega)
    have h2 := inspect_long hS t L (x.take (L + 1)) (by simp [List.length_take]; omega)
    simp [h1, h2]

private theorem checked_input {S : ℕ} (hS : 0 < S) (t L : ℕ) :
    (fun j => (checkInput hS t L).lenBoundT (inputBound (left 0) (L+1)) (left j)) =
      inputBound 0 (L+1) := by
    funext i
    have miss (j : Fin 4) : right j ≠ left i := by
      intro eq
      have hi := i.isLt
      have := congrArg Fin.val eq
      simp [left,right] at this
      omega
    have keep : (checkInput hS t L).Preserves (left i) :=
      ⟨by simpa [cp,Preserves,Prim.writes] using (miss 0).symm,
        preserves_map_of_not_mem miss _⟩
    rw [lenBoundT_of_preserves _ _ keep]
    by_cases hi : i = 0
    · subst i; simp [inputBound]
    · simp [inputBound,hi,Function.update_of_ne (left.injective.ne hi)]
theorem checked_clock {S : ℕ} (hS : 0 < S) (t L : ℕ) (p : XProg 105) :
    p.timeBoundT (inputBound 0 L) ≤ (checkedMachine hS t L p).time := by
  let l := inputBound (left 0) (L+1)
  have fits : inputBound (0 : Fin 105) L ≤ inputBound 0 (L+1) := by
    intro i
    by_cases hi : i = 0 <;> simp [inputBound,Function.update_apply,hi]
  have bound := p.timeBoundT_mono fits
  change _ ≤ _ + ((checkInput hS t L).timeBoundT l +
    (max _ (p.timeBoundT (fun j => (checkInput hS t L).lenBoundT l (left j))) + 1)) + _
  rw [checked_input]
  omega

/-- The extra clock charged to validate an arbitrary input is quadratic in its
size limit and the table checker size, including the rejection branch. -/
theorem checked_clock_upper {S : ℕ} (hS : 0 < S) (t L : ℕ) (p : XProg 105) :
    let B := (L+1)+L+(checkTables hS t).pcount+10
    (checkedMachine hS t L p).time ≤ (p.toMachineT 0 0 (L+1)).time + 9000*B^2 := by
  intro B
  let l := inputBound (left 0) (L+1)
  let v := (checkInput hS t L).lenBoundT l
  let a := inputBound (0 : Fin 105) (L+1)
  have dom (i : Fin 109) : l i ≤ L+1 := by simp [l,inputBound,Function.update_apply]; split <;> omega
  have hh := ((ubp_prim0 (.copy (right 0) (left 0)) rfl (L+1)).seq
    (inspect_bound hS t L (L+1) right)) l dom
  have time : (checkInput hS t L).timeBoundT l ≤ (2*((L+1)+1)+3)+8192*B^2 := hh.1
  have space (i : Fin 109) : v i ≤ 10*B := hh.2 i
  have reject := ((ubp_prim0 (.clear (left 0)) rfl (10*B)) v space).1
  have inner : (fun j => v (left j)) = a := checked_input ..
  have out : (checked hS t L p).lenBoundT l (left 0) = p.lenBoundT a 0 := by
    change max (Function.update v (left 0) 0 (left 0))
      (embedF left v (p.lenBoundT (fun j => v (left j))) (left 0)) = _
    rw [Function.update_self,embedF_apply_self,inner,Nat.zero_max]
  change (2*(L+1)+2)+((checkInput hS t L).timeBoundT l+
    (max ((clr (left 0)).timeBoundT v) (p.timeBoundT (fun j => v (left j)))+1))+
    (2*(checked hS t L p).lenBoundT l (left 0)+2) ≤
    ((2*(L+1)+2)+p.timeBoundT a+(2*p.lenBoundT a 0+2))+9000*B^2
  rw [out,inner]
  change (clr (left 0)).timeBoundT v ≤ _ at reject
  have hb : L+10 ≤ B := by dsimp [B]; omega
  rcases le_total ((clr (left 0)).timeBoundT v) (p.timeBoundT a) with le | ge
  · rw [max_eq_right le]; nlinarith [Nat.le_mul_self B]
  · rw [max_eq_left ge]; nlinarith [Nat.le_mul_self B]

/-- Besides the sampler states, the loader and length check contribute 37 states
per allowed input bit. The table check contributes a fixed number per transition layer. -/
theorem checked_states {S : ℕ} (hS : 0 < S) :
    ∃ a b : ℕ, ∀ t L (p : XProg 105),
      (checkedMachine hS t L p).states = p.size + 36*L + a*t + b := by
  obtain ⟨a,b,hs⟩ := inspect_states hS
  refine ⟨a,b+77,fun t L p => ?_⟩
  rw [checkedMachine,XProg.states_toMachineT,XProg.card_state]
  change (36+(second 105 (inspect hS t L)).size+(36+p.size+1))+4 = _
  rw [second,size_map,hs]; omega

end AdvancedEncryption.ExpLUT.LayerFamily.TableFormat
