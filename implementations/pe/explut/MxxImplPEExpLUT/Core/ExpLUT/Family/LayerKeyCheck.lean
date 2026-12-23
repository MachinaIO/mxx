import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerTableCheck
import MxxImplPEExpLUT.Core.Utils.TapeBanks
import SigabaNeoStd.Machines.Prog.MacroSize
import SigabaNeoStd.Machines.Prog.Lookup
import SigabaNeoStd.Machines.Prog.CoinFreeX
import SigabaNeoStd.Machines.Prog.AbsBound
import SigabaNeoStd.Machines.Prog.LoadB
import SigabaNeoStd.Machines.Prog.FrameIO

namespace AdvancedEncryption.ExpLUT.LayerFamily.TableFormat
open SigabaNeo SigabaNeo.Tape Tape.Prog
open scoped Tape.Prog

private def embed3 : Fin 3 → Fin 4 := Fin.castAdd 1
private def embed2 : Fin 2 → Fin 4 := Fin.castAdd 2
private def parseQuery : Tape.Prog 4 :=
  unfrP ⨾ clr 1 ⨾ unfrP ⨾ clr 1 ⨾ unfrP ⨾ cp 0 1 ⨾ putW 1 [true]

def start (w : List Bool) : Store 4 := ![w,[],[],[]]
private theorem read_field (w rest : List Bool) :
    unfrP.run (start (Turing.MultiTapeTM.frame w ++ rest)) = ![rest,w,[],[]] := by
  rw [run_unfrP _ w rest rfl rfl]
  funext i
  fin_cases i <;> simp [start]
private theorem discard (w rest : List Bool) : (clr 1 : Tape.Prog 4).run ![rest,w,[],[]] = start rest := by
  rw [run_clear]; funext i; fin_cases i <;> simp [start]

private theorem parse_query (pw msk w : List Bool) :
    parseQuery.run (start (encodeTuple [pw,msk,w])) = ![w,[true],[],[]] := by
  simp only [parseQuery,encodeTuple_cons,encodeTuple_nil,run_seq,read_field,discard,run_copy,run_putW]
  funext i; fin_cases i <;> simp

/-- Inspect a copy of the input on four tapes. An overlong input is rejected before
its possibly partial third field can reach the table parser. -/
noncomputable def inspect {S : ℕ} (hS : 0 < S) (t L : ℕ) : Tape.Prog 4 :=
  (leP L).map embed3 ⨾ .ifBlank 1 (nop 0)
    (clr 1 ⨾ parseQuery ⨾ (checkTables hS t).map embed2)

private theorem length_test (L : ℕ) (x : List Bool) :
    ((leP L).map embed3).run (start x) = ![x,if x.length ≤ L then [true] else [],[],[]] := by
  have inj : Function.Injective embed3 := Fin.castAdd_injective ..
  rw [run_map inj,run_leP,extend_update inj,extend_update inj,extend_comp_self]
  funext i; fin_cases i <;> simp [start,embed3] <;> by_cases hh : x.length ≤ L <;> simp [hh]

theorem inspect_long {S : ℕ} (hS : 0 < S) (t L : ℕ) (x : List Bool) (hx : L < x.length) :
    (inspect hS t L).run (start x) 1 = [] := by
  simp [inspect,run_ifBlank,length_test,Nat.not_le.mpr hx]

theorem inspect_query {S : ℕ} (hS : 0 < S) (t L : ℕ) (pw msk w : List Bool)
    (hx : (encodeTuple [pw,msk,w]).length ≤ L) :
    (inspect hS t L).run (start (encodeTuple [pw,msk,w])) 1 = if valid hS t w then [true] else [] := by
  rw [inspect,run_seq,length_test,run_ifBlank,ite_eq_right (by simp [hx])]
  simp only [ite_eq_left hx,run_seq,discard,parse_query]
  let e := embed2
  have inj : Function.Injective e := Fin.castAdd_injective ..
  rw [run_map inj]
  change Function.extend e _ _ (e 1) = _
  rw [inj.extend_apply,check_tables_run]
  rfl

theorem inspect_wf {S : ℕ} (hS : 0 < S) (t L : ℕ) : (inspect hS t L).WF :=
  ⟨(wf_leP L).map (Fin.castAdd_injective ..), trivial,trivial,
    ⟨wf_unfrP,trivial,wf_unfrP,trivial,wf_unfrP,trivial,wf_putW ..⟩,
    (check_properties hS t).1.map (Fin.castAdd_injective ..)⟩

theorem inspect_coinFree {S : ℕ} (hS : 0 < S) (t L : ℕ) : (inspect hS t L).CoinFree := by
  have hl := coinFree_leP L
  have hc := (check_properties hS t).2.1
  simp only [CoinFree] at hl hc ⊢
  simp only [inspect,coinFreeB,coinFreeB_mapP,hl,hc,parseQuery]
  rfl

private theorem straight_mapped {k m : ℕ} (u : Fin k → Fin m) (p : Tape.Prog k) (hp : p.LoopFree)
    (M : ℕ) : UBP (p.map u) M (p.pcount*(2*(M+p.pcount)+5)) (M+p.pcount) := by
  apply (ubp_global _ M).mono
  · rw [timeBound_map]; exact timeBound_le_pcount _ hp _
  · rw [lenBound_map]; exact lenBound_le_pcount _ hp _

private theorem length_code (L : ℕ) : (leP L).LoopFree ∧ (leP L).pcount = L+7 := by
  have drops : (tailsP (2 : Fin 3) L).LoopFree ∧ (tailsP (2 : Fin 3) L).pcount = L+1 := by
    induction L with
    | zero => exact ⟨trivial,rfl⟩
    | succ n ih =>
      refine ⟨⟨trivial,ih.1⟩,?_⟩
      simp only [tailsP,pcount,ih.2]; omega
  exact ⟨⟨trivial,trivial,drops.1,⟨trivial,trivial⟩,trivial⟩,
    by simp only [leP,pcount,drops.2]; omega⟩

/-- At fixed state width the inspector has an affine number of compiled states
in the input limit and the number of transition layers. -/
theorem inspect_states {S : ℕ} (hS : 0 < S) :
    ∃ a b : ℕ, ∀ t L, (inspect hS t L).size = 36*L + a*t + b := by
  have tails (L : ℕ) : (tailsP (2 : Fin 3) L).size = 36*L+36 := by
    induction L with
    | zero => rfl
    | succ L ih =>
      change 36+(tailsP (2 : Fin 3) L).size = _
      rw [ih]; omega
  have lengthSize (L : ℕ) : (leP L).size = 36*L+(leP 0).size := by
    simp only [leP,size_seq,tails]; omega
  let rows t := (checkTables hS t).size
  have step (t : ℕ) : rows (t+1) = (rows 1-rows 0) + rows t := by
    simp only [rows,checkTables,size_seq]; omega
  have total (t : ℕ) : rows t = (rows 1-rows 0)*t + rows 0 := by
    induction t with
    | zero => simp
    | succ t ih => rw [step,ih,Nat.mul_succ]; omega
  refine ⟨rows 1-rows 0,(inspect hS 0 0).size,fun t L => ?_⟩
  simp only [inspect,size_seq,size_ifBlank,size_map]
  rw [lengthSize L]; have := total t; dsimp only [rows] at *; omega

private theorem parse_bound {k : ℕ} (u : Fin 4 → Fin k) (M : ℕ) :
    UBP (parseQuery.map u) M (4096*(M+1)^2) (8*M+2) := by
  let endSize := 2*(2*(2*M))
  have endB := (ubp_prim0 (.copy (u 0) (u 1)) rfl endSize).seq
    (straight_mapped u (putW 1 [true]) (loopFree_putW ..) endSize)
  have hend := (ubp_map_unfrP u M).seq ((ubp_prim0 (.clear (u 1)) rfl _).seq
    ((ubp_map_unfrP u _).seq ((ubp_prim0 (.clear (u 1)) rfl _).seq ((ubp_map_unfrP u _).seq endB))))
  apply hend.mono
  · simp only [endSize,unfrT,pcount_putW,List.length_cons,List.length_nil]; nlinarith
  · simp only [endSize,pcount_putW,List.length_cons,List.length_nil]; omega

/-- Clock and tape bounds of predicate inspection when embedded in the physical machine.
The input limit and the number of table instructions both enter the quadratic bound. -/
theorem inspect_bound {S k : ℕ} (hS : 0 < S) (t L M : ℕ) (u : Fin 4 → Fin k) :
    let B := M+L+(checkTables hS t).pcount+10
    UBP ((inspect hS t L).map u) M (8192*B^2) (10*B) := by
  intro B
  let H := M+(L+7)
  have len := straight_mapped (u ∘ embed3) (leP L) (length_code L).1 M
  rw [(length_code L).2] at len
  have yes := (ubp_prim0 (.clear (u 1)) rfl H).seq ((parse_bound u H).seq
    (straight_mapped (u ∘ embed2) (checkTables hS t) (check_properties hS t).2.2 (8*H+2)))
  have entire := len.seq (ubp_ifBlank (i := u 1) (ubp_prim0 (.copy (u 0) (u 0)) rfl H) yes)
  change UBP (Tape.Prog.seq (((leP L).map embed3).map u) (.ifBlank (u 1) _
    (.seq _ (.seq (parseQuery.map u) (((checkTables hS t).map embed2).map u))))) _ _ _
  rw [map_map,map_map]
  apply entire.mono
  · dsimp only [H,B]; simp only [max_def]; split_ifs <;> nlinarith
  · dsimp only [H,B]; omega

end AdvancedEncryption.ExpLUT.LayerFamily.TableFormat
