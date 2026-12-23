import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerTableFormat
import SigabaNeoStd.Machines.Prog.Macros
import SigabaNeoStd.Machines.Prog.TableCost

namespace AdvancedEncryption.ExpLUT.LayerFamily.TableFormat
open SigabaNeo SigabaNeo.Tape Tape.Prog PE.BranchingProgram

/-- Check k bits on tape zero and clear tape one if any are missing or the row fails.
The continuation runs after the two branches rejoin. -/
private def readRow : ℕ → (List Bool → Bool) → Tape.Prog 2
  | 0, f => if f [] then nop 0 else clr 1
  | k+1,f => .ifBlank 0 (clr 1) (.ifBit 0
      (.seq (tl 0) (readRow k (fun w => f (true::w))))
      (.seq (tl 0) (readRow k (fun w => f (false::w)))))

private theorem read_row (k : ℕ) (f : List Bool → Bool) (s : Store 2) :
    let v := (readRow k f).run s
    v 0 = (s 0).drop k ∧ v 1 = if k ≤ (s 0).length ∧ f ((s 0).take k) then s 1 else [] := by
  induction k generalizing f s with
  | zero =>
    simp only [readRow]
    split <;> simp_all
  | succ k ih =>
    cases h : s 0 with
    | nil =>
      simp [readRow,run_ifBlank,h]
    | cons b w =>
      cases b <;>
        simp only [readRow,run_ifBlank,h,List.cons_ne_nil,ite_false,run_ifBit,Tape.hd,List.headD_cons,
          Bool.false_eq_true,ite_true,run_seq,run_tail,List.length_cons,Nat.succ_le_succ_iff,
          List.drop_succ_cons,List.take_succ_cons] <;>
        first
        | simpa [h,Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] using
            ih (fun v => f (false::v)) (Function.update s 0 (s 0).tail)
        | simpa [h,Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] using
            ih (fun v => f (true::v)) (Function.update s 0 (s 0).tail)

private noncomputable def rowTest {S : ℕ} (hS : 0 < S) (w : List Bool) : Bool := by
  classical exact decide (∃ f, transitionWord hS f = w)

private noncomputable def lastTest {S : ℕ} (hS : 0 < S) (w : List Bool) : Bool := by
  classical exact decide (∃ f, outputWord hS f = w)

/-- The finite control for one row is shared across indices at fixed S. Only the
sequence of transition rows grows with the security index. -/
noncomputable def checkTables {S : ℕ} (hS : 0 < S) : ℕ → Tape.Prog 2
  | 0 => .seq (readRow (2^address S) (lastTest hS)) (.ifBlank 0 (nop 0) (clr 1))
  | t+1 => .seq (readRow (2^address S*address S) (rowTest hS)) (checkTables hS t)

theorem check_tables_run {S : ℕ} (hS : 0 < S) (t : ℕ) (s : Store 2) :
    (checkTables hS t).run s 1 = if valid hS t (s 0) then s 1 else [] := by
  classical
  induction t generalizing s with
  | zero =>
    let W := 2^address S
    have len (f : Output S) : (outputWord hS f).length = W := by simp [outputWord,W]
    have h := read_row W (lastTest hS) s
    rw [checkTables,run_seq,run_ifBlank]
    dsimp only at h
    change (if (readRow W (lastTest hS)).run s 0 = [] then (_ : Store 2) else _) 1 = _
    simp only [h.1,List.drop_eq_nil_iff]
    split_ifs with hshort accept accept
    · simp only [run_nop]
      rw [h.2]
      have hh : ∃ f, outputWord hS f = s 0 := of_decide_eq_true accept
      obtain ⟨f,hf⟩ := hh
      have eq := (congrArg List.length hf).symm.trans (len f)
      simp [eq,List.take_of_length_le hshort,lastTest,hf,show ∃ f, outputWord hS f = s 0 from ⟨f,hf⟩]
    · simp only [run_nop]
      rw [h.2]
      have hh : ¬ ∃ f, outputWord hS f = s 0 := by simpa [valid] using accept
      simp [lastTest,List.take_of_length_le hshort,hh]
    · have hh : ∃ f, outputWord hS f = s 0 := of_decide_eq_true accept
      obtain ⟨f,hf⟩ := hh
      exact False.elim (hshort ((congrArg List.length hf).symm.trans (len f)).le)
    · simp
  | succ t ih =>
    let k := 2^address S*address S
    have h := read_row k (rowTest hS) s
    dsimp only at h
    rw [checkTables,run_seq,ih,h.1,h.2]
    have enough : rowTest hS ((s 0).take k) = true → k ≤ (s 0).length := by
      intro ok
      obtain ⟨f,hf⟩ : ∃ f, transitionWord hS f = (s 0).take k := of_decide_eq_true ok
      have size := congrArg List.length hf
      rw [transition_length,List.length_take] at size
      dsimp only [k]; omega
    change _ = if rowTest hS ((s 0).take k) && valid hS t ((s 0).drop k) then s 1 else []
    split_ifs <;> simp_all

private theorem row_properties (k : ℕ) (f : List Bool → Bool) :
    (readRow k f).WF ∧ (readRow k f).CoinFree ∧ (readRow k f).LoopFree := by
  induction k generalizing f with
  | zero => unfold readRow; split <;> exact ⟨trivial,rfl,trivial⟩
  | succ k ih =>
    obtain ⟨aw,ac,al⟩ := ih (fun w => f (true::w))
    obtain ⟨bw,bc,bl⟩ := ih (fun w => f (false::w))
    exact ⟨⟨trivial,⟨trivial,aw⟩,trivial,bw⟩,
      by simpa only [readRow,CoinFree,coinFreeB,Bool.true_and,Bool.and_eq_true] using
          (show (readRow k (fun w => f (true::w))).coinFreeB = true ∧
            (readRow k (fun w => f (false::w))).coinFreeB = true from ⟨ac,bc⟩),
      ⟨trivial,⟨trivial,al⟩,trivial,bl⟩⟩

theorem check_properties {S : ℕ} (hS : 0 < S) (t : ℕ) :
    (checkTables hS t).WF ∧ (checkTables hS t).CoinFree ∧ (checkTables hS t).LoopFree := by
  induction t with
  | zero =>
    obtain ⟨hw,hc,hl⟩ := row_properties _ (lastTest hS)
    exact ⟨⟨hw,trivial,trivial⟩,Bool.and_eq_true_iff.mpr ⟨hc,rfl⟩,hl,trivial,trivial⟩
  | succ t ih =>
    obtain ⟨hw,hc,hl⟩ := row_properties _ (rowTest hS)
    exact ⟨⟨hw,ih.1⟩,Bool.and_eq_true_iff.mpr ⟨hc,ih.2.1⟩,hl,ih.2.2⟩

/-- At fixed state count the checker adds a constant number of instructions per transition layer. -/
theorem check_count {S : ℕ} (hS : 0 < S) (t : ℕ) :
    (checkTables hS t).pcount = t*(readRow (2^address S*address S) (rowTest hS)).pcount +
      (checkTables hS 0).pcount := by
  induction t with
  | zero => simp
  | succ t ih =>
    change _ + (checkTables hS t).pcount = _
    rw [ih,Nat.succ_mul]; omega

end AdvancedEncryption.ExpLUT.LayerFamily.TableFormat
