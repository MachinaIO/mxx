import SigabaNeoStd.Machines.Prog.XFlat
import SigabaNeoStd.Machines.Prog.CoinFreeX
import MxxImplPEExpLUT.Core.RingBTVW.LayerExpressive
import SigabaNeoStd.Machines.Prog.Sample
import SigabaNeoStd.Machines.Prog.AppendW
import SigabaNeoStd.Machines.Prog.Macros

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices SigabaNeo.Tape SigabaNeo.Tape.XProg Matrix

namespace KeyFront

private def tapes (out src : List Bool) : Store 2 := ![out,src]

private def bitStep : Tape.Prog 2 :=
  .ifBit 1 (.seq (.prim (.snoc 0 true)) (.prim (.tail 1))) (.prim (.snoc 0 false))

/-- Pad a delimiter-terminated unary operand to the fixed register width.
The delimiter stays at the head while the padding zeros are emitted. -/
private def operand : ℕ → Tape.Prog 2
  | 0 => .prim (.tail 1)
  | W+1 => .seq bitStep (operand W)

private theorem operand_det : ∀ W, (operand W).CoinFree
  | 0 => rfl
  | W+1 => by
    simp only [operand,Tape.Prog.CoinFree,Tape.Prog.coinFreeB,Bool.and_eq_true]
    exact ⟨by decide,operand_det W⟩

private theorem operand_wf : ∀ W, (operand W).WF
  | 0 => trivial
  | W+1 => ⟨⟨⟨trivial,trivial⟩,trivial⟩,operand_wf W⟩

private theorem step_run (b : Bool) (src out : List Bool) :
    bitStep.run (tapes out (b::src)) = tapes (out++[b]) (if b then src else false::src) := by
  cases b <;> funext i <;> fin_cases i <;> rfl

private theorem operand_run (W j : ℕ) (hj : j ≤ W) (out rest : List Bool) :
    (operand W).run (tapes out (List.replicate j true ++ false::rest)) =
      tapes (out ++ RP.unary W j) rest := by
  induction W generalizing j out with
  | zero =>
    have : j = 0 := by omega
    subst j; funext i; fin_cases i <;> simp [operand,tapes,RP.unary]
  | succ W ih =>
    cases j with
    | zero =>
      change (operand W).run (bitStep.run (tapes out (false::rest))) = _
      rw [step_run,show (if false then rest else false::rest) = false::rest from rfl]
      rw [show false::rest = List.replicate 0 true ++ false::rest from rfl,ih 0 (by omega)]
      simp [RP.unary,List.replicate_succ,List.append_assoc]
    | succ j =>
      simp only [operand,Tape.Prog.run_seq,List.replicate_succ,List.cons_append,step_run,ite_true]
      rw [ih j (by omega)]
      simp [RP.unary,List.replicate_succ,List.append_assoc]

private def convert (W : ℕ) : ℕ → ℕ → Tape.Prog 2
  | _, 0 => .prim (.copy 0 0)
  | d, g+1 => .seq (Tape.Prog.emitU 0 W d) <|
    .seq (operand W) <| .seq (operand W) (convert W (d+1) g)

private theorem convert_wf (W d g : ℕ) : (convert W d g).WF := by
  induction g generalizing d with
  | zero => trivial
  | succ g ih => exact ⟨Tape.Prog.wf_emitU ..,operand_wf _,operand_wf _,ih _⟩

private theorem convert_det (W d g : ℕ) : (convert W d g).CoinFree := by
  induction g generalizing d with
  | zero => rfl
  | succ g ih =>
    simp only [convert,Tape.Prog.CoinFree,Tape.Prog.coinFreeB,Bool.and_eq_true]
    exact ⟨Tape.Prog.coinFree_emitU ..,operand_det _,operand_det _,ih _⟩

/-- Convert the first g public gates, leaving the suffix after their final delimiter. -/
private theorem convert_run (W : ℕ) (gs : GateList) (fits : ∀ g ∈ gs, g.1 ≤ W ∧ g.2 ≤ W)
    (d : ℕ) (out suffix : List Bool) :
    (convert W d gs.length).run (tapes out (unparse gs ++ suffix)) =
      tapes (out ++ gateRecords W d gs) suffix := by
  induction gs generalizing d out with
  | nil => funext i; fin_cases i <;> simp [convert,unparse,gateRecords,tapes]
  | cons g gs ih =>
    obtain ⟨a,b⟩ := g
    have ⟨ha,hb⟩ := fits (a,b) (by simp)
    let tail := unparse gs ++ suffix
    let src := List.replicate a true ++ false :: (List.replicate b true ++ false :: tail)
    have init : unparse ((a,b)::gs) ++ suffix = src := by simp [unparse,src,tail,List.append_assoc]
    have updated : Function.update (tapes out src) 0 ((tapes out src) 0 ++ RP.unary W d) =
        tapes (out ++ RP.unary W d) src := by funext i; fin_cases i <;> rfl
    rw [init,List.length_cons,convert,Tape.Prog.run_seq,Tape.Prog.run_emitU,← RP.unary,updated,
      Tape.Prog.run_seq,operand_run W a ha,Tape.Prog.run_seq,operand_run W b hb,
      ih (fun g hg => fits g (List.mem_cons_of_mem _ hg))]
    simp [gateRecords,List.append_assoc]

open PE.BranchingProgram

/-- Initialize the format bit, convert the compiler gates and discard the public output trailer. -/
private def translate (W d g : ℕ) : Tape.Prog 2 :=
  .seq (.seq (.prim (.clear 0)) (.prim (.snoc 0 false))) <|
    .seq (convert W d g) (.prim (.clear 1))

def predicateProgram (S n : ℕ) : Tape.Prog 2 :=
  translate (operandWidth S n) (n*8+1) (3+n*(S*1020))

def fromPredicate (S n : ℕ) : XProg 2 :=
  .prog (translate (operandWidth S n) (n*8+1) (3+n*(S*1020)))

theorem fromPredicate_wf (S n : ℕ) : (fromPredicate S n).WF :=
  ⟨⟨trivial,trivial⟩,convert_wf ..,trivial⟩

private theorem translate_det (W d g : ℕ) : (translate W d g).CoinFree := by
  simp only [translate,Tape.Prog.CoinFree,Tape.Prog.coinFreeB,Bool.and_eq_true]
  exact ⟨⟨trivial,trivial⟩,convert_det ..,trivial⟩

theorem predicateProgram_cert (S n : ℕ) : (predicateProgram S n).WF ∧ (predicateProgram S n).CoinFree :=
  ⟨⟨⟨trivial,trivial⟩,convert_wf ..,trivial⟩,translate_det ..⟩

theorem fromPredicate_det (S n : ℕ) : (fromPredicate S n).CoinFree := translate_det ..

theorem fromPredicate_law {S t} (hS : 0 < S) (F : Growing.Program S (t+1)) (initial : List Bool) :
    (fromPredicate S (t+1)).law ![initial,predicateWord hS F] =
      PMF.pure (![encodedRegisters hS F,[]] : Store 2) := by
  let n := t+1
  let p := (registerPredicate hS F).1
  let gs := toGates (n*8) p
  have len : p.length = 3+n*(S*1020) := (RP.length_pred ..).trans (registers_length hS F)
  have glen : gs.length = 3+n*(S*1020) := by simpa [gs,toGates] using len
  have fits (g) (hg : g ∈ gs) : g.1 ≤ operandWidth S n ∧ g.2 ≤ operandWidth S n := by
    have ⟨ha,hb⟩ := bnd_toGates (registerPredicate_closed hS F) g hg
    change g.1 ≤ n*8+p.length at ha
    change g.2 ≤ n*8+p.length at hb
    unfold operandWidth
    omega
  obtain ⟨suffix,hs⟩ : ∃ rest, predicateWord hS F = unparse gs ++ rest := by
    simp only [predicateWord,SLP.notW,SLP.addNand,predGates,gs,toGates,List.map_append,unparse,
      List.flatMap_append,p,n,List.append_assoc]
    exact ⟨_,rfl⟩
  have conv := convert_run (operandWidth S n) gs fits (n*8+1) [false] suffix
  rw [← hs,glen] at conv
  change (fromPredicate S n).law _ = _
  rw [fromPredicate,XProg.law_prog,Tape.Prog.law_eq_run_of_coinFree _ (translate_det ..)]
  congr 1
  rw [translate,Tape.Prog.run_seq]
  have reset : (Tape.Prog.seq (.prim (.clear 0)) (.prim (.snoc 0 false))).run
      (![initial,predicateWord hS F] : Store 2) = tapes [false] (predicateWord hS F) := by
    funext i; fin_cases i <;> rfl
  rw [reset]
  rw [Tape.Prog.run_seq,conv]
  change Function.update (tapes ([false] ++ gateRecords _ _ gs) suffix) 1 [] = _
  rw [show gateRecords (operandWidth S n) (n*8+1) gs = _ from records_registers hS F _]
  funext i
  fin_cases i <;> rfl

/-- Read the unary index and return the unread suffix after the delimiter.
The front end consumes at most one bit after the width limit. -/
def readOperand : ℕ → List Bool → ℕ × List Bool
  | 0, w => (0,w.tail)
  | _+1, [] => (0,[])
  | _+1, false::w => (0,w)
  | k+1, true::w =>
    let (j,rest) := readOperand k w
    (j+1,rest)

theorem readOperand_bound (W : ℕ) (w : List Bool) : (readOperand W w).1 ≤ W := by
  induction W generalizing w with
  | zero => simp [readOperand]
  | succ k ih =>
    cases w with
    | nil => simp [readOperand]
    | cons b w => cases b <;> simp [readOperand,ih]

private theorem operand_total (W : ℕ) (w out : List Bool) :
    (operand W).run (tapes out w) =
      tapes (out ++ RP.unary W (readOperand W w).1) (readOperand W w).2 := by
  induction W generalizing w out with
  | zero => funext i; fin_cases i <;> simp [operand,readOperand,tapes,RP.unary]
  | succ k ih =>
    cases w with
    | nil =>
      have empty : bitStep.run (tapes out []) = tapes (out ++ [false]) [] := by
        funext i; fin_cases i <;> rfl
      rw [operand,Tape.Prog.run_seq,empty,ih]
      cases k <;> simp [readOperand,RP.unary,List.replicate_succ,List.append_assoc]
    | cons b w =>
      cases b with
      | false =>
        exact operand_run (k+1) 0 (by omega) out w
      | true =>
        rw [operand,Tape.Prog.run_seq,step_run,ite_eq_left rfl,ih]
        simp [readOperand,RP.unary,List.replicate_succ,List.append_assoc]

/-- Operands actually consumed from a public word, including truncated words. -/
def readGates (W : ℕ) : ℕ → List Bool → GateList × List Bool
  | 0, w => ([],w)
  | g+1, w =>
    let a := readOperand W w
    let b := readOperand W a.2
    let tail := readGates W g b.2
    ((a.1,b.1)::tail.1,tail.2)

private theorem convert_total (W g d : ℕ) (out w : List Bool) :
    (convert W d g).run (tapes out w) =
      tapes (out ++ gateRecords W d (readGates W g w).1) (readGates W g w).2 := by
  induction g generalizing d w out with
  | zero => funext i; fin_cases i <;> simp [convert,readGates,tapes,gateRecords]
  | succ g ih =>
    have emit : (Tape.Prog.emitU (0 : Fin 2) W d).run (tapes out w) =
        tapes (out ++ RP.unary W d) w := by
      rw [Tape.Prog.run_emitU]
      funext i; fin_cases i <;> rfl
    simp only [convert,Tape.Prog.run_seq,emit,operand_total,ih,readGates,gateRecords,List.append_assoc]

def registerWord (S n : ℕ) (w : List Bool) : List Bool :=
  let W := operandWidth S n
  false :: gateRecords W (n*8+1) (readGates W (3+n*(S*1020)) w).1

/-- Total input law for the predicate converter shared by KeyGen and Dec. -/
theorem predicateProgram_run (S n : ℕ) (initial w : List Bool) :
    (predicateProgram S n).run ![initial,w] = ![registerWord S n w,[]] := by
  have reset : (Tape.Prog.seq (.prim (.clear 0)) (.prim (.snoc 0 false))).run
      (![initial,w] : Store 2) = tapes [false] w := by funext i; fin_cases i <;> rfl
  rw [predicateProgram,translate,Tape.Prog.run_seq,reset,Tape.Prog.run_seq,convert_total]
  funext i; fin_cases i <;> rfl

theorem fromPredicate_total (S n : ℕ) (initial w : List Bool) :
    (fromPredicate S n).law ![initial,w] = PMF.pure (![registerWord S n w,[]] : Store 2) := by
  rw [fromPredicate,XProg.law_prog,Tape.Prog.law_eq_run_of_coinFree _ (translate_det ..)]
  exact congrArg PMF.pure (predicateProgram_run S n initial w)

theorem registerWord_compiled {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1)) :
    registerWord S (t+1) (predicateWord hS F) = encodedRegisters hS F := by
  have eq := (fromPredicate_total S (t+1) [] (predicateWord hS F)).symm.trans
    (fromPredicate_law hS F [])
  have stores := (PMF.mem_support_pure_iff _ _).mp
    (eq ▸ (PMF.mem_support_pure_iff _ _).mpr rfl)
  exact congrFun stores 0

private theorem snocs (b : Bool) (n : ℕ) :
    (Tape.Prog.snocN (0 : Fin 2) b n).LoopFree ∧ (Tape.Prog.snocN (0 : Fin 2) b n).pcount = n+1 := by
  induction n with
  | zero => exact ⟨trivial,rfl⟩
  | succ n ih => exact ⟨⟨ih.1,trivial⟩,congrArg (·+1) ih.2⟩

private theorem operand_count (W : ℕ) : (operand W).LoopFree ∧ (operand W).pcount = 4*W+1 := by
  induction W with
  | zero => exact ⟨trivial,rfl⟩
  | succ W ih =>
    refine ⟨⟨⟨⟨trivial,trivial⟩,trivial⟩,ih.1⟩,?_⟩
    change 4+(operand W).pcount = _
    omega

private theorem code_count (W d g : ℕ) (fits : d+g ≤ W) :
    (convert W d g).LoopFree ∧ (convert W d g).pcount = g*(9*W+4)+1 := by
  induction g generalizing d with
  | zero => exact ⟨trivial,by simp [convert,Tape.Prog.pcount]⟩
  | succ g ih =>
    obtain ⟨free,count⟩ := ih (d+1) (by omega)
    have ⟨op,co⟩ := operand_count W
    refine ⟨⟨⟨(snocs true d).1,(snocs false (W-d)).1⟩,op,op,free⟩,?_⟩
    simp only [convert,Tape.Prog.emitU,Tape.Prog.pcount,(snocs ..).2,co,count,Nat.succ_mul]
    omega

def instructionCount (S n : ℕ) := (3+n*(S*1020))*(9*operandWidth S n+4)+4

theorem fromPredicate_count (S n : ℕ) :
    (fromPredicate S n).flat.LoopFree ∧ (fromPredicate S n).flat.pcount = instructionCount S n := by
  let W := operandWidth S n
  let g := 3+n*(S*1020)
  obtain ⟨hf,hc⟩ := code_count W (n*8+1) g (Nat.le_refl _)
  refine ⟨⟨⟨trivial,trivial⟩,hf,trivial⟩,?_⟩
  change (translate W (n*8+1) g).pcount = g*(9*W+4)+4
  simp [translate,Tape.Prog.pcount,hc]
  omega

/-- Front-end clock for arbitrary input tape bounds. At fixed S the instruction
count is quadratic in n, and the scan cost is linear in the largest tape. -/
theorem fromPredicate_clock (S n M : ℕ) (l : Fin 2 → ℕ) (h : ∀ i, l i ≤ M) :
    let P := instructionCount S n
    (fromPredicate S n).timeBoundT l ≤ P*(2*(M+P)+5) := by
  obtain ⟨free,count⟩ := fromPredicate_count S n
  exact count ▸ Tape.Prog.timeBoundT_le_pcount _ free l h

end KeyFront
end AdvancedEncryption.RingBTVW.LayerProgram
