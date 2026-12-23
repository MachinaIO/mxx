import MxxImplPEExpLUT.Core.RingBTVW.LayerKeyFront

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices SigabaNeo.Tape PE.BranchingProgram

namespace KeyFront

/-- Interpret the physical unary selector, including the final, initially-one
register which is addressed by an all-ones operand. -/
private def source (inputs registers j : ℕ) (fits : j ≤ inputs+registers) : Src (Fin inputs) registers :=
  if zero : j = 0 then .one
  else if ext : j ≤ inputs then .input ⟨j-1, by omega⟩
  else .reg ⟨j-inputs-1, by omega⟩

private theorem source_slot (inputs registers j : ℕ) (fits : j ≤ inputs+registers) :
    (source inputs registers j fits).slot = j := by
  unfold source
  split
  · subst j; rfl
  · split <;> simp only [Src.slot] <;> omega

private def readProgram (inputs g : ℕ) :
    (count dst : ℕ) → dst+count ≤ g → List Bool → RP (Fin inputs) (g+1)
  | 0, _, _, _ => []
  | count+1, dst, fits, w =>
    let W := inputs+(g+1)
    let a := readOperand W w
    let b := readOperand W a.2
    ⟨⟨dst,by omega⟩,source inputs (g+1) a.1 (readOperand_bound ..),
      source inputs (g+1) b.1 (readOperand_bound ..)⟩ ::
      readProgram inputs g count (dst+1) (by omega) b.2

private theorem readProgram_encoding (inputs g count dst : ℕ) (fits : dst+count ≤ g) (w : List Bool) :
    let W := inputs+(g+1)
    RP.rpW W (readProgram inputs g count dst fits w) =
      gateRecords W (inputs+1+dst) (readGates W count w).1 := by
  intro W
  induction count generalizing dst w with
  | zero => rfl
  | succ count ih =>
    simp only [readProgram,RP.rpW_cons,RP.regSlot,source_slot,readGates,gateRecords]
    rw [ih]
    simp only [W,Nat.add_assoc]

private theorem readProgram_length (inputs g count dst : ℕ) (fits : dst+count ≤ g) (w : List Bool) :
    (readProgram inputs g count dst fits w).length = count := by
  induction count generalizing dst w with
  | zero => rfl
  | succ _ ih => simp only [readProgram,List.length_cons,ih]

/-- The bounded gate front end assigns a register program to every public input word. -/
def decodedRegisters (S n : ℕ) (w : List Bool) :=
  let g := 3+n*(S*1020)
  readProgram (n*8) g g 0 (by omega) w

/-- Evaluate the bounded unary operands in order. The tape bank contains the
constant bit, the input bits and the gate results already written. -/
def gateBank (width : ℕ) : ℕ → List Bool → List Bool → List Bool
  | 0, _, bank => bank
  | count+1, w, bank =>
    let a := readOperand width w
    let b := readOperand width a.2
    gateBank width count b.2 (bank ++ [!(bank.getD a.1 true && bank.getD b.1 true)])

private theorem source_value {inputs registers j} (bound : j ≤ inputs+registers)
    (x : Fin inputs → Bool) (acc : List Bool) :
    (source inputs registers j bound).val x true (fun r => acc.getD r.val true) =
      (true :: (List.ofFn x ++ acc)).getD j true := by
  cases j with
  | zero => rfl
  | succ j =>
    simp only [List.getD_cons_succ]
    by_cases h : j < inputs
    · rw [List.getD_append _ _ _ _ (by simpa using h),List.getD_eq_getElem _ _ (by simpa using h)]
      simp [source,Src.val,h]
    · rw [List.getD_append_right _ _ _ _ (by simpa using Nat.le_of_not_gt h),List.length_ofFn]
      simp [source,Src.val,h,show j+1-inputs-1 = j-inputs by omega]

private theorem readProgram_value {inputs g} (x : Fin inputs → Bool) (count dst : ℕ) (fit : dst+count ≤ g)
    (w acc : List Bool) (len : acc.length = dst) (r : Fin (g+1)) :
    RP.run x true (fun a b => !(a && b)) (readProgram inputs g count dst fit w)
      (fun r => acc.getD r.val true) r =
      (gateBank (inputs+(g+1)) count w (true :: (List.ofFn x ++ acc))).getD (1+inputs+r.val) true := by
  induction count generalizing dst w acc with
  | zero =>
    change _ = (true :: (List.ofFn x ++ acc)).getD _ true
    rw [show 1+inputs+r.val = (inputs+r.val)+1 by omega,List.getD_cons_succ,
      List.getD_append_right _ _ _ _ (by simp),List.length_ofFn,Nat.add_sub_cancel_left]
    rfl
  | succ count ih =>
    let a := readOperand (inputs+(g+1)) w
    let b := readOperand (inputs+(g+1)) a.2
    let bank := true :: (List.ofFn x ++ acc)
    let bit := !(bank.getD a.1 true && bank.getD b.1 true)
    have update : Function.update (fun i : Fin (g+1) => acc.getD i.val true) ⟨dst,by omega⟩ bit =
        (fun i => (acc ++ [bit]).getD i.val true) := by
      funext i
      by_cases h : i.val = dst
      · have eq : i = ⟨dst,by omega⟩ := Fin.ext h
        rw [eq]
        rw [Function.update_self,List.getD_append_right _ _ _ _ (by omega),len,Nat.sub_self]
        rfl
      · rw [Function.update_of_ne (fun eq => h (congrArg Fin.val eq))]
        by_cases lt : i.val < acc.length
        · rw [List.getD_append _ _ _ _ lt]
        · rw [List.getD_eq_default _ _ (by omega),List.getD_eq_default _ _ (by simp; omega)]
    simp only [readProgram,RP.run_cons,source_value,gateBank]
    change RP.run _ _ _ _ (Function.update _ _ bit) r = (gateBank _ count b.2 (bank ++ [bit])).getD _ true
    rw [update]
    simpa only [bank,List.cons_append,List.append_assoc] using ih (dst+1) (by omega) b.2 (acc ++ [bit]) (by simp [len])

theorem decodedRegisters_length (S n : ℕ) (w : List Bool) :
    (decodedRegisters S n w).length = 3+n*(S*1020) :=
  readProgram_length ..

theorem registerWord_eq (S n : ℕ) (w : List Bool) :
    registerWord S n w = false :: RP.rpW (operandWidth S n) (decodedRegisters S n w) := by
  let g := 3+n*(S*1020)
  have width : operandWidth S n = n*8+(g+1) := by unfold operandWidth; omega
  unfold registerWord decodedRegisters
  rw [width,readProgram_encoding]

theorem fromPredicate_registers (S n : ℕ) (initial w : List Bool) :
    (fromPredicate S n).law ![initial,w] =
      PMF.pure (![false :: RP.rpW (operandWidth S n) (decodedRegisters S n w),[]] : Store 2) := by
  rw [fromPredicate_total,registerWord_eq]

private theorem readProgram_last (inputs g count dst : ℕ) (fits : dst+(count+1) ≤ g) (w : List Bool) :
    ∃ ins, (readProgram inputs g (count+1) dst fits w).getLast? = some ins ∧ ins.dst.val = dst+count := by
  induction count generalizing dst w with
  | zero => exact ⟨_,rfl,rfl⟩
  | succ count ih =>
    let W := inputs+(g+1)
    let rest := (readOperand W (readOperand W w).2).2
    obtain ⟨ins,last,index⟩ := ih (dst+1) (by omega) rest
    refine ⟨ins,?_,by omega⟩
    simpa only [readProgram,List.getLast?_cons_cons] using last

end KeyFront

/-- Register instructions and the destination read after the last NAND. -/
structure RegisterExecution (S n : ℕ) where
  slots : ℕ
  code : RP (Input n) slots
  output : Fin slots
  fits : n*8+slots ≤ operandWidth S n
  length_pos : 0 < n → code.length = 3+n*(S*1020)
  last : ∃ ins, code.getLast? = some ins ∧ ins.dst = output

namespace RegisterExecution

def word {S n} (e : RegisterExecution S n) := false :: RP.rpW (operandWidth S n) e.code

def predicate {S n} (e : RegisterExecution S n) := RP.pred e.code e.output

def compiled {S n} (hS : 0 < S) (F : Growing.Program S n) : RegisterExecution S n :=
  ⟨_, registers hS F, outputReg hS F, registers_fit hS F, (by
    intro hn
    cases n with
    | zero => omega
    | succ t => exact registers_length hS F), last_output hS F⟩

def decoded (S n : ℕ) (w : List Bool) : RegisterExecution S n := by
  let g := 3+n*(S*1020)
  refine ⟨g+1,KeyFront.decodedRegisters S n w,⟨g-1, by omega⟩,?_,fun _ => KeyFront.decodedRegisters_length ..,?_⟩
  · unfold operandWidth
    dsimp only [g]; omega
  · obtain ⟨ins,last,index⟩ := KeyFront.readProgram_last (n*8) g (g-1) 0
      (by dsimp [g]; omega) w
    have pos : g-1+1 = g := by dsimp [g]; omega
    refine ⟨ins,?_,Fin.ext (by simpa using index)⟩
    simpa only [pos,KeyFront.decodedRegisters] using last

theorem decoded_bit (S n : ℕ) (w : List Bool) (x : Input n → Bool) :
    let e := decoded S n w
    let gates := 3+n*(S*1020)
    SLP.evalBool x e.predicate.1 e.predicate.2 =
      (KeyFront.gateBank (operandWidth S n) gates w (true :: List.ofFn x)).getD (n*8+gates) true := by
  intro e gates
  rw [SLP.evalBool,RegisterExecution.predicate,RP.valueOf_pred]
  have h := KeyFront.readProgram_value (g := gates) x gates 0 (by omega) w [] rfl e.output
  have atOutput : 1+n*8+e.output.val = n*8+gates := by
    change 1+n*8+(gates-1) = _
    dsimp [gates]; omega
  rw [atOutput] at h
  have width : operandWidth S n = n*8+(gates+1) := by unfold operandWidth; dsimp [gates]; omega
  have code : e.code = KeyFront.readProgram (n*8) gates gates 0 (by omega) w := rfl
  rw [code]
  rw [width]
  simp only [List.append_nil,List.getD_nil] at h
  exact h

theorem decoded_depth (S n : ℕ) (w : List Bool) :
    let p := (decoded S n w).predicate
    SLP.depth p.1 p.2 ≤ 3+n*(S*1020) :=
  (SLP.depth_le_length ..).trans ((RP.length_pred ..).trans (KeyFront.decodedRegisters_length S n w)).le

end RegisterExecution
end AdvancedEncryption.RingBTVW.LayerProgram
