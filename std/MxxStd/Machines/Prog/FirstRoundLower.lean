import MxxStd.Machines.Prog.LoopCostLower

/-! Polynomial lower bounds for a concrete program's charged per-tape clock, obtained by
following the first iteration of every counted loop. Code zero permits an empty tape, and
code `d + 1` guarantees at least `n^d` cells. -/

namespace SigabaNeo.Tape.Prog.FirstRound

def value (n : ℕ) : ℕ → ℕ
  | 0 => 0
  | d+1 => n^d

def product : ℕ → ℕ → ℕ
  | a+1,b+1 => a+b+1
  | _,_ => 0

private theorem value_product (n a b : ℕ) :
    value n (product a b) = value n a * value n b := by
  cases a <;> cases b <;> simp [product,value,pow_add]

private theorem value_max (hn : 1 ≤ n) (a b : ℕ) :
    value n (max a b) = max (value n a) (value n b) := by
  have hm : Monotone (value n) := by
    intro x y h
    cases x with
    | zero => exact Nat.zero_le _
    | succ x =>
      cases y with
      | zero => omega
      | succ y => exact Nat.pow_le_pow_right hn (Nat.le_of_succ_le_succ h)
  exact hm.map_max

abbrev State (k : ℕ) := Fin k → ℕ

def primState {k} (p : Prim k) (s : State k) : State k :=
  match p with
  | .clear i | .tail i => Function.update s i 0
  | .copy i j => Function.update s i (s j)
  | .carry .. => s
  | .pop i j => Function.update (Function.update s i 0) j 0
  | .eq _ _ i => Function.update s i 1
  | .cons i _ | .snoc i _ | .consHead i _ | .snocHead i _ => Function.update s i (max 1 (s i))

private theorem update_sound {k n} {s : State k} {l : Fin k → ℕ} (h : ∀ j, value n (s j) ≤ l j)
    (i : Fin k) {a b} (hab : value n a ≤ b) :
    ∀ j, value n (Function.update s i a j) ≤ Function.update l i b j := by
  intro j
  by_cases he : j = i
  · simpa [he] using hab
  · simpa [Function.update_of_ne he] using h j

private theorem prim_sound {k n} (hn : 1 ≤ n) (p : Prim k) {s : State k} {l : Fin k → ℕ}
    (h : ∀ j, value n (s j) ≤ l j) : ∀ j, value n (primState p s j) ≤ p.lenT l j := by
  cases p with
  | clear i | tail i => exact update_sound h i (Nat.zero_le _)
  | copy i j => exact update_sound h i (h j)
  | carry _ _ _ => exact h
  | pop i j => exact update_sound (update_sound h i (Nat.zero_le _)) j (Nat.zero_le _)
  | eq _ _ i => exact update_sound h i (by simp [value])
  | cons i _ | snoc i _ | consHead i _ | snocHead i _ =>
    apply update_sound h i
    rw [value_max hn]
    exact max_le (by simp [value]) ((h i).trans (Nat.le_succ _))

def analyzeWith {k} (peak : State k → ℕ) (p : Prog k) (s : State k) : ℕ × State k :=
  match p with
  | .prim a => (max 1 (peak s),primState a s)
  | .coin i => (max 1 (peak s),Function.update s i 1)
  | .seq a b =>
    let x := analyzeWith peak a s
    let y := analyzeWith peak b x.2
    (max x.1 y.1,y.2)
  | .ifBit _ a b | .ifBlank _ a b =>
    let x := analyzeWith peak a s
    let y := analyzeWith peak b s
    (max x.1 y.1, fun i => max (x.2 i) (y.2 i))
  | .loop i b =>
    let x := analyzeWith peak b (Function.update s i 0)
    (max 1 (product (s i) (max x.1 (peak s))),s)

private theorem space_sound {k n} {s : State k} {l : Fin k → ℕ}
    (h : ∀ j, value n (s j) ≤ l j) : value n (supB s) ≤ supB l := by
  rcases isEmpty_or_nonempty (Fin k) with empty | full
  · simp [supB, value]
  have ⟨i, _, hi⟩ := Finset.exists_mem_eq_sup Finset.univ Finset.univ_nonempty s
  rw [supB, hi]
  exact (h i).trans (le_supB l i)

theorem soundWith {k n} (peak : State k → ℕ) (hp : ∀ s, peak s ≤ supB s) (hn : 1 ≤ n) (p : Prog k) (s : State k) (l : Fin k → ℕ)
    (h : ∀ j, value n (s j) ≤ l j) :
    value n (analyzeWith peak p s).1 ≤ timeBoundT p l ∧
    ∀ j, value n ((analyzeWith peak p s).2 j) ≤ lenBoundT p l j := by
  have peak_sound {a : State k} {b : Fin k → ℕ} (u : ∀ j, value n (a j) ≤ b j) :
      value n (peak a) ≤ supB b := by
    have eq := value_max hn (peak a) (supB a)
    rw [max_eq_right (hp a)] at eq
    exact ((Nat.le_max_left ..).trans_eq eq.symm).trans (space_sound u)
  induction p generalizing l s with
  | prim a =>
    simp only [analyzeWith,timeBoundT,lenBoundT,value_max hn,show value n 1 = 1 by simp [value]]
    exact ⟨max_le (by omega) ((peak_sound h).trans (by omega)), prim_sound hn a h⟩
  | coin i =>
    simp only [analyzeWith,timeBoundT,lenBoundT,value_max hn,show value n 1 = 1 by simp [value]]
    exact ⟨max_le (by omega) ((peak_sound h).trans (by omega)),update_sound h i (by simp [value])⟩
  | seq a b ia ib =>
    obtain ⟨ha,la⟩ := ia s l h
    obtain ⟨hb,lb⟩ := ib _ _ la
    exact ⟨by simp only [analyzeWith,value_max hn,timeBoundT]; omega, lb⟩
  | ifBit i a b ia ib | ifBlank i a b ia ib =>
    obtain ⟨ha,la⟩ := ia s l h
    obtain ⟨hb,lb⟩ := ib s l h
    refine ⟨?_,fun j => ?_⟩
    · simp only [analyzeWith,value_max hn,timeBoundT]; omega
    · simp only [analyzeWith,value_max hn,lenBoundT]; exact max_le_max (la j) (lb j)
  | loop i b ib =>
    have ⟨hb,_⟩ := ib _ (tailB i l) (update_sound h i (a := 0) (by simp [value]))
    constructor
    · simp only [analyzeWith,value_max hn,value_product,show value n 1 = 1 by simp [value]]
      apply max_le
      · simp only [timeBoundT]; omega
      apply LE.le.trans _ (loop_entry_lower i b l)
      apply Nat.mul_le_mul (h i)
      unfold roundTimeT
      exact max_le (hb.trans (by omega)) ((peak_sound h).trans (by omega))
    · intro j
      exact (h j).trans (le_iterSupT (loopStepT i b) (Nat.zero_le _) l j)

abbrev analyze {k} := @analyzeWith k supB

abbrev analyzeAt {k} (i : Fin k) := @analyzeWith k (fun s => s i)

theorem sound {k n} : ∀ (hn : 1 ≤ n) (p : Prog k) (s : State k) (l : Fin k → ℕ),
    (∀ j, value n (s j) ≤ l j) → value n (analyze p s).1 ≤ timeBoundT p l ∧
    ∀ j, value n ((analyze p s).2 j) ≤ lenBoundT p l j := @soundWith k n supB (fun _ => le_rfl)

theorem soundAt {k n} (i : Fin k) : ∀ (hn : 1 ≤ n) (p : Prog k) (s : State k) (l : Fin k → ℕ),
    (∀ j, value n (s j) ≤ l j) → value n (analyzeAt i p s).1 ≤ timeBoundT p l ∧
    ∀ j, value n ((analyzeAt i p s).2 j) ≤ lenBoundT p l j := @soundWith k n (fun s => s i) (fun s => le_supB s i)

end SigabaNeo.Tape.Prog.FirstRound

namespace SigabaNeo.Tape.XProg.FirstRound
open Prog.FirstRound

/-- First-round bounds through frames, using only the loop body for its per-round charge.
A leaf with more than `limit` tapes contributes zero to both output and time. Its enclosing
frame still preserves every outer tape. This permits local lower bounds without evaluating
the large subcomputations they skip. -/
def analyzeRounds (advance : Bool) (limit : ℕ) : {k : ℕ} → XProg k → Prog.FirstRound.State k → ℕ × Prog.FirstRound.State k
  | k, .prog p, s => if k ≤ limit then Prog.FirstRound.analyze p s else (0,fun _ => 0)
  | _, .frame e p, s =>
    let x := analyzeRounds advance limit p (fun i => s (e i))
    (x.1, embedF e s x.2)
  | _, .seq p q, s =>
    let x := analyzeRounds advance limit p s
    let y := analyzeRounds advance limit q x.2
    (max x.1 y.1, y.2)
  | _, .ifBit _ p q, s | _, .ifBlank _ p q, s =>
    let x := analyzeRounds advance limit p s
    let y := analyzeRounds advance limit q s
    (max x.1 y.1, fun i => max (x.2 i) (y.2 i))
  | _, .loop i p, s =>
    let x := analyzeRounds advance limit p (Function.update s i 0)
    (max 1 (product (s i) x.1),
      if advance && s i != 0 then fun j => max (s j) (x.2 j) else s)

theorem soundRounds (advance : Bool) (limit : ℕ) {k n} (hn : 1 ≤ n) (p : XProg k) (s : Prog.FirstRound.State k) (l : Fin k → ℕ)
    (h : ∀ i, value n (s i) ≤ l i) :
    value n (analyzeRounds advance limit p s).1 ≤ timeBoundT p l ∧
    ∀ i, value n ((analyzeRounds advance limit p s).2 i) ≤ lenBoundT p l i := by
  induction p with
  | prog p =>
    simp only [analyzeRounds]
    split
    · exact Prog.FirstRound.sound hn p s l h
    · exact ⟨Nat.zero_le _,fun _ => Nat.zero_le _⟩
  | frame e p ih =>
    obtain ⟨ht,hs⟩ := ih (fun j => s (e j)) (fun j => l (e j)) (fun j => h (e j))
    refine ⟨ht,fun i => ?_⟩
    simp only [analyzeRounds,lenBoundT,embedF]
    cases z : Turing.MultiTapeTM.partialInv e i with
    | none => exact h i
    | some j => exact hs j
  | seq a b ia ib =>
    obtain ⟨ha,la⟩ := ia s l h
    obtain ⟨hb,lb⟩ := ib _ _ la
    exact ⟨by simp only [analyzeRounds,value_max hn,timeBoundT]; omega, lb⟩
  | ifBit i a b ia ib | ifBlank i a b ia ib =>
    obtain ⟨ha,la⟩ := ia s l h
    obtain ⟨hb,lb⟩ := ib s l h
    refine ⟨?_,fun j => ?_⟩
    · simp only [analyzeRounds,value_max hn,timeBoundT]; omega
    · simp only [analyzeRounds,value_max hn,lenBoundT]; exact max_le_max (la j) (lb j)
  | loop i b ib =>
    have ⟨hb,lb⟩ := ib _ (tailB i l) (update_sound h i (a := 0) (by simp [value]))
    constructor
    · simp only [analyzeRounds,value_max hn,value_product,show value n 1 = 1 by simp [value]]
      apply max_le
      · simp only [timeBoundT]; omega
      apply LE.le.trans _ (loop_entry_lower i b l)
      apply Nat.mul_le_mul (h i)
      unfold Prog.roundTimeT
      exact hb.trans (by omega)
    · intro j
      have zero := (h j).trans (le_iterSupT (loopStepT i b) (Nat.zero_le (l i)) l j)
      simp only [analyzeRounds]
      split
      · rename_i yes
        have nonzero : s i ≠ 0 := bne_iff_ne.mp (Bool.and_eq_true_iff.mp yes).2
        have one : 1 ≤ l i := by
          obtain ⟨a,ha⟩ := Nat.exists_eq_succ_of_ne_zero nonzero
          have hi := h i
          rw [ha] at hi
          exact (Nat.one_le_pow _ _ hn).trans hi
        have after := le_iterSupT (loopStepT i b) one l j
        rw [value_max hn]
        rw [Function.iterate_one] at after
        exact max_le zero ((lb j).trans after)
      · exact zero
abbrev analyzeWithin := analyzeRounds false
abbrev soundWithin := soundRounds false
abbrev analyze {k} := @analyzeWithin k k

theorem sound {k n} : ∀ (_ : 1 ≤ n) (p : XProg k) (s : Prog.FirstRound.State k) (l : Fin k → ℕ),
    (∀ j, value n (s j) ≤ l j) → value n (analyze p s).1 ≤ timeBoundT p l ∧
    ∀ j, value n ((analyze p s).2 j) ≤ lenBoundT p l j := @soundWithin k k n

end SigabaNeo.Tape.XProg.FirstRound
