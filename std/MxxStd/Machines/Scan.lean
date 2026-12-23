import MxxStd.Machines.FromPolyTime

/-!
# Finite automata as machines

`Scan.machine δ acc q₀ T`: a deterministic machine without work tapes that reads its input once,
from left to right, through the finite automaton with transitions `δ`, start `q₀` and acceptance
`acc`, and then outputs `[acc q]` for the state `q` it ended in. With a clock `T` larger than the
input (`run`), its output is `[acc (x.foldl δ q₀)]`; its cost is `T` plus the description of an
automaton with `|Q|` states (`cost`).
-/

namespace SigabaNeo.Scan

open Turing MultiTapeTM

variable {Q : Type} (δ : Q → Bool → Q) (acc : Q → Bool)

/-- Read a symbol and move right; at the end of the input, output the verdict and halt. -/
def tm (q₀ : Q) : MultiTapeTM 0 Bool Q :=
  ofTr q₀ fun q sym _ => match sym with
    | some b => ⟨1, Fin.elim0, none, some (δ q b)⟩
    | none => ⟨0, Fin.elim0, some (acc q), none⟩

/-- A configuration of the scanner, before cell `j` of the input. -/
def cfg (x : List Bool) (q : Option Q) (j : ℕ) (out : List Bool) : Cfg 0 Bool Q x :=
  ⟨q, ⟨min (j+1) (x.length+1), by omega⟩, Fin.elim0, Fin.elim0, out⟩

theorem symbol {x : List Bool} {j : ℕ} (q : Option Q) (out : List Bool) :
    (cfg x q j out).inputSymbol = x[j]? := by
  by_cases h : j < x.length
  · rw [List.getElem?_eq_getElem h]
    exact inputSymbolInner j (by simp [cfg]; omega) h
  · rw [List.getElem?_eq_none (by omega)]
    apply inputSymbol_eq_none_of_boundary (Or.inr ?_)
    simp [cfg]; omega

theorem rightPos {x : List Bool} {j : ℕ} (q : Option Q) (out : List Bool) :
    moveInputPos (cfg x q j out).inputPos 1 = (cfg x q (j+1) out).inputPos := by
  apply Fin.ext
  simp [cfg, moveInputPos]
  split <;> simp <;> omega

/-- After `a ≤ |x|` steps, the scanner is before cell `a` in the state reached on `x.take a`. -/
theorem scan (q₀ : Q) (x : List Bool) (a : ℕ) (ha : a ≤ x.length) :
    (tm δ acc q₀).runFrom ((tm δ acc q₀).initCfg x) a =
      cfg x (some ((x.take a).foldl δ q₀)) a [] := by
  induction a with
  | zero => exact Cfg.ext_zero_tapes rfl rfl rfl
  | succ a ih =>
    rw [runFrom, Function.iterate_succ_apply', ← runFrom, ih (by omega), step_of_state rfl,
      symbol, List.getElem?_eq_getElem (by omega)]
    simp only [tm, tr_ofTr]
    apply Cfg.ext_zero_tapes
    · show some (δ _ _) = some _
      rw [List.take_add_one, List.getElem?_eq_getElem (show a < x.length by omega)]
      simp only [Option.toList_some, List.foldl_append, List.foldl_cons, List.foldl_nil]
    · exact rightPos _ _
    · rfl

/-- After `|x| + 1` steps, the scanner has halted with its verdict. -/
theorem scan_end (q₀ : Q) (x : List Bool) :
    (tm δ acc q₀).runFrom ((tm δ acc q₀).initCfg x) (x.length + 1) =
      cfg x none x.length [acc (x.foldl δ q₀)] := by
  rw [runFrom, Function.iterate_succ_apply', ← runFrom, scan δ acc q₀ x x.length le_rfl,
    step_of_state rfl, symbol, List.getElem?_eq_none (le_refl _), List.take_length]
  simp only [tm, tr_ofTr]
  apply Cfg.ext_zero_tapes
  · rfl
  · simp [Action.apply_inputPos, moveInputPos_zero, cfg]
  · rfl

variable [Finite Q]

/-- The scanner with the clock `T`. -/
noncomputable def machine (q₀ : Q) (T : ℕ) : Machine := Machine.ofTM (tm δ acc q₀) T

/-- **The output of the scanner**: with a clock larger than the input, the verdict of the
automaton. -/
theorem run (q₀ : Q) {T : ℕ} (x : List Bool) (hT : x.length + 1 ≤ T) :
    (machine δ acc q₀ T).run x = PMF.pure [acc (x.foldl δ q₀)] := by
  rw [machine, Machine.run_ofTM, runFrom_eq_of_halt _ _ hT (by rw [scan_end]; rfl), scan_end]
  rfl

theorem cost (q₀ : Q) (T : ℕ) :
    (machine δ acc q₀ T).cost = T + 6 * Nat.card Q * Machine.entryBits 0 (Nat.card Q) 0 := by
  simp [machine, Machine.ofTM, Machine.cost, Machine.descLen]

end SigabaNeo.Scan
