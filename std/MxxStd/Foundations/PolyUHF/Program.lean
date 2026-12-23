import MxxStd.Foundations.PolyUHF.Words
import MxxStd.Machines.Prog.FixedBlocks
import MxxStd.Machines.Prog.AbsBound

/-!
# Nine-tape implementation of binary polynomial hashing

Tapes 1, 2, 3 hold the accumulator, key and remaining message. Tape 4 holds
the feedback word. Tape 5 scans the key and tape 6 accumulates the product.
The inner and outer loops use tapes 7 and 8 as counters copied from tape 4.
Tape 0 holds the framed input.
-/

namespace SigabaNeo.Foundations.PolyUHF.Binary

open SigabaNeo.Tape SigabaNeo.Tape.Prog OTP
open scoped Prog

abbrev addP (i j : Fin 9) : Prog 9 := prim (.carry xorOp i j)

def shiftP : Prog 9 := ifBit 6 (sin false 6 ⨾ addP 6 4) (sin false 6)

def digitP : Prog 9 := shiftP ⨾ ifBit 5 (addP 6 1) (nop 6) ⨾ tl 5

/-- Read only the first n bits of the key, preserving the key and the outer counter. -/
def mulP : Prog 9 :=
  cp 5 2 ⨾ cp 6 4 ⨾ setZero 6 ⨾ forN 7 4 digitP ⨾ cp 1 6 ⨾ clr 6 ⨾ clr 5

def blockP : Prog 9 := ifBlank 3 (nop 1) (mulP ⨾ addP 1 3 ⨾ forN 7 4 (tl 3))

def finishP (puf : Bool) : Prog 9 :=
  if puf then mulP ⨾ forN 7 4 (tl 2) ⨾ addP 1 2 else nop 1

def core (puf : Bool) : Prog 9 :=
  cp 1 4 ⨾ setZero 1 ⨾ sin true 1 ⨾ forN 8 4 blockP ⨾ finishP puf

private theorem run_addP (i j : Fin 9) (s : Store 9) :
    run (addP i j) s = Function.update s i (xorWord (s i) (s j)) := rfl

private theorem run_shiftP (s : Store 9) :
    run shiftP s = Function.update s 6 (shift (s 4) (s 6)) := by
  rw [shiftP, run_ifBit, run_seq, run_addP, run_sin]
  cases h : hd (s 6) <;> simp [shift, h]

private theorem run_digitP (s : Store 9) :
    run digitP s = Function.update
      (Function.update s 6 (digitStep (s 4) (s 1) (s 6) (hd (s 5)))) 5 (s 5).tail := by
  rw [digitP, run_seq, run_shiftP, run_seq, run_ifBit, run_addP, run_nop]
  cases h : hd (s 5) <;> simp [digitStep, h, tl]

/-- State between whole-block operations. -/
def regs (t k m mask c : List Bool) : Store 9 := fun i ↦
  match i.val with
  | 1 => t | 2 => k | 3 => m | 4 => mask | 8 => c | _ => []

private def scanning (s : Store 9) (p : List Bool × List Bool) : Store 9 :=
  Function.update (Function.update s 5 p.2) 6 p.1

private def nextDigit (mask a : List Bool) (p : List Bool × List Bool) :=
  (digitStep mask a p.1 (hd p.2), p.2.tail)

private theorem nextDigit_iter (mask a : List Bool) (i : ℕ) (t k : List Bool)
    (hi : i ≤ k.length) :
    (nextDigit mask a)^[i] (t, k) = ((k.take i).foldl (digitStep mask a) t, k.drop i) := by
  induction i generalizing t k with
  | zero => simp
  | succ i ih =>
    cases k with
    | nil => simp at hi
    | cons b k =>
      rw [Function.iterate_succ_apply]
      exact ih _ k (Nat.le_of_succ_le_succ hi)

private theorem run_scan (s : Store 9) (p : List Bool × List Bool) :
    run (forN 7 4 digitP) (scanning s p) =
      Function.update (scanning s ((nextDigit (s 4) (s 1))^[(s 4).length] p)) 7 [] := by
  have step : ∀ a w, run digitP (Function.update (scanning s a) 7 w) =
      Function.update (scanning s (nextDigit (s 4) (s 1) a)) 7 w := by
    intro a w
    rw [run_digitP]
    funext i
    fin_cases i <;> simp [scanning, nextDigit]
  rw [run_forN 7 4 digitP (scanning s) _ step p _ rfl]
  rfl

theorem run_mulP (t k m mask c : List Bool) (hk : mask.length ≤ k.length) :
    run mulP (regs t k m mask c) =
      regs (mulWord mask t (k.take mask.length)) k m mask c := by
  let s := regs t k m mask c
  have init : run (setZero 6) (run (cp 6 4) (run (cp 5 2) s)) =
      scanning s (List.replicate mask.length false, k) := by
    simp [cp, scanning, s, regs]
  change run mulP s = _
  simp only [mulP, run_seq]
  rw [init, run_scan, show s 4 = mask from rfl, show s 1 = t from rfl, nextDigit_iter _ _ _ _ _ hk]
  simp only [cp, clr, run_copy, run_clear]
  funext i
  fin_cases i <;> simp [scanning, s, regs, mulWord]

private theorem run_drop (s : Store 9) {i : Fin 9} (hi : i ≠ 7) :
    run (forN 7 4 (tl i)) s =
      Function.update (Function.update s i ((s i).drop (s 4).length)) 7 [] := by
  have step (a w : List Bool) :
      run (tl i) (Function.update (Function.update s i a) 7 w) =
        Function.update (Function.update s i a.tail) 7 w := by
    rw [tl, run_tail]
    funext j
    by_cases h : j = i <;> simp [h, hi, Function.update_apply]
  rw [run_forN 7 4 (tl i) (fun a ↦ Function.update s i a) List.tail step (s i) s (by simp)]
  have drop (j : ℕ) (l : List Bool) : List.tail^[j] l = l.drop j := by
    induction j generalizing l with
    | zero => simp
    | succ j ih =>
      rw [Function.iterate_succ_apply, ih]
      cases l <;> simp
  rw [drop]

private theorem run_blockP (t k m mask c : List Bool) (hk : mask.length ≤ k.length) :
    run blockP (regs t k m mask c) =
      regs (blockStep mask k (t, m)).1 k (blockStep mask k (t, m)).2 mask c := by
  rw [blockP, run_ifBlank, show regs t k m mask c 3 = m from rfl]
  by_cases h : m = []
  · rw [ite_eq_left h, run_nop]
    simp [blockStep, h]
  · rw [ite_eq_right h, run_seq, run_mulP _ _ _ _ _ hk, run_seq, run_addP,
      run_drop _ (by decide)]
    funext i
    fin_cases i <;> simp [blockStep, h, regs]

private theorem run_blocks (t k m mask : List Bool) (hk : mask.length ≤ k.length) :
    run (forN 8 4 blockP) (regs t k m mask []) =
      let r := (blockStep mask k)^[mask.length] (t, m)
      regs r.1 k r.2 mask [] := by
  let G := fun p : List Bool × List Bool ↦ regs p.1 k p.2 mask []
  have upd (p : List Bool × List Bool) (w : List Bool) :
      Function.update (G p) 8 w = regs p.1 k p.2 mask w := by
    funext i
    fin_cases i <;> simp [G, regs]
  have step (a : List Bool × List Bool) (w : List Bool) :
      run blockP (Function.update (G a) 8 w) = Function.update (G (blockStep mask k a)) 8 w := by
    rw [upd, upd]
    exact run_blockP _ _ _ _ _ hk
  rw [run_forN 8 4 blockP G _ step (t, m) _ rfl, upd]
  rfl

private theorem run_finishP (puf : Bool) (t k m mask : List Bool) (hk : mask.length ≤ k.length) :
    run (finishP puf) (regs t k m mask []) =
      regs (finish puf mask k t) (if puf then k.drop mask.length else k) m mask [] := by
  cases puf
  · exact run_nop 1 _
  · simp only [finishP, finish, ite_true, run_seq, run_mulP _ _ _ _ _ hk,
      run_drop _ (show (2 : Fin 9) ≠ 7 by decide), run_addP]
    funext i
    fin_cases i <;> simp [regs]

theorem run_core (puf : Bool) (k m mask : List Bool) (hk : mask.length ≤ k.length) :
    let s := run (core puf) (regs [] k m mask [])
    s 1 = digest puf mask k m ∧ s 5 = [] := by
  have init : run (sin true 1) (run (setZero 1) (run (cp 1 4) (regs [] k m mask []))) =
      regs (oneWord mask.length) k m mask [] := by
    simp only [cp, run_copy, run_setZero, run_sin]
    funext i
    fin_cases i <;> simp [regs, oneWord]
  simp only [core, run_seq, init, run_blocks _ _ _ _ hk, run_finishP _ _ _ _ _ hk]
  exact ⟨rfl, rfl⟩

end SigabaNeo.Foundations.PolyUHF.Binary
