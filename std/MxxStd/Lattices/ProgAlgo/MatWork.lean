import MxxStd.Lattices.ProgAlgo.MatMul
import MxxStd.Machines.Prog.Work

/-! # The sweeps needed to stream the right operand in a matrix product -/

namespace SigabaNeo.Tape.Prog
open scoped SigabaNeo.Tape.Prog

variable {k : ℕ} {p q : Prog k} {z : ℕ}

/-- Skip a prefix preserving two template lengths. -/
private theorem past (i j : Fin k) (f : ℕ → ℕ → ℕ)
    (hi : p.Preserves i) (hj : p.Preserves j)
    (h : ∀ t, f (t i).length (t j).length ≤ work z q t) (s : Store k) :
    f (s i).length (s j).length ≤ work z (p ⨾ q) s := by
  rw [work_seq]
  have hh := h (p.run s)
  rw [run_preserved hi, run_preserved hj] at hh
  exact hh.trans (Nat.le_add_left ..)

private theorem count (c t i j : Fin k) (f : ℕ → ℕ → ℕ)
    (hci : c ≠ i) (hcj : c ≠ j) (hi : p.Preserves i) (hj : p.Preserves j)
    (h : ∀ a : Store k, f (a i).length (a j).length ≤ work z p a) (s : Store k) :
    (s t).length * f (s i).length (s j).length ≤ work z (forN c t p) s := by
  rw [forN, work_seq]
  apply le_trans _ (Nat.le_add_left ..)
  rw [work]
  let I := fun a : Store k => a i = s i ∧ a j = s j
  have H (a : Store k) (h : I a) : I (tailAt c a) := by
    simp [I,tailAt,Ne.symm hci,Ne.symm hcj,h.1,h.2]
  rw [show ((cp c t).run s c).length = (s t).length by simp [cp,run_prim,Prim.apply]]
  apply tally_lower I
  · intro a ha
    simp only [I, run_preserved hi, run_preserved hj]
    exact H a ha
  · intro a ha
    have hh := h (tailAt c a)
    rw [(H a ha).1,(H a ha).2] at hh
    exact hh.trans (Nat.le_add_left ..)
  · simp [I,cp,run_prim,Prim.apply,Ne.symm hci,Ne.symm hcj]

/-- Skipping `l` entries reads the full column width at least `l` times. -/
private theorem skip_lower (z : ℕ) (s : Store 59) :
    (s 8).length*z ≤ work z (map skL skipP) s := by
  rw [skipP, forN, map, map, work_seq]
  apply le_trans _ (Nat.le_add_left ..)
  have h := work_loop z (skL 1) (map skL (map skv dropP)) ((map skL (cp 1 3)).run s)
  rw [show ((map skL (cp 1 3)).run s (skL 1)).length = (s 8).length by
    simp [map,run_prim,Prim.apply]; rfl] at h
  exact h

private theorem term_lower (z : ℕ) (s : Store 59) :
    (s 8).length*z ≤ work z tBody s := by
  unfold tBody
  iterate 6 apply past 8 7 (fun l _ => l*z) (preserves_of_preservesB (by decide)) (preserves_of_preservesB (by decide))
  intro a
  exact (skip_lower z a).trans (Nat.le_add_right ..)

private theorem entry_lower (z : ℕ) (s : Store 59) :
    (s 7).length * ((s 8).length*z) ≤ work z jBody s := by
  unfold jBody
  iterate 4 apply past 8 7 (fun l n => n*(l*z)) (preserves_of_preservesB (by decide)) (preserves_of_preservesB (by decide))
  intro a
  exact (count 22 7 8 7 (fun l _ => l*z) (by decide) (by decide)
    (preserves_of_preservesB (by decide)) (preserves_of_preservesB (by decide))
    (term_lower z) a).trans (Nat.le_add_right ..)

private theorem row_lower (z : ℕ) (s : Store 59) :
    (s 8).length * ((s 7).length * ((s 8).length*z)) ≤ work z iBody s := by
  unfold iBody
  apply past 8 7 (fun l n => l*(n*(l*z))) (preserves_of_preservesB (by decide)) (preserves_of_preservesB (by decide))
  intro a
  exact (count 21 8 8 7 (fun l n => n*(l*z)) (by decide) (by decide)
    (preserves_of_preservesB (by decide)) (preserves_of_preservesB (by decide))
    (entry_lower z) a).trans (Nat.le_add_right ..)

/-- Charge each skipped entry the length of an external tape that stays occupied.
The input templates on tapes 6, 7, 8 specify rows, inner dimension, columns. -/
theorem work_matMulP (z : ℕ) (s : Store 59) :
    (s 6).length * ((s 8).length * ((s 7).length * ((s 8).length*z))) ≤
      work z matMulP s := by
  let a := (cp 10 1 : Prog 59).run ((cp 0 9 : Prog 59).run s)
  have h := count 20 6 8 7 (fun l n => l*(n*(l*z))) (p := iBody)
    (by decide) (by decide) (preserves_of_preservesB (by decide)) (preserves_of_preservesB (by decide)) (row_lower z) a
  rw [show a 6 = s 6 from rfl, show a 7 = s 7 from rfl, show a 8 = s 8 from rfl] at h
  exact h.trans ((Nat.le_add_right ..).trans ((Nat.le_add_left ..).trans (Nat.le_add_left ..)))

end SigabaNeo.Tape.Prog
