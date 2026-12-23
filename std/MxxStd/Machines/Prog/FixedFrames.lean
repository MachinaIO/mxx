import MxxStd.Machines.Prog.FixedBlocks

/-!
# Fixed-width reads and writes of tuple fields

These programs use public widths. A truncated input is padded with zeroes
on read, so the length bound also holds off the intended input format.
-/

namespace SigabaNeo.Tape.Prog
open Cslib Turing

variable {k d : ℕ} {i o : Fin k}

/-- The body of a frame, without its terminator. -/
def payload (w : List Bool) := w.flatMap fun b ↦ [true,b]

theorem frame_eq (w : List Bool) : MultiTapeTM.frame w = payload w ++ [false] := rfl

theorem frame_append (w v : List Bool) :
    MultiTapeTM.frame (w ++ v) = payload w ++ MultiTapeTM.frame v := by
  simp [frame_eq, payload]

theorem payload_length (w : List Bool) : (payload w).length = 2*w.length := by
  have h := length_frame w
  rw [frame_eq, List.length_append] at h
  simpa using h

/-- Read one payload bit after each marker, taking a missing bit as false. -/
def field : ℕ → List Bool → List Bool
  | 0, _ => []
  | n+1, w => decide (w.tail.head? = some true) :: field n w.tail.tail

@[simp] theorem length_field (n : ℕ) (w : List Bool) : (field n w).length = n := by
  induction n generalizing w <;> simp [field, *]

theorem field_payload (w rest : List Bool) : field w.length (payload w ++ rest) = w := by
  induction w with
  | nil => rfl
  | cons b w ih =>
    change decide ((some b : Option Bool) = some true) :: field w.length (payload w ++ rest) = _
    cases b <;> simp [ih]

def readFixed (i o : Fin k) (n : ℕ) : Prog k :=
  iter i (prim (.tail i) ⨾ ifBit i (prim (.snoc o true)) (prim (.snoc o false)) ⨾
    prim (.tail i)) n

theorem Checked.readFixed (i o : Fin k) (n : ℕ) : (Prog.readFixed i o n).Checked d :=
  .iter _ (.seq (.prim _) (.seq (.ifBit _ (.prim _) (.prim _)) (.prim _))) _

theorem coinFree_readFixed (i o : Fin k) (n : ℕ) : (readFixed i o n).CoinFree :=
  coinFree_iter _ (prim (.tail i) ⨾ ifBit i (prim (.snoc o true)) (prim (.snoc o false)) ⨾
    prim (.tail i)) rfl n

theorem law_readFixed (h : i ≠ o) (n : ℕ) (s : Store k) :
    (readFixed i o n).law s =
      PMF.pure (Function.update (Function.update s i ((s i).drop (2*n)))
        o (s o ++ field n (s i))) := by
  induction n generalizing s with
  | zero => simp [readFixed, iter, law_prim, Prim.apply, field]
  | succ n ih =>
    unfold readFixed at *
    rw [iter, law_seq]
    by_cases ht : (s i).tail.head? = some true <;> simp at ht <;>
      simp [law_seq, law_prim, Prim.apply, law_ifBit, ht, h, Ne.symm h, ih, field,
        Function.update_comm (Ne.symm h), List.drop_tail, Nat.mul_succ, Nat.add_comm,
        show 1 + (1 + 2*n) = 2 + 2*n by omega]

theorem law_read_payload (h : i ≠ o) (s : Store k) {n : ℕ} (w rest : List Bool)
    (hw : w.length = n) (hi : s i = payload w ++ rest) :
    (readFixed i o n).law s =
      PMF.pure (Function.update (Function.update s i rest) o (s o ++ w)) := by
  subst n
  rw [law_readFixed h, hi, field_payload, List.drop_left' (payload_length w)]

theorem law_read_frame (h : i ≠ o) (s : Store k) {n : ℕ} (w rest : List Bool)
    (hw : w.length = n) (hi : s i = MultiTapeTM.frame w ++ rest) :
    (readFixed i o n).law s =
      PMF.pure (Function.update (Function.update s i (false :: rest)) o (s o ++ w)) := by
  apply law_read_payload h s w _ hw
  simp [hi, frame_eq]

/-- Append a complete frame to `o` and consume the source word on `i`. -/
def writeFixed (i o : Fin k) (n : ℕ) : Prog k :=
  iter i (prim (.snoc o true) ⨾ prim (.snocHead o i) ⨾ prim (.tail i)) n ⨾
    prim (.snoc o false)

theorem Checked.writeFixed (i o : Fin k) (n : ℕ) : (Prog.writeFixed i o n).Checked d :=
  .seq (.iter _ (.seq (.prim _) (.seq (.prim _) (.prim _))) _) (.prim _)

theorem coinFree_writeFixed (i o : Fin k) (n : ℕ) : (writeFixed i o n).CoinFree :=
  .seq (coinFree_iter _ (prim (.snoc o true) ⨾ prim (.snocHead o i) ⨾ prim (.tail i)) rfl n) rfl

theorem law_writeFixed (h : i ≠ o) {n : ℕ} (s : Store k) (hw : (s i).length = n) :
    (writeFixed i o n).law s = PMF.pure
      (Function.update (Function.update s i []) o (s o ++ MultiTapeTM.frame (s i))) := by
  induction n generalizing s with
  | zero =>
    have hi : s i = [] := List.length_eq_zero_iff.mp hw
    rw [show Function.update s i [] = s by rw [← hi]; simp]
    rw [writeFixed, iter, law_seq, law_prim, apply_copy_self, PMF.pure_bind,
      law_prim, hi, frame_nil]
    rfl
  | succ n ih =>
    obtain ⟨b,r,hr⟩ := List.exists_cons_of_ne_nil (show s i ≠ [] from by simp [← List.length_pos_iff, hw])
    have hl : r.length = n := by simpa [hr] using hw
    let t := Function.update (Function.update s i r) o (s o ++ [true,b])
    have ht : (t i).length = n := by simp [t, h, hl]
    have step : (prim (.snoc o true) ⨾ prim (.snocHead o i) ⨾ prim (.tail i)).law s =
        PMF.pure t := by
      simp [law_seq, law_prim, Prim.apply, h, hr, t, Function.update_comm (Ne.symm h)]
    rw [writeFixed, iter, law_seq, law_seq_pure step]
    rw [← law_seq, ← writeFixed, ih t ht]
    simp [t, h, hr, Function.update_comm (Ne.symm h)]

end SigabaNeo.Tape.Prog
