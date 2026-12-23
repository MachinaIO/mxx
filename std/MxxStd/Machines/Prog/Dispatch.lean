import MxxStd.Machines.Prog.Macros
import MxxStd.Machines.Prog.AppendW

/-!
# Branching on a block of bits

Loop-free building blocks which read a fixed number of bits and continue with a program chosen
by the bits read (a complete decision tree), and which append, for a list of blocks of a word,
an arbitrary function of each block:

* `readBits m w`: the first `m` bits of `w`, blanks read as `false`;
* `dispatch i m f`: consume `m` bits of tape `i`, then run `f` on them (`run_dispatch`);
* `appW o w`: append the constant word `w` to tape `o` (`run_appW`);
* `stage out src tmp off m f`: append `f (readBits m (drop off src))` to `out`, through the
  scratch tape `tmp` (`run_stage`); `stages` runs a list of them (`run_stages`).

The decision trees have `2^m` leaves: at a fixed block width their size is a constant factor
(`pcount_stages_le`).
-/

namespace SigabaNeo.Tape.Prog

variable {k : ℕ}

/-- The first `m` bits of a word, blanks read as `false`. -/
def readBits (m : ℕ) (w : List Bool) : List Bool := (w ++ List.replicate m false).take m

@[simp] theorem readBits_zero (w : List Bool) : readBits 0 w = [] := by simp [readBits]

theorem readBits_succ_nil (m : ℕ) : readBits (m+1) [] = false :: readBits m [] := by
  simp [readBits, List.replicate_succ]

theorem readBits_succ_cons (m : ℕ) (b : Bool) (w : List Bool) :
    readBits (m+1) (b :: w) = b :: readBits m w := by
  simp only [readBits, List.cons_append, List.take_succ_cons, List.take_append,
    List.take_replicate]
  congr 3
  omega

@[simp] theorem length_readBits (m : ℕ) (w : List Bool) : (readBits m w).length = m := by
  simp [readBits]

theorem readBits_of_le {m : ℕ} {w : List Bool} (h : m ≤ w.length) : readBits m w = w.take m := by
  rw [readBits, List.take_append_of_le_length h]

/-- Consume the first `m` bits of tape `i` (blanks read as `false`) and run `f` on them. -/
def dispatch (i : Fin k) : ℕ → (List Bool → Prog k) → Prog k
  | 0, f => f []
  | m+1, f => .ifBit i (.seq (.prim (.tail i)) (dispatch i m (fun w => f (true :: w))))
      (.seq (.prim (.tail i)) (dispatch i m (fun w => f (false :: w))))

theorem run_dispatch (i : Fin k) (m : ℕ) (f : List Bool → Prog k) (s : Store k) :
    (dispatch i m f).run s = (f (readBits m (s i))).run (Function.update s i ((s i).drop m)) := by
  induction m generalizing f s with
  | zero => simp [dispatch]
  | succ m ih =>
    simp only [dispatch, run_ifBit, run_seq, run_tail]
    cases h : s i with
    | nil =>
      simp only [hd, List.headD_nil, Bool.false_eq_true, ite_false, ih, Function.update_self,
        List.tail_nil, Function.update_idem, List.drop_nil, readBits_succ_nil]
    | cons b w =>
      cases b <;> simp [hd, ih, readBits_succ_cons]

theorem dispatch_wf (i : Fin k) (m : ℕ) {f : List Bool → Prog k} (h : ∀ w, (f w).WF) :
    (dispatch i m f).WF := by
  induction m generalizing f with
  | zero => exact h []
  | succ m ih => exact ⟨⟨trivial, ih fun w => h _⟩, trivial, ih fun w => h _⟩

theorem dispatch_coinFree (i : Fin k) (m : ℕ) {f : List Bool → Prog k}
    (h : ∀ w, (f w).CoinFree) : (dispatch i m f).CoinFree := by
  induction m generalizing f with
  | zero => exact h []
  | succ m ih =>
    simp only [CoinFree, dispatch, coinFreeB, Bool.true_and, Bool.and_eq_true]
    exact ⟨ih fun w => h _, ih fun w => h _⟩

theorem dispatch_loopFree (i : Fin k) (m : ℕ) {f : List Bool → Prog k}
    (h : ∀ w, (f w).LoopFree) : (dispatch i m f).LoopFree := by
  induction m generalizing f with
  | zero => exact h []
  | succ m ih => exact ⟨⟨trivial, ih fun w => h _⟩, trivial, ih fun w => h _⟩

theorem dispatch_pcount (i : Fin k) (m : ℕ) {f : List Bool → Prog k} {P : ℕ}
    (h : ∀ w, w.length = m → (f w).pcount ≤ P) : (dispatch i m f).pcount + 3 ≤ 2^m * (P+3) := by
  induction m generalizing f with
  | zero => simpa [dispatch] using h [] rfl
  | succ m ih =>
    have a := ih (f := fun w => f (true :: w)) fun w hw => h _ (by simp [hw])
    have b := ih (f := fun w => f (false :: w)) fun w hw => h _ (by simp [hw])
    simp only [dispatch, pcount, pow_succ] at *
    nlinarith

/-- Append the constant word `w` to tape `o`. -/
def appW (o : Fin k) : List Bool → Prog k
  | [] => nop o
  | b :: w => .seq (.prim (.snoc o b)) (appW o w)

theorem run_appW (o : Fin k) : ∀ (w : List Bool) (s : Store k),
    (appW o w).run s = Function.update s o (s o ++ w)
  | [], s => by simp [appW]
  | b :: w, s => by
    rw [appW, run_seq, run_appW o w, run_prim]
    simp [Prim.apply]

theorem appW_wf (o : Fin k) : ∀ w, (appW o w).WF
  | [] => trivial
  | _ :: w => ⟨trivial, appW_wf o w⟩

theorem appW_coinFree (o : Fin k) : ∀ w, (appW o w).CoinFree
  | [] => rfl
  | _ :: w => by
    simpa only [CoinFree, appW, coinFreeB, Bool.true_and] using appW_coinFree o w

theorem appW_loopFree (o : Fin k) : ∀ w, (appW o w).LoopFree
  | [] => trivial
  | _ :: w => ⟨trivial, appW_loopFree o w⟩

@[simp] theorem pcount_appW (o : Fin k) : ∀ w, (appW o w).pcount = w.length + 1
  | [] => rfl
  | _ :: w => by simp only [appW, pcount, pcount_appW o w, List.length_cons]; omega

theorem run_dropN (n : ℕ) (i : Fin k) (s : Store k) :
    (dropN n i).run s = Function.update s i ((s i).drop n) := by
  rw [dropN, run_iter]
  induction n generalizing s with
  | zero => simp
  | succ n ih =>
    rw [Function.iterate_succ_apply, ih, run_tail]
    simp [List.drop_tail]

/-- Append `f` of the `m` bits after the first `off` bits of `src` to `out`, through `tmp`. -/
def stage (out src tmp : Fin k) (off m : ℕ) (f : List Bool → List Bool) : Prog k :=
  .seq (.prim (.copy tmp src)) <| .seq (dropN off tmp) <|
    .seq (dispatch tmp m fun r => appW out (f r)) (.prim (.clear tmp))

theorem run_stage {out src tmp : Fin k} (h₁ : out ≠ tmp) (_h₂ : src ≠ tmp) (off m : ℕ)
    (f : List Bool → List Bool) (s : Store k) :
    (stage out src tmp off m f).run s = Function.update (Function.update s out
      (s out ++ f (readBits m ((s src).drop off)))) tmp [] := by
  simp only [stage, run_seq, run_copy, run_dropN, run_dispatch, run_appW, run_clear,
    Function.update_self, Function.update_of_ne h₁, Function.update_idem]
  funext j
  by_cases ht : j = tmp
  · subst j; simp
  · by_cases ho : j = out
    · subst j; simp [Function.update_of_ne h₁]
    · simp [Function.update_of_ne ht, Function.update_of_ne ho]

/-- A block of a word: its offset, its width and the word appended for it. -/
abbrev Block := ℕ × ℕ × (List Bool → List Bool)

/-- The word appended for the blocks `es` of `w`. -/
def blocksWord (es : List Block) (w : List Bool) : List Bool :=
  es.flatMap fun e => e.2.2 (readBits e.2.1 (w.drop e.1))

theorem length_le_blocksWord {es : List Block} {e : Block} (he : e ∈ es) (w : List Bool) :
    (e.2.2 (readBits e.2.1 (w.drop e.1))).length ≤ (blocksWord es w).length := by
  induction es with
  | nil => cases he
  | cons e' es ih =>
    have split : blocksWord (e' :: es) w =
        e'.2.2 (readBits e'.2.1 (w.drop e'.1)) ++ blocksWord es w := by
      simp [blocksWord]
    rw [split, List.length_append]
    rcases List.mem_cons.1 he with rfl | he
    · omega
    · have := ih he; omega

/-- Run the stages of a list of blocks. -/
def stages (out src tmp : Fin k) : List Block → Prog k
  | [] => nop out
  | e :: es => .seq (stage out src tmp e.1 e.2.1 e.2.2) (stages out src tmp es)

theorem run_stages {out src tmp : Fin k} (h₁ : out ≠ tmp) (h₂ : src ≠ tmp) (h₃ : src ≠ out)
    (es : List Block) (s : Store k) (blank : s tmp = []) :
    (stages out src tmp es).run s = Function.update s out (s out ++ blocksWord es (s src)) := by
  induction es generalizing s with
  | nil => simp [stages, blocksWord]
  | cons e es ih =>
    rw [stages, run_seq, run_stage h₁ h₂, ih _ (by simp)]
    have hsrc : Function.update (Function.update s out
        (s out ++ e.2.2 (readBits e.2.1 ((s src).drop e.1)))) tmp [] src = s src := by
      rw [Function.update_of_ne h₂, Function.update_of_ne h₃]
    rw [hsrc]
    funext j
    by_cases ho : j = out
    · subst j; simp [Function.update_of_ne h₁, blocksWord]
    · by_cases ht : j = tmp
      · subst j; simp [Function.update_of_ne (Ne.symm h₁), blank]
      · simp [Function.update_of_ne ho, Function.update_of_ne ht]

theorem stages_wf (out src tmp : Fin k) : ∀ es, (stages out src tmp es).WF
  | [] => trivial
  | _ :: es => ⟨⟨trivial, wf_iter _ (.prim (.tail tmp)) trivial _, dispatch_wf _ _ fun _ => appW_wf _ _, trivial⟩,
      stages_wf out src tmp es⟩

theorem stages_coinFree (out src tmp : Fin k) : ∀ es, (stages out src tmp es).CoinFree
  | [] => rfl
  | e :: es => by
    simp only [CoinFree, stages, stage, coinFreeB, Bool.true_and, Bool.and_true,
      Bool.and_eq_true]
    exact ⟨⟨coinFree_iter _ (.prim (.tail tmp)) rfl _, dispatch_coinFree _ _ fun _ => appW_coinFree _ _⟩,
      stages_coinFree out src tmp es⟩

theorem stages_loopFree (out src tmp : Fin k) : ∀ es, (stages out src tmp es).LoopFree
  | [] => trivial
  | _ :: es => ⟨⟨trivial, loopFree_iter _ (.prim (.tail tmp)) trivial _,
      dispatch_loopFree _ _ fun _ => appW_loopFree _ _, trivial⟩, stages_loopFree out src tmp es⟩

/-- Blocks with offsets at most `D`, widths at most `m` and words at most `P` long. -/
theorem pcount_stages_le (out src tmp : Fin k) {D m P : ℕ} : ∀ (es : List Block),
    (∀ e ∈ es, e.1 ≤ D ∧ e.2.1 ≤ m ∧ ∀ r, r.length = e.2.1 → (e.2.2 r).length ≤ P) →
    (stages out src tmp es).pcount ≤ es.length * (D + 2^m * (P+4)) + 1
  | [], _ => by simp [stages, nop, pcount]
  | e :: es, h => by
    have ih := pcount_stages_le out src tmp es fun e he => h e (List.mem_cons_of_mem _ he)
    obtain ⟨hd, hm, hp⟩ := h e List.mem_cons_self
    have tree := dispatch_pcount tmp e.2.1 (f := fun r => appW out (e.2.2 r)) (P := P+1)
      (fun r hr => by simpa using hp r hr)
    have pow := Nat.pow_le_pow_right (by decide : 0 < 2) hm
    have grow := Nat.mul_le_mul_right (P+4) pow
    simp only [stages, stage, pcount, pcount_dropN, List.length_cons] at *
    nlinarith

end SigabaNeo.Tape.Prog
