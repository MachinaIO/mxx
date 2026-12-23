import MxxStd.Machines.ExecutionLoops
import MxxStd.Machines.Prog.FixedFrames

/-!
# Lower bounds for compiled programs

We follow the run that writes `false` at each coin. Each primitive sweeps all occupied
columns, including the tapes outside a mapped subprogram. `work z` allows a lower bound
`z` on the length of such an outside tape. Branch and loop tests may be omitted when
proving a lower bound.
-/

namespace SigabaNeo.Tape.Prog
open Cslib Turing MultiTapeMachine MultiTapePTM Trace

variable {k n : ℕ} {p q : Prog k} {i : Fin k} {s : Store k}

theorem head_true (w : List Bool) : hd w = true ↔ w.head? = some true := by
  cases w <;> simp

theorem run_mem (p : Prog k) (s : Store k) : p.run s ∈ (p.law s).support := by
  induction p generalizing s with
  | prim => simp [run, law, denote]
  | coin i =>
    rw [run, law, denote, ProbComp.eval_map, PMF.mem_support_map_iff]
    exact ⟨false, by simp [ProbComp.eval_uniform], rfl⟩
  | seq p q hp hq =>
    rw [run, law, denote, ProbComp.eval_bind, PMF.mem_support_bind_iff]
    exact ⟨_,hp s,hq _⟩
  | ifBlank i p q hp hq =>
    rw [run, law, denote]
    split <;> first | exact hp s | exact hq s
  | ifBit i p q hp hq =>
    simp only [run, head_true, law, denote]
    split <;> first | exact hp s | exact hq s
  | loop i body ih =>
    rw [run_loop, law, denote]
    generalize (s i).length = N
    induction N generalizing s with
    | zero => simp
    | succ N h =>
      rw [Function.iterate_succ_apply, OracleComp.iterate_succ_bind,
        ProbComp.eval_bind, PMF.mem_support_bind_iff]
      exact ⟨_,ih _,h _⟩

theorem run_preserved (h : p.Preserves i) (s : Store k) : p.run s i = s i :=
  preserves_spec i p h s _ (run_mem p s)

def tally {α : Type} (next : α → α) (charge : α → ℕ) : ℕ → α → ℕ
  | 0, _ => 0
  | n+1, a => charge a + tally next charge n (next a)

def work (z : ℕ) : Prog k → Store k → ℕ
  | prim _, s => max z (maxLen s)
  | coin _, _ => 0
  | seq p q, s => work z p s + work z q (p.run s)
  | ifBlank i p q, s => if s i = [] then work z p s else work z q s
  | ifBit i p q, s => if hd (s i) then work z p s else work z q s
  | loop i body, s =>
    tally (fun a => body.run (tailAt i a))
      (fun a => max z (maxLen a) + work z body (tailAt i a)) (s i).length s

theorem work_seq (z : ℕ) (p q : Prog k) (s : Store k) :
    work z (seq p q) s = work z p s + work z q (p.run s) := rfl

private theorem repeat_work (x : List Bool) (h : p.Preserves i)
    (hp : ∀ s, Words p.compile x s (p.run s) (work 0 p s)) (s : Store k) (hs : s i ≠ []) :
    Words (repeatUntilBlank i (loopRound i p.compile)) x s ((loop i p).run s)
      (work 0 (loop i p) s) := by
  rw [run_loop, work]
  generalize hn : (s i).length = N
  induction N generalizing s with
  | zero => exact (hs (List.length_eq_zero_iff.mp hn)).elim
  | succ N ih =>
    rw [Function.iterate_succ_apply, tally]
    let t := p.run (tailAt i s)
    have ht : (t i).length = N := by
      simp only [t, run_preserved h, tailAt, Function.update_self, List.length_tail, hn]
      omega
    have step : Words (loopRound i p.compile) x s t (max 0 (maxLen s) +
        work 0 p (tailAt i s)) := by
      rw [zero_max]
      exact (Trace.prim (.tail i) x s).seq (hp _)
    by_cases hN : N = 0
    · rw [hN] at ht ⊢
      simpa only [tally, Nat.add_zero, Function.iterate_zero_apply] using
        step.lastRound i (List.length_eq_zero_iff.mp ht)
    · exact step.nextRound (i := i) (fun he => hN (ht.symm.trans (by rw [he]; rfl)))
        (ih t (fun he => hN (ht.symm.trans (by rw [he]; rfl))) ht)

/-- Every well-formed compiled program realizes this witness. -/
theorem work_path (p : Prog k) (h : p.WF) (x : List Bool) (s : Store k) :
    Words p.compile x s (p.run s) (work 0 p s) := by
  induction p generalizing s with
  | prim a => rw [work, zero_max]; exact Trace.prim a x s
  | coin i =>
    exact Words.of_sample (ws := id) (compile_runsWords _ h x _ s [] le_rfl) (run_mem _ _)
  | seq p q hp hq => exact (hp h.1 s).seq (hq h.2 _)
  | ifBlank i p q hp hq =>
    rw [work, run_ifBlank, compile]
    split
    · exact (hp h.1 s).empty i _ ‹_›
    · exact (hq h.2 s).nonempty i _ ‹_›
  | ifBit i p q hp hq =>
    simp only [work, run_ifBit, head_true, compile]
    split
    · exact (hp h.1 s).bitTrue i _ ‹_›
    · exact (hq h.2 s).bitFalse i _ ‹_›
  | loop i p ih =>
    by_cases hs : s i = []
    · have h0 : work 0 (loop i p) s = 0 := by simp [work, hs, tally]
      rw [h0]
      exact Words.of_sample (ws := id) (compile_runsWords _ h x _ s [] le_rfl) (run_mem _ _)
    · rw [compile]
      exact (repeat_work x h.2 (ih h.1) s hs).nonempty i _ hs

/-- A nonnegative charge per step, preserved for the whole iteration. -/
theorem tally_lower {α : Type} {f : α → α} {w : α → ℕ}
    (I : α → Prop) {C : ℕ} (hi : ∀ a, I a → I (f a)) (hw : ∀ a, I a → C ≤ w a)
    {a : α} (ha : I a) (m : ℕ) : m*C ≤ tally f w m a := by
  induction m generalizing a with
  | zero => simp [tally]
  | succ m ih =>
    rw [tally, Nat.succ_mul, Nat.add_comm]
    exact Nat.add_le_add (hw a ha) (ih (hi a ha))

theorem work_loop (z : ℕ) (i : Fin k) (p : Prog k) (s : Store k) :
    (s i).length*z ≤ work z (loop i p) s :=
  tally_lower (fun _ => True) (fun _ _ => trivial)
    (fun _ _ => (le_max_left ..).trans (Nat.le_add_right ..)) trivial _

theorem work_square (z : ℕ) (h : p.Preserves i) (s : Store k) :
    (s i).length^2 ≤ 2 * work z (loop i p) s := by
  rw [work]
  generalize hn : (s i).length = N
  induction N generalizing s with
  | zero => simp
  | succ n ih =>
    have ht : (p.run (tailAt i s) i).length = n := by
      simp [run_preserved h, tailAt, hn]
    specialize ih _ ht
    have hb := (length_le_maxLen s i).trans (le_max_right z _)
    rw [tally, Nat.mul_add, Nat.mul_add]
    rw [hn] at hb
    nlinarith


section Mapping
variable {u : Fin n → Fin k} {z : ℕ}

/-- Either no external charge is needed or an untouched tape witnesses it. -/
def Outside (u : Fin n → Fin k) (z : ℕ) (s : Store k) : Prop :=
  z = 0 ∨ ∃ i, (∀ t, u t ≠ i) ∧ z ≤ (s i).length

theorem Outside.after (h : Outside u z s) (p : Prog n) :
    Outside u z ((map u p).run s) := by
  rcases h with h|⟨i,hi,hl⟩
  · exact .inl h
  exact .inr ⟨i,hi, (run_preserved (preserves_map_of_not_mem hi p) s).symm ▸ hl⟩

theorem Outside.bound (h : Outside u z s) : max z (maxLen (s ∘ u)) ≤ max 0 (maxLen s) := by
  rw [zero_max]
  apply max_le
  · rcases h with h|⟨i,_,hl⟩
    · simp [h]
    exact hl.trans (length_le_maxLen s _)
  exact (maxLen_le_iff ..).mpr fun i => length_le_maxLen s (u i)

theorem work_map (hu : Function.Injective u) (p : Prog n) (s : Store k)
    (h : Outside u z s) : work z p (s ∘ u) ≤ work 0 (map u p) s := by
  induction p generalizing s with
  | prim a => exact h.bound
  | coin => exact le_rfl
  | seq p q hp hq =>
    rw [map, work_seq, work_seq]
    apply Nat.add_le_add (hp s h)
    have ht := hq _ (h.after p)
    rw [run_map hu, extend_comp_of_inj hu] at ht
    rw [run_map hu]
    exact ht
  | ifBlank i p q hp hq =>
    simp only [map, work, Function.comp_apply]
    split <;> first | exact hp _ h | exact hq _ h
  | ifBit i p q hp hq =>
    simp only [map, work, Function.comp_apply]
    split <;> first | exact hp _ h | exact hq _ h
  | loop i p ih =>
    rw [map, work, work]
    change tally _ _ (s (u i)).length (s ∘ u) ≤ _
    generalize (s (u i)).length = N
    induction N generalizing s with
    | zero => exact le_rfl
    | succ N hN =>
      rw [tally, tally]
      have ht : tailAt (u i) s ∘ u = tailAt i (s ∘ u) := by
        funext t
        simp only [Function.comp_apply, tailAt, Function.update_apply, hu.eq_iff]
      have ho : Outside u z (tailAt (u i) s) := h.after (prim (.tail i))
      have hb := ih _ ho
      rw [ht] at hb
      apply Nat.add_le_add (Nat.add_le_add h.bound hb)
      have hr := hN _ (ho.after p)
      rw [run_map hu, extend_comp_of_inj hu, ht] at hr
      rw [run_map hu, ht]
      exact hr

end Mapping

theorem work_writeTail (i : Fin k) (w : List Bool) (s : Store k) :
    w.length^2 + 2*w.length*(s i).length + 2*(s i).length ≤ 2 * work 0 (writeTail i w) s := by
  induction w generalizing s with
  | nil => simp [writeTail, work, length_le_maxLen]
  | cons b w ih =>
    rw [writeTail, work_seq, work, zero_max, List.length_cons]
    have h := ih ((prim (.snoc i b)).run s)
    rw [show ((prim (.snoc i b)).run s i).length = (s i).length+1 by
      simp [run_prim, Prim.apply]] at h
    have hl := length_le_maxLen s i
    nlinarith


/-- A repeated sweep that adds one bit to the same tape per iteration. -/
theorem work_iter_grow (i o : Fin k) (p : Prog k)
    (grow : ∀ s, (p.run s o).length = (s o).length + 1)
    (pay : ∀ s, (s o).length ≤ work 0 p s) (N : ℕ) (s : Store k) :
    N^2 + 2*N*(s o).length + 2*(s o).length ≤ 2 * work 0 (iter i p N) s := by
  induction N generalizing s with
  | zero => simp [iter, work, length_le_maxLen]
  | succ n ih =>
    rw [iter, work_seq]
    have h := ih (p.run s)
    rw [grow] at h
    nlinarith [pay s]

theorem work_readFixed {i o : Fin k} (h : i ≠ o) (N : ℕ) (s : Store k) :
    N^2 ≤ 2 * work 0 (readFixed i o N) s := by
  unfold readFixed
  refine (Nat.le_add_right ..).trans ((Nat.le_add_right ..).trans
    (work_iter_grow _ o _ ?_ ?_ N s))
  · intro a
    simp only [run_seq, run_ifBit]
    split <;> simp [run_prim, Prim.apply, h.symm]
  · intro a
    rw [work_seq, work, zero_max]
    exact (length_le_maxLen a o).trans (Nat.le_add_right ..)

end SigabaNeo.Tape.Prog
