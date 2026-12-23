import MxxStd.Machines.Prog.Lookup

namespace SigabaNeo.Tape

variable {k : ℕ} [NeZero k]

/-- Install a fixed word on each tape in the supplied list. -/
def setTapes (fixed : Store k) : List (Fin k) → Tape.Prog k
  | [] => .prim (.copy 0 0)
  | i::is => .seq (Tape.Prog.putW i (fixed i)) (setTapes fixed is)

theorem setTapes_run (fixed : Store k) : ∀ is (s : Store k),
    (setTapes fixed is).run s = fun i => if i ∈ is then fixed i else s i
  | [],s => by funext j; simp [setTapes]
  | i::is,s => by
    rw [setTapes,Tape.Prog.run_seq,Tape.Prog.run_putW,setTapes_run fixed is]
    funext j
    by_cases e : j = i <;> simp_all

theorem setTapes_wf (fixed : Store k) : ∀ is, (setTapes fixed is).WF
  | [] => trivial
  | _::is => ⟨Tape.Prog.wf_putW ..,setTapes_wf fixed is⟩

theorem setTapes_det (fixed : Store k) : ∀ is, (setTapes fixed is).CoinFree
  | [] => rfl
  | i::is => by
    simp only [setTapes,Tape.Prog.CoinFree,Tape.Prog.coinFreeB,Bool.and_eq_true]
    exact ⟨Tape.Prog.coinFree_putW ..,setTapes_det fixed is⟩

theorem setTapes_lengths (fixed : Store k) : ∀ is (l : Fin k → ℕ),
    (setTapes fixed is).lenBoundT l = fun i => if i ∈ is then (fixed i).length else l i
  | [],l => by funext j; simp [setTapes,Tape.Prog.lenBoundT,Prim.lenT,Function.update_apply]; rintro rfl; rfl
  | i::is,l => by
    change (setTapes fixed is).lenBoundT ((Tape.Prog.putW i (fixed i)).lenBoundT l) = _
    rw [Tape.Prog.lenBoundT_putW,setTapes_lengths]
    funext j
    by_cases eq : j = i <;> simp_all [Function.update_apply]

theorem setTapes_loopFree (fixed : Store k) : ∀ is, (setTapes fixed is).LoopFree
  | [] => trivial
  | i::is => ⟨Tape.Prog.loopFree_putW i _,setTapes_loopFree fixed is⟩

theorem setTapes_count (fixed : Store k) (L : ℕ) (fits : ∀ i, (fixed i).length ≤ L)
    (is : List (Fin k)) : (setTapes fixed is).pcount ≤ is.length*(L+1)+1 := by
  induction is with
  | nil => simp [setTapes,Tape.Prog.pcount]
  | cons i is ih =>
    simp only [setTapes,Tape.Prog.pcount,Tape.Prog.pcount_putW,List.length_cons,Nat.succ_mul]
    have := fits i
    omega

end SigabaNeo.Tape
