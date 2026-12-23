import MxxStd.Machines.Prog.BoundsT

namespace SigabaNeo.Tape

/-- Input tape whose width is copied to the queried output tape. Carry instructions
alter bits while preserving widths. -/
def Prim.widthSource (p : Prim k) (t : Fin k) : Option (Fin k) :=
  match p with
  | .copy i j => some (if t = i then j else t)
  | .carry .. => some t
  | q => if t ∈ q.writes then none else some t

private theorem Prim.widthSource_sound (p : Prim k) (l : Fin k → ℕ) (i j : Fin k)
    (h : p.widthSource i = some j) : p.lenT l i = l j := by
  cases p with
  | copy a b =>
    simp only [widthSource,Option.some.injEq] at h
    subst j
    by_cases ha : i = a <;> simp [lenT,ha]
  | carry f a b => exact congrArg l (Option.some.inj h)
  | _ =>
    simp only [widthSource] at h
    split at h
    · contradiction
    · cases h; exact lenT_of_not_mem _ l (by assumption)

/-- Trace an exact width backwards. A loop retains a width if its counter is
distinct and one iteration retains that width. -/
def Prog.widthSource : Prog k → Fin k → Option (Fin k)
  | .prim p,t => p.widthSource t
  | .coin i,t => if t = i then none else some t
  | .seq p q,t => (q.widthSource t).bind p.widthSource
  | .ifBlank _ p q,t | .ifBit _ p q,t =>
    if p.widthSource t = q.widthSource t then p.widthSource t else none
  | .loop i p,t => if t ≠ i ∧ p.widthSource t = some t then some t else none

theorem Prog.widthSource_sound (p : Prog k) (l : Fin k → ℕ) (i j : Fin k)
    (h : p.widthSource i = some j) : p.lenBoundT l i = l j := by
  induction p generalizing l i j with
  | prim p => exact p.widthSource_sound l i j h
  | coin r =>
    simp only [widthSource] at h
    split at h
    · contradiction
    · cases h; exact Function.update_of_ne (by assumption) ..
  | seq p q hp hq =>
    cases eq : q.widthSource i with
    | none => simp [widthSource,eq] at h
    | some r =>
      simp only [widthSource,eq,Option.bind_some] at h
      exact (hq _ i r eq).trans (hp l r j h)
  | ifBlank _ p q hp hq | ifBit _ p q hp hq =>
    simp only [widthSource] at h
    split at h
    · rename_i he
      change max _ _ = _
      rw [hp l i j h,hq l i j (he.symm.trans h),max_self]
    · contradiction
  | loop r p hp =>
    simp only [widthSource] at h
    split at h
    · rename_i he
      cases h
      have step (n : ℕ) : ((loopStepT r p)^[n] l) i = l i := by
        induction n with
        | zero => rfl
        | succ n ih =>
          rw [Function.iterate_succ_apply',loopStepT,hp _ _ _ he.2,tailB,Function.update_of_ne he.1,ih]
      show (Finset.range (l r+1)).sup (fun n => ((loopStepT r p)^[n] l) i) = l i
      simp only [step]; exact Finset.sup_const ⟨0,by simp⟩ _
    · contradiction

/-- Input tape whose width bounds the output. A loop counter and a queue
being drained can shrink even when their exact final widths are unknown. -/
def Prim.widthUpperSource (p : Prim k) (t : Fin k) : Option (Fin k) :=
  match p with
  | .tail _ | .clear _ => some t
  | .pop i j => some (if t = j then i else t)
  | q => q.widthSource t

private theorem Prim.widthUpperSource_sound (p : Prim k) (l : Fin k → ℕ) (i j : Fin k)
    (h : p.widthUpperSource i = some j) : p.lenT l i ≤ l j := by
  cases p with
  | tail x | clear x =>
    cases h
    by_cases hi : i = x <;> simp [lenT,hi]
  | pop a b =>
    simp only [widthUpperSource,Option.some.injEq] at h
    subst j
    by_cases hb : i = b <;> by_cases ha : i = a <;>
      simp_all [lenT]
  | _ => simp only [widthUpperSource] at h; exact (widthSource_sound _ l i j h).le

def Prog.widthUpperSource : Prog k → Fin k → Option (Fin k)
  | .prim p,i => p.widthUpperSource i
  | .coin r,i => if i = r then none else some i
  | .seq p q,i => (q.widthUpperSource i).bind p.widthUpperSource
  | .ifBlank _ p q,i | .ifBit _ p q,i =>
    if p.widthUpperSource i = q.widthUpperSource i then p.widthUpperSource i else none
  | .loop _ p,i => if p.widthUpperSource i = some i then some i else none

theorem Prog.widthUpperSource_sound (p : Prog k) (l : Fin k → ℕ) (i j : Fin k)
    (h : p.widthUpperSource i = some j) : p.lenBoundT l i ≤ l j := by
  induction p generalizing l i j with
  | prim p => exact p.widthUpperSource_sound l i j h
  | coin r =>
    simp only [widthUpperSource] at h
    split at h
    · contradiction
    · cases h; exact (Function.update_of_ne (by assumption) ..).le
  | seq p q hp hq =>
    cases e : q.widthUpperSource i with
    | none => simp [widthUpperSource,e] at h
    | some r => exact (hq _ i r e).trans (hp l r j (by simpa [widthUpperSource,e] using h))
  | ifBlank _ p q hp hq | ifBit _ p q hp hq =>
    simp only [widthUpperSource] at h
    split at h
    · rename_i eq
      exact max_le (hp l i j h) (hq l i j (eq.symm.trans h))
    · contradiction
  | loop r p ih =>
    simp only [widthUpperSource] at h
    split at h
    · rename_i eq
      cases h
      have bound (n : ℕ) : ((loopStepT r p)^[n] l) i ≤ l i := by
        induction n with
        | zero => exact le_rfl
        | succ n hn =>
          rw [Function.iterate_succ_apply',loopStepT]
          exact (ih _ i i eq).trans ((tailB_le _ _ i).trans hn)
      change (Finset.range (l r+1)).sup (fun n => ((loopStepT r p)^[n] l) i) ≤ l i
      exact Finset.sup_le fun n _ => bound n
    · contradiction

end SigabaNeo.Tape
