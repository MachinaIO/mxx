import MxxStd.Machines.Prog.PackedDegree
import MxxStd.Machines.Prog.AppendWCost

namespace SigabaNeo.Tape.Prog
open SigabaNeo

/-- Each tape has its own polynomial degree. The constant can increase across a phase. -/
def FitsDegrees (g : Fin k → ℕ) (l : ℕ → Fin k → ℕ) : Prop :=
  ∀ j, PolyCost (fun n => l n j) (g j)

def DegreePhase (g : Fin k → ℕ) (d : ℕ) (p : Prog k) : Prop :=
  ∀ l, FitsDegrees g l → PolyCost (fun n => p.timeBoundT (l n)) d ∧
    FitsDegrees g (fun n => p.lenBoundT (l n))

theorem DegreePhase.seq {p q : Prog k} (a : DegreePhase g d p) (b : DegreePhase g d q) :
    DegreePhase g d (p.seq q) := by
  intro l hl
  obtain ⟨t,v⟩ := a l hl
  obtain ⟨u,w⟩ := b _ v
  exact ⟨by simpa only [timeBoundT_seq,Nat.max_self] using t.add u,w⟩

theorem DegreePhase.of_closed {m fuel s d} {p : Prog k} (ok : PackedDegree.closed m fuel s d p = true) :
    DegreePhase (fun j => PackedDegree.grade m s j.val) d p := by
  intro l hl
  obtain ⟨C,pos,fit⟩ := PackedDegree.common_input hl
  obtain ⟨f,hf,bound⟩ := PackedDegree.closed_bound ok C pos
  exact ⟨hf.mono fun n => (bound n _ (fit n)).1,fun j => ⟨C,fun n => (bound n _ (fit n)).2 j⟩⟩

theorem degree_transition {m fuel s v d} {p : Prog k} (ok : PackedDegree.between m fuel s v d p = true)
    {l : ℕ → Fin k → ℕ} (input : FitsDegrees (fun j => PackedDegree.grade m s j.val) l) :
    PolyCost (fun n => p.timeBoundT (l n)) d ∧
    FitsDegrees (fun j => PackedDegree.grade m v j.val) (fun n => p.lenBoundT (l n)) := by
  obtain ⟨C,pos,fit⟩ := PackedDegree.common_input input
  obtain ⟨f,hf,bound⟩ := PackedDegree.between_bound ok C pos
  exact ⟨hf.mono fun n => (bound n _ (fit n)).1,fun j => ⟨C,fun n => (bound n _ (fit n)).2 j⟩⟩

theorem FitsDegrees.write {m s v : ℕ} {l : ℕ → Fin k → ℕ} (i : Fin k) (small : v < 2^16)
    (fit : FitsDegrees (fun j => PackedDegree.grade m s j.val) l)
    (known : PolyCost (fun n => l n i) (min m v.log2)) :
    FitsDegrees (fun j => PackedDegree.grade m (PackedDegree.write s i.val v) j.val) l := by
  intro j
  simp only [PackedDegree.grade,PackedDegree.field_write _ _ _ _ small]
  by_cases eq : j = i
  · subst j; simpa using known
  · simpa only [PackedDegree.grade,ite_eq_right (fun e => eq (Fin.ext e))] using fit j

private theorem finiteSup {ι : Type*} (s : Finset ι) (f : ι → ℕ → ℕ) {d}
    (h : ∀ i, PolyCost (f i) d) : PolyCost (fun n => s.sup fun i => f i n) d := by
  choose c hc using h
  exact ⟨s.sup c,fun n => Finset.sup_le fun i hi =>
    (hc i n).trans (Nat.mul_le_mul_right _ (Finset.le_sup (f := c) hi))⟩

theorem FitsDegrees.peak {l : ℕ → Fin k → ℕ} (hl : FitsDegrees g l) (hd : ∀ i, g i ≤ d) :
    PolyCost (fun n => supB (l n)) d :=
  finiteSup Finset.univ (fun i n => l n i) fun i => (hl i).weaken (hd i)

/-- Appending may double the leading constant on the destination without changing its degree. -/
theorem DegreePhase.append {g : Fin k → ℕ} {o x a b : Fin k} {cap d : ℕ}
    (oa : o ≠ a) (ob : o ≠ b) (ab : a ≠ b) (xa : x ≠ a) (xb : x ≠ b)
    (dest : g x ≤ g o) (tmp : g x ≤ g a) (peak : ∀ j, g j ≤ cap) (cost : g x + cap ≤ d) :
    DegreePhase g d (appT o x a b) := by
  intro l hl
  let M n := 2*supB (l n)
  have room (n) : l n o + l n x ≤ M n := by
    simpa only [M,two_mul] using Nat.add_le_add (le_supB (l n) o) (le_supB (l n) x)
  have bound n := appT_bounds oa ob ab xa xb (l n) (fun j => (le_supB _ j).trans
    (Nat.le_mul_of_pos_left _ (by decide : 0 < 2))) (room n)
  have size : PolyCost M cap := by simpa only [M,Nat.zero_add] using (PolyCost.const 2).mul (hl.peak peak)
  have clock := (((PolyCost.const 4).mul (hl x)).add (PolyCost.const 6)).mul
    (((PolyCost.const 2).mul size).add (PolyCost.const 5))
  refine ⟨(clock.weaken (by simpa only [Nat.zero_add,Nat.max_zero] using cost)).mono
    (fun n => (bound n).1),fun j => ?_⟩
  by_cases e : j = o
  · subst j
    exact (((hl o).add ((hl x).weaken dest)).weaken (by simp)).mono fun n => by simpa using (bound n).2 o
  by_cases f : j = a
  · subst j
    exact ((hl x).weaken tmp).mono fun n => by simpa [e] using (bound n).2 a
  by_cases z : j = b
  · subst j
    exact ((PolyCost.const 0).weaken (Nat.zero_le _)).mono fun n => by simpa [e,f] using (bound n).2 b
  exact (hl j).mono fun n => by simpa [e,f,z] using (bound n).2 j

/-- A loop whose counter has degree zero executes a bounded number of rounds.
Each round may increase the constants in the tape lengths while preserving their degrees. -/
theorem DegreePhase.loop_bounded {p : Prog k} (i : Fin k) (hd : ∀ j, g j ≤ d)
    (body : DegreePhase g d p) {l : ℕ → Fin k → ℕ} (hl : FitsDegrees g l)
    (countCost : PolyCost (fun n => l n i) 0) :
    PolyCost (fun n => (Prog.loop i p).timeBoundT (l n)) d ∧
      FitsDegrees g (fun n => (Prog.loop i p).lenBoundT (l n)) := by
  obtain ⟨B,count'⟩ := countCost
  have count (n) : l n i ≤ B := by simpa using count' n
  let atRound (j n : ℕ) := (loopStepT i p)^[j] (l n)
  have tailFit {v : ℕ → Fin k → ℕ} (hv : FitsDegrees g v) :
      FitsDegrees g (fun n => tailB i (v n)) :=
    fun j => (hv j).mono fun n => tailB_le i (v n) j
  have valid (j) : FitsDegrees g (atRound j) := by
    induction j with
    | zero => exact hl
    | succ j ih =>
      simpa only [atRound,Function.iterate_succ_apply',loopStepT] using (body _ (tailFit ih)).2
  have rounds (j) : PolyCost (fun n => roundTimeT p.timeBoundT i (atRound j n)) d := by
    have overhead := ((PolyCost.const 2).mul ((valid j).peak hd)).add (PolyCost.const 3)
    simpa only [roundTimeT,Nat.zero_add,Nat.max_zero,Nat.max_self] using
      overhead.add (body _ (tailFit (valid j))).1
  let r n := (Finset.range (B+1)).sup fun j => roundTimeT p.timeBoundT i (atRound j n)
  have hr : PolyCost r d := finiteSup _ _ rounds
  refine ⟨?_,?_⟩
  · apply (((PolyCost.const B).mul (hr.add (PolyCost.const 1))).add (PolyCost.const 2) |>.weaken (by omega : _ ≤ d)).mono
    intro n
    exact (timeBoundT_loop_le i p _ (R := r n) (fun j hj => Finset.le_sup
      (f := fun j => roundTimeT p.timeBoundT i (atRound j n)) (Finset.mem_range.mpr (by have := count n; omega)))).trans
      (Nat.add_le_add_right (Nat.mul_le_mul_right _ (count n)) _)
  · intro t
    apply (finiteSup (Finset.range (B+1)) (fun j n => atRound j n t) (fun j => valid j t)).mono
    intro n
    exact Finset.sup_le fun j hj => Finset.le_sup (f := fun j => atRound j n t)
      (Finset.mem_range.mpr (lt_of_lt_of_le (Finset.mem_range.mp hj) (Nat.succ_le_succ (count n))))

theorem DegreePhase.loop_const {p : Prog k} (i : Fin k) (hi : g i = 0) (hd : ∀ j, g j ≤ d)
    (body : DegreePhase g d p) : DegreePhase g d (.loop i p) :=
  fun l hl => body.loop_bounded i hd hl (hi ▸ hl i)

/-- The compiler's loop output bounds every intermediate store. A separately proved space
certificate therefore bounds the clock of a growing loop even when a round can append data. -/
theorem loop_clock_of_output {g : Fin k → ℕ} (p : Prog k) (i : Fin k)
    {l : ℕ → Fin k → ℕ} {a b : ℕ} (count : PolyCost (fun n => l n i) a)
    (output : FitsDegrees g (fun n => (Prog.loop i p).lenBoundT (l n)))
    (peak : ∀ j, g j ≤ b)
    (round : ∀ v, FitsDegrees g v → PolyCost (fun n => p.timeBoundT (v n)) b) :
    PolyCost (fun n => (Prog.loop i p).timeBoundT (l n)) (a+b) := by
  let v n j := (loopStepT i p)^[j] (l n)
  let cost n j := roundTimeT p.timeBoundT i (v n j)
  have existsPeak n := Finset.exists_mem_eq_sup (Finset.range (l n i+1))
    (show (Finset.range (l n i+1)).Nonempty from ⟨0,Finset.mem_range.mpr (Nat.zero_lt_succ _)⟩) (cost n)
  choose j member high using existsPeak
  have fit : FitsDegrees g (fun n => v n (j n)) := fun r => (output r).mono fun n =>
    Finset.le_sup (f := fun s => v n s r) (member n)
  have cut : FitsDegrees g (fun n => tailB i (v n (j n))) :=
    fun r => (fit r).mono fun n => tailB_le _ _ r
  have body := round _ cut
  have fees := ((PolyCost.const 2).mul (fit.peak peak)).add (PolyCost.const 3)
  have hcost : PolyCost (fun n => cost n (j n)) b := by
    simpa only [cost,roundTimeT,Nat.zero_add,Nat.max_zero,Nat.max_self] using fees.add body
  apply (show PolyCost (fun n => l n i * (cost n (j n)+1)+2) (a+b) from by
    simpa only [Nat.max_zero] using (count.mul (hcost.add (PolyCost.const 1))).add (PolyCost.const 2)).mono
  intro n
  exact timeBoundT_loop_le i p _ fun idx hi =>
    (Finset.le_sup (f := cost n) (Finset.mem_range.mpr (Nat.lt_succ_of_lt hi))).trans_eq (high n)

end SigabaNeo.Tape.Prog
