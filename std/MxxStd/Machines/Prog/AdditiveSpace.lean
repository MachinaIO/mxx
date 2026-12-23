import MxxStd.Machines.Prog.StraightSize
import MxxStd.Machines.Prog.Det

namespace SigabaNeo.Tape.Prog

/-- A program with an additive bound on workspace. Sequentially unrolling such
programs adds their charges, including when the unrolling length depends on the input
parameter. The degree controls the clock as a function of ambient tape capacity. -/
structure AdditiveSpace (p : Prog k) (charge degree : ℕ) : Prop where
  size : p.size ≤ charge
  space (L : ℕ) : p.lenBound L ≤ L + charge
  clock (L : ℕ) : p.timeBound L ≤ charge * (L + charge + 1)^degree

namespace AdditiveSpace

theorem mono (h : AdditiveSpace p A d) (hab : A ≤ B) (hde : d ≤ e) : AdditiveSpace p B e := by
  refine ⟨h.size.trans hab,fun L => (h.space L).trans (by omega),fun L => (h.clock L).trans ?_⟩
  exact Nat.mul_le_mul hab ((Nat.pow_le_pow_left (by omega : L+A+1 ≤ L+B+1) d).trans
    (Nat.pow_le_pow_right (by omega) hde))

theorem seq (h : AdditiveSpace p A d) (g : AdditiveSpace q B d) :
    AdditiveSpace (p.seq q) (A+B) d := by
  refine ⟨Nat.add_le_add h.size g.size,fun L => (g.space _).trans (by have := h.space L; omega),fun L => ?_⟩
  change p.timeBound L + q.timeBound (p.lenBound L) ≤ _
  rw [Nat.add_mul]
  apply Nat.add_le_add
  · exact (h.clock L).trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by omega) _))
  · apply (g.clock _).trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left _ _))
    have := h.space L; omega

theorem map {p : Prog k} (h : AdditiveSpace p A d) (u : Fin k → Fin j) :
    AdditiveSpace (Prog.map u p) A d := by
  refine ⟨?_,?_,?_⟩
  · simpa only [size_map] using h.size
  · simpa only [lenBound_map] using h.space
  · simpa only [timeBound_map] using h.clock

theorem straight (p : Prog k) (free : p.LoopFree) :
    AdditiveSpace p (60*p.pcount+5) 1 := by
  refine ⟨(size_le_pcount _ free).trans (Nat.le_add_right ..),
    fun L => (lenBound_le_pcount _ free L).trans (by omega),fun L => ?_⟩
  rw [pow_one]
  apply (timeBound_le_pcount _ free L).trans
  nlinarith only [Nat.zero_le (p.pcount*p.pcount), Nat.zero_le (L*p.pcount)]

theorem noGrow (p : Prog k) (free : p.NoGrow) :
    AdditiveSpace p (max p.size p.tbC) p.tbD := by
  refine ⟨Nat.le_max_left ..,fun L => by rw [lenBound_eq _ free]; omega,fun L => ?_⟩
  exact (timeBound_le p free L).trans (Nat.mul_le_mul (Nat.le_max_right ..) (Nat.pow_le_pow_left (by omega) _))

end AdditiveSpace

/-- One polynomial charge for every row index at each security parameter. -/
def IndexedCost {ι : ℕ → Type} (p : (n : ℕ) → ι n → Prog k) : Prop :=
  ∃ A a d, PolyCost A a ∧ ∀ n i, AdditiveSpace (p n i) (A n) d

namespace IndexedCost
variable {ι : ℕ → Type} {p q : (n : ℕ) → ι n → Prog k}

theorem straight {A : ℕ → ℕ} {a} (hA : PolyCost A a)
    (free : ∀ n i, (p n i).LoopFree) (count : ∀ n i, (p n i).pcount ≤ A n) : IndexedCost p := by
  refine ⟨_,_,1,((PolyCost.const 60).mul hA).add (PolyCost.const 5),fun n i => ?_⟩
  exact (AdditiveSpace.straight _ (free n i)).mono (by have := count n i; omega) le_rfl

theorem fixed (w : Prog k) (ng : w.NoGrow) : IndexedCost (fun n (_ : ι n) => w) :=
  ⟨_,_,_,PolyCost.const _,fun _ _ => AdditiveSpace.noGrow w ng⟩

theorem seq (h : IndexedCost p) (g : IndexedCost q) :
    IndexedCost (fun n i => (p n i).seq (q n i)) := by
  obtain ⟨A,a,d,ha,run⟩ := h
  obtain ⟨B,b,e,hb,run'⟩ := g
  exact ⟨_,_,max d e,ha.add hb,fun n i =>
    ((run n i).mono le_rfl (Nat.le_max_left ..)).seq ((run' n i).mono le_rfl (Nat.le_max_right ..))⟩

theorem map (u : Fin k → Fin j) (h : IndexedCost p) :
    IndexedCost (fun n i => Prog.map u (p n i)) := by
  obtain ⟨A,a,d,ha,run⟩ := h
  exact ⟨A,a,d,ha,fun n i => (run n i).map u⟩

theorem unroll (h : IndexedCost p) (xs : (n : ℕ) → List (ι n)) {b : ℕ}
    (length : PolyCost (fun n => (xs n).length) b) (last : Prog k) (ng : last.NoGrow) :
    IndexedCost (fun n (_ : Unit) => (xs n).foldr (fun i acc => (p n i).seq acc) last) := by
  obtain ⟨A,a,d,ha,run⟩ := h
  let C := max last.size last.tbC
  let D := max d last.tbD
  refine ⟨_,_,D,(length.mul ha).add (PolyCost.const C),fun n _ => ?_⟩
  have bound (is : List (ι n)) :
      AdditiveSpace (is.foldr (fun i acc => (p n i).seq acc) last) (is.length*A n+C) D := by
    induction is with
    | nil => simpa [C] using (AdditiveSpace.noGrow last ng).mono le_rfl (Nat.le_max_right d last.tbD)
    | cons i is ih =>
      simpa [Nat.succ_mul,Nat.add_left_comm,Nat.add_assoc,Nat.add_comm] using
        ((run n i).mono le_rfl (Nat.le_max_left d last.tbD)).seq ih
  exact bound (xs n)

end IndexedCost
end SigabaNeo.Tape.Prog
