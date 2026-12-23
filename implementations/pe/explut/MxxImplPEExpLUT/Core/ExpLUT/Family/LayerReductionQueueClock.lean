import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyDecoderClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

namespace QueueClock

abbrev Widths := Fin 105 → ℕ
abbrev Fits (v : Widths) (M : ℕ) := ∀ i, v i ≤ M
abbrev Out (p : Code) := (compile p).lenBoundT
abbrev Time (p : Code) := (compile p).timeBoundT

/-- A monotone polynomial majorant. Composition is used when a nested loop
derives its counter from several template widths. -/
structure Majorant where
  eval : ℕ → ℕ
  mono : Monotone eval
  poly : ∀ {f : ℕ → ℕ} {a}, PolyCost f a → ∃ b, PolyCost (fun t => eval (f t)) b

namespace Majorant

def arg : Majorant := ⟨id,monotone_id,fun h => ⟨_,h⟩⟩
def lit (x : ℕ) : Majorant := ⟨fun _ => x,monotone_const,fun _ => ⟨_,PolyCost.const x⟩⟩
def add (p q : Majorant) : Majorant :=
  ⟨fun n => p.eval n+q.eval n,fun _ _ h => Nat.add_le_add (p.mono h) (q.mono h),fun h => by
    obtain ⟨_,a⟩ := p.poly h; obtain ⟨_,b⟩ := q.poly h; exact ⟨_,a.add b⟩⟩
def mul (p q : Majorant) : Majorant :=
  ⟨fun n => p.eval n*q.eval n,fun _ _ h => Nat.mul_le_mul (p.mono h) (q.mono h),fun h => by
    obtain ⟨_,a⟩ := p.poly h; obtain ⟨_,b⟩ := q.poly h; exact ⟨_,a.mul b⟩⟩
def pow (p : Majorant) (e : ℕ) : Majorant :=
  ⟨fun n => (p.eval n)^e,fun _ _ h => Nat.pow_le_pow_left (p.mono h) _,fun h => by
    obtain ⟨_,a⟩ := p.poly h; exact ⟨_,a.pow e⟩⟩
def comp (p q : Majorant) : Majorant :=
  ⟨fun n => p.eval (q.eval n),p.mono.comp q.mono,fun h => by obtain ⟨_,b⟩ := q.poly h; exact p.poly b⟩
end Majorant

open Majorant

/-- Tape growth per invocation is additive in the incoming queue width M.
Only the bounded operands described by I determine that increment. -/
def Rule (p : Code) (I : ℕ → Widths → Prop) (grow clock : Majorant) : Prop :=
  ∀ L M v, I L v → Fits v M →
    Time p v ≤ clock.eval (M+L) ∧ Fits (Out p v) (M+grow.eval L)

def Scan (p : Code) (I : ℕ → Widths → Prop) : Prop := ∃ g c, Rule p I g c

theorem Scan.stable (p : Code) (ng : (compile p).flat.NoGrow) (I) : Scan p I := by
  let q := (compile p).flat
  refine ⟨lit 0,(lit q.tbC).mul ((arg.add (lit 1)).pow q.tbD),?_⟩
  intro L M v _ fit
  obtain ⟨time,out⟩ := nongrowing_clock p q.tbD ng le_rfl v fit
  exact ⟨time.trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by omega : M+1 ≤ M+L+1) _)),out⟩

theorem Scan.append (dst src : Fin 64) : Scan (.app dst src) (fun L v => v (tR src) ≤ L) := by
  refine ⟨arg,(((lit 4).mul arg).add (lit 6)).mul (((lit 2).mul arg).add (lit 5)),?_⟩
  intro L M v small fit
  obtain ⟨time,out,_⟩ := append_register_clock dst src v
    (fun i => (fit i).trans (Nat.le_add_right M L)) (Nat.add_le_add (fit _) small)
  exact ⟨time.trans (Nat.mul_le_mul_right _ (Nat.add_le_add_right
    (Nat.mul_le_mul_left 4 (small.trans (Nat.le_add_left ..))) _)),out⟩

theorem Scan.seq {p q : Code} {I J : ℕ → Widths → Prop}
    (hp : Scan p I) (hq : Scan q J) (next : Majorant)
    (handoff : ∀ L v, I L v → J (next.eval L) (Out p v)) : Scan (.seq p q) I := by
  obtain ⟨a,b,hp⟩ := hp
  obtain ⟨c,d,hq⟩ := hq
  refine ⟨a.add (c.comp next),b.add (d.comp ((arg.add a).add next)),?_⟩
  intro L M v iv fit
  obtain ⟨ta,x⟩ := hp L M v iv fit
  obtain ⟨tb,y⟩ := hq _ _ _ (handoff L v iv) x
  exact ⟨Nat.add_le_add ta (tb.trans (d.mono (Nat.add_le_add
    (Nat.add_le_add (Nat.le_add_right ..) (a.mono (Nat.le_add_left ..))) (next.mono (Nat.le_add_left ..))))),
    fun i => (y i).trans_eq (Nat.add_assoc ..)⟩

def repeatTime (count g c : Majorant) :=
  let cap := arg.add (count.mul g)
  let round := (((lit 2).mul cap).add (lit 3)).add (c.comp (cap.add arg))
  (count.mul (round.add (lit 1))).add (lit 2)

/-- The loop may run a polynomial number of rounds. Width is charged once
per round, so a long queue never multiplies the size of its own next update. -/
theorem Rule.rep {p : Code} {I : ℕ → Widths → Prop} {g c : Majorant} (cnt : Fin 64) (data : Rule p I g c)
    (count : Majorant) (iterations : ∀ L v, I L v → v (tR cnt) ≤ count.eval L)
    (down : ∀ L (x y : Widths), y ≤ x → I L x → I L y)
    (inv : ∀ L v, I L v → I L (Out p v)) :
    Rule (.rep cnt p) I (count.mul g) (repeatTime count g c) := by
  let growth := count.mul g
  let cap := arg.add growth
  let round := (((lit 2).mul cap).add (lit 3)).add (c.comp (cap.add arg))
  intro L M v hv fit
  let n := v (tR cnt)
  let step := XProg.loopStepT (tR cnt) (compile p)
  have countLe := iterations L v hv
  have state (j : ℕ) : Fits (step^[j] v) (M+j*g.eval L) ∧ I L (step^[j] v) := by
    induction j with
    | zero => exact ⟨by simpa using fit,hv⟩
    | succ j ih =>
      let u := step^[j] v
      let y := tailB (tR cnt) u
      have hy := down L u y (tailB_le (tR cnt) u) ih.2
      have bounded := (data L _ y hy (fun i => (tailB_le _ u i).trans (ih.1 i))).2
      rw [Function.iterate_succ_apply']
      exact ⟨fun i => (bounded i).trans_eq (by rw [Nat.succ_mul,Nat.add_assoc]), inv L y hy⟩
  have limit (j) (hj : j ≤ n) : Fits (step^[j] v) (M+growth.eval L) :=
    fun i => ((state j).1 i).trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ (hj.trans countLe)) _)
  have ambient : M+growth.eval L ≤ cap.eval (M+L) :=
    Nat.add_le_add (Nat.le_add_right ..) (growth.mono (Nat.le_add_left ..))
  refine ⟨?_,Tape.iterSupT_le (g := step) limit⟩
  apply (XProg.timeBoundT_loop_le (tR cnt) (compile p) v (R := round.eval (M+L)) _).trans
    (Nat.add_le_add_right (Nat.mul_le_mul_right _ (countLe.trans (count.mono (Nat.le_add_left ..)))) _)
  intro j hj
  let u := step^[j] v
  let y := tailB (tR cnt) u
  have ub i := (limit j hj.le i).trans ambient
  have hy := down L u y (tailB_le (tR cnt) u) (state j).2
  have time := (data L _ y hy (fun i => (tailB_le _ u i).trans (ub i))).1
  exact Nat.add_le_add (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (Tape.Prog.supB_le_of ub)) _)
    (time.trans (c.mono (Nat.add_le_add_left (Nat.le_add_left ..) _)))

theorem Scan.rep {p : Code} {I : ℕ → Widths → Prop} (cnt : Fin 64) (hp : Scan p I)
    (count : Majorant) (iterations : ∀ L v, I L v → v (tR cnt) ≤ count.eval L)
    (down : ∀ L (x y : Widths), y ≤ x → I L x → I L y)
    (inv : ∀ L v, I L v → I L (Out p v)) : Scan (.rep cnt p) I := by
  obtain ⟨g,c,data⟩ := hp
  exact ⟨_,_,data.rep cnt count iterations down inv⟩

theorem Scan.resources {p : Code} {I} (hp : Scan p I) {l : ℕ → Widths} {limit : ℕ → ℕ} {a b : ℕ}
    (fit : PolyCost (fun t => supB (l t)) a) (small : PolyCost limit b) (iv : ∀ t, I (limit t) (l t)) :
    ∃ d w, PolyCost (fun t => Time p (l t)) d ∧ PolyCost (fun t => supB (Out p (l t))) w := by
  obtain ⟨g,c,data⟩ := hp
  obtain ⟨_,clock⟩ := c.poly (fit.add small)
  obtain ⟨_,grow⟩ := g.poly small
  have h t := data _ _ _ (iv t) (le_supB (l t))
  exact ⟨_,_,clock.mono fun t => (h t).1,(fit.add grow).mono fun t => Finset.sup_le fun i _ => (h t).2 i⟩

abbrev Small (ports : List (Fin 105)) (L : ℕ) (v : Widths) :=
  ∀ i ∈ ports, v i ≤ L

structure Certificate (p : Code) where
  ports : List (Fin 105)
  scan : Scan p (Small ports)

namespace Certificate

def stable (p : Code) (ng : (compile p).flat.NoGrow) : Certificate p :=
  ⟨[],Scan.stable p ng _⟩

def append (dst src : Fin 64) : Certificate (.app dst src) := by
  refine ⟨[tR src],?_⟩
  obtain ⟨g,c,h⟩ := Scan.append dst src
  exact ⟨g,c,fun L M v hv => h L M v (hv _ (List.mem_cons_self ..))⟩

private def vmReg (i : Fin 105) : Fin 64 := ⟨i.val-41, by have := i.isLt; omega⟩

def source (p : Code) (i : Fin 105) :=
  if i = 37 ∨ (41 ≤ i.val ∧ p.writes (vmReg i) = false) then some i
  else (compile p).flat.widthUpperSource i

theorem source_le (p : Code) (i j : Fin 105) (h : source p i = some j) (v : Widths) :
    Out p v i ≤ v j := by
  unfold source at h
  split at h
  · rename_i fast
    cases h
    rcases fast with h | ⟨lo,keep⟩
    · subst i; exact (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word p) v).le
    · have eq : tR (vmReg i) = i := Fin.ext (by change 41+(i.val-41) = i.val; omega)
      exact eq ▸ (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ keep) v).le
  · rw [show Out p v = (compile p).flat.lenBoundT v from (XProg.lenBoundT_flat ..).symm]
    exact Tape.Prog.widthUpperSource_sound _ _ _ _ h

/-- Trace the right segment's bounded operands back through the left segment.
The test checks that every requested width has an exact source. -/
def seq {p q : Code} (a : Certificate p) (b : Certificate q)
    (traces : b.ports.all (fun i => (source p i).isSome) = true) : Certificate (.seq p q) := by
  let deps := a.ports ++ b.ports.filterMap (source p)
  refine ⟨deps,?_⟩
  have widen : Scan p (Small deps) := by
    obtain ⟨g,c,rule⟩ := a.scan
    exact ⟨g,c,fun L M v h => rule L M v (fun i hi => h i (List.mem_append_left _ hi))⟩
  apply widen.seq b.scan arg
  intro L v hv i hi
  obtain ⟨j,e⟩ := Option.isSome_iff_exists.mp ((List.all_eq_true.mp traces) i hi)
  exact (source_le p _ _ e v).trans
    (hv j (List.mem_append_right _ (List.mem_filterMap.mpr ⟨i,hi,e⟩)))

/-- A bounded operand retains its original width in every round. The loop
counter limits the number of additions to the ambient width. -/
def rep (cnt : Fin 64) {p : Code} (a : Certificate p)
    (keeps : (tR cnt :: a.ports).all (fun i => source p i == some i) = true) :
    Certificate (.rep cnt p) := by
  let deps := tR cnt :: a.ports
  have widen : Scan p (Small deps) := by
    obtain ⟨g,c,rule⟩ := a.scan
    exact ⟨g,c,fun L M v h => rule L M v (fun i hi => h i (List.mem_cons_of_mem _ hi))⟩
  refine ⟨deps,widen.rep cnt arg (fun _ _ h => h _ (List.mem_cons_self ..))
    (fun _ _ _ down small i hi => (down i).trans (small i hi)) ?_⟩
  intro L v h i hi
  exact (source_le p _ _ (beq_iff_eq.mp ((List.all_eq_true.mp keeps) i hi)) v).trans (h i hi)

def branch (r : Fin 64) {p q : Code} (a : Certificate p) (b : Certificate q) :
    Certificate (.ifb r p q) := by
  refine ⟨a.ports ++ b.ports,?_⟩
  obtain ⟨g,c,left⟩ := a.scan
  obtain ⟨h,d,right⟩ := b.scan
  refine ⟨g.add h,(c.add d).add (lit 1),?_⟩
  intro L M v small fit
  obtain ⟨tp,op⟩ := left L M v (fun i hi => small i (List.mem_append_left _ hi)) fit
  obtain ⟨tq,oq⟩ := right L M v (fun i hi => small i (List.mem_append_right _ hi)) fit
  exact ⟨Nat.add_le_add_right (max_le (tp.trans (Nat.le_add_right ..)) (tq.trans (Nat.le_add_left ..))) 1,
    fun i => max_le ((op i).trans (Nat.add_le_add_left (Nat.le_add_right ..) _))
      ((oq i).trans (Nat.add_le_add_left (Nat.le_add_left ..) _))⟩

/-- Fixed-width loops may double a template each round. Their ambient
queues still grow only by the per-round increment from the certificate. -/
theorem boundedRounds (cnt : Fin 64) {p : Code} (a : Certificate p) (rounds : ℕ)
    (advance : ∀ L v, Small a.ports L v → Small a.ports (2*L) (Out p v)) :
    Scan (.rep cnt p) (fun L v => Small a.ports L v ∧ v (tR cnt) ≤ rounds) := by
  obtain ⟨g,c,work⟩ := a.scan
  let scale := (lit (2^rounds)).mul arg
  let growth := (lit rounds).mul (g.comp scale)
  let cap := arg.add growth
  let one := (((lit 2).mul cap).add (lit 3)).add (c.comp (cap.add scale))
  refine ⟨growth,((lit rounds).mul (one.add (lit 1))).add (lit 2),?_⟩
  intro L M v hv fit
  let step := XProg.loopStepT (tR cnt) (compile p)
  let R := g.eval (scale.eval L)
  have limit (j : ℕ) (hj : j ≤ rounds) : 2^j*L ≤ scale.eval L :=
    Nat.mul_le_mul_right L (Nat.pow_le_pow_right (by decide) hj)
  have state (j : ℕ) (hj : j ≤ rounds) :
      Fits (step^[j] v) (M+j*R) ∧ Small a.ports (2^j*L) (step^[j] v) := by
    induction j with
    | zero => simpa using And.intro fit hv.1
    | succ j ih =>
      let u := step^[j] v
      let y := tailB (tR cnt) u
      obtain ⟨uFit,uSmall⟩ := ih (by omega)
      have ySmall : Small a.ports (2^j*L) y := fun i hi => (tailB_le _ u i).trans (uSmall i hi)
      have h := (work _ _ y ySmall (fun i => (tailB_le _ u i).trans (uFit i))).2
      rw [Function.iterate_succ_apply']
      constructor
      · intro i
        exact (h i).trans ((Nat.add_le_add_left (g.mono (limit j (by omega))) _).trans_eq
          (by change M+j*R+R = M+(j+1)*R; ring))
      · have eq : 2*(2^j*L) = 2^(j+1)*L := by rw [pow_succ]; ring
        exact eq ▸ advance _ y ySmall
  have ambient : M+growth.eval L ≤ cap.eval (M+L) :=
    Nat.add_le_add (Nat.le_add_right ..) (growth.mono (Nat.le_add_left ..))
  have fitAt (j) (hj : j ≤ v (tR cnt)) : Fits (step^[j] v) (M+growth.eval L) :=
    fun i => ((state j (hj.trans hv.2)).1 i).trans (Nat.add_le_add_left (Nat.mul_le_mul_right R (hj.trans hv.2)) _)
  refine ⟨?_,Tape.iterSupT_le (g := step) fitAt⟩
  apply (XProg.timeBoundT_loop_le (tR cnt) (compile p) v (R := one.eval (M+L)) _).trans
    (Nat.add_le_add_right (Nat.mul_le_mul_right _ hv.2) _)
  intro j hj
  let u := step^[j] v
  have ub i := (fitAt j hj.le i).trans ambient
  have small := (state j (hj.le.trans hv.2)).2
  have time := (work (2^j*L) _ (tailB (tR cnt) u)
    (fun i hi => (tailB_le _ u i).trans (small i hi)) (fun i => (tailB_le _ u i).trans (ub i))).1
  exact Nat.add_le_add (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (Tape.Prog.supB_le_of ub)) _)
    (time.trans (c.mono (Nat.add_le_add_left ((limit j (hj.le.trans hv.2)).trans
      (scale.mono (Nat.le_add_left ..))) _)))

theorem resources {p : Code} (cert : Certificate p) (l : ℕ → Widths) {a : ℕ}
    (input : PolyCost (fun t => supB (l t)) a) :
    ∃ d w, PolyCost (fun t => Time p (l t)) d ∧ PolyCost (fun t => supB (Out p (l t))) w :=
  cert.scan.resources input input (fun t i _ => le_supB (l t) i)

end Certificate

end QueueClock
end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
