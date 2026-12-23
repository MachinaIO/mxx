import MxxStd.Machines.Prog.StraightSize
import MxxStd.Machines.Prog.UBP
import MxxStd.Machines.Prog.Det
import MxxStd.Machines.Prog.FlatCertificates

namespace SigabaNeo.Tape.Prog

/-- Each loop preserves the scalar length bound and has time degree at most
`d+1`. Instructions between loops may extend the tapes. -/
def BoundedLoops {k : ℕ} : Prog k → ℕ → Prop
  | .seq p q, d | .ifBit _ p q, d | .ifBlank _ p q, d => BoundedLoops p d ∧ BoundedLoops q d
  | .loop i body, d => body.NoGrow ∧ (loop i body).tbD ≤ d+1
  | _, _ => True

theorem BoundedLoops.straight {k d : ℕ} {p : Prog k} (h : p.LoopFree) : p.BoundedLoops d := by
  induction p with
  | seq _ _ a b | ifBit _ _ _ a b | ifBlank _ _ _ a b => exact ⟨a h.1,b h.2⟩
  | loop => exact h.elim
  | prim | coin => trivial

theorem BoundedLoops.of_noGrow {k d : ℕ} (p : Prog k) (h : p.NoGrow) (degree : p.tbD ≤ d+1) :
    p.BoundedLoops d := by
  induction p with
  | seq _ _ a b | ifBit _ _ _ a b | ifBlank _ _ _ a b =>
    exact ⟨a (Bool.and_eq_true_iff.mp h).1 ((le_max_left ..).trans degree),
      b (Bool.and_eq_true_iff.mp h).2 ((le_max_right ..).trans degree)⟩
  | loop => exact ⟨h,degree⟩
  | prim | coin => trivial

theorem BoundedLoops.map {k j d : ℕ} (f : Fin k → Fin j) (p : Prog k) (h : p.BoundedLoops d) :
    (p.map f).BoundedLoops d := by
  induction p with
  | seq _ _ a b | ifBit _ _ _ a b | ifBlank _ _ _ a b => exact ⟨a h.1,b h.2⟩
  | loop i body =>
    exact ⟨h.1.map f,by simpa only [Prog.map,tbD,tbD_map] using h.2⟩
  | prim | coin => trivial

theorem BoundedLoops.weaken {k a b : ℕ} (p : Prog k) (h : p.BoundedLoops a) (le : a ≤ b) :
    p.BoundedLoops b := by
  induction p with
  | seq _ _ l r | ifBit _ _ _ l r | ifBlank _ _ _ l r => exact ⟨l h.1,r h.2⟩
  | loop => exact ⟨h.1,h.2.trans (Nat.succ_le_succ le)⟩
  | prim | coin => trivial

private theorem clockCoeff_le_size {k : ℕ} (p : Prog k) : p.tbC ≤ p.size := by
  induction p <;> simp only [tbC,size_prim,size_coin,size_loop,size_seq,size_ifBlank,size_ifBit] <;> omega

/-- The state table bounds the total growth outside loops. At the resulting
capacity, the loop degree bounds the cost of each compiled instruction. -/
theorem BoundedLoops.resources {k d : ℕ} (p : Prog k) (h : p.BoundedLoops d) (M : ℕ) :
    UBP p M (p.size*(2*(M+p.size)+5)^(d+1)) (M+p.size) := by
  have bound (q : Prog k) (hq : q.BoundedLoops d) (L C : ℕ) (room : L+q.size ≤ C) :
      q.timeBound L ≤ q.size*(2*C+5)^(d+1) ∧ q.lenBound L ≤ L+q.size := by
    have base : 2*C+5 ≤ (2*C+5)^(d+1) := Nat.le_self_pow (by omega) _
    induction q generalizing L with
    | prim op =>
      have pad : op.pad ≤ 1 := by cases op <;> simp [Prim.pad]
      have grow : op.grow ≤ 1 := by cases op <;> simp [Prim.grow]
      have one : 1 ≤ (prim op).size := by simp only [size_prim]; omega
      have big := Nat.le_mul_of_pos_left ((2*C+5)^(d+1)) one
      constructor
      · change 2*(L+op.pad)+3 ≤ _; omega
      · change L+op.grow ≤ _; omega
    | coin i =>
      have big := Nat.le_mul_of_pos_left ((2*C+5)^(d+1)) (by decide : 0 < 37)
      simp only [timeBound,lenBound,size_coin] at *; omega
    | seq p q ih jq =>
      simp only [size_seq] at room ⊢
      obtain ⟨a,b⟩ := ih hq.1 L (by omega)
      obtain ⟨c,e⟩ := jq hq.2 (p.lenBound L) (by omega)
      simp only [timeBound,lenBound,Nat.add_mul]; omega
    | ifBit i p q ih jq | ifBlank i p q ih jq =>
      simp only [size_ifBit,size_ifBlank] at room ⊢
      obtain ⟨a,b⟩ := ih hq.1 L (by omega)
      obtain ⟨c,e⟩ := jq hq.2 L (by omega)
      simp only [timeBound,lenBound,Nat.add_mul,Nat.one_mul]; omega
    | loop i body ih =>
      have ng : (loop i body).NoGrow := hq.1
      have pow : (L+1)^(loop i body).tbD ≤ (2*C+5)^(d+1) :=
        (Nat.pow_le_pow_left (by omega : L+1 ≤ 2*C+5) _).trans
          (Nat.pow_le_pow_right (by omega) hq.2)
      exact ⟨(timeBound_le _ ng _).trans (Nat.mul_le_mul (clockCoeff_le_size _) pow),
        (lenBound_eq _ ng L).le.trans (Nat.le_add_right ..)⟩
  obtain ⟨time,width⟩ := bound p h M (M+p.size) le_rfl
  exact (ubp_global p M).mono time width

/-- A family with bounded loop depth transports polynomial bounds through its
actual clock and output-width analyses, for arbitrary polynomial input widths. -/
theorem BoundedLoops.family {k d a b : ℕ} (p : ℕ → Prog k) (h : ∀ n, (p n).BoundedLoops d)
    (states : PolyCost (fun n => (p n).size) a) (l : ℕ → Fin k → ℕ)
    (input : PolyCost (fun n => supB (l n)) b) :
    PolyCost (fun n => (p n).timeBoundT (l n)) (a+max b a*(d+1)) ∧
    PolyCost (fun n => supB ((p n).lenBoundT (l n))) (max b a) := by
  let width := input.add states
  let time := states.mul ((((PolyCost.const 2).mul width).add (PolyCost.const 5)).pow (d+1))
  have cert n := (h n).resources _ _ (l n) (le_supB _)
  exact ⟨by simpa using time.mono (f := fun n => (p n).timeBoundT (l n)) (fun n => (cert n).1),
    width.mono fun n => Finset.sup_le fun i _ => (cert n).2 i⟩

end SigabaNeo.Tape.Prog


namespace SigabaNeo.Tape.XProg

theorem flat_state_count {k : ℕ} (p : XProg k) : p.flat.size = p.size := by
  induction p <;> simp_all [flat,XProg.size,Prog.size_map]

theorem boundedLoop_resources {k d a b : ℕ} (p : ℕ → XProg k) (h : ∀ n, (p n).flat.BoundedLoops d)
    (states : PolyCost (fun n => (p n).size) a) (l : ℕ → Fin k → ℕ)
    (input : PolyCost (fun n => supB (l n)) b) :
    PolyCost (fun n => (p n).timeBoundT (l n)) (a+max b a*(d+1)) ∧
      PolyCost (fun n => supB ((p n).lenBoundT (l n))) (max b a) := by
  have flatSize : PolyCost (fun n => (p n).flat.size) a := by simpa only [flat_state_count] using states
  obtain ⟨time,width⟩ := Prog.BoundedLoops.family _ h flatSize l input
  exact ⟨time.mono fun n => timeBoundT_le_flat ..,by simpa only [lenBoundT_flat] using width⟩

end SigabaNeo.Tape.XProg
