import MxxStd.Machines.Prog.FrameFamilyCost
import MxxStd.Machines.Prog.FamilyCost

namespace SigabaNeo.Tape.XProg
open SigabaNeo.Tape.Prog SigabaNeo

def clockDegree (a : ℕ) : {k : ℕ} → XProg k → ℕ
  | _, .prog p => a * p.tbD
  | _, .frame _ p => clockDegree a p
  | _, .loop _ p => a + max a (clockDegree a p)
  | _, .seq p q | _, .ifBit _ p q | _, .ifBlank _ p q => max (clockDegree a p) (clockDegree a q)

theorem stable_clock_degree {k a} (p : XProg k) (h : stable p = true) (m : ℕ → ℕ) (hm : PolyCost m a) :
    ∃ t : ℕ → ℕ, PolyCost t (clockDegree a p) ∧ ∀ n, Ph p (fun _ => m n) (t n) (fun _ => m n) := by
  induction p with
  | prog p =>
    refine ⟨fun n => p.tbC * (m n + 1)^p.tbD, by simpa only [clockDegree, Nat.zero_add, Nat.max_zero] using (PolyCost.const p.tbC).mul ((hm.add (PolyCost.const 1)).pow p.tbD), fun n l hl => ?_⟩
    exact ⟨((SigabaNeo.Tape.Prog.timeBoundT_mono p hl).trans (SigabaNeo.Tape.Prog.timeBoundT_const_le p _)).trans
      (SigabaNeo.Tape.Prog.timeBound_le p h _), Sym.lenBoundT_le_const p h hl⟩
  | frame e p ih =>
    obtain ⟨t,ht,h⟩ := ih h
    refine ⟨t,ht,fun n l hl => ?_⟩
    have hh := h n (fun i => l (e i)) (fun i => hl (e i))
    refine ⟨hh.1,fun i => ?_⟩
    change embedF e l _ i ≤ _
    rcases embedF_cases e l _ i with ⟨_,he⟩ | ⟨j,_,he⟩
    · exact he.trans_le (hl _)
    · exact he.trans_le (hh.2 j)
  | @loop j i p ih =>
    obtain ⟨t,ht,h⟩ := ih h
    refine ⟨fun n => m n * (2*m n+3+t n+1)+2, by simpa only [clockDegree, Nat.zero_add, Nat.max_zero] using
      (hm.mul (((((PolyCost.const 2).mul hm).add (PolyCost.const 3)).add ht).add (PolyCost.const 1))).add (PolyCost.const 2), fun n l hl => ?_⟩
    let cap : Fin j → ℕ := fun _ => m n
    have htail := tailB_le i cap
    have hh := h n _ htail
    refine ⟨(timeBoundT_loop_le_of_inv i p hl hh.2).trans ?_, lenBoundT_loop_le_of_inv i p hl hh.2⟩
    apply Nat.add_le_add_right
    apply Nat.mul_le_mul (hl i)
    simp only [SigabaNeo.Tape.Prog.roundTimeT]
    have := supB_const_le (k := j) (m n)
    dsimp [cap] at *
    omega
  | seq p q ip iq =>
    obtain ⟨hp,hq⟩ := Bool.and_eq_true_iff.mp h
    obtain ⟨t,ht,hp⟩ := ip hp
    obtain ⟨u,hu,hq⟩ := iq hq
    exact ⟨_,ht.add hu,fun n => (hp n).seq (hq n)⟩
  | ifBit i p q ip iq | ifBlank i p q ip iq =>
    obtain ⟨hp,hq⟩ := Bool.and_eq_true_iff.mp h
    obtain ⟨t,ht,hp⟩ := ip hp
    obtain ⟨u,hu,hq⟩ := iq hq
    refine ⟨fun n => max (t n) (u n)+1, by simpa only [clockDegree, Nat.max_zero] using (ht.max hu).add (PolyCost.const 1), fun n l hl =>
      ⟨Nat.add_le_add_right (max_le_max (hp n l hl).1 (hq n l hl).1) 1,
       fun i => max_le ((hp n l hl).2 i) ((hq n l hl).2 i)⟩⟩

def RunAt (d t : ℕ) {k} (p : ℕ → XProg k) : Prop :=
  ∀ m : ℕ → ℕ, PolyCost m d → ∃ time s : ℕ → ℕ, PolyCost time t ∧ PolyCost s d ∧
    ∀ n, Ph (p n) (fun _ => m n) (time n) (fun _ => s n)

theorem RunAt.seq {k d t} {p q : ℕ → XProg k} (hp : RunAt d t p) (hq : RunAt d t q) :
    RunAt d t (fun n => .seq (p n) (q n)) := by
  intro m hm
  obtain ⟨t,s,ht,hs,h⟩ := hp m hm
  obtain ⟨u,o,hu,ho,g⟩ := hq s hs
  exact ⟨_,_,by simpa only [Nat.max_self] using ht.add hu,ho,fun n => (h n).seq (g n)⟩

theorem RunAt.frame {k j d t} (e : Fin j ↪ Fin k) {p : ℕ → XProg j} (h : RunAt d t p) :
    RunAt d t (fun n => .frame e (p n)) := by
  intro m hm
  obtain ⟨t,s,ht,hs,h⟩ := h m hm
  refine ⟨_,_,ht,by simpa only [Nat.max_self] using hm.max hs,fun n l hl => ?_⟩
  have hh := h n (fun i => l (e i)) (fun i => hl (e i))
  refine ⟨hh.1,fun i => ?_⟩
  change embedF e l _ i ≤ _
  rcases embedF_cases e l _ i with ⟨_,he⟩ | ⟨j,_,he⟩
  · exact he.trans_le ((hl _).trans (le_max_left ..))
  · exact he.trans_le ((hh.2 j).trans (le_max_right ..))

theorem RunAt.stable {k d t} {p : XProg k} (h : stable p = true) (hd : clockDegree d p ≤ t) : RunAt d t (fun _ => p) := by
  intro m hm
  obtain ⟨t,ht,h⟩ := stable_clock_degree p h m hm
  exact ⟨t,m,ht.weaken hd,hm,h⟩

end SigabaNeo.Tape.XProg
