import CslibFrontier.Foundations.Data.Nat.PolynomialBound.Closure
import MxxStd.Machines.Prog.PhaseB
import MxxStd.Machines.Prog.UBP

/-! Polynomial closure rules for the actual per-tape time and length bounds. -/
namespace SigabaNeo.Tape.XProg

open Cslib

/-- Every program in the family maps polynomial tape lengths to polynomial clocks and lengths. -/
def PolyRun {k} (p : ℕ → XProg k) : Prop :=
  ∀ M : ℕ → ℕ, PolynomiallyBounded M →
    ∃ t s : ℕ → ℕ, PolynomiallyBounded t ∧ PolynomiallyBounded s ∧ ∀ n, Ph (p n) (fun _ => M n) (t n) (fun _ => s n)

theorem PolyRun.seq {k} {p q : ℕ → XProg k} (hp : PolyRun p) (hq : PolyRun q) :
    PolyRun (fun n => .seq (p n) (q n)) := by
  intro m hm
  obtain ⟨t,s,ht,hs,h⟩ := hp m hm
  obtain ⟨u,o,hu,ho,g⟩ := hq s hs
  exact ⟨_,_,ht.add hu,ho,fun n => (h n).seq (g n)⟩

theorem PolyRun.frame {k j} (e : Fin j ↪ Fin k) {p : ℕ → XProg j} (h : PolyRun p) :
    PolyRun (fun n => .frame e (p n)) := by
  intro m hm
  obtain ⟨t,s,ht,hs,h⟩ := h m hm
  refine ⟨_,_,ht,hm.max hs,fun n l hl => ?_⟩
  have hh := h n (fun i => l (e i)) (fun i => hl (e i))
  refine ⟨hh.1,fun i => ?_⟩
  change embedF e l _ i ≤ _
  rcases embedF_cases e l _ i with ⟨_,he⟩ | ⟨j,_,he⟩
  · exact he.trans_le ((hl _).trans (le_max_left ..))
  · exact he.trans_le ((hh.2 j).trans (le_max_right ..))

/-- A fixed framed program all of whose primitives preserve the maximum word length. -/
def stable : {k : ℕ} → XProg k → Bool
  | _, .prog p => p.noGrowB
  | _, .frame _ p | _, .loop _ p => stable p
  | _, .seq p q | _, .ifBit _ p q | _, .ifBlank _ p q => stable p && stable q

theorem stable_clock {k} (p : XProg k) (h : stable p = true) (m : ℕ → ℕ) (hm : PolynomiallyBounded m) :
    ∃ t : ℕ → ℕ, PolynomiallyBounded t ∧ ∀ n, Ph p (fun _ => m n) (t n) (fun _ => m n) := by
  induction p with
  | prog p =>
    refine ⟨fun n => p.tbC * (m n + 1)^p.tbD, by fun_prop, fun n l hl => ?_⟩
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
    refine ⟨fun n => m n * (2*m n+3+t n+1)+2, by fun_prop, fun n l hl => ?_⟩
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
    refine ⟨fun n => max (t n) (u n)+1, by fun_prop, fun n l hl =>
      ⟨Nat.add_le_add_right (max_le_max (hp n l hl).1 (hq n l hl).1) 1,
       fun i => max_le ((hp n l hl).2 i) ((hq n l hl).2 i)⟩⟩

theorem PolyRun.of_stable {k} {p : XProg k} (h : stable p = true) : PolyRun (fun _ => p) := by
  intro m hm
  obtain ⟨t,ht,h⟩ := stable_clock p h m hm
  exact ⟨t,m,ht,hm,h⟩

theorem PolyRun.primitive {k} (p : Prim k) : PolyRun (fun _ => prog (.prim p)) := by
  intro m hm
  exact ⟨_,_,(by fun_prop : PolynomiallyBounded (fun n => 2*(m n+1)+3)),hm.add (.const 1),fun n => Prog.ubp_prim p _⟩

theorem PolyRun.literal {k} (t c : Fin k) (hct : c ≠ t) {f : ℕ → ℕ} (hf : PolynomiallyBounded f) :
    PolyRun (fun n => natP t c (f n)) := by
  intro m hm
  let s n := max (m n) (f n)
  have hs : PolynomiallyBounded s := hm.max hf
  refine ⟨fun n => (2*f n+1)*(4*s n+12),s,by fun_prop,hs,fun n l hl => ?_⟩
  have large (i) : l i ≤ s n := (hl i).trans (le_max_left ..)
  have hn : f n ≤ s n := le_max_right ..
  obtain ⟨hlen,ht⟩ := natP_bounds hct (f n) l (s n) large hn
  refine ⟨ht,fun i => (hlen i).trans ?_⟩
  simp only [natB]; split_ifs <;> first | exact hn | exact max_le (large _) hn | exact large _

end SigabaNeo.Tape.XProg
