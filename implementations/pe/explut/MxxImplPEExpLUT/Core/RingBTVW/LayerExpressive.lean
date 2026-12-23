import MxxImplPEExpLUT.Core.RingBTVW.LayerRegisters
import SigabaNeoStd.Machines.GatesSLPBound
import SigabaNeoStd.Machines.Prog.FrameIO

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices PE.BranchingProgram

private theorem wires_closed {ι W} (rp : RP ι W) (p : SLP ι) (m : Fin W → Wire ι)
    (hp : SLP.Closed p) (hm : ∀ i, SLP.Valid p (m i)) :
    let q := RP.toSLPAux rp (p, m)
    SLP.Closed q.1 ∧ ∀ i, SLP.Valid q.1 (q.2 i) := by
  induction rp generalizing p m with
  | nil => exact ⟨hp, hm⟩
  | cons ins rp ih =>
    have src (a : Src ι W) : SLP.Valid p (a.wire m) := by cases a <;> first | trivial | apply hm
    have h := SLP.good_addNand hp (src ins.a) (src ins.b)
    apply ih _ _ h.1
    intro i
    by_cases hi : i = ins.dst
    · subst i; rw [Function.update_self]; exact h.2.1
    · rw [Function.update_of_ne hi]; exact (hm i).ext h.2.2

theorem registerPredicate_closed {S n} (hS : 0 < S) (F : Growing.Program S n) :
    SLP.Closed (registerPredicate hS F).1 :=
  (wires_closed (registers hS F) [] (fun _ => .one) SLP.closed_nil (fun _ => trivial)).1

private theorem word_length {k} (p : SLP (Fin k)) (w : Wire (Fin k)) (hp : SLP.Closed p)
    (hw : SLP.Valid p w) :
    (unparse (predGates p w)).length ≤ (p.length+1)*(2*(k+p.length+1)+2) := by
  let gs := predGates p w
  have bound := bnd_predGates hp hw
  have elems (g) (hg : g ∈ gs) : g.1+g.2+2 ≤ 2*(k+p.length+1)+2 := by
    obtain ⟨hl,hr⟩ := bound g hg
    omega
  rw [length_unparse, ← length_predGates p w]
  change (gs.map _).sum ≤ gs.length * _
  generalize gs = l at elems ⊢
  induction l with
  | nil => simp
  | cons x xs ih =>
    have hx := elems x (by simp)
    have ht := ih fun g hg => elems g (List.mem_cons_of_mem _ hg)
    simpa only [List.map_cons, List.sum_cons, List.length_cons, Nat.add_mul, one_mul, Nat.add_comm] using Nat.add_le_add hx ht

def gateBound (S n : ℕ) := 5+n*(S*1020)
def predicateBound (S n : ℕ) := gateBound S n * (2*(8*n+gateBound S n)+2)

theorem predicateWord_bound {S n} (hS : 0 < S) (F : Growing.Program S n) :
    (predicateWord hS F).length ≤ predicateBound S n := by
  let rp := registers hS F
  let r := outputReg hS F
  have h := wires_closed rp [] (fun _ => .one) SLP.closed_nil (fun _ => trivial)
  have hg := SLP.good_notW h.1 (h.2 r)
  apply (word_length _ _ hg.1 hg.2.1).trans
  have hl : rp.length ≤ 3+n*(S*1020) := registers_bound hS F
  change ((SLP.notW (RP.pred rp r).1 _).1.length+1)*_ ≤ _
  simp only [SLP.length_notW, RP.length_pred, RP.length_toSLPAux, List.length_nil, Nat.zero_add]
  unfold predicateBound gateBound
  exact Nat.mul_le_mul (by omega) (by omega)

/-- The full tuple accepted by the public evaluator at index n. -/
def evalBound (S : ℕ) (hS : 0 < S) (n : ℕ) :=
  2*((PE.paramsWord (Growing.univ S hS n) (linearUseParams n)).length +
    predicateBound S n + 8*n)+3

theorem eval_input_fits {S n} (hS : 0 < S) (F : Growing.Program S n) (x : Growing.Attribute n) :
    (encodeTuple [PE.paramsWord (Growing.univ S hS n) (linearUseParams n), predicateWord hS F,
      Growing.encAttribute n x]).length ≤ evalBound S hS n := by
  simp only [Tape.Prog.encodeTuple_cons, Tape.Prog.encodeTuple_nil, List.length_append,
    Tape.Prog.length_frame, List.length_nil, evalBound]
  have := Growing.attribute_length x
  have := predicateWord_bound hS F
  omega

end AdvancedEncryption.RingBTVW.LayerProgram
