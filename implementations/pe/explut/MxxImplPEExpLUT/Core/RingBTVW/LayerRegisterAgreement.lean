import MxxImplPEExpLUT.Core.RingBTVW.LayerReadRegisters

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices PE.BranchingProgram

private theorem unary_head {W a b : ℕ} {xs ys : List Bool} (ha : a ≤ W) (hb : b ≤ W)
    (h : RP.unary W a ++ xs = RP.unary W b ++ ys) : a = b ∧ xs = ys := by
  have ht := congrArg (List.take W) h
  have hd := congrArg (List.drop W) h
  have takeHead (z : List Bool) (suffix : List Bool) (len : z.length = W) :
      (z ++ suffix).take W = z := len ▸ List.take_left
  have suffix (z : List Bool) (tail : List Bool) (len : z.length = W) :
      (z ++ tail).drop W = tail := len ▸ List.drop_left
  rw [takeHead _ _ (RP.length_unary ha),takeHead _ _ (RP.length_unary hb)] at ht
  rw [suffix _ _ (RP.length_unary ha),suffix _ _ (RP.length_unary hb)] at hd
  exact ⟨by simpa [RP.unary,List.count_replicate] using congrArg (List.count true) ht,hd⟩

private theorem source_wire {n a b} {s : Src (Fin n) a} {u : Src (Fin n) b}
    {v : Fin a → Wire (Fin n)} {w : Fin b → Wire (Fin n)}
    (h : s.slot = u.slot) (agree : ∀ i j, i.val = j.val → v i = w j) :
    s.wire v = u.wire w := by
  cases s <;> cases u <;> simp only [Src.slot,Src.wire] at *
  all_goals first | rfl | (apply congrArg Wire.input; apply Fin.ext; omega) | (apply agree; omega) | omega

private theorem unfold_agrees {n a b W} (ha : n+a ≤ W) (hb : n+b ≤ W)
    (p : RP (Fin n) a) (q : RP (Fin n) b) (len : p.length = q.length)
    (encoded : RP.rpW W p = RP.rpW W q) (initial : SLP (Fin n))
    (v : Fin a → Wire (Fin n)) (w : Fin b → Wire (Fin n))
    (agree : ∀ i j, i.val = j.val → v i = w j) :
    let left := RP.toSLPAux p (initial,v)
    let right := RP.toSLPAux q (initial,w)
    left.1 = right.1 ∧ ∀ i j, i.val = j.val → left.2 i = right.2 j := by
  induction p generalizing q initial v w with
  | nil => cases q with
    | nil => exact ⟨rfl,agree⟩
    | cons => simp at len
  | cons i p ih =>
    cases q with
    | nil => simp at len
    | cons j q =>
      simp only [RP.rpW_cons,List.append_assoc] at encoded
      have dstBound {r} (bound : n+r ≤ W) (i : Fin r) : RP.regSlot n i ≤ W := by
        unfold RP.regSlot; omega
      have srcBound {r} (bound : n+r ≤ W) (s : Src (Fin n) r) : s.slot ≤ W := by
        have := s.slot_lt; omega
      obtain ⟨dest,h⟩ := unary_head (dstBound ha i.dst) (dstBound hb j.dst) encoded
      obtain ⟨lhs,h⟩ := unary_head (srcBound ha i.a) (srcBound hb j.a) h
      obtain ⟨rhs,rest⟩ := unary_head (srcBound ha i.b) (srcBound hb j.b) h
      simp only [RP.toSLPAux,source_wire lhs agree,source_wire rhs agree]
      apply ih q (by simpa using len) rest
      intro x y xy
      simp only [RP.regSlot] at dest
      by_cases hx : x = i.dst
      · have hy : y = j.dst := Fin.ext (by subst x; omega)
        simp [hx,hy]
      · have hy : y ≠ j.dst := by intro eq; apply hx; apply Fin.ext; subst y; omega
        simp [Function.update_of_ne hx,Function.update_of_ne hy,agree x y xy]

/-- The public encoding of a compiled program reproduces its full homomorphic predicate. -/
theorem decoded_compiled {S t} (hS : 0 < S) (F : Growing.Program S (t+1)) :
    (RegisterExecution.decoded S (t+1) (predicateWord hS F)).predicate = registerPredicate hS F := by
  let a := RegisterExecution.decoded S (t+1) (predicateWord hS F)
  let b := RegisterExecution.compiled hS F
  have same : a.word = b.word := (KeyFront.registerWord_eq ..).symm.trans (KeyFront.registerWord_compiled hS F)
  have eq := unfold_agrees a.fits b.fits a.code b.code
    ((a.length_pos (by omega)).trans (b.length_pos (by omega)).symm)
    (List.cons.inj same).2 [] (fun _ => .one) (fun _ => .one) (by intros; rfl)
  have out : a.output.val = b.output.val := by
    change (3+(t+1)*(S*1020))-1 = (compile hS (t+1) F).1.length+1
    rw [compile_length]; omega
  exact Prod.ext eq.1 (eq.2 _ _ out)

end AdvancedEncryption.RingBTVW.LayerProgram
