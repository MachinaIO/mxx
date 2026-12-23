import MxxStd.Machines.Prog.FrameMatch
import MxxStd.Machines.Prog.Work

/-! # A quartic path through the first-match program

With `n` copies of `[true]` in the first tuple and `n` empty frames in the second
there is no match. Each comparison consumes a copy of the entire remaining
first tuple, including the part beyond the first mismatch.
-/

namespace SigabaNeo.Tape.Prog
open Turing
open scoped SigabaNeo.Tape.Prog

private theorem work_cons {k : ℕ} {i : Fin k} {p : Prog k} (hp : p.Preserves i)
    (s : Store k) (b : Bool) (w : List Bool) :
    let a := Function.update s i w
    work 0 p a + work 0 (loop i p) (p.run a) ≤
      work 0 (loop i p) (Function.update s i (b::w)) := by
  have e : tailAt i (Function.update s i (b::w)) = Function.update s i w := by
    simp [tailAt]
  dsimp only
  simp only [work, run_preserved hp, Function.update_self, List.length_cons, tally, e]
  omega

private theorem compare_work (s : Store 8) : (s 0).length^2 ≤ 2 * work 0 cmpP s := by
  have h := work_square 0 (p := cmpBody) (i := 2) (preserves_of_preservesB (by decide))
    ((cp 2 0 : Prog 8).run s)
  rw [show (cp 2 0 : Prog 8).run s 2 = s 0 from rfl] at h
  rw [cmpP, work_seq, work_seq]
  exact h.trans (Nat.mul_le_mul_left _ ((Nat.le_add_right ..).trans (Nat.le_add_left ..)))

private theorem inner_work (s : Store 15) (hs : s 3 = []) :
    (s 0).length^2 ≤ 2 * work 0 innerBody s := by
  let a := (cp 7 1 : Prog 15).run ((cp 6 0 : Prog 15).run s)
  have h := (compare_work (a ∘ cmpU)).trans (Nat.mul_le_mul_left _
    (work_map (u := cmpU) (by decide) cmpP a (.inl rfl)))
  rw [show (a ∘ cmpU) 0 = s 0 from rfl] at h
  rw [innerBody, work, ite_eq_left hs, work_seq, work_seq, work_seq]
  exact h.trans (Nat.mul_le_mul_left _ ((Nat.le_add_right ..).trans
    ((Nat.le_add_left ..).trans (Nat.le_add_left ..))))

private def first (n : ℕ) := List.replicate n [true]
private def second (n : ℕ) := List.replicate n ([] : List Bool)

private theorem first_len (n : ℕ) : n ≤ (encodeTuple (first n)).length := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [show first (n+1) = [true] :: first n from List.replicate_succ,
      encodeTuple_cons, List.length_append, length_frame]
    omega

private theorem inner_work_all (s : Store 15) (hs : InnerReady s)
    {r : List Bool} (hb : s 1 = MultiTapeTM.frame [] ++ r)
    (n : ℕ) (w c : List Bool) (hw : w.length = n) :
    n^3 ≤ 6 * work 0 innerP (Function.update (innerG s (first n,c,false)) 5 w) := by
  induction n generalizing w c with
  | zero => simp
  | succ n ih =>
    cases w with
    | nil => simp at hw
    | cons b w =>
      let a := (first (n+1),c,false)
      let t := Function.update (innerG s a) 5 w
      have h := work_cons (i := 5) (p := innerBody) (preserves_of_preservesB (by decide))
        (innerG s a) b w
      have hc := inner_work t rfl
      rw [show t 0 = encodeTuple (first (n+1)) from rfl] at hc
      have hl := (Nat.pow_le_pow_left (first_len (n+1)) 2).trans hc
      have e : innerStep (s 1) a = (first n,inc c,false) := by
        simp only [a,innerStep,hb,show first (n+1) = [true] :: first n from List.replicate_succ,
          encodeTuple_cons,cmpRes_frame]
        simp
      dsimp only at h
      rw [run_innerBody s hs, e] at h
      specialize ih w (inc c) (by simpa using hw)
      change (n+1)^3 ≤ 6 * work 0 (loop 5 innerBody) (Function.update (innerG s a) 5 (b::w))
      unfold innerP at ih
      unfold t at hl
      nlinarith

private theorem inner_lower (s : Store 15) (hs : InnerReady s) {r : List Bool}
    (hb : s 1 = MultiTapeTM.frame [] ++ r) (n : ℕ)
    (h0 : s 0 = encodeTuple (first n)) (h3 : s 3 = []) (h5 : (s 5).length = n) :
    n^3 ≤ 6 * work 0 innerP s := by
  have h := inner_work_all s hs hb n (s 5) (s 2) h5
  have e : Function.update (innerG s (first n,s 2,false)) 5 (s 5) = s := by
    funext t
    simp [innerG,flagW,Function.update_apply]
    split_ifs <;> first | subst t; simp [h0,h3] | rfl
  rwa [e] at h

private theorem outer_work (s : Store 21) (hs : OuterReady s) {r : List Bool}
    (hb : s 1 = MultiTapeTM.frame [] ++ r) (n : ℕ) (h15 : s 15 = encodeTuple (first n))
    (h17 : s 17 = []) (h20 : (s 20).length = n) : n^3 ≤ 6 * work 0 outerBody s := by
  let a := (cp 5 20 : Prog 21).run ((cp 2 18).run ((cp 0 15).run s))
  have ha : InnerReady (a ∘ innerU) := by
    obtain ⟨_,_,h4,_,h6,h7,h8,h9,h10,h11,h12,h13,h14⟩ := hs
    exact ⟨h4,h6,h7,h8,h9,h10,h11,h12,h13,h14⟩
  have h := (inner_lower (a ∘ innerU) ha hb n h15 hs.2.1 h20).trans
    (Nat.mul_le_mul_left _ (work_map (u := innerU) (Fin.castLE_injective _) innerP a (.inl rfl)))
  rw [outerBody,work,ite_eq_left h17,work_seq,work_seq,work_seq,work_seq]
  exact h.trans (Nat.mul_le_mul_left _ ((Nat.le_add_right ..).trans
    ((Nat.le_add_left ..).trans ((Nat.le_add_left ..).trans (Nat.le_add_left ..)))))

private theorem miss (r : List Bool) (n : ℕ) (c : List Bool) :
    ((innerStep (MultiTapeTM.frame [] ++ r))^[n] (first n,c,false)).2.2 = false := by
  have h := iterate_innerStep [] r (first n) c
  rw [show (first n).length = n from List.length_replicate] at h
  rw [h]
  clear h
  induction n generalizing c with
  | zero => rfl
  | succ n ih =>
    rw [show first (n+1) = [true] :: first n from List.replicate_succ, innerF, ite_eq_right (by decide)]
    exact ih _

private theorem outer_work_all (s : Store 21) (hs : OuterReady s) (n : ℕ)
    (h15 : s 15 = encodeTuple (first n)) (h20 : (s 20).length = n)
    (m : ℕ) (w c : List Bool) (ys : List (List Bool)) (hw : w.length = m) :
    m*n^3 ≤ 6 * work 0 outerP (Function.update (outerG s (second m,ys,false,c)) 19 w) := by
  induction m generalizing w c ys with
  | zero => simp
  | succ m ih =>
    cases w with
    | nil => simp at hw
    | cons b w =>
      let a := (second (m+1),ys,false,c)
      let t := Function.update (outerG s a) 19 w
      let r := encodeTuple (second m)
      have hb : t 1 = MultiTapeTM.frame [] ++ r := by
        change encodeTuple (second (m+1)) = _
        rw [show second (m+1) = [] :: second m from List.replicate_succ]
        rfl
      have ht : OuterReady t := by
        obtain ⟨e0,e3,e4,e5,e6,e7,e8,e9,e10,e11,e12,e13,e14⟩ := hs
        exact ⟨e0,e3,e4,e5,e6,e7,e8,e9,e10,e11,e12,e13,e14⟩
      have hl := outer_work t ht hb n h15 rfl h20
      have h := work_cons (i := 19) (p := outerBody) (preserves_of_preservesB (by decide))
        (outerG s a) b w
      let c' := ((innerStep (MultiTapeTM.frame [] ++ r))^[n] (first n,s 18,false)).2.1
      have e : outerStep (first n) (s 18) (s 20).length a = (second m,ys.tail,false,c') := by
        rw [h20]
        simp only [outerStep,a,Bool.false_eq_true,↓reduceIte]
        rw [show second (m+1) = [] :: second m from List.replicate_succ, encodeTuple_cons,
          miss,ite_eq_right (by decide)]
        rfl
      dsimp only at h
      rw [run_outerBody s hs _ h15,e] at h
      specialize ih w c' ys.tail (by simpa using hw)
      rw [Nat.succ_mul, Nat.add_comm]
      exact (Nat.add_le_add hl ih).trans ((Nat.left_distrib ..).symm.le.trans
        (Nat.mul_le_mul_left _ h))

private theorem outer_lower (s : Store 21) (hs : OuterReady s) (n : ℕ)
    (h15 : s 15 = encodeTuple (first n)) (h20 : (s 20).length = n)
    (h19 : (s 19).length = n) (h1 : s 1 = encodeTuple (second n))
    (ys : List (List Bool)) (h16 : s 16 = encodeTuple ys) (h17 : s 17 = []) :
    n^4 ≤ 6 * work 0 outerP s := by
  have e : Function.update (outerG s (second n,ys,false,s 2)) 19 (s 19) = s := by
    funext t
    simp only [outerG, flagW, Bool.false_eq_true, ↓reduceIte, Function.update_apply]
    fin_cases t <;> simp [h1,h16,h17]
  rw [show n^4 = n*n^3 by ring]
  have h := outer_work_all s hs n h15 h20 n (s 19) (s 2) ys h19
  rwa [e] at h

/-- A full double scan on two disjoint tuples. -/
theorem pair_work (n : ℕ) (p : List Bool) (hp : p.length = n) (ys : List (List Bool)) :
    n^4 ≤ 6 * work 0 pairP (pairStore
      (encodeTuple [p,encodeTuple (List.replicate n [true])])
      (encodeTuple (List.replicate n [])) (encodeTuple ys)) := by
  let s := pairStore (encodeTuple [p,encodeTuple (first n)])
    (encodeTuple (second n)) (encodeTuple ys)
  let a := (pairRead ⨾ pairSetup).run s
  have he := run_pairRead_setup p (encodeTuple (first n)) (encodeTuple (second n)) (encodeTuple ys)
  have h : n^4 ≤ 6 * work 0 outerP (a ∘ pairU) := by
    unfold a s
    rw [he]
    refine outer_lower _ ?_ n rfl hp hp rfl ys rfl rfl
    exact ⟨rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩
  have hm := h.trans (Nat.mul_le_mul_left _ (work_map (u := pairU) (by decide)
    outerP a (.inl rfl)))
  rw [pairP,work_seq,work_seq,work_seq]
  exact hm.trans (Nat.mul_le_mul_left _ ((Nat.le_add_right ..).trans
    ((Nat.le_add_left ..).trans (Nat.le_add_left ..))))

end SigabaNeo.Tape.Prog
