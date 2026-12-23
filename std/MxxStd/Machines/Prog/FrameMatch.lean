import MxxStd.Machines.Prog.FrameSelect

/-!
# Comparing framed words in place, and the first matching pair of two tuples

Coin-free tape programs over tuples `encodeTuple ws` (frames `[true, b₀, true, b₁, …, false]`):

* `cmpP : Prog 8`: whether the first frames of tapes `0` and `1` hold the same word, without
  extracting them (`run_cmpP`, `cmpRes_frame`).
* `incOp`: the big-endian increment of the `carry` primitive (`carryOp_incOp`).
* `stripP : Prog 4`: drop the leading zeros of a big-endian word, so that its reversal is
  `Nat.bits` of its value (`run_stripP`, `dropZeros_eq`).
* `catP : Prog 3`: append tape `1` to tape `0` (`run_catP`).
* `innerP`, `outerP`: the double loop of the first matching pair (`matchPair`): for each word
  `b j` in order, the first `i` with `a i = b j` (`run_outerP`, `outerF_ofFn`).

Every program of the double loop is in the fragment `NoGrow`, so its time is read off the syntax
(`tbC`, `tbD`).
-/

namespace SigabaNeo.Tape

open Cslib Turing

/-! ### Big-endian increment -/

/-- Increment by one; the carry is the *negated* carry (so the carry into the last digit is
`1`). -/
def incOp : DigitOp := fun x _ c => (xor x !c, !(x && !c))

theorem carryOp_incOp (w ys : List Bool) (h : bval w + 1 < 2 ^ w.length) :
    (carryOp incOp w ys).1 = true ∧ bval (carryOp incOp w ys).2 = bval w + 1 := by
  induction w generalizing ys with
  | nil => simp at h
  | cons x xs ih =>
    rw [bval_cons, List.length_cons, pow_succ] at h
    have hlt := bval_lt xs
    by_cases hx : bval xs + 1 < 2 ^ xs.length
    · obtain ⟨h1, h2⟩ := ih ys.tail hx
      simp only [carryOp, h1, incOp, bval_cons, length_carryOp, h2]
      cases x <;> simp <;> omega
    · -- `xs` is all ones, so `x` is `false`
      have hxs : bval xs + 1 = 2 ^ xs.length := by omega
      have hx0 : x = false := by
        cases x
        · rfl
        · simp only [↓reduceIte] at h; omega
      subst hx0
      have hall : ∀ ys', carryOp incOp xs ys' = (false, List.replicate xs.length false) := by
        clear ih h hx
        induction xs with
        | nil => intro; rfl
        | cons y ys ih' =>
          intro ys'
          rw [bval_cons, List.length_cons, pow_succ] at hxs
          have := bval_lt ys
          have hy : y = true := by
            cases y
            · simp at hxs; omega
            · rfl
          subst hy
          simp only [↓reduceIte] at hxs
          simp only [carryOp, ih' this (by omega), incOp, List.length_cons, List.replicate_succ]
          rfl
      simp only [carryOp, hall, incOp, bval_cons]
      simp
      have : bval (List.replicate xs.length false) = 0 := by
        clear hall hxs h hx hlt ih
        induction xs with
        | nil => rfl
        | cons _ _ ih => simpa [List.replicate_succ, bval_cons] using ih
      omega

/-! ### Leading zeros -/

/-- Drop the leading `false` digits. -/
def dropZeros : List Bool → List Bool
  | false :: w => dropZeros w
  | w => w

theorem lval_append_single (l : List Bool) (b : Bool) :
    lval (l ++ [b]) = lval l + (if b then 2 ^ l.length else 0) := by
  induction l with
  | nil => simp [lval]
  | cons x xs ih =>
    simp only [List.cons_append, lval, ih, List.length_cons, pow_succ]
    split_ifs <;> ring

/-- `Nat.bits` of the value of a word without trailing zeros is the word. -/
theorem bits_lval : ∀ l : List Bool, (l = [] ∨ l.getLast? = some true) → (lval l).bits = l
  | [], _ => by simp [lval]
  | b :: l, h => by
    have hl : l = [] ∨ l.getLast? = some true := by
      rcases h with h | h
      · simp at h
      · cases l with
        | nil => left; rfl
        | cons y l => right; simpa [List.getLast?_cons_cons] using h
    have hb : lval l = 0 → b = true := by
      intro h0
      rcases hl with rfl | hl
      · simpa using h
      · exfalso
        obtain ⟨l', rfl⟩ : ∃ l', l = l' ++ [true] := by
          refine ⟨l.dropLast, ?_⟩
          rw [List.getLast?_eq_some_iff] at hl
          obtain ⟨ys, hys⟩ := hl
          rw [hys, List.dropLast_concat]
        rw [lval_append_single] at h0
        simp at h0
    rw [lval, show (if b then 1 else 0) + 2 * lval l = Nat.bit b (lval l) by
      cases b <;> simp [Nat.bit]; ring]
    rw [Nat.bits_append_bit _ _ hb, bits_lval l hl]

theorem dropZeros_eq : ∀ w : List Bool, dropZeros w = (bval w).bits.reverse
  | [] => by simp [dropZeros]
  | false :: w => by simp [dropZeros, bval_cons, dropZeros_eq w]
  | true :: w => by
    have h : (bval (true :: w)).bits = (true :: w).reverse := by
      have e : lval (true :: w).reverse = bval (true :: w) := by
        rw [← bval_reverse, List.reverse_reverse]
      rw [← e]
      exact bits_lval _ (Or.inr (by simp))
    rw [h, List.reverse_reverse]
    rfl

end SigabaNeo.Tape

namespace SigabaNeo.Tape.Prog

open Cslib Turing

/-! ### Comparing first frames -/

/-- Mark done, unequal (tape `5 := ` tape `7`, which holds `[true]`). -/
def cmpDiff : Prog 8 := prim (.copy 5 7)

/-- Nothing. -/
def cmpNop : Prog 8 := prim (.copy 5 5)

/-- Both markers `true`: compare the data bits. -/
def cmpBT : Prog 8 :=
  prim (.clear 3) ⨾ prim (.clear 4) ⨾ prim (.pop 0 3) ⨾ prim (.pop 1 4) ⨾
    ifBit 3 (ifBit 4 cmpNop cmpDiff) (ifBit 4 cmpDiff cmpNop)

/-- One round of `cmpP` (tapes `0`, `1` the words, `3`, `4` the popped bits, `5` done, `6` equal,
`7` the constant `[true]`). -/
def cmpBody : Prog 8 :=
  ifBlank 5
    (prim (.pop 0 3) ⨾ prim (.pop 1 4) ⨾
      ifBit 3 (ifBit 4 cmpBT cmpDiff) (ifBit 4 cmpDiff (prim (.copy 5 7) ⨾ prim (.copy 6 7))) ⨾
      prim (.clear 3) ⨾ prim (.clear 4))
    cmpNop

/-- **Compare the first frames of tapes `0` and `1`** (counter `2`): tape `6 := [true]` if they
hold the same word, `[]` otherwise; tapes `0`, `1` end blank. -/
def cmpP : Prog 8 :=
  prim (.copy 2 0) ⨾ loop 2 cmpBody ⨾ prim (.clear 5) ⨾ prim (.clear 0) ⨾ prim (.clear 1)

/-- The abstract round of `cmpP`: the two words, done, equal. -/
def cmpStep (a : List Bool × List Bool × Bool × Bool) : List Bool × List Bool × Bool × Bool :=
  if a.2.2.1 then a else
    if hd a.1 then
      if hd a.2.1 then (a.1.tail.tail, a.2.1.tail.tail, hd a.1.tail != hd a.2.1.tail, a.2.2.2)
      else (a.1.tail, a.2.1.tail, true, a.2.2.2)
    else
      if hd a.2.1 then (a.1.tail, a.2.1.tail, true, a.2.2.2)
      else (a.1.tail, a.2.1.tail, true, true)

/-- The result of `cmpP` on the words `p`, `q`. -/
def cmpRes (p q : List Bool) : Bool := (cmpStep^[p.length] (p, q, false, false)).2.2.2

theorem iterate_cmpStep_done (p q : List Bool) (e : Bool) :
    ∀ n, cmpStep^[n] (p, q, true, e) = (p, q, true, e)
  | 0 => rfl
  | n + 1 => by rw [Function.iterate_succ_apply]; exact iterate_cmpStep_done p q e n

theorem iterate_cmpStep_frame (r₁ r₂ : List Bool) : ∀ (u v : List Bool) (n : ℕ),
    u.length + 1 ≤ n →
    (cmpStep^[n] (MultiTapeTM.frame u ++ r₁, MultiTapeTM.frame v ++ r₂, false, false)).2.2 =
      (true, decide (u = v))
  | [], [], n + 1, _ => by
    rw [Function.iterate_succ_apply]
    simp [cmpStep, frame_nil, iterate_cmpStep_done]
  | [], y :: v, n + 1, _ => by
    rw [Function.iterate_succ_apply]
    simp [cmpStep, frame_nil, frame_cons, iterate_cmpStep_done]
  | x :: u, [], n + 1, _ => by
    rw [Function.iterate_succ_apply]
    simp [cmpStep, frame_nil, frame_cons, iterate_cmpStep_done]
  | x :: u, y :: v, n + 1, h => by
    rw [Function.iterate_succ_apply]
    by_cases hxy : x = y
    · subst hxy
      simp only [cmpStep, frame_cons, List.cons_append, hd_cons, List.tail_cons, bne_self_eq_false,
        Bool.false_eq_true, ↓reduceIte]
      rw [iterate_cmpStep_frame r₁ r₂ u v n (by simp at h; omega)]
      simp
    · have hne : (x != y) = true := by simpa using hxy
      simp only [cmpStep, frame_cons, List.cons_append, hd_cons, List.tail_cons, hne,
        Bool.false_eq_true, ↓reduceIte]
      rw [iterate_cmpStep_done]
      simp [hxy]

/-- **`cmpP` decides the equality of the first frames.** -/
theorem cmpRes_frame (u v r₁ r₂ : List Bool) :
    cmpRes (MultiTapeTM.frame u ++ r₁) (MultiTapeTM.frame v ++ r₂) = decide (u = v) := by
  unfold cmpRes
  rw [iterate_cmpStep_frame r₁ r₂ u v _ (by simp [length_frame]; omega)]

/-- The store of an abstract state of `cmpP`. -/
def cmpG (s : Store 8) (a : List Bool × List Bool × Bool × Bool) : Store 8 :=
  Function.update (Function.update (Function.update (Function.update s 0 a.1) 1 a.2.1) 5
    (flagW a.2.2.1)) 6 (flagW a.2.2.2)

theorem run_cmpBody (s : Store 8) (h3 : s 3 = []) (h4 : s 4 = []) (h7 : s 7 = [true])
    (a : List Bool × List Bool × Bool × Bool) (w : List Bool) :
    run cmpBody (Function.update (cmpG s a) 2 w) = Function.update (cmpG s (cmpStep a)) 2 w := by
  obtain ⟨p, q, d, e⟩ := a
  funext t
  cases d
  · rcases p with _ | ⟨x, p⟩ <;> rcases q with _ | ⟨y, q⟩
    · simp [cmpBody, cmpG, cmpStep, run_ifBlank, run_ifBit, run_prim, Prim.apply, flagW,
        Function.update_apply, h3, h4, h7]
      fin_cases t <;> simp [h3, h4]
    · cases y <;>
      · simp [cmpBody, cmpDiff, cmpG, cmpStep, run_ifBlank, run_ifBit, run_prim, Prim.apply, flagW,
          Function.update_apply, h3, h4, h7]
        fin_cases t <;> simp [h3, h4]
    · cases x <;>
      · simp [cmpBody, cmpDiff, cmpG, cmpStep, run_ifBlank, run_ifBit, run_prim, Prim.apply, flagW,
          Function.update_apply, h3, h4, h7]
        fin_cases t <;> simp [h3, h4]
    · cases x <;> cases y
      · simp [cmpBody, cmpDiff, cmpG, cmpStep, run_ifBlank, run_ifBit, run_prim, Prim.apply, flagW,
          Function.update_apply, h3, h4, h7]
        fin_cases t <;> simp [h3, h4]
      · simp [cmpBody, cmpDiff, cmpG, cmpStep, run_ifBlank, run_ifBit, run_prim, Prim.apply, flagW,
          Function.update_apply, h3, h4, h7]
        fin_cases t <;> simp [h3, h4]
      · simp [cmpBody, cmpDiff, cmpG, cmpStep, run_ifBlank, run_ifBit, run_prim, Prim.apply, flagW,
          Function.update_apply, h3, h4, h7]
        fin_cases t <;> simp [h3, h4]
      · rcases p with _ | ⟨x', p⟩ <;> rcases q with _ | ⟨y', q⟩ <;>
          (try cases x') <;> (try cases y') <;>
        · simp [cmpBody, cmpBT, cmpNop, cmpDiff, cmpG, cmpStep, run_ifBlank, run_ifBit, run_prim,
            Prim.apply, flagW, Function.update_apply, h3, h4, h7]
          fin_cases t <;> simp [h3, h4]
  · simp [cmpBody, cmpNop, cmpG, cmpStep, run_ifBlank, run_prim, Prim.apply, flagW,
      Function.update_apply]
    fin_cases t <;> simp

/-- **The law of `cmpP`.** -/
theorem run_cmpP (s : Store 8) (h3 : s 3 = []) (h4 : s 4 = []) (h5 : s 5 = []) (h6 : s 6 = [])
    (h7 : s 7 = [true]) :
    run cmpP s = Function.update (Function.update (Function.update (Function.update s 0 []) 1 [])
      2 []) 6 (flagW (cmpRes (s 0) (s 1))) := by
  have hl := run_loop_iter 2 cmpBody (cmpG s) cmpStep (fun _ => True)
    (fun a w _ => run_cmpBody s h3 h4 h7 a w) (fun _ _ => trivial) (s 0) (s 0, s 1, false, false)
    trivial
  have hs : Function.update s 2 (s 0) = Function.update (cmpG s (s 0, s 1, false, false)) 2 (s 0) := by
    funext t
    simp only [cmpG, flagW, Bool.false_eq_true, ↓reduceIte, Function.update_apply]
    fin_cases t <;> simp [h5, h6]
  simp only [cmpP, run_seq, run_prim, Prim.apply]
  rw [hs, hl]
  funext t
  simp only [cmpG, cmpRes, flagW, Function.update_apply]
  fin_cases t <;> simp [h5] <;> rfl

theorem noGrow_cmpP : cmpP.NoGrow := rfl

/-! ### Stripping leading zeros -/

/-- **Drop the leading zeros of tape `0`** (counter `1`, flag `2`, constant `[true]` on `3`). -/
def stripP : Prog 4 :=
  prim (.copy 1 0) ⨾ loop 1 (ifBlank 2 (ifBit 0 (prim (.copy 2 3)) (prim (.tail 0)))
    (prim (.copy 2 2))) ⨾ prim (.clear 2)

/-- The abstract round of `stripP`. -/
def stripStep (a : List Bool × Bool) : List Bool × Bool :=
  if a.2 then a else if hd a.1 then (a.1, true) else (a.1.tail, false)

theorem iterate_stripStep : ∀ (w : List Bool) (n : ℕ), w.length ≤ n →
    (stripStep^[n] (w, false)).1 = dropZeros w
  | [], 0, _ => rfl
  | [], n + 1, _ => by
    rw [Function.iterate_succ_apply]
    exact iterate_stripStep [] n (by simp)
  | false :: w, n + 1, h => by
    rw [Function.iterate_succ_apply]
    simp only [stripStep, hd_cons, Bool.false_eq_true, ↓reduceIte, List.tail_cons]
    exact iterate_stripStep w n (by simp at h; omega)
  | true :: w, n + 1, _ => by
    rw [Function.iterate_succ_apply]
    simp only [stripStep, hd_cons, ↓reduceIte, Bool.false_eq_true]
    have : ∀ m, stripStep^[m] (true :: w, true) = (true :: w, true) := by
      intro m
      induction m with
      | zero => rfl
      | succ m ih => rw [Function.iterate_succ_apply]; exact ih
    rw [this]
    rfl

/-- **The law of `stripP`.** -/
theorem run_stripP (s : Store 4) (h2 : s 2 = []) (h3 : s 3 = [true]) :
    run stripP s = Function.update (Function.update s 0 (dropZeros (s 0))) 1 [] := by
  let G : List Bool × Bool → Store 4 := fun a =>
    Function.update (Function.update s 0 a.1) 2 (flagW a.2)
  have hl := run_loop_iter 1 (ifBlank 2 (ifBit 0 (prim (.copy 2 3)) (prim (.tail 0)))
    (prim (.copy 2 2))) G stripStep (fun _ => True) (fun a w _ => by
      obtain ⟨u, d⟩ := a
      funext t
      cases d
      · rcases u with _ | ⟨x, u⟩
        · simp [G, stripStep, run_ifBlank, run_ifBit, run_prim, Prim.apply, flagW,
            Function.update_apply]
          fin_cases t <;> simp
        · cases x
          · simp [G, stripStep, run_ifBlank, run_ifBit, run_prim, Prim.apply, flagW,
              Function.update_apply]
            fin_cases t <;> simp
          · simp [G, stripStep, run_ifBlank, run_ifBit, run_prim, Prim.apply, flagW,
              Function.update_apply, h3]
            fin_cases t <;> simp [h3]
      · simp [G, stripStep, run_ifBlank, run_prim, Prim.apply, flagW, Function.update_apply]
        fin_cases t <;> simp) (fun _ _ => trivial) (s 0) (s 0, false) trivial
  have hs : Function.update s 1 (s 0) = Function.update (G (s 0, false)) 1 (s 0) := by
    funext t
    simp only [G, flagW, Bool.false_eq_true, ↓reduceIte, Function.update_apply]
    fin_cases t <;> simp [h2]
  simp only [stripP, run_seq, run_prim, Prim.apply]
  rw [hs, hl]
  have hz := iterate_stripStep (s 0) (s 0).length le_rfl
  funext t
  simp only [G, Function.update_apply]
  fin_cases t <;> simp [h2, hz]

theorem coinFree_stripP : stripP.CoinFree := rfl

theorem wf_stripP : stripP.WF := wf_of_wfB (by decide)

/-! ### Concatenation -/

/-- **Append tape `1` to tape `0`**, consuming it (counter `2`). -/
def catP : Prog 3 := prim (.copy 2 1) ⨾ loop 2 (prim (.snocHead 0 1) ⨾ prim (.tail 1))

/-- The abstract round of `catP`. -/
def catStep (a : List Bool × List Bool) : List Bool × List Bool := (a.1 ++ a.2.take 1, a.2.tail)

theorem iterate_catStep : ∀ (d r : List Bool), catStep^[r.length] (d, r) = (d ++ r, [])
  | d, [] => by simp
  | d, b :: r => by
    rw [List.length_cons, Function.iterate_succ_apply]
    simp only [catStep, List.tail_cons, List.take_succ_cons, List.take_zero]
    rw [iterate_catStep, List.append_assoc]
    rfl

/-- **The law of `catP`.** -/
theorem run_catP (s : Store 3) :
    run catP s = Function.update (Function.update (Function.update s 0 (s 0 ++ s 1)) 1 []) 2 [] := by
  let G : List Bool × List Bool → Store 3 := fun a => Function.update (Function.update s 0 a.1) 1 a.2
  have hl := run_loop_iter 2 (prim (.snocHead 0 1) ⨾ prim (.tail 1)) G catStep
    (fun _ => True) (fun a w _ => by
      funext t
      simp only [G, catStep, run_seq, run_prim, Prim.apply, Function.update_apply]
      try (fin_cases t <;> simp)) (fun _ _ => trivial) (s 1) (s 0, s 1) trivial
  have hs : Function.update s 2 (s 1) = Function.update (G (s 0, s 1)) 2 (s 1) := by
    funext t
    simp only [G, Function.update_apply]
    try (fin_cases t <;> simp)
  simp only [catP, run_seq, run_prim, Prim.apply]
  rw [hs, hl, iterate_catStep]

theorem coinFree_catP : catP.CoinFree := rfl

theorem wf_catP : catP.WF := wf_of_wfB (by decide)

end SigabaNeo.Tape.Prog

namespace SigabaNeo.Tape.Prog

open Cslib Turing

theorem run_map_cmpP {k : ℕ} {u : Fin 8 → Fin k} (hu : Function.Injective u) (s : Store k)
    (h3 : s (u 3) = []) (h4 : s (u 4) = []) (h5 : s (u 5) = []) (h6 : s (u 6) = [])
    (h7 : s (u 7) = [true]) :
    run (map u cmpP) s = Function.update (Function.update (Function.update (Function.update s
      (u 0) []) (u 1) []) (u 2) []) (u 6) (flagW (cmpRes (s (u 0)) (s (u 1)))) := by
  rw [run_map hu, run_cmpP (s ∘ u) h3 h4 h5 h6 h7, extend_update hu, extend_update hu,
    extend_update hu, extend_update hu, extend_comp_self]
  rfl

/-! ### The inner loop: the first word of a tuple equal to a given word -/

/-- The big-endian increment of a word. -/
def inc (c : List Bool) : List Bool := (carryOp incOp c c).2

theorem length_inc (c : List Bool) : (inc c).length = c.length := length_carryOp _ _ _

theorem bval_iterate_inc (z : List Bool) (hz : bval z = 0) :
    ∀ k, k < 2 ^ z.length → bval (inc^[k] z) = k ∧ (inc^[k] z).length = z.length
  | 0, _ => ⟨by simpa using hz, rfl⟩
  | k + 1, hk => by
    obtain ⟨h1, h2⟩ := bval_iterate_inc z hz k (by omega)
    rw [Function.iterate_succ_apply']
    refine ⟨?_, by rw [length_inc, h2]⟩
    rw [inc, (carryOp_incOp _ _ (by rw [h1, h2]; omega)).2, h1]

/-- Tapes of `cmpP` inside `innerP`. -/
def cmpU : Fin 8 → Fin 15 := ![6, 7, 8, 9, 10, 11, 12, 4]

/-- Tapes of the frame skipper inside `innerP`. -/
def skipU : Fin 3 → Fin 15 := ![0, 13, 14]

/-- One round of `innerP` (tapes: `0` the remaining tuple `A'`, `1` the other tuple `TB`, `2` the
counter `C`, `3` found, `4` the constant `[true]`, `6 … 14` scratch): unless found, compare the
first frames of `A'` and `TB`; if equal mark found, otherwise drop the frame of `A'` and
increment `C`. -/
def innerBody : Prog 15 :=
  ifBlank 3
    (prim (.copy 6 0) ⨾ prim (.copy 7 1) ⨾ map cmpU cmpP ⨾
      ifBit 12 (prim (.copy 3 4)) (map skipU skipFrP ⨾ prim (.carry incOp 2 2)) ⨾
      prim (.clear 12))
    (prim (.copy 3 3))

/-- **The inner loop**, one round per bit of tape `5`. -/
def innerP : Prog 15 := loop 5 innerBody

/-- The abstract round of `innerP` against the word `tb` of tape `1`. -/
def innerStep (tb : List Bool) (a : List (List Bool) × List Bool × Bool) :
    List (List Bool) × List Bool × Bool :=
  if a.2.2 then a else
    if cmpRes (encodeTuple a.1) tb then (a.1, a.2.1, true) else (a.1.tail, inc a.2.1, false)

/-- The store of an abstract state of `innerP`. -/
def innerG (s : Store 15) (a : List (List Bool) × List Bool × Bool) : Store 15 :=
  Function.update (Function.update (Function.update s 0 (encodeTuple a.1)) 2 a.2.1) 3
    (flagW a.2.2)

/-- The scratch tapes of `innerP` are blank and tape `4` holds `[true]`. -/
def InnerReady (s : Store 15) : Prop :=
  s 4 = [true] ∧ s 6 = [] ∧ s 7 = [] ∧ s 8 = [] ∧ s 9 = [] ∧ s 10 = [] ∧ s 11 = [] ∧
    s 12 = [] ∧ s 13 = [] ∧ s 14 = []

theorem run_innerBody (s : Store 15) (hs : InnerReady s) (a : List (List Bool) × List Bool × Bool)
    (w : List Bool) :
    run innerBody (Function.update (innerG s a) 5 w) =
      Function.update (innerG s (innerStep (s 1) a)) 5 w := by
  obtain ⟨h4, h6, h7, h8, h9, h10, h11, h12, h13, h14⟩ := hs
  obtain ⟨as, c, fi⟩ := a
  have hcmp : Function.Injective cmpU := by decide
  have hskip : Function.Injective skipU := by decide
  cases fi
  · simp only [innerBody, run_ifBlank, innerG, flagW, Bool.false_eq_true, ↓reduceIte,
      Function.update_apply, run_seq, run_prim, Prim.apply]
    simp only [show (3 : Fin 15) ≠ 5 by decide, show (3 : Fin 15) = 3 from rfl, ↓reduceIte]
    rw [run_map_cmpP hcmp _ (by simp [cmpU, h9]) (by simp [cmpU, h10]) (by simp [cmpU, h11])
      (by simp [cmpU, h12]) (by simp [cmpU, h4])]
    simp only [run_ifBit]
    by_cases hc : cmpRes (encodeTuple as) (s 1) = true
    · simp [hc, cmpU, flagW, Function.update_apply, innerStep]
      funext t
      fin_cases t <;> simp [h4, h6, h7, h8, h9, h10, h11, h12, h13, h14]
    · simp only [Bool.not_eq_true] at hc
      simp [hc, cmpU, flagW, Function.update_apply, innerStep]
      rw [run_map_skipFrP hskip _ as (by simp [skipU]) (by simp [skipU, h14])]
      funext t
      simp only [skipU, run_prim, Prim.apply, Function.update_apply]
      fin_cases t <;> simp [h4, h6, h7, h8, h9, h10, h11, h12, h13, h14, inc]
  · simp [innerBody, run_ifBlank, innerG, innerStep, flagW, run_prim, Prim.apply]

/-- **The law of `innerP`**: `|s 5|` abstract rounds. -/
theorem run_innerP (s : Store 15) (hs : InnerReady s) (as : List (List Bool))
    (h0 : s 0 = encodeTuple as) (h3 : s 3 = []) :
    run innerP s =
      Function.update (innerG s ((innerStep (s 1))^[(s 5).length] (as, s 2, false))) 5 [] := by
  have e : s = Function.update (innerG s (as, s 2, false)) 5 (s 5) := by
    funext t
    simp only [innerG, flagW, Bool.false_eq_true, ↓reduceIte, Function.update_apply]
    fin_cases t <;> simp [h0, h3]
  conv_lhs => rw [e]
  exact run_loop_iter 5 innerBody (innerG s) (innerStep (s 1)) (fun _ => True)
    (fun a w _ => run_innerBody s hs a w) (fun _ _ => trivial) (s 5) (as, s 2, false) trivial

theorem iterate_innerStep_found (tb : List Bool) (as : List (List Bool)) (c : List Bool) :
    ∀ n, (innerStep tb)^[n] (as, c, true) = (as, c, true)
  | 0 => rfl
  | n + 1 => by
    rw [Function.iterate_succ_apply]
    exact iterate_innerStep_found tb as c n

/-- The inner loop on lists: the first word equal to `bj`, counting the words dropped. -/
def innerF (bj : List Bool) : List (List Bool) → List Bool → List (List Bool) × List Bool × Bool
  | [], c => ([], c, false)
  | u :: as, c => if u = bj then (u :: as, c, true) else innerF bj as (inc c)

theorem iterate_innerStep (bj r : List Bool) : ∀ (as : List (List Bool)) (c : List Bool),
    (innerStep (MultiTapeTM.frame bj ++ r))^[as.length] (as, c, false) = innerF bj as c
  | [], c => rfl
  | u :: as, c => by
    rw [List.length_cons, Function.iterate_succ_apply]
    have hc : cmpRes (encodeTuple (u :: as)) (MultiTapeTM.frame bj ++ r) = decide (u = bj) := by
      rw [encodeTuple_cons, cmpRes_frame]
    by_cases hu : u = bj
    · subst hu
      have hc' : cmpRes (encodeTuple (u :: as)) (MultiTapeTM.frame u ++ r) = true := by simp [hc]
      simp only [innerStep, hc', ↓reduceIte, Bool.false_eq_true]
      rw [iterate_innerStep_found]
      simp [innerF]
    · simp only [innerStep, hc, hu, decide_false, ↓reduceIte, Bool.false_eq_true, List.tail_cons]
      rw [iterate_innerStep bj r as (inc c)]
      simp [innerF, hu]

/-- **The inner loop on a tuple `List.ofFn a`**: the first `i` with `a i = bj`. -/
theorem innerF_ofFn (bj : List Bool) : ∀ {m : ℕ} (a : Fin m → List Bool) (c : List Bool),
    innerF bj (List.ofFn a) c =
      match (List.finRange m).find? (fun i => a i == bj) with
      | some i => ((List.ofFn a).drop i, inc^[i] c, true)
      | none => ([], inc^[m] c, false)
  | 0, a, c => by simp [innerF]
  | m + 1, a, c => by
    rw [List.ofFn_succ, List.finRange_succ, List.find?_cons]
    by_cases h0 : a 0 = bj
    · simp [innerF, h0]
    · have ih := innerF_ofFn bj (fun i => a i.succ) (inc c)
      simp only [innerF, h0, ↓reduceIte, ih, List.find?_map]
      have hb : (a 0 == bj) = false := by simpa using h0
      simp only [hb]
      cases hf : (List.finRange m).find? (fun i => a i.succ == bj) with
      | none =>
        rw [show List.find? ((fun i => a i == bj) ∘ Fin.succ) (List.finRange m) = none from hf]
        simp [Function.iterate_succ_apply]
      | some i =>
        rw [show List.find? ((fun i => a i == bj) ∘ Fin.succ) (List.finRange m) = some i from hf]
        simp [Function.iterate_succ_apply]

theorem run_map_innerP {k : ℕ} {u : Fin 15 → Fin k} (hu : Function.Injective u) (s : Store k)
    (hs : InnerReady (s ∘ u)) (as : List (List Bool)) (h0 : s (u 0) = encodeTuple as)
    (h3 : s (u 3) = []) :
    run (map u innerP) s =
      Function.update (Function.update (Function.update (Function.update s (u 0)
        (encodeTuple ((innerStep (s (u 1)))^[(s (u 5)).length] (as, s (u 2), false)).1)) (u 2)
        ((innerStep (s (u 1)))^[(s (u 5)).length] (as, s (u 2), false)).2.1) (u 3)
        (flagW ((innerStep (s (u 1)))^[(s (u 5)).length] (as, s (u 2), false)).2.2)) (u 5) [] := by
  rw [run_map hu, run_innerP (s ∘ u) hs as h0 h3, innerG, extend_update hu, extend_update hu,
    extend_update hu, extend_update hu, extend_comp_self]
  rfl

/-! ### The outer loop: the first matching pair -/

/-- Tapes of `innerP` inside `outerP`. -/
def innerU : Fin 15 → Fin 21 := Fin.castLE (by norm_num)

/-- Tapes of the frame skipper of the other tuple inside `outerP`. -/
def skipB : Fin 3 → Fin 21 := ![1, 13, 14]

/-- Tapes of the frame skipper of the companion tuple inside `outerP`. -/
def skipY : Fin 3 → Fin 21 := ![16, 13, 14]

/-- One round of `outerP` (tapes: `1` the remaining tuple `TB`, `2` the counter, `15` the tuple
`A`, `16` a companion tuple `TY` advanced with `TB`, `17` found, `18` the zero counter, `20` the
round template of `innerP`; the rest as in `innerP`): unless found, run `innerP` on a copy of `A`
against the first frame of `TB`; if it finds a match, mark found (keeping the counter), otherwise
drop the first frames of `TB` and `TY`. -/
def outerBody : Prog 21 :=
  ifBlank 17
    (prim (.copy 0 15) ⨾ prim (.copy 2 18) ⨾ prim (.copy 5 20) ⨾ map innerU innerP ⨾
      ifBlank 3 (map skipB skipFrP ⨾ map skipY skipFrP) (prim (.copy 17 4)) ⨾
      prim (.clear 3) ⨾ prim (.clear 0))
    (prim (.copy 17 17))

/-- **The outer loop**, one round per bit of tape `19`. -/
def outerP : Prog 21 := loop 19 outerBody

/-- The abstract round of `outerP`, for the tuple `as₀` (tape `15`), the zero counter `cz` and
`n` rounds of `innerP`. -/
def outerStep (as₀ : List (List Bool)) (cz : List Bool) (n : ℕ)
    (a : List (List Bool) × List (List Bool) × Bool × List Bool) :
    List (List Bool) × List (List Bool) × Bool × List Bool :=
  if a.2.2.1 then a else
    if ((innerStep (encodeTuple a.1))^[n] (as₀, cz, false)).2.2 then
      (a.1, a.2.1, true, ((innerStep (encodeTuple a.1))^[n] (as₀, cz, false)).2.1)
    else (a.1.tail, a.2.1.tail, false, ((innerStep (encodeTuple a.1))^[n] (as₀, cz, false)).2.1)

/-- The store of an abstract state of `outerP`. -/
def outerG (s : Store 21) (a : List (List Bool) × List (List Bool) × Bool × List Bool) :
    Store 21 :=
  Function.update (Function.update (Function.update (Function.update s 1 (encodeTuple a.1)) 16
    (encodeTuple a.2.1)) 17 (flagW a.2.2.1)) 2 a.2.2.2

/-- The scratch tapes of `outerP` are blank and tape `4` holds `[true]`. -/
def OuterReady (s : Store 21) : Prop :=
  s 0 = [] ∧ s 3 = [] ∧ s 4 = [true] ∧ s 5 = [] ∧ s 6 = [] ∧ s 7 = [] ∧ s 8 = [] ∧ s 9 = [] ∧
    s 10 = [] ∧ s 11 = [] ∧ s 12 = [] ∧ s 13 = [] ∧ s 14 = []

theorem run_outerBody (s : Store 21) (hs : OuterReady s) (as₀ : List (List Bool))
    (h15 : s 15 = encodeTuple as₀) (a : List (List Bool) × List (List Bool) × Bool × List Bool)
    (w : List Bool) :
    run outerBody (Function.update (outerG s a) 19 w) =
      Function.update (outerG s (outerStep as₀ (s 18) (s 20).length a)) 19 w := by
  obtain ⟨h0, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14⟩ := hs
  obtain ⟨bs, ys, fd, c⟩ := a
  have hin : Function.Injective innerU := Fin.castLE_injective _
  have hb : Function.Injective skipB := by decide
  have hy : Function.Injective skipY := by decide
  cases fd
  · simp only [outerBody, run_ifBlank, outerG, flagW, Bool.false_eq_true, ↓reduceIte,
      Function.update_apply, run_seq, run_prim, Prim.apply]
    simp only [show (17 : Fin 21) ≠ 19 by decide, ↓reduceIte]
    rw [run_map_innerP hin _ (by
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
          simp [innerU, h4, h6, h7, h8, h9, h10, h11, h12, h13, h14])
      as₀ (by simp [innerU, h15]) (by simp [innerU, h3])]
    simp only [innerU, Fin.castLE, Function.update_apply]
    simp only [Fin.reduceFinMk, Fin.isValue, Fin.reduceEq, ↓reduceIte, outerStep,
      Bool.false_eq_true]
    set r := (innerStep (encodeTuple bs))^[(s 20).length] (as₀, s 18, false) with hr
    cases hfi : r.2.2
    · have hfi' : ((innerStep (encodeTuple bs))^[(s 20).length] (as₀, s 18, false)).2.2 = false :=
        hfi
      simp only [hfi, flagW, Bool.false_eq_true, ↓reduceIte]
      rw [run_map_skipFrP hb _ bs (by simp [skipB]) (by simp [skipB, h14])]
      rw [run_map_skipFrP hy _ ys (by simp [skipY, skipB]) (by simp [skipY, skipB, h14])]
      funext t
      simp only [skipB, skipY, Function.update_apply]
      fin_cases t <;> simp [h0, h3, h5, h13, hfi', hr]
    · have hfi' : ((innerStep (encodeTuple bs))^[(s 20).length] (as₀, s 18, false)).2.2 = true :=
        hfi
      simp only [hfi, flagW, ↓reduceIte, reduceCtorEq, Bool.true_eq_false]
      funext t
      simp only [Function.update_apply]
      fin_cases t <;> simp [h0, h3, h4, h5, hfi', hr]
  · simp [outerBody, run_ifBlank, outerG, outerStep, flagW, run_prim, Prim.apply]

/-- **The law of `outerP`**: `|s 19|` abstract rounds. -/
theorem run_outerP (s : Store 21) (hs : OuterReady s) (as₀ : List (List Bool))
    (h15 : s 15 = encodeTuple as₀) (bs ys : List (List Bool)) (h1 : s 1 = encodeTuple bs)
    (h16 : s 16 = encodeTuple ys) (h17 : s 17 = []) :
    run outerP s = Function.update (outerG s ((outerStep as₀ (s 18) (s 20).length)^[(s 19).length]
      (bs, ys, false, s 2))) 19 [] := by
  have e : s = Function.update (outerG s (bs, ys, false, s 2)) 19 (s 19) := by
    funext t
    simp only [outerG, flagW, Bool.false_eq_true, ↓reduceIte, Function.update_apply]
    fin_cases t <;> simp [h1, h16, h17]
  conv_lhs => rw [e]
  exact run_loop_iter 19 outerBody (outerG s) (outerStep as₀ (s 18) (s 20).length) (fun _ => True)
    (fun a w _ => run_outerBody s hs as₀ h15 a w) (fun _ _ => trivial) (s 19) _ trivial

theorem iterate_outerStep_found (as₀ : List (List Bool)) (cz : List Bool) (n : ℕ)
    (bs ys : List (List Bool)) (c : List Bool) :
    ∀ m, (outerStep as₀ cz n)^[m] (bs, ys, true, c) = (bs, ys, true, c)
  | 0 => rfl
  | m + 1 => by
    rw [Function.iterate_succ_apply]
    exact iterate_outerStep_found as₀ cz n bs ys c m

/-- The outer loop on lists. -/
def outerF (as₀ : List (List Bool)) (cz : List Bool) :
    List (List Bool) → List (List Bool) → List Bool →
      List (List Bool) × List (List Bool) × Bool × List Bool
  | [], ys, c => ([], ys, false, c)
  | bj :: bs, ys, c =>
    if (innerF bj as₀ cz).2.2 then (bj :: bs, ys, true, (innerF bj as₀ cz).2.1)
    else outerF as₀ cz bs ys.tail (innerF bj as₀ cz).2.1

theorem iterate_outerStep (as₀ : List (List Bool)) (cz : List Bool) :
    ∀ (bs ys : List (List Bool)) (c : List Bool),
    (outerStep as₀ cz as₀.length)^[bs.length] (bs, ys, false, c) = outerF as₀ cz bs ys c
  | [], ys, c => rfl
  | bj :: bs, ys, c => by
    rw [List.length_cons, Function.iterate_succ_apply]
    have hi : (innerStep (encodeTuple (bj :: bs)))^[as₀.length] (as₀, cz, false) =
        innerF bj as₀ cz := by
      rw [encodeTuple_cons, iterate_innerStep]
    by_cases hf : (innerF bj as₀ cz).2.2
    · simp only [outerStep, hi, hf, ↓reduceIte, Bool.false_eq_true]
      rw [iterate_outerStep_found]
      simp [outerF, hf]
    · simp only [outerStep, hi, hf, ↓reduceIte, Bool.false_eq_true, List.tail_cons]
      rw [iterate_outerStep as₀ cz bs ys.tail]
      simp [outerF, hf]

/-- The first matching pair of two tuples: for the first `j` (in order) such that some `a i`
equals `b j`, the first such `i`. -/
def matchPair {m n : ℕ} (a : Fin m → List Bool) (b : Fin n → List Bool) : Option (Fin m × Fin n) :=
  (List.finRange n).findSome? (fun j => ((List.finRange m).find? (fun i => a i == b j)).map (·, j))

theorem findSome?_map_option {α β γ : Type} (φ : β → γ) (h : α → Option β) :
    ∀ l : List α, l.findSome? (fun x => (h x).map φ) = (l.findSome? h).map φ
  | [] => rfl
  | x :: l => by
    rw [List.findSome?_cons, List.findSome?_cons]
    cases h x with
    | none => exact findSome?_map_option φ h l
    | some y => rfl

/-- **The outer loop on tuples**: the first matching pair (`matchPair`), with the companion tuple
advanced to the matched index and the counter at the matched index of `a`. -/
theorem outerF_ofFn {m : ℕ} (a : Fin m → List Bool) (cz : List Bool) :
    ∀ {n : ℕ} (b y : Fin n → List Bool) (c : List Bool),
    outerF (List.ofFn a) cz (List.ofFn b) (List.ofFn y) c =
      match matchPair a b with
      | some (i, j) => ((List.ofFn b).drop j, (List.ofFn y).drop j, true, inc^[i] cz)
      | none => ([], [], false, if n = 0 then c else inc^[m] cz)
  | 0, b, y, c => by simp [outerF, matchPair]
  | n + 1, b, y, c => by
    have hin := innerF_ofFn (b 0) a cz
    have hm : matchPair a b = match (List.finRange m).find? (fun i => a i == b 0) with
        | some i => some (i, 0)
        | none => (matchPair a (fun j => b j.succ)).map (fun p => (p.1, p.2.succ)) := by
      rw [matchPair, List.finRange_succ, List.findSome?_cons, List.findSome?_map]
      cases (List.finRange m).find? (fun i => a i == b 0) with
      | some i => rfl
      | none =>
        simp only [Option.map_none]
        rw [matchPair, ← findSome?_map_option]
        congr 1
        funext j
        simp [Option.map_map, Function.comp_def]
    rw [hm, List.ofFn_succ, List.ofFn_succ, outerF]
    cases hf : (List.finRange m).find? (fun i => a i == b 0) with
    | some i => simp [hin, hf]
    | none =>
      simp only [hin, hf, Bool.false_eq_true, ↓reduceIte, List.tail_cons]
      rw [outerF_ofFn a cz (fun j => b j.succ) (fun j => y j.succ)]
      cases matchPair a (fun j => b j.succ) with
      | none => simp
      | some p => simp

theorem run_map_outerP {k : ℕ} {u : Fin 21 → Fin k} (hu : Function.Injective u) (s : Store k)
    (hs : OuterReady (s ∘ u)) (as₀ : List (List Bool)) (h15 : s (u 15) = encodeTuple as₀)
    (bs ys : List (List Bool)) (h1 : s (u 1) = encodeTuple bs) (h16 : s (u 16) = encodeTuple ys)
    (h17 : s (u 17) = []) :
    run (map u outerP) s =
      Function.update (Function.update (Function.update (Function.update (Function.update s
        (u 1) (encodeTuple ((outerStep as₀ (s (u 18)) (s (u 20)).length)^[(s (u 19)).length]
          (bs, ys, false, s (u 2))).1))
        (u 16) (encodeTuple ((outerStep as₀ (s (u 18)) (s (u 20)).length)^[(s (u 19)).length]
          (bs, ys, false, s (u 2))).2.1))
        (u 17) (flagW ((outerStep as₀ (s (u 18)) (s (u 20)).length)^[(s (u 19)).length]
          (bs, ys, false, s (u 2))).2.2.1))
        (u 2) ((outerStep as₀ (s (u 18)) (s (u 20)).length)^[(s (u 19)).length]
          (bs, ys, false, s (u 2))).2.2.2) (u 19) [] := by
  rw [run_map hu, run_outerP (s ∘ u) hs as₀ h15 bs ys h1 h16 h17, outerG, extend_update hu,
    extend_update hu, extend_update hu, extend_update hu, extend_update hu, extend_comp_self]
  rfl

/-! ### The first matching pair, from tuples to the output word -/

/-- Tapes of `outerP` inside `pairP`. -/
def pairU : Fin 21 → Fin 28 :=
  ![6, 2, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 5, 20, 21, 22, 23, 4]

/-- Read `encodeTuple [p, A]` from tape `0`: `p` onto tape `4`, `A` onto tape `5`. -/
def pairRead : Prog 28 :=
  map ![0, 4, 26, 27] unfrP ⨾ map ![0, 5, 26, 27] unfrP

/-- The constant `[true]` (tape `9`), the zero counter of width `|p|` (tape `22`), a copy of the
companion tuple (tape `20`) and the round counter of `outerP` (tape `23`). -/
def pairSetup : Prog 28 :=
  prim (.snoc 9 true) ⨾ prim (.copy 22 4) ⨾ prim (.carry zeroOp 22 22) ⨾ prim (.copy 20 3) ⨾
    prim (.copy 23 4)

/-- Write the output: on a match, `true :: Nat.bits i` (from the counter, tape `7`) and the
matched word of the companion tuple; otherwise `[]` and the first word of the companion tuple;
then frame both and concatenate them on tape `1`. -/
def pairOut : Prog 28 :=
  ifBlank 21 (map ![3, 25, 26, 27] unfrP)
    (map ![7, 26, 27, 9] stripP ⨾ map ![7, 24, 26] revP ⨾ prim (.cons 24 true) ⨾
      map ![20, 25, 26, 27] unfrP) ⨾
  map ![24, 26, 27] frP ⨾ map ![25, 26, 27] frP ⨾ map ![24, 25, 26] catP ⨾ prim (.copy 1 24)

/-- **The first matching pair** (`28` tapes). Input: `encodeTuple [p, encodeTuple A]` on tape `0`,
`encodeTuple B` on tape `2`, `encodeTuple Y` on tape `3`; output on tape `1`. -/
def pairP : Prog 28 := pairRead ⨾ pairSetup ⨾ map pairU outerP ⨾ pairOut

theorem pairP_coinFree : pairP.CoinFree := rfl

theorem pairP_wf : pairP.WF := wf_of_wfB (by decide)

/-- The start store of `pairP`. -/
def pairStore (x tB tY : List Bool) : Store 28 :=
  Function.update (Function.update (Function.update (fun _ => []) 0 x) 2 tB) 3 tY

theorem run_pairRead_setup (p tA tB tY : List Bool) :
    run (pairRead ⨾ pairSetup) (pairStore (encodeTuple [p, tA]) tB tY) =
      Function.update (Function.update (Function.update (Function.update (Function.update
        (Function.update (Function.update (Function.update (fun _ => []) 2 tB) 3 tY) 4 p) 5 tA)
        9 [true]) 22 (List.replicate p.length false)) 20 tY) 23 p := by
  have h₁ : Function.Injective (![0, 4, 26, 27] : Fin 4 → Fin 28) := by decide
  have h₂ : Function.Injective (![0, 5, 26, 27] : Fin 4 → Fin 28) := by decide
  simp only [pairRead, pairSetup, run_seq]
  rw [FramedKit.run_map_unfrP h₁ _ p (encodeTuple [tA])
    (by simp [pairStore, encodeTuple_cons]) (by simp [pairStore])]
  rw [FramedKit.run_map_unfrP h₂ _ tA []
    (by simp [pairStore, encodeTuple_single]) (by simp [pairStore])]
  simp only [run_prim, Prim.apply]
  funext x
  simp only [pairStore, Function.update_apply]
  fin_cases x <;> simp [carryOp_zeroOp_snd]

theorem run_pair_outer {n : ℕ} (p : List Bool) (hp : p.length = n) (a b y : Fin n → List Bool) :
    run (map pairU outerP)
      (Function.update (Function.update (Function.update (Function.update (Function.update
        (Function.update (Function.update (Function.update (fun _ => []) 2
        (encodeTuple (List.ofFn b))) 3 (encodeTuple (List.ofFn y))) 4 p) 5
        (encodeTuple (List.ofFn a))) 9 [true]) 22 (List.replicate p.length false)) 20
        (encodeTuple (List.ofFn y))) 23 p) =
      Function.update (Function.update (Function.update (Function.update (Function.update
        (Function.update (Function.update (Function.update (Function.update (fun _ => []) 2
        (encodeTuple (outerF (List.ofFn a) (List.replicate n false) (List.ofFn b) (List.ofFn y)
          []).1)) 3 (encodeTuple (List.ofFn y))) 4 p) 5 (encodeTuple (List.ofFn a))) 9 [true])
        22 (List.replicate n false)) 20
        (encodeTuple (outerF (List.ofFn a) (List.replicate n false) (List.ofFn b) (List.ofFn y)
          []).2.1))
        21 (flagW (outerF (List.ofFn a) (List.replicate n false) (List.ofFn b) (List.ofFn y)
          []).2.2.1))
        7 (outerF (List.ofFn a) (List.replicate n false) (List.ofFn b) (List.ofFn y) []).2.2.2 := by
  have hu : Function.Injective pairU := by decide
  rw [run_map_outerP hu _ (by
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [pairU])
    (List.ofFn a) (by simp [pairU]) (List.ofFn b) (List.ofFn y) (by simp [pairU])
    (by simp [pairU]) (by simp [pairU])]
  have e19 : (pairU 19) = 23 := rfl
  have e20 : (pairU 20) = 4 := rfl
  have e18 : (pairU 18) = 22 := rfl
  have e2 : (pairU 2) = 7 := rfl
  simp only [e19, e20, e18, e2, Function.update_apply]
  simp only [Fin.isValue, Fin.reduceEq, ↓reduceIte]
  have key := iterate_outerStep (List.ofFn a) (List.replicate n false) (List.ofFn b)
    (List.ofFn y) []
  simp only [List.length_ofFn] at key
  simp only [hp, key]
  funext x
  simp only [pairU, Function.update_apply]
  fin_cases x <;> simp

/-- The store after the double loop. -/
def pairStore₃ (T2 tY p tA cz T20 : List Bool) (f : Bool) (c : List Bool) : Store 28 :=
  Function.update (Function.update (Function.update (Function.update (Function.update
    (Function.update (Function.update (Function.update (Function.update (fun _ => []) 2 T2) 3 tY)
    4 p) 5 tA) 9 [true]) 22 cz) 20 T20) 21 (flagW f)) 7 c

theorem run_map_catP {k : ℕ} {u : Fin 3 → Fin k} (hu : Function.Injective u) (s : Store k) :
    run (map u catP) s = Function.update (Function.update (Function.update s (u 0)
      (s (u 0) ++ s (u 1))) (u 1) []) (u 2) [] := by
  rw [run_map hu, run_catP (s ∘ u), extend_update hu, extend_update hu, extend_update hu,
    extend_comp_self]
  rfl

theorem run_map_stripP {k : ℕ} {u : Fin 4 → Fin k} (hu : Function.Injective u) (s : Store k)
    (h2 : s (u 2) = []) (h3 : s (u 3) = [true]) :
    run (map u stripP) s =
      Function.update (Function.update s (u 0) (dropZeros (s (u 0)))) (u 1) [] := by
  rw [run_map hu, run_stripP (s ∘ u) h2 h3, extend_update hu, extend_update hu, extend_comp_self]
  rfl

theorem run_pairOut_tail (s : Store 28) (h26 : s 26 = []) (h27 : s 27 = []) :
    run (prim (.copy 1 24)) (run (map ![24, 25, 26] catP) (run (map ![25, 26, 27] frP)
      (run (map ![24, 26, 27] frP) s))) 1 = encodeTuple [s 24, s 25] := by
  have h₁ : Function.Injective (![24, 26, 27] : Fin 3 → Fin 28) := by decide
  have h₂ : Function.Injective (![25, 26, 27] : Fin 3 → Fin 28) := by decide
  have h₃ : Function.Injective (![24, 25, 26] : Fin 3 → Fin 28) := by decide
  rw [FramedKit.run_map_frP h₁ _ (by simp [h27])]
  rw [FramedKit.run_map_frP h₂ _ (by simp [h27])]
  rw [run_map_catP h₃]
  simp [run_prim, Prim.apply, encodeTuple_cons, show encodeTuple [] = [] from rfl]

/-- **Output on abort**: `[]` and the first word of the companion tuple. -/
theorem run_pairOut_abort (T2 key r p tA cz T20 c : List Bool) :
    run pairOut (pairStore₃ T2 (MultiTapeTM.frame key ++ r) p tA cz T20 false c) 1 =
      encodeTuple [[], key] := by
  have hU : Function.Injective (![3, 25, 26, 27] : Fin 4 → Fin 28) := by decide
  simp only [pairOut, run_seq, run_ifBlank]
  simp only [pairStore₃, flagW, Bool.false_eq_true, ↓reduceIte, Function.update_apply]
  simp only [Fin.isValue, Fin.reduceEq, ↓reduceIte]
  rw [FramedKit.run_map_unfrP hU _ key r (by simp [pairStore₃]) (by simp [pairStore₃])]
  rw [run_pairOut_tail _ (by simp) (by simp)]
  simp

/-- **Output on a match**: `true :: Nat.bits (bval c)` and the first word of `T20`. -/
theorem run_pairOut_found (T2 tY p tA cz key r c : List Bool) :
    run pairOut (pairStore₃ T2 tY p tA cz (MultiTapeTM.frame key ++ r) true c) 1 =
      encodeTuple [true :: (bval c).bits, key] := by
  have hS : Function.Injective (![7, 26, 27, 9] : Fin 4 → Fin 28) := by decide
  have hR : Function.Injective (![7, 24, 26] : Fin 3 → Fin 28) := by decide
  have hU : Function.Injective (![20, 25, 26, 27] : Fin 4 → Fin 28) := by decide
  simp only [pairOut, run_seq, run_ifBlank]
  simp only [pairStore₃, flagW, ↓reduceIte, Function.update_apply]
  simp only [Fin.isValue, Fin.reduceEq, ↓reduceIte, reduceCtorEq]
  rw [run_map_stripP hS _ (by simp) (by simp)]
  rw [run_map_revP hR, run_prim (.cons 24 true)]
  simp only [Prim.apply]
  rw [FramedKit.run_map_unfrP hU _ key r (by simp) (by simp)]
  rw [run_pairOut_tail _ (by simp) (by simp)]
  simp [dropZeros_eq]

/-- The message of `pairP`: `true :: Nat.bits i` on the match `(i, j)`, `[]` on none. -/
def pairMsg {m n : ℕ} : Option (Fin m × Fin n) → List Bool
  | none => []
  | some (i, _) => true :: i.val.bits

/-- The key of `pairP`: the companion word `y j` on the match `(i, j)`, `y 0` on none. -/
def pairKey {n : ℕ} (y : Fin (n + 1) → List Bool) {m : ℕ} : Option (Fin m × Fin (n + 1)) → List Bool
  | none => y 0
  | some (_, j) => y j

theorem bval_replicate_false (n : ℕ) : bval (List.replicate n false) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simpa [List.replicate_succ, bval_cons] using ih

/-- **The law of `pairP`**: on `encodeTuple [p, encodeTuple (List.ofFn a)]` (tape `0`, with
`|p| = n + 1`), `encodeTuple (List.ofFn b)` (tape `2`) and `encodeTuple (List.ofFn y)` (tape `3`),
tape `1` ends with `encodeTuple [pairMsg r, pairKey y r]` for `r = matchPair a b`. -/
theorem run_pairP {n : ℕ} (p : List Bool) (hp : p.length = n + 1)
    (a b y : Fin (n + 1) → List Bool) :
    run pairP (pairStore (encodeTuple [p, encodeTuple (List.ofFn a)])
      (encodeTuple (List.ofFn b)) (encodeTuple (List.ofFn y))) 1 =
      encodeTuple [pairMsg (matchPair a b), pairKey y (matchPair a b)] := by
  rw [pairP, run_seq, run_seq, run_seq, ← run_seq pairRead pairSetup]
  rw [run_pairRead_setup, run_pair_outer p hp, outerF_ofFn]
  cases hm : matchPair a b with
  | none =>
    have e := run_pairOut_abort (encodeTuple []) (y 0) (encodeTuple (List.ofFn fun j => y j.succ))
      p (encodeTuple (List.ofFn a)) (List.replicate (n + 1) false) (encodeTuple [])
      (if n + 1 = 0 then [] else inc^[n + 1] (List.replicate (n + 1) false))
    rw [← encodeTuple_cons, ← List.ofFn_succ] at e
    exact e
  | some ij =>
    obtain ⟨i, j⟩ := ij
    have hj : (List.ofFn y).drop j = y j :: (List.ofFn y).drop (j + 1) := by
      rw [List.drop_eq_getElem_cons (by rw [List.length_ofFn]; exact j.isLt), List.getElem_ofFn]
    have e := run_pairOut_found (encodeTuple ((List.ofFn b).drop j)) (encodeTuple (List.ofFn y)) p
      (encodeTuple (List.ofFn a)) (List.replicate (n + 1) false) (y j)
      (encodeTuple ((List.ofFn y).drop (j + 1))) (inc^[i] (List.replicate (n + 1) false))
    rw [← encodeTuple_cons, ← hj] at e
    have hb := (bval_iterate_inc (List.replicate (n + 1) false) (bval_replicate_false _) i
      (by rw [List.length_replicate]; exact i.isLt.trans (Nat.lt_two_pow_self))).1
    rw [hb] at e
    simp only [pairMsg, pairKey]
    exact e

/-! ### Uniform bounds -/

theorem noGrow_outerP : outerP.NoGrow := rfl

theorem noGrow_stripP : stripP.NoGrow := rfl

theorem tbC_outerP : tbC outerP = 197 := rfl

theorem tbD_outerP : tbD outerP = 4 := rfl

/-- The double loop, on any tapes: at most `197 (M + 1)⁴` steps, no word lengthened. -/
theorem ubp_map_outerP {k : ℕ} (u : Fin 21 → Fin k) (M : ℕ) :
    UBP (map u outerP) M (197 * (M + 1) ^ 4) M := by
  have h := ubp_global (map u outerP) M
  rw [timeBound_map, lenBound_map, lenBound_eq outerP noGrow_outerP] at h
  refine h.mono ?_ le_rfl
  have := timeBound_le outerP noGrow_outerP M
  rwa [tbC_outerP, tbD_outerP] at this

theorem ubp_map_stripP {k : ℕ} (u : Fin 4 → Fin k) (M : ℕ) :
    UBP (map u stripP) M (21 * (M + 1) ^ 2) M := by
  have h := ubp_global (map u stripP) M
  rw [timeBound_map, lenBound_map, lenBound_eq stripP noGrow_stripP] at h
  refine h.mono ?_ le_rfl
  exact timeBound_le stripP noGrow_stripP M

/-- The time of `catP` from tapes at most `M`. -/
def catT (M : ℕ) : ℕ := revT M

theorem ubp_map_catP {k : ℕ} (u : Fin 3 → Fin k) (M : ℕ) :
    UBP (map u catP) M (catT M) (2 * M) := by
  have hb : ∀ M', UBP (map u (prim (.snocHead 0 1) ⨾ prim (.tail 1))) M'
      (2 * (M' + 1) + 3 + (2 * (M' + 2) + 3)) (M' + 1) := fun M' =>
    ((ubp_prim (.snocHead (u 0) (u 1)) M').seq (ubp_prim0 (.tail (u 1)) rfl (M' + 1))).mono
      (by omega) le_rfl
  have h := (ubp_prim0 (.copy (u 2) (u 1)) rfl M).seq (ubp_loop (u 2) _ 1 _ hb M)
  refine h.mono (le_of_eq ?_) (by omega)
  simp only [catT, revT]

theorem UBP.ifBlank_add {k : ℕ} {i : Fin k} {p q : Prog k} {M T U M' : ℕ} (hp : UBP p M T M')
    (hq : UBP q M U M') : UBP (ifBlank i p q) M (T + U + 1) M' :=
  (ubp_ifBlank hp hq).mono (by omega) (by simp)

/-- The time of `pairP` from tapes at most `M` (with `A = 4 M + 1`). -/
def pairT (M : ℕ) : ℕ :=
  unfrT M + unfrT (2 * M) + (2 * (4 * M + 1) + 3) + 4 * (2 * (4 * M + 2) + 3) +
    197 * (4 * M + 2) ^ 4 +
    (unfrT (4 * M + 1) + (21 * (4 * M + 2) ^ 2 + revT (4 * M + 1) + (2 * (8 * M + 3) + 3) +
      unfrT (8 * M + 3)) + 1) +
    frT (16 * M + 6) + frT (48 * M + 19) + catT (144 * M + 58) + (2 * (288 * M + 117) + 3)

/-- **The uniform bound of `pairP`.** -/
theorem ubp_pairP (M : ℕ) : UBP pairP M (pairT M) (288 * M + 116) := by
  have r1 := ubp_map_unfrP (![0, 4, 26, 27] : Fin 4 → Fin 28) M
  have r2 := ubp_map_unfrP (![0, 5, 26, 27] : Fin 4 → Fin 28) (2 * M)
  have s1 := ubp_prim (.snoc (9 : Fin 28) true) (2 * (2 * M))
  have s2 := ubp_prim0 (.copy (22 : Fin 28) 4) rfl (2 * (2 * M) + 1)
  have s3 := ubp_prim0 (.carry zeroOp (22 : Fin 28) 22) rfl (2 * (2 * M) + 1)
  have s4 := ubp_prim0 (.copy (20 : Fin 28) 3) rfl (2 * (2 * M) + 1)
  have s5 := ubp_prim0 (.copy (23 : Fin 28) 4) rfl (2 * (2 * M) + 1)
  have ho := ubp_map_outerP pairU (2 * (2 * M) + 1)
  have t1 := (ubp_map_unfrP (![3, 25, 26, 27] : Fin 4 → Fin 28) (2 * (2 * M) + 1)).mono le_rfl
    (show 2 * (2 * (2 * M) + 1) ≤ 2 * (2 * (2 * (2 * M) + 1) + 1) by omega)
  have e1 := ubp_map_stripP (![7, 26, 27, 9] : Fin 4 → Fin 28) (2 * (2 * M) + 1)
  have e2 := ubp_map_revP (![7, 24, 26] : Fin 3 → Fin 28) (2 * (2 * M) + 1)
  have e3 := ubp_prim (.cons (24 : Fin 28) true) (2 * (2 * (2 * M) + 1))
  have e4 := ubp_map_unfrP (![20, 25, 26, 27] : Fin 4 → Fin 28) (2 * (2 * (2 * M) + 1) + 1)
  have hthen := t1
  have helse := e1.seq (e2.seq (e3.seq e4))
  have hout := UBP.ifBlank_add (i := (21 : Fin 28)) hthen
    helse
  have f1 := ubp_map_frP (![24, 26, 27] : Fin 3 → Fin 28) (2 * (2 * (2 * (2 * M) + 1) + 1))
  have f2 := ubp_map_frP (![25, 26, 27] : Fin 3 → Fin 28)
    (3 * (2 * (2 * (2 * (2 * M) + 1) + 1)) + 1)
  have f3 := ubp_map_catP (![24, 25, 26] : Fin 3 → Fin 28)
    (3 * (3 * (2 * (2 * (2 * (2 * M) + 1) + 1)) + 1) + 1)
  have f4 := ubp_prim0 (.copy (1 : Fin 28) 24) rfl
    (2 * (3 * (3 * (2 * (2 * (2 * (2 * M) + 1) + 1)) + 1) + 1))
  have h : UBP pairP M _ _ :=
    (r1.seq r2).seq ((s1.seq (s2.seq (s3.seq (s4.seq s5)))).seq (ho.seq
      ((hout.seq (f1.seq (f2.seq (f3.seq f4)))))))
  refine h.mono (le_of_eq ?_) (by omega)
  simp only [pairT]
  ring_nf

/-- The time of `pairP` is quartic: at most `600000 (M + 1)⁴`. -/
theorem pairT_le (M : ℕ) : pairT M ≤ 600000 * (M + 1) ^ 4 := by
  simp only [pairT, unfrT, frT, revT, catT]
  ring_nf
  nlinarith [Nat.zero_le (M ^ 4), Nat.zero_le (M ^ 3), Nat.zero_le (M ^ 2), Nat.zero_le M]

/-! ### The compiled machine -/

/-- **The closed phase of `pairP`** in the word specification of cslib-frontier: from any store
whose words are at most `M` long, the compiled machine realizes the point mass at
`run pairP s` within `600000 (M + 1)⁴` steps (for `RunsWords.ofClosed`). -/
theorem compile_pairP_runsWords (x : List Bool) (s : Store 28) (M : ℕ) (hM : maxLen s ≤ M)
    (out₀ : List Bool) :
    (compile pairP).RunsWords x s out₀ (600000 * (M + 1) ^ 4)
      (ProbOracleComp.sample (pure (run pairP s))) id (fun _ => []) := by
  have h := compile_runsWordsT pairP pairP_wf x (fun _ => M) s out₀ ((fits_const_iff s M).mpr hM)
  rw [denote_eq_run_of_coinFree pairP pairP_coinFree] at h
  exact h.mono (((ubp_pairP M) (fun _ => M) (fun _ => le_rfl)).1.trans (pairT_le M))

end SigabaNeo.Tape.Prog
