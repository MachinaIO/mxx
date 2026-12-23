import MxxStd.Machines.Prog.FramedKit
import MxxStd.Machines.Prog.UBP

/-!
# Selecting a component of a tuple by a binary index

Coin-free tape programs that pick the `i`-th word of a tuple `encodeTuple es` when `i` is given
in binary, as `Nat.bits i` (cslib's `MultiTapeTM.encNat`, little-endian):

* `bval w`: the value of `w` read **big-endian**; `bval (Nat.bits i).reverse = i`
  (`bval_reverse_bits`).
* Digit operations of the `carry` primitive (which runs from the last digit to the first, so it
  computes big-endian arithmetic): `decOp` decrements (`carryOp_decOp_pos`), `orOp` writes, in the
  first digit, whether the word is nonzero (`hd_carryOp_orOp`).
* `revP : Prog 3`: tape `1 := reverse (s 0) ++ s 1`, consuming tape `0` (`run_revP`).
* `skipFrP : Prog 3`: drop the first frame of tape `0`, so `encodeTuple es` becomes
  `encodeTuple es.tail` (`run_skipP`).
* `frameSelP : Prog 6`: on `A = encodeTuple es` (tape `0`) and a big-endian counter `R` (tape `1`), for
  each bit of tape `2` (a round counter): if `R ≠ 0`, drop a frame of `A` and decrement `R`
  (`run_frameSelP`). With at least `bval R` rounds, `A` becomes `encodeTuple (es.drop (bval R))`
  (`selIter_fst`). It never lengthens a word (`noGrow_selP`), so its time is at most
  `tbC frameSelP * (L + 1) ^ 3` (`ubp_selP`).
-/

namespace SigabaNeo.Tape

open Cslib Turing

/-! ### Big-endian values -/

/-- The value of a word read big-endian (first digit most significant). -/
def bval : List Bool → ℕ
  | [] => 0
  | x :: xs => (if x then 2 ^ xs.length else 0) + bval xs

/-- The value of a word read little-endian (as `Nat.bits`). -/
def lval : List Bool → ℕ
  | [] => 0
  | b :: l => (if b then 1 else 0) + 2 * lval l

@[simp] theorem bval_nil : bval [] = 0 := rfl

theorem bval_cons (x : Bool) (xs : List Bool) :
    bval (x :: xs) = (if x then 2 ^ xs.length else 0) + bval xs := rfl

theorem bval_append_single (l : List Bool) (b : Bool) :
    bval (l ++ [b]) = 2 * bval l + (if b then 1 else 0) := by
  induction l with
  | nil => simp [bval]
  | cons x xs ih =>
    simp only [List.cons_append, bval_cons, ih, List.length_append, List.length_singleton,
      pow_succ]
    split_ifs <;> ring

theorem bval_reverse (l : List Bool) : bval l.reverse = lval l := by
  induction l with
  | nil => rfl
  | cons b l ih => rw [List.reverse_cons, bval_append_single, ih, lval]; ring

theorem lval_bits (n : ℕ) : lval n.bits = n := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp [lval]
    · rcases Nat.even_or_odd' n with ⟨m, rfl | rfl⟩
      · have hm : m ≠ 0 := by omega
        rw [Nat.bit0_bits m hm, lval, ih m (by omega)]
        simp
      · rw [Nat.bit1_bits m, lval, ih m (by omega)]
        simp; ring

theorem bval_reverse_bits (n : ℕ) : bval n.bits.reverse = n := by
  rw [bval_reverse, lval_bits]

theorem bval_lt (l : List Bool) : bval l < 2 ^ l.length := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    rw [bval_cons, List.length_cons, pow_succ]
    split_ifs <;> omega

theorem bval_replicate_true (m : ℕ) : bval (List.replicate m true) + 1 = 2 ^ m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    rw [List.replicate_succ, bval_cons, List.length_replicate, pow_succ]
    simp only [↓reduceIte]
    omega

theorem bval_eq_zero_cons {x : Bool} {xs : List Bool} (h : bval (x :: xs) = 0) :
    x = false ∧ bval xs = 0 := by
  rw [bval_cons] at h
  cases x
  · simpa using h
  · simp only [↓reduceIte] at h
    have := Nat.one_le_two_pow (n := xs.length)
    omega

/-! ### Big-endian digit operations -/

/-- Decrement by one; the carry is the *negated* borrow (so the borrow into the last digit is
`1`). -/
def decOp : DigitOp := fun x _ c => (xor x !c, !(!x && !c))

/-- The running disjunction: every digit becomes the disjunction of itself and the later digits. -/
def orOp : DigitOp := fun x _ c => (x || c, x || c)

theorem carryOp_decOp_zero (R ys : List Bool) (h : bval R = 0) :
    carryOp decOp R ys = (false, List.replicate R.length true) := by
  induction R generalizing ys with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨rfl, h'⟩ := bval_eq_zero_cons h
    simp only [carryOp, ih ys.tail h', decOp, List.length_cons, List.replicate_succ]
    rfl

theorem carryOp_decOp_pos (R ys : List Bool) (h : 0 < bval R) :
    (carryOp decOp R ys).1 = true ∧ bval (carryOp decOp R ys).2 = bval R - 1 := by
  induction R generalizing ys with
  | nil => simp at h
  | cons x xs ih =>
    rcases Nat.eq_zero_or_pos (bval xs) with h0 | hpos
    · have hz := carryOp_decOp_zero xs ys.tail h0
      have hx : x = true := by
        cases x
        · rw [bval_cons, h0] at h; simp at h
        · rfl
      subst hx
      simp only [carryOp, hz, decOp, bval_cons, List.length_replicate]
      have := bval_replicate_true xs.length
      simp only [Bool.not_false, Bool.xor_true, Bool.not_true, Bool.false_and, Bool.not_false,
        ↓reduceIte, Bool.false_eq_true, zero_add, h0, add_zero, true_and]
      omega
    · obtain ⟨h1, h2⟩ := ih ys.tail hpos
      simp only [carryOp, h1, decOp, bval_cons, length_carryOp, h2]
      cases x
      · simp
      · simp [Nat.add_sub_assoc (show 1 ≤ bval xs from hpos)]

theorem carryOp_orOp (R ys : List Bool) :
    (carryOp orOp R ys).1 = decide (0 < bval R) ∧ hd (carryOp orOp R ys).2 = decide (0 < bval R) := by
  induction R generalizing ys with
  | nil => simp [carryOp]
  | cons x xs ih =>
    have h1 := (ih ys.tail).1
    simp only [carryOp, h1, orOp, bval_cons, hd_cons, and_self]
    have := Nat.one_le_two_pow (n := xs.length)
    cases x <;> simp

theorem hd_carryOp_orOp (R ys : List Bool) :
    hd (carryOp orOp R ys).2 = decide (0 < bval R) := (carryOp_orOp R ys).2

end SigabaNeo.Tape

namespace SigabaNeo.Tape.Prog

open Cslib Turing

/-! ### Reversal -/

/-- **Reverse tape `0` onto the front of tape `1`** (counter `2`). -/
def revP : Prog 3 := prim (.copy 2 0) ⨾ loop 2 (prim (.consHead 1 0) ⨾ prim (.tail 0))

/-- The abstract round of `revP`. -/
def revStep (a : List Bool × List Bool) : List Bool × List Bool := (a.1.tail, a.1.take 1 ++ a.2)

theorem iterate_revStep : ∀ (r d : List Bool), revStep^[r.length] (r, d) = ([], r.reverse ++ d)
  | [], d => rfl
  | b :: r, d => by
    rw [List.length_cons, Function.iterate_succ_apply]
    simp only [revStep, List.tail_cons, List.take_succ_cons, List.take_zero]
    rw [iterate_revStep r, List.reverse_cons, List.append_assoc]

/-- **The law of `revP`.** -/
theorem run_revP (s : Store 3) :
    run revP s = Function.update (Function.update (Function.update s 0 []) 1
      ((s 0).reverse ++ s 1)) 2 [] := by
  let G : List Bool × List Bool → Store 3 := fun a => Function.update (Function.update s 0 a.1) 1 a.2
  have hl := run_loop_iter 2 (prim (.consHead 1 0) ⨾ prim (.tail 0)) G revStep
    (fun _ => True) (fun a w _ => by
      funext t
      simp only [G, revStep, run_seq, run_prim, Prim.apply, Function.update_apply]
      try (fin_cases t <;> simp)) (fun _ _ => trivial) (s 0) (s 0, s 1) trivial
  have hs : Function.update s 2 (s 0) = Function.update (G (s 0, s 1)) 2 (s 0) := by
    funext t
    simp only [G, Function.update_apply]
    try (fin_cases t <;> simp)
  simp only [revP, run_seq, run_prim, Prim.apply]
  rw [hs, hl, iterate_revStep]

theorem coinFree_revP : revP.CoinFree := rfl

theorem wf_revP : revP.WF := by
  simp [revP, WF, Preserves, Prim.writes]

/-! ### Skipping a frame -/

/-- One round of `skipFrP`: unless done (tape `2` nonblank), drop a pair `true b`, or the
terminator `false` (then mark done). -/
def skipFrBody : Prog 3 :=
  ifBlank 2 (ifBit 0 (prim (.tail 0) ⨾ prim (.tail 0)) (prim (.pop 0 2))) (prim (.copy 2 2))

/-- **Drop the first frame of tape `0`** (counter `1`, flag `2`, blank before and after). -/
def skipFrP : Prog 3 := prim (.copy 1 0) ⨾ loop 1 skipFrBody ⨾ prim (.clear 2)

/-- The abstract round of `skipFrP`. -/
def skipFrStep (a : List Bool × Bool) : List Bool × Bool :=
  if a.2 then a else
    match a.1 with
    | true :: r => (r.tail, false)
    | false :: r => (r, true)
    | [] => ([], false)

theorem iterate_skipFrStep_done (r : List Bool) : ∀ n, skipFrStep^[n] (r, true) = (r, true)
  | 0 => rfl
  | n + 1 => by rw [Function.iterate_succ_apply]; exact iterate_skipFrStep_done r n

theorem iterate_skipFrStep_nil : ∀ n, skipFrStep^[n] ([], false) = ([], false)
  | 0 => rfl
  | n + 1 => by rw [Function.iterate_succ_apply]; exact iterate_skipFrStep_nil n

theorem iterate_skipFrStep (r : List Bool) : ∀ (u : List Bool) (n : ℕ), u.length + 1 ≤ n →
    skipFrStep^[n] (MultiTapeTM.frame u ++ r, false) = (r, true)
  | [], n + 1, _ => by
    rw [Function.iterate_succ_apply, frame_nil]
    exact iterate_skipFrStep_done r n
  | b :: u, n + 1, h => by
    rw [Function.iterate_succ_apply, frame_cons]
    simp only [skipFrStep, List.cons_append, Bool.false_eq_true, ↓reduceIte, List.tail_cons]
    exact iterate_skipFrStep r u n (by simp at h; omega)

/-- The store of an abstract state of `skipFrP`. -/
def skipFrG (s : Store 3) (a : List Bool × Bool) : Store 3 :=
  Function.update (Function.update s 0 a.1) 2 (if a.2 then [false] else [])

theorem run_skipFrBody (s : Store 3) (a : List Bool × Bool) (w : List Bool) :
    run skipFrBody (Function.update (skipFrG s a) 1 w) = Function.update (skipFrG s (skipFrStep a)) 1 w := by
  obtain ⟨r, d⟩ := a
  funext t
  cases d
  · rcases r with _ | ⟨b, r⟩
    · simp [skipFrBody, skipFrG, skipFrStep, run_ifBlank, run_ifBit, run_prim, Prim.apply,
        Function.update_apply]
      fin_cases t <;> simp
    · cases b
      · simp [skipFrBody, skipFrG, skipFrStep, run_ifBlank, run_ifBit, run_prim, Prim.apply,
          Function.update_apply]
        fin_cases t <;> simp
      · simp [skipFrBody, skipFrG, skipFrStep, run_ifBlank, run_ifBit, run_prim, Prim.apply,
          Function.update_apply]
        fin_cases t <;> simp
  · simp [skipFrBody, skipFrG, skipFrStep, run_ifBlank, run_prim, Prim.apply, Function.update_apply]
    fin_cases t <;> simp

/-- **The law of `skipFrP`** on a tuple: `encodeTuple es` becomes `encodeTuple es.tail`. -/
theorem run_skipFrP (s : Store 3) (es : List (List Bool)) (h0 : s 0 = encodeTuple es)
    (h2 : s 2 = []) :
    run skipFrP s = Function.update (Function.update s 0 (encodeTuple es.tail)) 1 [] := by
  have hl := run_loop_iter 1 skipFrBody (skipFrG s) skipFrStep (fun _ => True)
    (fun a w _ => run_skipFrBody s a w) (fun _ _ => trivial) (s 0) (s 0, false) trivial
  have hs : Function.update s 1 (s 0) = Function.update (skipFrG s (s 0, false)) 1 (s 0) := by
    funext t
    simp only [skipFrG, Bool.false_eq_true, ↓reduceIte, Function.update_apply]
    fin_cases t <;> simp <;> first | exact h2 | exact h2.symm
  simp only [skipFrP, run_seq, run_prim, Prim.apply]
  rw [hs, hl]
  cases es with
  | nil =>
    rw [h0, show encodeTuple [] = [] from rfl, List.length_nil, Function.iterate_zero_apply]
    funext t
    simp only [skipFrG, Bool.false_eq_true, ↓reduceIte, Function.update_apply]
    fin_cases t <;> simp [h2] <;> rfl
  | cons u es =>
    rw [h0, encodeTuple_cons, iterate_skipFrStep _ u _ (by simp; omega)]
    funext t
    simp only [skipFrG, ↓reduceIte, Function.update_apply, List.tail_cons]
    fin_cases t <;> simp [h2]

theorem coinFree_skipFrP : skipFrP.CoinFree := rfl

theorem wf_skipFrP : skipFrP.WF := by
  simp [skipFrP, skipFrBody, WF, Preserves, Prim.writes]

theorem noGrow_skipFrP : skipFrP.NoGrow := rfl

theorem run_map_skipFrP {k : ℕ} {u : Fin 3 → Fin k} (hu : Function.Injective u) (s : Store k)
    (es : List (List Bool)) (h0 : s (u 0) = encodeTuple es) (h2 : s (u 2) = []) :
    run (map u skipFrP) s =
      Function.update (Function.update s (u 0) (encodeTuple es.tail)) (u 1) [] := by
  rw [run_map hu, run_skipFrP (s ∘ u) es h0 h2, extend_update hu, extend_update hu,
    extend_comp_self]

/-! ### Selection by a big-endian counter -/

/-- The tapes `0` (tuple), `4` (counter), `5` (flag) of the frame skipper inside `frameSelP`. -/
def selSkip : Fin 3 → Fin 6 := ![0, 4, 5]

theorem selSkip_injective : Function.Injective selSkip := by decide

/-- One round of `frameSelP`: `Z := [R ≠ 0]` (tape `3`); if so, drop a frame of tape `0` and decrement
tape `1`. -/
def selBody : Prog 6 :=
  prim (.copy 3 1) ⨾ prim (.carry orOp 3 3) ⨾
    ifBit 3 (map selSkip skipFrP ⨾ prim (.carry decOp 1 1)) (prim (.copy 3 3)) ⨾
    prim (.clear 3)

/-- **Select by a big-endian counter**: for each bit of tape `2`, one round of `selBody`. -/
def frameSelP : Prog 6 := loop 2 selBody

/-- The abstract round of `frameSelP`. -/
def selStep (a : List (List Bool) × List Bool) : List (List Bool) × List Bool :=
  if 0 < bval a.2 then (a.1.tail, (carryOp decOp a.2 a.2).2) else a

/-- The store of an abstract state of `frameSelP`. -/
def frameSelG (s : Store 6) (a : List (List Bool) × List Bool) : Store 6 :=
  Function.update (Function.update s 0 (encodeTuple a.1)) 1 a.2

theorem run_selBody (s : Store 6) (h3 : s 3 = []) (h4 : s 4 = []) (h5 : s 5 = [])
    (a : List (List Bool) × List Bool) (w : List Bool) :
    run selBody (Function.update (frameSelG s a) 2 w) = Function.update (frameSelG s (selStep a)) 2 w := by
  obtain ⟨es, R⟩ := a
  have e1 : (Function.update (frameSelG s (es, R)) 2 w) 1 = R := by simp [frameSelG]
  simp only [selBody, run_seq, run_prim, Prim.apply, run_ifBit, e1, Function.update_self,
    Function.update_idem, hd_carryOp_orOp]
  by_cases hR : 0 < bval R
  · simp only [hR, decide_true, ↓reduceIte, selStep]
    rw [run_map_skipFrP selSkip_injective _ es (by simp [selSkip, frameSelG])
      (by simp [selSkip, frameSelG, h5])]
    funext t
    simp only [frameSelG, selSkip, Function.update_apply]
    fin_cases t <;> simp [h3, h4]
  · simp only [hR, decide_false, Bool.false_eq_true, ↓reduceIte, selStep]
    funext t
    simp only [frameSelG, Function.update_apply]
    fin_cases t <;> simp [h3]

/-- **The law of `frameSelP`**: `|s 2|` abstract rounds; tape `2` ends blank. -/
theorem run_frameSelP (s : Store 6) (h3 : s 3 = []) (h4 : s 4 = []) (h5 : s 5 = [])
    (es : List (List Bool)) (h0 : s 0 = encodeTuple es) :
    run frameSelP s = Function.update (frameSelG s (selStep^[(s 2).length] (es, s 1))) 2 [] := by
  have hs : s = Function.update (frameSelG s (es, s 1)) 2 (s 2) := by
    funext t
    simp only [frameSelG, Function.update_apply]
    fin_cases t <;> simp [h0]
  conv_lhs => rw [hs]
  exact run_loop_iter 2 selBody (frameSelG s) selStep (fun _ => True)
    (fun a w _ => run_selBody s h3 h4 h5 a w) (fun _ _ => trivial) (s 2) (es, s 1) trivial

theorem selStep_of_zero {a : List (List Bool) × List Bool} (h : bval a.2 = 0) : selStep a = a := by
  simp [selStep, h]

/-- **After enough rounds the tuple has lost its first `bval R` words.** -/
theorem selIter_fst : ∀ (m : ℕ) (es : List (List Bool)) (R : List Bool), bval R ≤ m →
    (selStep^[m] (es, R)).1 = es.drop (bval R)
  | 0, es, R, h => by simp [show bval R = 0 by omega]
  | m + 1, es, R, h => by
    rw [Function.iterate_succ_apply]
    by_cases hR : 0 < bval R
    · have hd := carryOp_decOp_pos R R hR
      rw [show selStep (es, R) = (es.tail, (carryOp decOp R R).2) by simp [selStep, hR],
        selIter_fst m _ _ (by omega), hd.2, List.drop_tail]
      congr 1
      omega
    · have h0 : bval R = 0 := by omega
      rw [selStep_of_zero h0, Function.iterate_fixed (selStep_of_zero h0), h0]
      rfl

theorem coinFree_selP : frameSelP.CoinFree := rfl

theorem noGrow_selP : frameSelP.NoGrow := rfl

theorem wf_selP : frameSelP.WF := wf_of_wfB (by decide)

theorem run_map_selP {k : ℕ} {u : Fin 6 → Fin k} (hu : Function.Injective u) (s : Store k)
    (h3 : s (u 3) = []) (h4 : s (u 4) = []) (h5 : s (u 5) = []) (es : List (List Bool))
    (h0 : s (u 0) = encodeTuple es) :
    run (map u frameSelP) s =
      Function.update (Function.update (Function.update s (u 0)
        (encodeTuple (selStep^[(s (u 2)).length] (es, s (u 1))).1)) (u 1)
        (selStep^[(s (u 2)).length] (es, s (u 1))).2) (u 2) [] := by
  rw [run_map hu, run_frameSelP (s ∘ u) h3 h4 h5 es h0, frameSelG, extend_update hu, extend_update hu,
    extend_update hu, extend_comp_self]
  rfl

theorem run_map_revP {k : ℕ} {u : Fin 3 → Fin k} (hu : Function.Injective u) (s : Store k) :
    run (map u revP) s = Function.update (Function.update (Function.update s (u 0) []) (u 1)
      ((s (u 0)).reverse ++ s (u 1))) (u 2) [] := by
  rw [run_map hu, run_revP (s ∘ u), extend_update hu, extend_update hu, extend_update hu,
    extend_comp_self]
  rfl

/-! ### Picking a component by an optional binary index -/

/-- Tapes of `pickP` (`11` tapes): `0` the input, `1` the output, `2` the round counter (the
first input word), `3` the tuple, `4` the optional index, `5` the big-endian counter, `6`, `7`
the counter and flag of the frame reader, `8`, `9`, `10` the scratch of `frameSelP`. -/
def pickU₁ : Fin 4 → Fin 11 := ![0, 2, 6, 7]
def pickU₂ : Fin 4 → Fin 11 := ![0, 3, 6, 7]
def pickU₃ : Fin 4 → Fin 11 := ![0, 4, 6, 7]
def pickUr : Fin 3 → Fin 11 := ![4, 5, 6]
def pickUs : Fin 6 → Fin 11 := ![3, 5, 2, 8, 9, 10]
def pickUo : Fin 4 → Fin 11 := ![3, 1, 6, 7]
def pickUf : Fin 3 → Fin 11 := ![1, 6, 7]

/-- **Pick a component by an optional binary index.** On `encodeTuple [p, encodeTuple es, m]`
(tape `0`): if `m = []`, output `encodeTuple [[]]`; if `m = true :: Nat.bits i`, drop `i` frames
of the tuple (one round per bit of `p`, so `i ≤ |p|` is needed) and output
`encodeTuple [es[i]]` (tape `1`). -/
def pickRead : Prog 11 := map pickU₁ unfrP ⨾ map pickU₂ unfrP ⨾ map pickU₃ unfrP

@[inherit_doc pickRead]
def pickP : Prog 11 :=
  pickRead ⨾
  ifBlank 4 (prim (.snoc 1 false))
    (prim (.tail 4) ⨾ map pickUr revP ⨾ map pickUs frameSelP ⨾ map pickUo unfrP ⨾ map pickUf frP)

theorem pickP_coinFree : pickP.CoinFree := rfl

theorem pickP_wf : pickP.WF := wf_of_wfB (by decide)

/-- The store after reading the three input words. -/
theorem run_pickRead (p t m : List Bool) :
    run pickRead (inputStore 0 (encodeTuple [p, t, m])) =
      Function.update (Function.update (Function.update (fun _ => []) 2 p) 3 t) 4 m := by
  have h₁ : Function.Injective pickU₁ := by decide
  have h₂ : Function.Injective pickU₂ := by decide
  have h₃ : Function.Injective pickU₃ := by decide
  simp only [pickRead, run_seq]
  rw [FramedKit.run_map_unfrP h₁ _ p (encodeTuple [t, m])
    (by simp [pickU₁, inputStore, encodeTuple_cons]) (by simp [pickU₁, inputStore])]
  rw [FramedKit.run_map_unfrP h₂ _ t (encodeTuple [m])
    (by simp [pickU₁, pickU₂, inputStore, encodeTuple_cons])
    (by simp [pickU₁, pickU₂, inputStore])]
  rw [FramedKit.run_map_unfrP h₃ _ m []
    (by simp [pickU₁, pickU₂, pickU₃, inputStore, encodeTuple_single])
    (by simp [pickU₁, pickU₂, pickU₃, inputStore])]
  funext x
  simp only [pickU₁, pickU₂, pickU₃, inputStore, Function.update_apply]
  fin_cases x <;> simp

/-- **`pickP` without an index**: the output is `encodeTuple [[]]`. -/
theorem run_pickP_none (p t : List Bool) :
    run pickP (inputStore 0 (encodeTuple [p, t, []])) 1 = encodeTuple [[]] := by
  rw [pickP, run_seq, run_pickRead, run_ifBlank]
  simp [run_prim, Prim.apply, encodeTuple_single]

/-- **`pickP` with an index**: the output is `encodeTuple [es[i]]`. -/
theorem run_pickP_some (p : List Bool) (es : List (List Bool)) (i : ℕ) (hi : i < es.length)
    (hp : i ≤ p.length) :
    run pickP (inputStore 0 (encodeTuple [p, encodeTuple es, true :: i.bits])) 1 =
      encodeTuple [es[i]] := by
  have hr : Function.Injective pickUr := by decide
  have hs : Function.Injective pickUs := by decide
  have ho : Function.Injective pickUo := by decide
  have hf : Function.Injective pickUf := by decide
  rw [pickP, run_seq, run_pickRead, run_ifBlank]
  simp only [Function.update_self, reduceCtorEq, ↓reduceIte, run_seq, run_prim, Prim.apply,
    List.tail_cons, Function.update_idem]
  -- reverse the index
  set B : Store 11 := fun _ => []
  have e2 : run (map pickUr revP) (Function.update (Function.update (Function.update B 2 p) 3
      (encodeTuple es)) 4 i.bits) = Function.update (Function.update (Function.update B 2 p) 3
      (encodeTuple es)) 5 i.bits.reverse := by
    rw [run_map_revP hr]
    funext x
    simp only [pickUr, Function.update_apply]
    fin_cases x <;> simp [B]
  rw [e2]
  -- select
  set a := selStep^[p.length] (es, i.bits.reverse) with ha
  have e3 : run (map pickUs frameSelP) (Function.update (Function.update (Function.update B 2 p) 3
      (encodeTuple es)) 5 i.bits.reverse) =
      Function.update (Function.update B 3 (encodeTuple a.1)) 5 a.2 := by
    rw [run_map_selP hs _ (by simp [pickUs, B]) (by simp [pickUs, B]) (by simp [pickUs, B]) es
      (by simp [pickUs])]
    funext x
    simp only [pickUs, Function.update_apply]
    fin_cases x <;> simp [B, ha]
  rw [e3]
  have ha1 : a.1 = es[i] :: es.drop (i + 1) := by
    rw [ha, selIter_fst _ _ _ (by rw [bval_reverse_bits]; exact hp), bval_reverse_bits,
      List.drop_eq_getElem_cons hi]
  -- read the selected word
  rw [FramedKit.run_map_unfrP ho _ es[i] (encodeTuple (es.drop (i + 1)))
    (by simp [pickUo, ha1]; rw [List.drop_eq_getElem_cons hi, encodeTuple_cons]) (by simp [pickUo, B])]
  rw [FramedKit.run_map_frP hf _ (by simp [pickUf, pickUo, B])]
  simp [pickUf, pickUo, B, encodeTuple_single]

/-! ### Uniform bounds -/

theorem tbC_selP : tbC frameSelP = 44 := rfl

theorem tbD_selP : tbD frameSelP = 3 := rfl

/-- `frameSelP`, on any tapes: at most `44 (M + 1)³` steps, no word lengthened. -/
theorem ubp_map_selP {k : ℕ} (u : Fin 6 → Fin k) (M : ℕ) :
    UBP (map u frameSelP) M (44 * (M + 1) ^ 3) M := by
  have h := ubp_global (map u frameSelP) M
  rw [timeBound_map, lenBound_map, lenBound_eq frameSelP noGrow_selP] at h
  refine h.mono ?_ le_rfl
  have := timeBound_le frameSelP noGrow_selP M
  rwa [tbC_selP, tbD_selP] at this

/-- The time of `revP` from tapes at most `M`. -/
def revT (M : ℕ) : ℕ :=
  (2 * (M + 1) + 3) + (M * (2 * (M + 1 * M) + 3 +
    (2 * (M + 1 * M + 1) + 3 + (2 * (M + 1 * M + 2) + 3)) + 1) + 2)

/-- `revP`, on any tapes: at most `revT M` steps, words at most `2 M` long. -/
theorem ubp_map_revP {k : ℕ} (u : Fin 3 → Fin k) (M : ℕ) :
    UBP (map u revP) M (revT M) (2 * M) := by
  have hb : ∀ M', UBP (map u (prim (.consHead 1 0) ⨾ prim (.tail 0))) M'
      (2 * (M' + 1) + 3 + (2 * (M' + 2) + 3)) (M' + 1) := fun M' =>
    ((ubp_prim (.consHead (u 1) (u 0)) M').seq (ubp_prim0 (.tail (u 0)) rfl (M' + 1))).mono
      (by omega) le_rfl
  have h := (ubp_prim0 (.copy (u 2) (u 0)) rfl M).seq (ubp_loop (u 2) _ 1 _ hb M)
  refine h.mono (le_of_eq ?_) (by omega)
  simp only [revT]



/-- The time of `pickP` from tapes at most `n` long. -/
def pickT (n : ℕ) : ℕ :=
  unfrT n + unfrT (2 * n) + unfrT (4 * n) +
    (max (2 * (8 * n + 1) + 3)
      (2 * (8 * n + 1) + 3 + revT (8 * n) + 44 * (16 * n + 1) ^ 3 + unfrT (16 * n) +
        frT (32 * n)) + 1)

/-- The uniform bound of `pickP` from tapes at most `n` long. -/
theorem ubp_pickP (n : ℕ) : UBP pickP n (pickT n) (96 * n + 1) := by
  have h1 := ubp_map_unfrP pickU₁ n
  have h2 := ubp_map_unfrP pickU₂ (2 * n)
  have h3 := ubp_map_unfrP pickU₃ (2 * (2 * n))
  have hthen := ubp_prim (.snoc (1 : Fin 11) false) (2 * (2 * (2 * n)))
  have he1 := ubp_prim0 (.tail (4 : Fin 11)) rfl (2 * (2 * (2 * n)))
  have he2 := ubp_map_revP pickUr (2 * (2 * (2 * n)))
  have he3 := ubp_map_selP pickUs (2 * (2 * (2 * (2 * n))))
  have he4 := ubp_map_unfrP pickUo (2 * (2 * (2 * (2 * n))))
  have he5 := ubp_map_frP pickUf (2 * (2 * (2 * (2 * (2 * n)))))
  have helse := he1.seq (he2.seq (he3.seq (he4.seq he5)))
  have h : UBP pickP n _ _ := (h1.seq (h2.seq h3)).seq (ubp_ifBlank (i := 4) hthen helse)
  refine h.mono (le_of_eq ?_) (by omega)
  simp only [pickT]
  ring_nf

/-- The clock of `pickP` (with loading and emitting) is cubic: `200000 (n + 1)³`. -/
theorem pickT_total_le (n : ℕ) : (2 * n + 2) + pickT n + (2 * (96 * n + 1) + 2) ≤
    200000 * (n + 1) ^ 3 := by
  simp only [pickT]
  rw [max_eq_right (by omega)]
  simp only [unfrT, frT, revT]
  ring_nf
  nlinarith [Nat.zero_le (n ^ 3), Nat.zero_le (n ^ 2), Nat.zero_le n]

end SigabaNeo.Tape.Prog
