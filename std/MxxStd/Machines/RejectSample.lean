import MxxStd.Machines.Prog.CapBound
import MxxStd.Machines.Prog.Sample
import CslibFrontier.Languages.Probabilistic.Repeat

/-!
# Rejection sampling of a bounded number as a tape program

`pointP m : XProg 13` draws `m` attempts of `b` fair bits each (`b` the length of the template on
tape `4`), read most significant bit first, keeps the first attempt `v` with `v ≤ c` (`c` the
number whose `b` bits, most significant first, are the template on tape `5`), and writes on tape `0`
the binary digits of the kept number, least significant first (`Nat.bits`), or the empty word (the
number `0`) when no attempt is kept. Its law is `law_pointP`: the attempts are uniform values of
`Fin (2 ^ b)`, drawn as by `OracleComp.replicate m (ProbComp.uniform _)`.

The tapes: `0` the output, `1` the flag "kept", `2` the attempt register, `3` the kept attempt,
`4` the template `false^b`, `5` the bound `c`, `6 7` copies popped by the comparison, `8 9` the
popped bits, `10 11` the comparison flags (also the flag "started" of the conversion), `12` the loop
counter. Every attempt is in the capped fragment (`XProg.capB`): it never lengthens a tape beyond
`b`, so `m` attempts cost `m` times one attempt (`vb_pointP`).
-/

namespace SigabaNeo.Tape.Reject

open Cslib Cslib.Probability SigabaNeo.Encode Prog
open scoped Prog

/-! ### Numbers from bits, most significant first -/

/-- The number of a word, most significant bit first, after the accumulator `a`. -/
def foldMSB (a : ℕ) (l : List Bool) : ℕ := l.foldl (fun a x => 2 * a + x.toNat) a

/-- The number of a word, most significant bit first. -/
def ofMSB (l : List Bool) : ℕ := foldMSB 0 l

@[simp] theorem foldMSB_nil (a : ℕ) : foldMSB a [] = a := rfl

@[simp] theorem foldMSB_cons (a : ℕ) (x : Bool) (l : List Bool) :
    foldMSB a (x :: l) = foldMSB (2 * a + x.toNat) l := rfl

theorem ofMSB_snoc (l : List Bool) (x : Bool) : ofMSB (l ++ [x]) = 2 * ofMSB l + x.toNat := by
  simp [ofMSB, foldMSB, List.foldl_append]

/-- The `b` low bits of `v`, most significant first. -/
def msbBits : ℕ → ℕ → List Bool
  | 0, _ => []
  | b + 1, v => msbBits b (v / 2) ++ [decide (v % 2 = 1)]

@[simp] theorem length_msbBits : ∀ (b v : ℕ), (msbBits b v).length = b
  | 0, _ => rfl
  | b + 1, v => by simp [msbBits, length_msbBits b]

theorem ofMSB_msbBits : ∀ (b v : ℕ), ofMSB (msbBits b v) = v % 2 ^ b
  | 0, v => by simp [msbBits, ofMSB, Nat.mod_one]
  | b + 1, v => by
    rw [msbBits, ofMSB_snoc, ofMSB_msbBits b, pow_succ, mul_comm (2 ^ b) 2, Nat.mod_mul]
    rcases Nat.mod_two_eq_zero_or_one v with h | h <;> simp [h] <;> ring

theorem ofMSB_lt (l : List Bool) : ofMSB l < 2 ^ l.length := by
  induction l using List.reverseRecOn with
  | nil => simp [ofMSB]
  | append_singleton l x ih =>
    rw [ofMSB_snoc, List.length_append, List.length_singleton, pow_succ]
    cases x <;> simp <;> omega

/-- The encoding of `Fin (2 ^ b)` by its `b` bits, most significant first. -/
def msbEnc (b : ℕ) : FixedEnc (Fin (2 ^ b)) b where
  enc v := msbBits b v.val
  inj v w h := by
    have := congrArg ofMSB h
    rw [ofMSB_msbBits, ofMSB_msbBits, Nat.mod_eq_of_lt v.isLt, Nat.mod_eq_of_lt w.isLt] at this
    exact Fin.ext this
  length v := length_msbBits b v.val

theorem ofMSB_msbEnc (b : ℕ) (v : Fin (2 ^ b)) : ofMSB ((msbEnc b).enc v) = v.val := by
  show ofMSB (msbBits b v.val) = v.val
  rw [ofMSB_msbBits, Nat.mod_eq_of_lt v.isLt]

/-- **Uniform bits are a uniform number.** -/
theorem uniformList_eq_map_msbEnc (b : ℕ) :
    BitString.uniformList b = (PMF.uniformOfFintype (Fin (2 ^ b))).map (msbEnc b).enc :=
  (uniform_map_enc (msbEnc b) (by simp)).symm

/-! ### The comparison -/

/-- One step of the comparison of two words, most significant bit first: `d` records a difference
seen, `g` that the first word is the larger. -/
def cmpStep (d g x y : Bool) : Bool × Bool := if d then (d, g) else (x != y, g || (x && !y))

/-- The comparison of two words of equal length. -/
def cmpF : List Bool → List Bool → Bool → Bool → Bool × Bool
  | x :: v, y :: c, d, g => cmpF v c (cmpStep d g x y).1 (cmpStep d g x y).2
  | _, _, d, g => (d, g)

theorem cmpStep_spec (A C : ℕ) (x y : Bool) :
    cmpStep (decide (A ≠ C)) (decide (C < A)) x y =
      (decide (2 * A + x.toNat ≠ 2 * C + y.toNat), decide (2 * C + y.toNat < 2 * A + x.toNat)) := by
  by_cases h : A = C
  · subst h; cases x <;> cases y <;> simp [cmpStep]
  · rcases Nat.lt_or_gt_of_ne h with h' | h' <;>
      cases x <;> cases y <;> simp [cmpStep, h] <;> omega

theorem cmpF_spec : ∀ (v c : List Bool), v.length = c.length → ∀ A C : ℕ,
    cmpF v c (decide (A ≠ C)) (decide (C < A)) =
      (decide (foldMSB A v ≠ foldMSB C c), decide (foldMSB C c < foldMSB A v))
  | [], [], _, A, C => rfl
  | x :: v, y :: c, h, A, C => by
    simp only [List.length_cons, Nat.add_right_cancel_iff] at h
    simp only [cmpF, cmpStep_spec, foldMSB_cons]
    exact cmpF_spec v c h _ _
  | [], _ :: _, h, _, _ => by simp at h
  | _ :: _, [], h, _, _ => by simp at h

/-- **The comparison decides `ofMSB c < ofMSB v`.** -/
theorem cmpF_gt (v c : List Bool) (h : v.length = c.length) :
    (cmpF v c false false).2 = decide (ofMSB c < ofMSB v) := by
  have := cmpF_spec v c h 0 0
  simp only [ne_eq, not_true_eq_false, decide_false, lt_self_iff_false] at this
  rw [this]; rfl

/-! ### Flags and stores -/

/-- A flag: `[true]` when set, blank otherwise. -/
def flag (b : Bool) : List Bool := if b then [true] else []

@[simp] theorem flag_true : flag true = [true] := rfl
@[simp] theorem flag_false : flag false = [] := rfl

theorem flag_eq_nil (b : Bool) : flag b = [] ↔ b = false := by cases b <;> simp

/-- `f := [true]` (the template `4` equals itself). -/
def setT (f : Fin 13) : Prog 13 := .prim (.eq 4 4 f)

/-- Do nothing. -/
def nop13 : Prog 13 := Prog.nop 0

variable (zb cn : List Bool)

/-! ### One attempt -/

/-- One round of the comparison: pop a bit of the attempt and one of the bound, then update the
flags `10` (a difference seen) and `11` (the attempt is the larger). -/
def cmpBody : Prog 13 :=
  .prim (.pop 6 8) ⨾ .prim (.pop 7 9) ⨾
    .ifBlank 10 (.ifBit 8 (.ifBit 9 nop13 (setT 10 ⨾ setT 11)) (.ifBit 9 (setT 10) nop13)) nop13

/-- Keep the attempt if none is kept yet and it is not above the bound. -/
def selectP : Prog 13 := .ifBlank 1 (.ifBlank 11 (.prim (.copy 3 2) ⨾ setT 1) nop13) nop13

/-- Compare the attempt with the bound, keep it if valid, clear the scratch. -/
def cmpSel : Prog 13 :=
  .prim (.copy 6 2) ⨾ .prim (.copy 7 5) ⨾ .prim (.copy 12 4) ⨾ .loop 12 cmpBody ⨾ selectP ⨾
    XProg.clearsP 10 [11, 8, 9, 2]

/-- **One attempt**: `b` fair bits into the register `2`, then the comparison. -/
def attempt : XProg 13 :=
  .seq (.prog (.prim (.copy 2 4))) (.seq (XProg.coinsP 2 8 12 4) (.prog cmpSel))

/-- `m` attempts. -/
def attempts : ℕ → XProg 13
  | 0 => .prog nop13
  | m + 1 => .seq attempt (attempts m)

/-- The store between attempts: the flag `f`, the kept attempt `sel`, the templates. -/
def attSt (f : Bool) (sel : List Bool) : Store 13 :=
  ![[], flag f, [], sel, zb, cn, [], [], [], [], [], [], []]

/-- The store in the comparison loop (the counter `12` blank). -/
def cmpSt (f : Bool) (sel u : List Bool) (a : List Bool × List Bool × List Bool × List Bool ×
    Bool × Bool) : Store 13 :=
  ![[], flag f, u, sel, zb, cn, a.1, a.2.1, a.2.2.1, a.2.2.2.1, flag a.2.2.2.2.1,
    flag a.2.2.2.2.2, []]

/-- One round of the comparison loop on its abstract state. -/
def cmpRound (a : List Bool × List Bool × List Bool × List Bool × Bool × Bool) :
    List Bool × List Bool × List Bool × List Bool × Bool × Bool :=
  (a.1.tail, a.2.1.tail, a.1.take 1, a.2.1.take 1,
    cmpStep a.2.2.2.2.1 a.2.2.2.2.2 (hd a.1) (hd a.2.1))

theorem hd_take_one (w : List Bool) : hd (w.take 1) = hd w := by cases w <;> rfl

theorem run_cmpBody (f : Bool) (sel u : List Bool) (a) (w : List Bool) :
    run cmpBody (Function.update (cmpSt zb cn f sel u a) 12 w) =
      Function.update (cmpSt zb cn f sel u (cmpRound a)) 12 w := by
  obtain ⟨vc, cc, x, y, d, g⟩ := a
  funext t
  cases d <;> cases hx : hd vc <;> cases hy : hd cc <;>
    simp only [cmpBody, cmpRound, run_seq, run_pop, run_ifBlank, run_ifBit, run_prim, run_nop,
      setT, nop13, Prim.apply, cmpSt, cmpStep] <;>
    fin_cases t <;> simp [flag, hd_take_one, hx, hy]

theorem iterate_cmpRound : ∀ (vc cc : List Bool), vc.length = cc.length →
    ∀ (x y : List Bool) (d g : Bool), ∃ x' y',
      cmpRound^[vc.length] (vc, cc, x, y, d, g) = ([], [], x', y', cmpF vc cc d g)
  | [], [], _, x, y, d, g => ⟨x, y, rfl⟩
  | v :: vc, c :: cc, h, x, y, d, g => by
    simp only [List.length_cons, Nat.add_right_cancel_iff] at h
    rw [List.length_cons, Function.iterate_succ_apply]
    exact iterate_cmpRound vc cc h _ _ _ _
  | [], _ :: _, h, _, _, _, _ => by simp at h
  | _ :: _, [], h, _, _, _, _ => by simp at h

/-- The kept state after an attempt `u`. -/
def attNext (f : Bool) (sel u : List Bool) : Bool × List Bool :=
  if !f && !(cmpF u cn false false).2 then (true, u) else (f, sel)

theorem run_cmpSel (f : Bool) (sel u : List Bool) (hu : u.length = zb.length)
    (hc : cn.length = zb.length) :
    run cmpSel (Function.update (attSt zb cn f sel) 2 u) =
      attSt zb cn (attNext cn f sel u).1 (attNext cn f sel u).2 := by
  have h0 : run (.prim (.copy 6 2) ⨾ .prim (.copy 7 5) ⨾ .prim (.copy 12 4))
      (Function.update (attSt zb cn f sel) 2 u) =
      Function.update (cmpSt zb cn f sel u (u, cn, [], [], false, false)) 12 zb := by
    funext t; fin_cases t <;> rfl
  have hl := run_loop_iter 12 cmpBody (cmpSt zb cn f sel u) cmpRound (fun _ => True)
    (fun a w _ => run_cmpBody zb cn f sel u a w) (fun _ _ => trivial) zb
    (u, cn, [], [], false, false) trivial
  obtain ⟨x', y', hit⟩ := iterate_cmpRound u cn (hu.trans hc.symm) [] [] false false
  rw [← hu, hit] at hl
  simp only [cmpSel, run_seq] at h0 ⊢
  rw [h0, hl, XProg.run_clearsP]
  simp only [attNext]
  cases f <;> cases hg : (cmpF u cn false false).2 <;>
    simp [selectP, cmpSt, attSt, setT, nop13, Prim.apply, run, hg] <;>
    funext t <;> fin_cases t <;> rfl

theorem coinFree_cmpSel : cmpSel.CoinFree := rfl


/-- **The law of one attempt**: `b` uniform bits `u`, then the kept state `attNext`. -/
theorem law_attempt (f : Bool) (sel : List Bool) (hc : cn.length = zb.length) :
    attempt.law (attSt zb cn f sel) = (BitString.uniformList zb.length).map
      (fun u => attSt zb cn (attNext cn f sel u).1 (attNext cn f sel u).2) := by
  have hcoins := XProg.shiftLaw_coinsP (r := (2 : Fin 13)) (b := 8) (c := 12) (t := 4)
    (by decide) (by decide) (by decide) zb.length
  rw [attempt, XProg.law_seq, XProg.law_prim, PMF.pure_bind, XProg.law_seq,
    hcoins _ ⟨rfl, rfl, rfl⟩, PMF.bind_map]
  rw [← PMF.bind_pure_comp]
  refine PMF.bind_congr_on_support _ _ _ fun u hu => ?_
  have hu' : u.length = zb.length := BitString.length_of_mem_support_uniformList hu
  simp only [Function.comp_apply, XProg.law_prog, law_eq_run_of_coinFree _ coinFree_cmpSel]
  have hs : Function.update (Prim.apply (.copy 2 4) (attSt zb cn f sel)) 2
      ((Prim.apply (.copy 2 4) (attSt zb cn f sel) 2 ++ u).drop zb.length) =
      Function.update (attSt zb cn f sel) 2 u := by
    simp only [Prim.apply, Function.update_self, Function.update_idem]
    congr 1
    show (zb ++ u).drop zb.length = u
    simp
  rw [hs, run_cmpSel zb cn f sel u hu' hc]

/-- The kept state after an attempt of value `v`. -/
def stepV (b c : ℕ) (st : Bool × List Bool) (v : Fin (2 ^ b)) : Bool × List Bool :=
  if !st.1 && decide (v.val ≤ c) then (true, (msbEnc b).enc v) else st

theorem attNext_enc (f : Bool) (sel : List Bool) (v : Fin (2 ^ zb.length))
    (hc : cn.length = zb.length) :
    attNext cn f sel ((msbEnc zb.length).enc v) = stepV zb.length (ofMSB cn) (f, sel) v := by
  simp only [attNext, stepV]
  rw [cmpF_gt _ _ (by rw [(msbEnc _).length, hc]), ofMSB_msbEnc]
  cases f <;> by_cases h : v.val ≤ ofMSB cn <;> simp [h, Nat.not_lt.mpr, not_le.mp]

/-- **The law of one attempt**, on uniform values. -/
theorem law_attempt' (f : Bool) (sel : List Bool) (hc : cn.length = zb.length) :
    attempt.law (attSt zb cn f sel) = (PMF.uniformOfFintype (Fin (2 ^ zb.length))).map
      (fun v => attSt zb cn (stepV zb.length (ofMSB cn) (f, sel) v).1
        (stepV zb.length (ofMSB cn) (f, sel) v).2) := by
  rw [law_attempt zb cn f sel hc, uniformList_eq_map_msbEnc, PMF.map_comp]
  congr 1
  funext v
  simp only [Function.comp_apply, attNext_enc zb cn f sel v hc]

/-- **The law of `m` attempts**: uniform values, kept by `stepV`. -/
theorem law_attempts (hc : cn.length = zb.length) :
    ∀ (m : ℕ) (f : Bool) (sel : List Bool), (attempts m).law (attSt zb cn f sel) =
      (ProbComp.eval (OracleComp.replicate m (ProbComp.uniform (Fin (2 ^ zb.length))))).map
        (fun vs => attSt zb cn (vs.foldl (stepV zb.length (ofMSB cn)) (f, sel)).1
          (vs.foldl (stepV zb.length (ofMSB cn)) (f, sel)).2)
  | 0, f, sel => by
    simp only [attempts, XProg.law_prog, OracleComp.replicate_zero, ProbComp.eval_pure,
      PMF.pure_map, List.foldl_nil]
    rw [law_eq_run_of_coinFree nop13 rfl]
    simp [nop13]
  | m + 1, f, sel => by
    rw [attempts, XProg.law_seq, law_attempt' zb cn f sel hc, PMF.bind_map,
      OracleComp.replicate_succ, ProbComp.eval_bind, ProbComp.eval_uniform, PMF.map_bind]
    congr 1
    funext v
    simp only [Function.comp_apply, law_attempts hc m, ProbComp.eval_map, PMF.map_comp]
    congr 1

/-! ### Conversion to binary digits -/

/-- One round of the conversion: pop a bit of the kept attempt (most significant first) and
prepend it to the output once a `1` has been seen. -/
def convBody : Prog 13 :=
  .prim (.pop 3 8) ⨾ .ifBlank 10 (.ifBit 8 (.prim (.consHead 0 8) ⨾ setT 10) nop13)
    (.prim (.consHead 0 8))

/-- The conversion of the kept attempt into its binary digits, least significant first. -/
def conv : Prog 13 := (.prim (.copy 12 3) ⨾ .loop 12 convBody) ⨾ XProg.clearsP 2 [3, 6, 7, 8, 9, 10, 11, 12]

/-- The store in the conversion loop. -/
def convSt (f : Bool) (a : List Bool × List Bool × List Bool × Bool) : Store 13 :=
  ![a.2.1, flag f, [], a.1, zb, cn, [], [], a.2.2.1, [], flag a.2.2.2, [], []]

/-- One round of the conversion on its abstract state (kept attempt, output, popped bit,
started). -/
def convRound (a : List Bool × List Bool × List Bool × Bool) :
    List Bool × List Bool × List Bool × Bool :=
  (a.1.tail, if a.2.2.2 || hd a.1 then a.1.take 1 ++ a.2.1 else a.2.1, a.1.take 1,
    a.2.2.2 || hd a.1)

theorem run_convBody (f : Bool) (a) (w : List Bool) :
    run convBody (Function.update (convSt zb cn f a) 12 w) =
      Function.update (convSt zb cn f (convRound a)) 12 w := by
  obtain ⟨sel, out, x, st⟩ := a
  funext t
  cases st <;> cases hx : hd sel <;>
    simp only [convBody, convRound, run_seq, run_ifBlank, run_ifBit, run_prim,
      setT, nop13, Prim.apply, convSt] <;>
    fin_cases t <;> simp [flag, hd_take_one, hx]

theorem bits_bit (A : ℕ) (x : Bool) :
    (2 * A + x.toNat).bits = if decide (A ≠ 0) || x then x :: A.bits else A.bits := by
  by_cases hA : A = 0
  · subst hA; cases x <;> simp
  · rw [← Nat.bit_val, Nat.bits_append_bit _ _ (fun h => absurd h hA)]
    simp [hA]

theorem iterate_convRound : ∀ (sel : List Bool) (A : ℕ) (x : List Bool), ∃ x',
    convRound^[sel.length] (sel, A.bits, x, decide (A ≠ 0)) =
      ([], (foldMSB A sel).bits, x', decide (foldMSB A sel ≠ 0))
  | [], A, x => ⟨x, rfl⟩
  | y :: sel, A, x => by
    rw [List.length_cons, Function.iterate_succ_apply]
    have h1 : convRound (y :: sel, A.bits, x, decide (A ≠ 0)) =
        (sel, (2 * A + y.toNat).bits, [y], decide (2 * A + y.toNat ≠ 0)) := by
      simp only [convRound, List.tail_cons, List.take_succ_cons, List.take_zero, hd,
        List.headD_cons, bits_bit]
      refine Prod.ext rfl (Prod.ext ?_ (Prod.ext rfl ?_))
      · by_cases hA : A = 0 <;> cases y <;> simp [hA]
      · by_cases hA : A = 0 <;> cases y <;> simp [hA]
    rw [h1]
    exact iterate_convRound sel _ _

/-- The store after the attempts and the conversion: the output word, the flag. -/
def outSt (out : List Bool) (f : Bool) : Store 13 :=
  ![out, flag f, [], [], zb, cn, [], [], [], [], [], [], []]

theorem run_conv (f : Bool) (sel : List Bool) :
    run conv (attSt zb cn f sel) = outSt zb cn (ofMSB sel).bits f := by
  have h0 : run (.prim (.copy 12 3)) (attSt zb cn f sel) =
      Function.update (convSt zb cn f (sel, (0 : ℕ).bits, [], decide ((0 : ℕ) ≠ 0))) 12 sel := by
    funext t; fin_cases t <;> rfl
  have hl := run_loop_iter 12 convBody (convSt zb cn f) convRound (fun _ => True)
    (fun a w _ => run_convBody zb cn f a w) (fun _ _ => trivial) sel
    (sel, (0 : ℕ).bits, [], decide ((0 : ℕ) ≠ 0)) trivial
  obtain ⟨x', hit⟩ := iterate_convRound sel 0 []
  rw [hit] at hl
  simp only [conv, run_seq] at h0 ⊢
  rw [h0, hl, XProg.run_clearsP]
  funext t; fin_cases t <;> simp [outSt, convSt, ofMSB]

theorem coinFree_conv : conv.CoinFree := rfl

/-! ### The point sampler -/

/-- **The point sampler**: `m` attempts, then the conversion. -/
def pointP (m : ℕ) : XProg 13 := .seq (attempts m) (.prog conv)

/-- The first value not above `c`, or `0`. -/
def firstLE {b : ℕ} (c : ℕ) (vs : List (Fin (2 ^ b))) : ℕ :=
  ((vs.find? fun v => decide (v.val ≤ c)).map Fin.val).getD 0

theorem foldl_stepV_true (b c : ℕ) (sel : List Bool) :
    ∀ vs : List (Fin (2 ^ b)), vs.foldl (stepV b c) (true, sel) = (true, sel)
  | [] => rfl
  | v :: vs => by simp [stepV, foldl_stepV_true b c sel vs]

theorem foldl_stepV (b c : ℕ) : ∀ vs : List (Fin (2 ^ b)),
    ofMSB (vs.foldl (stepV b c) (false, [])).2 = firstLE c vs
  | [] => rfl
  | v :: vs => by
    by_cases h : v.val ≤ c
    · simp [stepV, h, firstLE, foldl_stepV_true, ofMSB_msbEnc]
    · simp only [List.foldl_cons, stepV, h, decide_false, Bool.and_false, Bool.false_eq_true,
        ↓reduceIte, foldl_stepV b c vs, firstLE, List.find?_cons, h]

/-- **The law of the point sampler**: on `m` uniform values of `Fin (2 ^ b)`, the binary digits of
the first value not above the bound, `0` if none; the flag records whether one was kept. -/
theorem law_pointP (hc : cn.length = zb.length) (m : ℕ) : (pointP m).law (attSt zb cn false []) =
      (ProbComp.eval (OracleComp.replicate m (ProbComp.uniform (Fin (2 ^ zb.length))))).map
        (fun vs => outSt zb cn (firstLE (ofMSB cn) vs).bits
          (vs.foldl (stepV zb.length (ofMSB cn)) (false, [])).1) := by
  rw [pointP, XProg.law_seq, law_attempts zb cn hc m false [], PMF.bind_map,
    ← PMF.bind_pure_comp]
  congr 1
  funext vs
  simp only [Function.comp_apply, XProg.law_prog, law_eq_run_of_coinFree _ coinFree_conv,
    run_conv, foldl_stepV]


/-! ### Well-formedness and bounds -/

theorem wf_pointP (m : ℕ) : (pointP m).WF := by
  refine ⟨?_, Prog.wf_of_wfB (by decide)⟩
  induction m with
  | zero => trivial
  | succ m ih => exact ⟨XProg.wf_of_xWfB (by decide), ih⟩

theorem preserves_pointP (m : ℕ) (t : Fin 13) (ht : t = 4 ∨ t = 5) : (pointP m).Preserves t := by
  refine ⟨?_, ?_⟩
  · induction m with
    | zero => rcases ht with rfl | rfl <;> exact Prog.preserves_of_preservesB (by decide)
    | succ m ih =>
      exact ⟨XProg.preserves_of_xPresB (by rcases ht with rfl | rfl <;> decide), ih⟩
  · rcases ht with rfl | rfl <;> exact Prog.preserves_of_preservesB (by decide)

theorem capB_attempts : ∀ m, (attempts m).capB = true
  | 0 => rfl
  | m + 1 => by simp [attempts, XProg.capB, capB_attempts m]; decide

theorem capT_attempts (M : ℕ) : ∀ m,
    (attempts m).capT M = m * attempt.capT M + (2 * (M + 1) + 3)
  | 0 => by simp [attempts, XProg.capT, XProg.progCapT, nop13, Prog.nop]
  | m + 1 => by simp only [attempts, XProg.capT, capT_attempts M m]; ring

/-- The time of one round of the conversion from tapes at most `M`. -/
def convRoundT (M : ℕ) : ℕ := 5 * (2 * (M + 3) + 3) + 2

theorem ubp_convBody (M : ℕ) : UBP convBody M (convRoundT M) (M + 2) := by
  have h1 := ubp_prim0 (.pop (3 : Fin 13) 8) rfl M
  have hc := (ubp_prim (.consHead (0 : Fin 13) 8) M).seq (ubp_prim (.eq (4 : Fin 13) 4 10) (M + 1))
  have hn := ubp_prim0 (.copy (0 : Fin 13) 0) rfl M
  have hi := ubp_ifBit (i := (8 : Fin 13)) hc hn
  have hb := ubp_ifBlank (i := (10 : Fin 13)) hi (ubp_prim (.consHead (0 : Fin 13) 8) M)
  refine (h1.seq hb).mono ?_ ?_ <;> simp only [convRoundT, max_def] <;> split_ifs <;> omega

/-- The time of the conversion from tapes at most `M`. -/
def convT (M : ℕ) : ℕ :=
  (2 * (M + 1) + 3) + (M * (2 * (M + 2 * M) + 3 + convRoundT (M + 2 * M) + 1) + 2) +
    9 * (2 * (3 * M + 1) + 3)

theorem vb_conv (M : ℕ) :
    XProg.VB (.prog conv) (fun _ => M) (convT M)
      (fun x => if x = 2 ∨ x ∈ [3, 6, 7, 8, 9, 10, 11, 12] then 0 else 3 * M) := by
  have h1 := XProg.VB.ofUBP (ubp_prim0 (.copy (12 : Fin 13) 3) rfl M)
  have h2 := XProg.VB.ofUBP (ubp_loop (12 : Fin 13) convBody 2 convRoundT ubp_convBody M)
  have h3 := XProg.VB.clearsP (2 : Fin 13) [3, 6, 7, 8, 9, 10, 11, 12]
    (a := fun _ => M + 2 * M) (M := 3 * M) (fun _ => by omega)
  have h := XProg.VB.progSeq (XProg.VB.progSeq h1 h2) h3
  refine h.mono le_rfl (le_of_eq (by simp only [convT, List.length_cons, List.length_nil]))
    fun x => ?_
  by_cases hx : x = 2 ∨ x ∈ ([3, 6, 7, 8, 9, 10, 11, 12] : List (Fin 13)) <;>
    simp only [hx, ite_true, ite_false] <;> omega

/-- The bound after the point sampler: the output and the flag at most `3 M`, the templates kept,
the scratch blank. -/
def ptOut (a : Fin 13 → ℕ) (M : ℕ) : Fin 13 → ℕ :=
  fun t => if t = 0 ∨ t = 1 then 3 * M else if t = 4 ∨ t = 5 then a t else 0

/-- **The time and bounds of the point sampler**: from tapes at most `M ≥ 1`, at most
`m · capT attempt M + convT M + 2 M + 5` steps. -/
theorem vb_pointP (m : ℕ) {a : Fin 13 → ℕ} {M : ℕ} (hM : 1 ≤ M) (ha : ∀ i, a i ≤ M) :
    XProg.VB (pointP m) a (m * attempt.capT M + (2 * (M + 1) + 3) + convT M) (ptOut a M) := by
  have h1 := XProg.vb_cap (attempts m) (capB_attempts m) M hM
  rw [capT_attempts] at h1
  have h := (XProg.VB.seq h1 (vb_conv M)).mono (a' := a) (fun i => ha i) le_rfl le_rfl
  have h4 := h.preserve 4 (preserves_pointP m 4 (Or.inl rfl))
  have h5 := h4.preserve 5 (preserves_pointP m 5 (Or.inr rfl))
  refine h5.mono le_rfl le_rfl fun t => ?_
  fin_cases t <;> simp [ptOut, Function.update_apply]

/-- The time of an attempt in closed form. -/
theorem capT_attempt_le (M : ℕ) : attempt.capT M ≤ 219 * (M + 1) ^ 2 :=
  (XProg.capT_le M attempt).trans (le_of_eq (by rfl))

theorem convT_le (M : ℕ) : convT M ≤ 200 * (M + 1) ^ 2 := by
  simp only [convT, convRoundT]; nlinarith

end SigabaNeo.Tape.Reject
