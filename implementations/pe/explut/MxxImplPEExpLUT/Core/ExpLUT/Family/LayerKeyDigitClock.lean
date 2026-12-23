import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyTotalClock

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

private abbrev B := Fin 105 → ℕ
private abbrev out (p : Code) := (compile p).lenBoundT
private abbrev time (p : Code) := (compile p).timeBoundT
private abbrev fits (v : B) (m : ℕ) := ∀ i, v i ≤ m
private theorem keep (p : Code) (r : Fin 64) (h : p.writes r = false) (v : B) :
    out p v (tR r) = v (tR r) := XProg.lenBoundT_of_preserves _ _ (preserves_compile p r h) v
private theorem word (p : Code) (v : B) : out p v 37 = v 37 :=
  XProg.lenBoundT_of_preserves _ _ (compile_preserves_word p) v
private theorem seqT (p q : Code) (v : B) : time (.seq p q) v = time p v + time q (out p v) := rfl
private theorem seqL (p q : Code) (v : B) : out (.seq p q) v = out q (out p v) := rfl

/-- The exit bound of a compiled counted loop includes every round's entry. -/
theorem counted_clock_of_rounds (c : Fin 64) (p : Code) (v : B) (m k cost : ℕ) (I : ℕ → B → Prop)
    (fit : fits (out (.rep c p) v) m) (count : v (tR c) ≤ k) (init : I 0 v)
    (down : ∀ {j} {x y : B}, x ≤ y → I j y → I j x) (next : ∀ j x, I j x → I (j+1) (out p x))
    (body : ∀ j, j < k → ∀ x, fits x m → I j x → time p x ≤ cost) :
    time (.rep c p) v ≤ k*(2*m+3+cost+1)+2 := by
  let step := XProg.loopStepT (tR c) (compile p)
  have inv (j : ℕ) : I j (step^[j] v) := by
    induction j with
    | zero => exact init
    | succ j ih =>
      rw [Function.iterate_succ_apply']
      exact next _ _ (down (tailB_le (tR c) (step^[j] v)) ih)
  apply (XProg.timeBoundT_loop_le (tR c) (compile p) v (R := 2*m+3+cost) ?_).trans
    (Nat.add_le_add_right (Nat.mul_le_mul_right _ count) 2)
  intro j hj
  let x := step^[j] v
  have fx : fits x m := fun i => (le_iterSupT step hj.le v i).trans (fit i)
  have tail := tailB_le (tR c) x
  exact Nat.add_le_add (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (Tape.Prog.supB_le_of fx)) 3)
    (body j (lt_of_lt_of_le hj count) _ (fun i => (tail i).trans (fx i)) (down tail (inv j)))

theorem counted_clock_of_exit (c : Fin 64) (p : Code) (v : B) (m k cost : ℕ) (I : B → Prop)
    (fit : fits (out (.rep c p) v) m) (count : v (tR c) ≤ k) (init : I v)
    (down : ∀ {x y : B}, x ≤ y → I y → I x) (next : ∀ x, I x → I (out p x))
    (body : ∀ x, fits x m → I x → time p x ≤ cost) :
    time (.rep c p) v ≤ k*(2*m+3+cost+1)+2 :=
  counted_clock_of_rounds c p v m k cost (fun _ => I) fit count init down (fun _ => next) (fun _ _ => body)

private abbrev dig := Code.op .dig rTd rY rU
private abbrev reset := Code.seq (.clr rZq) (.clr rU)
private abbrev loadRow := Code.seq decRowLoadC (.op .sub rY rQx rIa)
private noncomputable def digitClock (D : Dims) (m R : ℕ) :=
  BoxBudget.counterBudget D m rU dig + ((4*R+6)*(2*(m+R)+5)+10*(2*(m+R+1)+5))
private noncomputable def queueClock (D : Dims) (m K R : ℕ) := (compile reset).flat.tbC*(m+1) +
  (K*(2*m+3+digitClock D m R+1)+2)

set_option maxHeartbeats 900000
set_option maxRecDepth 10000

private theorem queue_clock (D : Dims) (v : B) (shape : BoxBudget.Templates D v) (m K R : ℕ) (fit : fits v m)
    (one : v (tR rB1) ≤ 1) (hw : v 37 ≤ R) (cnt : v (tR rCK) ≤ K) (hK : K ≤ D.K) :
    let M := m+K*(R+1)
    time digQC v ≤ queueClock D M K R := by
  intro M
  let u := out reset v
  let I (j : ℕ) (x : B) := x (tR rB1) ≤ 1 ∧ x 37 ≤ R ∧ BoxBudget.Templates D x ∧ x (tR rU) ≤ j
  have fitM : fits v M := fun i => (fit i).trans (Nat.le_add_right ..)
  have cap : fits (out digQC v) M := fun i => (digit_queue_work_space v m R fit one hw i).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ cnt) m)
  have pre := nongrowing_clock reset 1 (by decide +kernel) (by decide +kernel) v fitM
  have loop := counted_clock_of_rounds rCK digQBody u M K (digitClock D M R) I cap
    ((keep reset _ (by decide) v).le.trans cnt) ⟨(keep reset _ (by decide) v).le.trans one,(word reset v).le.trans hw,shape.after reset,by change Function.update (out (.clr rZq) v) (tR rU) 0 (tR rU) ≤ 0; rw [Function.update_self]⟩
    (fun h hi => ⟨(h _).trans hi.1,(h _).trans hi.2.1,hi.2.2.1.down h,(h _).trans hi.2.2.2⟩)
    (fun j x hi => by
      let pre := Code.seq dig (.app rZq rTd)
      let z := out pre x
      have t := append_register_clock rU rB1 z (M := supB z + supB z)
        (fun k => (le_supB z k).trans (Nat.le_add_right ..)) (Nat.add_le_add (le_supB z _) (le_supB z _))
      have grow : out digQBody x (tR rU) ≤ j+1 := t.2.2.trans (Nat.add_le_add
        ((keep pre rU (by decide) x).le.trans hi.2.2.2) ((keep pre rB1 (by decide) x).le.trans hi.1))
      exact ⟨(keep digQBody _ (by decide) x).le.trans hi.1,(word digQBody x).le.trans hi.2.1,hi.2.2.1.after _,grow⟩)
    (fun j hj x fx hi => by
      let y := out dig x
      let z := out (.app rZq rTd) y
      have op := nongrowing_clock dig 4 (by decide +kernel) (by decide +kernel) x fx
      have width := (register_width dig (tR rTd) 37 (by decide +kernel) x).le.trans hi.2.1
      have ap := append_register_clock rZq rTd y (fun i => (op.2 i).trans (Nat.le_add_right M R))
        (Nat.add_le_add (op.2 _) width)
      have unit : z (tR rB1) ≤ 1 := ((keep (.app rZq rTd) _ (by decide) y).trans (keep dig _ (by decide) x)).le.trans hi.1
      have ap' := append_register_clock rU rB1 z (fun i => (ap.2.1 i).trans (Nat.le_add_right _ 1))
        (Nat.add_le_add (ap.2.1 _) unit)
      exact Nat.add_le_add (BoxBudget.counter_le D M rU dig x hi.2.2.1 fx (hi.2.2.2.trans (hj.le.trans hK))) (Nat.add_le_add
        (ap.1.trans (Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_left 4 width) 6)))
        (ap'.1.trans (Nat.mul_le_mul_right _ (by omega)))))
  have eq : time digQC v = time reset v + time (.rep rCK digQBody) u := by
    simp only [digQC,reset,u,seqT,seqL,Nat.add_assoc]
  rw [eq]
  exact Nat.add_le_add (by simpa only [pow_one] using pre.1) loop

private noncomputable def rowClock (D : Dims) (m K R : ℕ) :=
  BoxBudget.fixedBudget D m loadRow + (queueClock D (m+K*(R+1)) K R +
    (4*(K*R)+6)*(2*(m+K*(R+1)+K*R)+5))

private theorem rows_clock (D : Dims) (v : B) (shape : BoxBudget.Templates D v) (m W K R : ℕ) (fit : fits v m) (one : v (tR rB1) ≤ 1)
    (hw : v 37 ≤ R) (hk : v (tR rQk) ≤ K) (count : v (tR rQc) ≤ W) (hK : K ≤ D.K) :
    let M := m+W*(K*(R+1)+K*R)
    time decRowsC v ≤ (compile (.clr rDq)).flat.tbC*(M+1) + (W*(2*M+3+rowClock D M K R+1)+2) := by
  intro M
  let u := out (.clr rDq) v
  let I (x : B) := x (tR rB1) ≤ 1 ∧ x 37 ≤ R ∧ x (tR rQk) ≤ K ∧ BoxBudget.Templates D x
  have cap : fits (out decRowsC v) M := fun i => (digit_rows_work_space v m K R fit one hw hk i).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ count) m)
  have pre := nongrowing_clock (.clr rDq) 1 (by decide +kernel) (by decide +kernel) v
    (fun i => (fit i).trans (Nat.le_add_right m (W*(K*(R+1)+K*R))))
  have loop := counted_clock_of_exit rQc decRowBodyC u M W (rowClock D M K R) I cap
    ((keep _ _ (by decide) v).le.trans count)
    ⟨(keep (.clr rDq) _ (by decide) v).le.trans one,(word _ v).le.trans hw,(keep (.clr rDq) _ (by decide) v).le.trans hk,shape.after _⟩
    (fun h hi => ⟨(h _).trans hi.1,(h _).trans hi.2.1,(h _).trans hi.2.2.1,hi.2.2.2.down h⟩)
    (fun x hi => ⟨(keep decRowBodyC _ (by decide) x).le.trans hi.1,(word _ x).le.trans hi.2.1,
      (keep decRowBodyC _ (by decide) x).le.trans hi.2.2.1,hi.2.2.2.after _⟩)
    (fun x fx hi => by
      let y := out loadRow x
      let z := out digQC y
      have ld := nongrowing_clock loadRow 4 (by decide +kernel) (by decide +kernel) x fx
      have cnt := (register_width loadRow (tR rCK) (tR rQk) (by decide +kernel) x).le.trans hi.2.2.1
      have unit := (keep loadRow _ (by decide) x).le.trans hi.1
      have w := (word loadRow x).le.trans hi.2.1
      have g := queue_clock D y (hi.2.2.2.after loadRow) M K R ld.2 unit w cnt hK
      have sz : fits z (M+K*(R+1)) := fun i => (digit_queue_work_space y M R ld.2 unit w i).trans
        (Nat.add_le_add_left (Nat.mul_le_mul_right _ cnt) M)
      have wid := (digit_queue_width y).trans (Nat.mul_le_mul cnt w)
      have ap := append_register_clock rDq rZq z (fun i => (sz i).trans (Nat.le_add_right _ (K*R)))
        (Nat.add_le_add (sz _) wid)
      have eq : time decRowBodyC x = time loadRow x + (time digQC y + time (.app rDq rZq) z) := by
        simp only [decRowBodyC,decomposeC,loadRow,y,z,seqT,seqL,Nat.add_assoc]
      rw [eq]
      exact Nat.add_le_add (BoxBudget.fixed_le D M loadRow x hi.2.2.2 fx) (Nat.add_le_add g (ap.1.trans
        (Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_left 4 wid) 6)))))
  exact Nat.add_le_add (by simpa only [pow_one] using pre.1) loop

private abbrev selectTarget := Code.seq (.drop 0 2) (.seq (.cp 3 rZ) (.seq (.mvR 3 0) (.cp rQa 3)))
private def unaryClock (n m : ℕ) := (24*n+1)*(2*m+5)
private def targetClock (m : ℕ) := (compile (.cp 0 14)).flat.tbC*(m+1) + (unaryClock m m +
  ((compile selectTarget).flat.tbC*(m+1)^2 + (unaryClock m m + (4*m+6)*(2*(m+m)+5))))

private theorem target_clock (D : Dims) (n m : ℕ) (v : B) (fit : fits v m) (unit : v (tR rB1) ≤ 1)
    (offset : mpkDOffset D n ≤ m) (pad : ((setting D).E.W-1)*(D.N*D.K) ≤ m) :
    time (targetC D n) v ≤ targetClock m ∧ fits (out (targetC D n) v) (m+m) := by
  let a := Code.cp 0 14
  let p := natC 2 rB1 (mpkDOffset D n)
  let J := ((setting D).E.W-1)*(D.N*D.K)
  let q := natC 2 rB1 J
  let x := out a v
  let y := out p x
  let z := out selectTarget y
  let u := out q z
  have cp := nongrowing_clock a 1 (by decide +kernel) (by decide +kernel) v fit
  have ux := (keep a _ (by decide) v).le.trans unit
  have lit := unary_offset_clock 2 rB1 (by decide) m _ offset x cp.2 ux
  have mid := nongrowing_clock selectTarget 2 (by decide +kernel) (by decide +kernel) y lit.2.1
  have uz := ((keep selectTarget _ (by decide) y).trans (keep p _ (natC_writes _ _ _ _ (by decide)) x)).le.trans ux
  have lit' := unary_offset_clock 2 rB1 (by decide) m J pad z mid.2 uz
  have ap := append_register_clock rQa 2 u (fun i => (lit'.2.1 i).trans (Nat.le_add_right m m))
    (Nat.add_le_add (lit'.2.1 _) (lit'.2.2.trans pad))
  have mono (j : ℕ) (hj : j ≤ m) : unaryClock j m ≤ unaryClock m m :=
    Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_left 24 hj) 1)
  have eq : time (targetC D n) v = time a v + (time p x + (time selectTarget y + (time q z + time (.app rQa 2) u))) := by
    simp only [targetC,targetHeadC,selectTarget,a,p,q,J,x,y,z,u,seqT,seqL,Nat.add_assoc]
  rw [eq]
  exact ⟨Nat.add_le_add (by simpa only [pow_one] using cp.1) (Nat.add_le_add (lit.1.trans (mono _ offset))
    (Nat.add_le_add mid.1 (Nat.add_le_add (lit'.1.trans (mono _ pad))
      (ap.1.trans (Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_left 4 (lit'.2.2.trans pad)) 6)))))),ap.2.1⟩

private noncomputable def tailClock (D : Dims) (m W K R : ℕ) :=
  let M := m+m
  let U := M+W*(K*(R+1)+K*R)
  targetClock m + ((compile (.cp rQb 15)).flat.tbC*(M+1) + (unaryClock W M +
    (unaryClock K M + ((compile (.clr rDq)).flat.tbC*(U+1) + (W*(2*U+3+rowClock D U K R+1)+2)))))

private theorem digit_tail (D : Dims) (n m : ℕ) (v : B) (shape : BoxBudget.Templates D v) (fit : fits v m)
    (unit : v (tR rB1) ≤ 1) (wordSize : v 37 ≤ D.N*D.K)
    (offset : mpkDOffset D n ≤ m) (room : ((setting D).E.W-1)*(D.N*D.K) ≤ m)
    (hW : (setting D).E.W ≤ m) (hK : D.K ≤ m) :
    let W := (setting D).E.W
    let p := Code.seq (targetC D n) (.seq (.cp rQb 15)
      (.seq (natC rQc rB1 W) (.seq (natC rQk rB1 D.K) decRowsC)))
    time p v ≤ tailClock D m W D.K (D.N*D.K) := by
  intro W p
  let a := targetC D n
  let b := Code.cp rQb 15
  let c := natC rQc rB1 W
  let d := natC rQk rB1 D.K
  let x := out a v
  let y := out b x
  let z := out c y
  let u := out d z
  have tgt := target_clock D n m v fit unit offset room
  have cp := nongrowing_clock b 1 (by decide +kernel) (by decide +kernel) x tgt.2
  have uy := ((keep b _ (by decide) x).trans (keep a _ (targetC_frame _ _ _ (by decide) (by decide)
    (by decide) (by decide)) v)).le.trans unit
  have l := unary_offset_clock rQc rB1 (by decide) (m+m) W (hW.trans (Nat.le_add_right ..)) y cp.2 uy
  have uz := (keep c _ (natC_writes _ _ _ _ (by decide)) y).le.trans uy
  have k := unary_offset_clock rQk rB1 (by decide) (m+m) D.K (hK.trans (Nat.le_add_right ..)) z l.2.1 uz
  have last := rows_clock D u ((((shape.after a).after b).after c).after d) (m+m) W D.K (D.N*D.K) k.2.1
    ((keep d _ (natC_writes _ _ _ _ (by decide)) z).le.trans uz)
    (((word d z).trans ((word c y).trans ((word b x).trans (word a v)))).le.trans wordSize)
    k.2.2 ((keep d _ (natC_writes _ _ _ _ (by decide)) z).le.trans l.2.2) le_rfl
  exact Nat.add_le_add tgt.1 (Nat.add_le_add (by simpa only [pow_one] using cp.1)
    (Nat.add_le_add l.1 (Nat.add_le_add k.1 last)))

attribute [local irreducible] PolyCost
private theorem tail_degree (bits : ℕ) {m K R : ℕ → ℕ} (W : ℕ) (hm : PolyCost m 11)
    (hk : PolyCost K 2) (hr : PolyCost R 4) : PolyCost (fun t => tailClock (dimensions bits (t+1)) (m t) W (K t) (R t)) 22 := by
  let k := PolyCost.const
  let w := k W
  let M := hm.add hm
  let a := hk.mul (hr.add (k 1))
  let b := hk.mul hr
  let U := M.add (w.mul (a.add b))
  let V := U.add a
  let scan {f : ℕ → ℕ} {d : ℕ} (h : PolyCost f d) := ((k 2).mul h).add (k 5)
  let natCst {f g : ℕ → ℕ} {d e : ℕ} (h : PolyCost f d) (j : PolyCost g e) :=
    ((((k 24).mul h).add (k 1)).mul (scan j))
  let target := ((k (compile (.cp 0 14)).flat.tbC).mul (hm.add (k 1))).add ((natCst hm hm).add
    (((k (compile selectTarget).flat.tbC).mul ((hm.add (k 1)).pow 2)).add ((natCst hm hm).add
      ((((k 4).mul hm).add (k 6)).mul (scan M)))))
  let digT := (BoxBudget.counter_degree bits _ V rU dig 20 (by decide +kernel)).add
    (((((k 4).mul hr).add (k 6)).mul (scan (V.add hr))).add ((k 10).mul (scan ((V.add hr).add (k 1)))))
  let rounds {f g h : ℕ → ℕ} {d e j : ℕ} (c : PolyCost f d) (cap : PolyCost g e) (cost : PolyCost h j) :=
    (c.mul (((((k 2).mul cap).add (k 3)).add cost).add (k 1))).add (k 2)
  let queue := ((k (compile reset).flat.tbC).mul (V.add (k 1))).add (rounds hk V digT)
  let row := (BoxBudget.fixed_degree bits _ U loadRow 22 (by decide +kernel)).add
    (queue.add ((((k 4).mul b).add (k 6)).mul (scan (V.add b))))
  exact target.add (((k (compile (.cp rQb 15)).flat.tbC).mul (M.add (k 1))).add ((natCst w M).add
    ((natCst hk M).add (((k (compile (.clr rDq)).flat.tbC).mul (U.add (k 1))).add (rounds w U row)))))

private noncomputable abbrev dim (S t : ℕ) := dimensions (address S) (t+1)
private noncomputable abbrev dec (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  out (candidateC (dim S t) (boxBits (address S) (t+1))) (keyCandidateInput S hS t)

/-- Clock of the actual public-row computation that precedes target selection. -/
noncomputable def keyPublicRowsClock (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  time (publicRowsC (dim S t)) (dec S hS t)

theorem key_digit_tail_clock_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => keyDigitClock S hS t - keyPublicRowsClock S hS t) 22 := by
  let b := address S
  let D := dim S
  let v t := out (publicRowsC (D t)) (dec S hS t)
  let W := 2^b
  let R t := (D t).N*(D t).K
  let m t := supB (v t) + publicBits (D t) (t+1) + W*R t + W + (D t).K
  have hu : PolyCost (unitSize b) 1 := by unfold PolyCost; exact ⟨b+16,fun n => by simp [unitSize]⟩
  have hn : PolyCost (fun n => (dimensions b n).N) 2 := by unfold PolyCost; exact ⟨_,ring_size_upper b⟩
  have hk : PolyCost (fun t => (D t).K) 2 := ((PolyCost.const 1024).mul (hu.pow 2)).succIndex
  have hr : PolyCost R 4 := hn.succIndex.mul hk
  have hm : PolyCost m 11 := (((((public_rows_work_upper S hS).add (public_degree b).succIndex).add
    ((PolyCost.const W).mul hr)).add (PolyCost.const W)).add hk)
  apply (tail_degree b W hm hk hr).mono
  intro t
  let d := D t
  let bits := boxBits b (t+1)
  let l := dec S hS t
  have unit := (correction_entry_templates d (t+1) bits (keyCandidateInput S hS t) []).1
  change out (.clr 18) (out (.cp 17 rDq) (out (keyDigitsC d (t+1)) l)) (tR rB1) = 1 at unit
  rw [keep (.clr 18) _ (by decide),keep (.cp 17 rDq) _ (by decide),
    keep _ _ (keyDigitsC_frame _ _ _ (by tauto))] at unit
  have bitsz : l 37 = d.N*d.K := (word (candidateC d bits) _).trans (key_candidate_word S hS t)
  have off : mpkDOffset d (t+1) ≤ publicBits d (t+1) := (Nat.sub_le ..).trans_eq (public_size ..)
  have pad : (W-1)*R t ≤ W*R t := Nat.mul_le_mul_right _ (Nat.sub_le ..)
  have summands (a b c e f : ℕ) : let M := a+b+c+e+f; a ≤ M ∧ b ≤ M ∧ c ≤ M ∧ e ≤ M ∧ f ≤ M := by dsimp; omega
  have room := summands (supB (v t)) (publicBits d (t+1)) (W*R t) W (D t).K
  have init : CorrectionTemplates d (keyCandidateInput S hS t) := key_candidate_dimension S hS t
  have sh := (init.after (candidateC d bits)).after (publicRowsC d)
  let h := digit_tail d (t+1) (m t) (v t) (fun j lo hi => (sh j lo hi).le) (fun i => (le_supB _ i).trans room.1)
    ((keep (publicRowsC d) rB1 (publicRowsC_frame d rB1 (Or.inr (Or.inr (Or.inr (Or.inl rfl))))) l).le.trans unit.le)
    ((word (publicRowsC d) l).le.trans bitsz.le)
    (off.trans room.2.1) (pad.trans room.2.2.1)
    room.2.2.2.1 room.2.2.2.2
  change time (keyDigitsC d (t+1)) l - time (publicRowsC d) l ≤ _
  rw [keyDigitsC,seqT,Nat.add_sub_cancel_left]
  exact h

/-- The validated KeyGen clock outside the public rows is O(n^28) per call. -/
theorem key_clock_without_public_rows (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (keyMachine S hS t).time - keyPublicRowsClock S hS t) 26 :=
  ((key_clock_remainder_upper S hS).add (key_digit_tail_clock_upper S hS)).mono fun t =>
    show _ ≤ ((keyMachine S hS t).time - keyDigitClock S hS t) + (keyDigitClock S hS t - keyPublicRowsClock S hS t) by omega

end AdvancedEncryption.ExpLUT.LayerFamily
