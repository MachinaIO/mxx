import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyAssemblyClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerBoxBudget

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

private abbrev B := Fin 105 → ℕ
private abbrev time (p : Code) := (compile p).timeBoundT
private abbrev out (p : Code) := (compile p).lenBoundT
private abbrev fits (v : B) (m : ℕ) := ∀ i, v i ≤ m

private theorem keep (p : Code) (r : Fin 64) (h : p.writes r = false) (v : B) :
    out p v (tR r) = v (tR r) := XProg.lenBoundT_of_preserves _ _ (preserves_compile p r h) v

private theorem seq_time (p q : Code) (v : B) : time (.seq p q) v = time p v + time q (out p v) := rfl
private theorem seq_out (p q : Code) (v : B) : out (.seq p q) v = out q (out p v) := rfl

private abbrev digOps := Code.seq (.op .dig rTd rTa rDi) (.seq (.op .add rFa rFa rTd)
  (.seq (.op .dig rTd rTnb rDi) (.op .add rFa rFa rTd)))
private abbrev start := Code.seq boxLoadC (.seq (.op .add rTa rTx rRR)
  (.seq (.op .sub rTnb rRR rTx) (.seq (.cp rDi rTBk) (.cp rDc rTKB))))
private abbrev finish := Code.seq (.eqb rTx rFa rZ) (.ifb rTx .nop (.cp rDq rB1))

private theorem eq_clock (r a b : Fin 64) (ne : ¬(r=a ∨ r=b ∨ a=b)) (v : B)
    (fit : fits v m) (pos : 1 ≤ m) :
    time (.eqb r a b) v ≤ 2*m+5 ∧ fits (out (.eqb r a b) v) m := by
  let e := mkE (fEq r a b) (fEq_inj ne)
  let u := fun j => v (e j)
  let p : Tape.Prog 3 := .prim (.eq 0 1 2)
  change (compile (.eqb r a b)).timeBoundT v ≤ _ ∧ fits ((compile (.eqb r a b)).lenBoundT v) m
  rw [compile,dite_eq_right ne]
  constructor
  · have h := Tape.Prog.supB_le_of (fun i => fit (e i))
    change 2*(supB u+0)+3 ≤ _
    change supB u ≤ m at h
    omega
  · intro j
    rcases embedF_cases e v (p.lenBoundT u) j with ⟨_,eq⟩|⟨i,_,eq⟩
    · exact eq.trans_le (fit _)
    · apply eq.trans_le
      fin_cases i <;> first | exact pos | exact fit _

private abbrev latch := Code.ifb rTx .nop (.cp rDq rB1)
private def endClock (m : ℕ) := (2*m+5) + (compile latch).flat.tbC*(m+1)^1
private noncomputable def digitClock (D : Dims) (m : ℕ) := BoxBudget.budget D m true + 10*(2*m+5)
private noncomputable def coordClock (D : Dims) (m h : ℕ) := BoxBudget.budget D m false +
  (h*(2*m+3+digitClock D m+1)+2) + endClock m

set_option maxRecDepth 10000
set_option maxHeartbeats 1200000

private theorem digit_loop (D : Dims) (v : B) (shape : BoxBudget.Templates D v) (m : ℕ) (fit : fits v m) (unit : v (tR rB1) ≤ 1)
    (room : v (tR rDi)+v (tR rDc) ≤ D.K) (hK : D.K ≤ m) :
    time (.rep rDc tstBody) v ≤ v (tR rDc)*(2*m+3+digitClock D m+1)+2 ∧
    fits (out (.rep rDc tstBody) v) m := by
  let I (u : B) := u (tR rB1) ≤ 1 ∧ BoxBudget.Templates D u
  have h := append_loop_clock_bounded rDc rDi tstBody m 1 (digitClock D m) D.K I
    (fun h u => ⟨(h _).trans u.1,u.2.down h⟩) (fun u fu hu cap => by
      let x := out digOps u
      have a := nongrowing_clock digOps 4 (by decide +kernel) (by decide +kernel) u fu
      have one : x (tR rB1) ≤ 1 := (keep digOps _ (by decide) u).le.trans hu.1
      have same : x (tR rDi) = u (tR rDi) := keep digOps _ (by decide) u
      have app := append_register_clock rDi rB1 x a.2 (by omega)
      have hb : time tstBody u = time digOps u + time (.app rDi rB1) x := by
        simp only [tstBody,digOps,x,seq_time,seq_out,Nat.add_assoc]
      have outb : out tstBody u = out (.app rDi rB1) x := rfl
      change time tstBody u ≤ _ ∧ fits (out tstBody u) m ∧ I (out tstBody u) ∧ out tstBody u (tR rDi) ≤ _
      rw [hb,outb]
      exact ⟨Nat.add_le_add (BoxBudget.bounded D m true u hu.2 fu (fun _ => by omega)) (app.1.trans (Nat.mul_le_mul_right _ (by omega))),app.2.1,
        ⟨(keep (.app rDi rB1) rB1 (by decide) x).le.trans one,hu.2.after tstBody⟩,app.2.2.trans (by omega)⟩)
    v fit ⟨unit,shape⟩ (by simpa using room)
  exact ⟨h.1,h.2.1⟩

private theorem coordinate (D : Dims) (v : B) (shape : BoxBudget.Templates D v) (m H : ℕ) (fit : fits v m) (pos : 1 ≤ m) (unit : v (tR rB1) ≤ 1)
    (room : v (tR rTBk)+H ≤ D.K) (hK : D.K ≤ m) (high : v (tR rTKB) ≤ H) :
    time boxBodyC v ≤ coordClock D m H ∧ fits (out boxBodyC v) m := by
  let x := out start v
  let y := out (.rep rDc tstBody) x
  have a := nongrowing_clock start 3 (by decide +kernel) (by decide +kernel) v fit
  have di : x (tR rDi) = v (tR rTBk) := register_width start _ _ (by decide +kernel) v
  have dc : x (tR rDc) = v (tR rTKB) := register_width start _ _ (by decide +kernel) v
  have loop := digit_loop D x (shape.after start) m a.2 ((keep start _ (by decide) v).le.trans unit) (by omega) hK
  have e := eq_clock rTx rFa rZ (by decide) y loop.2 pos
  have l := nongrowing_clock latch 1 (by decide +kernel) (by decide +kernel) _ e.2
  have f : time finish y ≤ endClock m ∧ fits (out finish y) m := ⟨Nat.add_le_add e.1 l.1,l.2⟩
  have eq : time boxBodyC v = time start v + time (.rep rDc tstBody) x + time finish y := by
    simp only [boxBodyC,ballTestC,tstC,start,finish,x,y,seq_time,seq_out,Nat.add_assoc]
  rw [eq]
  exact ⟨Nat.add_le_add (Nat.add_le_add (BoxBudget.bounded D m false v shape fit (by simp)) (loop.1.trans (Nat.add_le_add_right
    (Nat.mul_le_mul_right _ (dc.le.trans high)) _))) f.1,f.2⟩

/-- Clock and exit tape lengths for the full family of coefficient-ball tests. The
two digit templates are retained across coordinates; the digit index is reset at each one. -/
theorem key_box_clock (D : Dims) (v : B) (shape : BoxBudget.Templates D v) (m L H : ℕ) (fit : fits v m) (pos : 1 ≤ m) (unit : v (tR rB1) ≤ 1)
    (low : v (tR rTBk) ≤ L) (high : v (tR rTKB) ≤ H) (room : L+H ≤ D.K) (hK : D.K ≤ m) :
    time boxFamilyC v ≤ (compile (.clr rDq)).flat.tbC*(m+1)^1 +
      (v (tR rQc)*(2*m+3+coordClock D m H+1)+2) + ((compile (.clr rQb)).flat.tbC*(m+1)^1+(2*m+5)) ∧
      fits (out boxFamilyC v) m := by
  let u := out (.clr rDq) v
  let y := out (.rep rQc boxBodyC) u
  let I (x : B) := x (tR rB1) ≤ 1 ∧ x (tR rTBk) ≤ L ∧ x (tR rTKB) ≤ H ∧ BoxBudget.Templates D x
  have a := nongrowing_clock (.clr rDq) 1 (by decide +kernel) (by decide +kernel) v fit
  have init : I u := ⟨(keep _ _ (by decide) v).le.trans unit,
    (keep _ _ (by decide) v).le.trans low,(keep _ _ (by decide) v).le.trans high,shape.after _⟩
  have loop := append_loop_clock rQc rB1 boxBodyC m 0 (coordClock D m H) I
    (fun h hx => ⟨(h _).trans hx.1,(h _).trans hx.2.1,(h _).trans hx.2.2.1,hx.2.2.2.down h⟩)
    (fun x fx hx _ => by
      have c := coordinate D x hx.2.2.2 m H fx pos hx.1 ((Nat.add_le_add_right hx.2.1 H).trans room) hK hx.2.2.1
      have kb := keep boxBodyC rB1 (by decide) x
      exact ⟨c.1,c.2,⟨kb.le.trans hx.1,(keep boxBodyC _ (by decide) x).le.trans hx.2.1,
        (keep boxBodyC _ (by decide) x).le.trans hx.2.2.1,hx.2.2.2.after _⟩,by simpa using kb.le⟩)
    u a.2 init (by simpa using a.2 (tR rB1))
  have clear := nongrowing_clock (.clr rQb) 1 (by decide +kernel) (by decide +kernel) y loop.2.1
  have e := eq_clock rTx rDq rQb (by decide) _ clear.2 pos
  have count : u (tR rQc) = v (tR rQc) := keep _ _ (by decide) v
  rw [←count]
  exact ⟨Nat.add_le_add (Nat.add_le_add a.1 loop.1) (Nat.add_le_add clear.1 e.1),e.2⟩

private theorem emit_radius (bs : List Bool) (v : B) (fit : fits v m)
    (one : v (tR rB1) ≤ 1) (bit : v (tR 5) ≤ 1) (room : v (tR rRR)+bs.length ≤ m) :
    time (emitBitsC rRR bs) v ≤ (10*bs.length+1)*(2*m+5) ∧ fits (out (emitBitsC rRR bs) v) m ∧
      out (emitBitsC rRR bs) v (tR rRR) ≤ v (tR rRR)+bs.length := by
  induction bs generalizing v with
  | nil =>
    have h := nongrowing_clock .nop 1 (by decide +kernel) (by decide +kernel) v fit
    have tm := Tape.Prog.supB_le_of (fun i : Fin 1 => fit (f1 tX0 i))
    exact ⟨by change 2*(supB (fun i : Fin 1 => v (f1 tX0 i))+0)+3 ≤ _; simp; omega,
      h.2,(keep .nop rRR rfl v).le⟩
  | cons b bs ih =>
    let s : Fin 64 := if b then 5 else rB1
    have width : v (tR s) ≤ 1 := by cases b <;> first | exact bit | exact one
    let p := Code.app rRR s
    let x := out p v
    have room' : v (tR rRR)+1+bs.length ≤ m := by simpa [Nat.add_assoc,Nat.add_comm 1] using room
    have app := append_register_clock rRR s v fit (by omega)
    have saved (r : Fin 64) (hr : rRR ≠ r) := keep p r (by simp [p,Code.writes,hr]) v
    have len : x (tR rRR) ≤ v (tR rRR)+1 := app.2.2.trans (Nat.add_le_add_left width _)
    obtain ⟨tm,cap,last⟩ := ih x app.2.1 ((saved _ (by decide)).le.trans one)
      ((saved _ (by decide)).le.trans bit) (by omega)
    refine ⟨(Nat.add_le_add app.1 tm).trans ?_,cap,last.trans ?_⟩
    · rw [←Nat.add_mul,List.length_cons]; exact Nat.mul_le_mul_right _ (by omega)
    · rw [List.length_cons]; omega

private abbrev headA := Code.seq (.clr 7) (.seq (.clr 5) (.clr 6))
private abbrev headB := Code.seq (.eqb 5 6 7) (.seq (.eqb 6 5 7) (.clr rRR))
private abbrev moveRadius := Code.seq (.cp 7 rRR) (.clr rRR)

private def radiusClock (m N K : ℕ) :=
  (compile headA).flat.tbC*(m+1) + (2*m+5+(2*m+5+(compile (.clr rRR)).flat.tbC*(m+1))) +
  ((10*K+1)*(2*m+5) + ((compile moveRadius).flat.tbC*(m+1) +
  ((24*N+1)*(2*m+5) + (N*(2*m+3+(4*K+6)*(2*m+5)+1)+2))))

private theorem clear_width (v : B) : out (.clr rRR) v (tR rRR) = 0 := by
  change Function.update v (tR rRR) 0 (tR rRR) = 0
  exact Function.update_self ..

private theorem radius_clock (N K r : ℕ) (v : B) (fit : fits v m) (pos : 1 ≤ m)
    (unit : v (tR rB1) ≤ 1) (hN : N ≤ m) (hK : K ≤ m) (hR : N*K ≤ m) :
    time (radiusC N K r) v ≤ radiusClock m N K ∧ fits (out (radiusC N K r) v) m := by
  let w := Lattices.Algo.encM K (r : ZMod (2^K-1))
  let x := out headA v
  let y := out headB x
  let a := out (emitBitsC rRR w) y
  let b := out moveRadius a
  let c := out (natC 2 rB1 N) b
  have pre := nongrowing_clock headA 1 (by decide +kernel) (by decide +kernel) v fit
  have e := eq_clock 5 6 7 (by decide) x pre.2 pos
  have f := eq_clock 6 5 7 (by decide) _ e.2 pos
  have g := nongrowing_clock (.clr rRR) 1 (by decide +kernel) (by decide +kernel) _ f.2
  have wy : y (tR rRR) = 0 := clear_width (out (.eqb 6 5 7) (out (.eqb 5 6 7) x))
  have u : y (tR rB1) ≤ 1 := (keep (.seq headA headB) _ (by decide) v).le.trans unit
  have bit : y (tR 5) ≤ 1 := by
    let z := out (.eqb 5 6 7) x
    change out (.seq (.eqb 6 5 7) (.clr rRR)) z (tR 5) ≤ 1
    rw [keep _ _ (by decide)]
    let emb := mkE (fEq 5 6 7) (fEq_inj (by decide))
    change (compile (.eqb 5 6 7)).lenBoundT x (emb 2) ≤ 1
    rw [compile,dite_eq_right (by decide)]
    change embedF emb x _ (emb 2) ≤ 1
    rw [embedF_apply_self]; rfl
  have hw : w.length = K := Lattices.Algo.length_encM ..
  have em := emit_radius w y g.2 u bit (by rw [wy,hw]; simpa)
  have mv := nongrowing_clock moveRadius 1 (by decide +kernel) (by decide +kernel) a em.2.1
  have ub : b (tR rB1) ≤ 1 := (keep moveRadius _ (by decide) a).le.trans
    ((keep _ _ (emitBitsC_frame _ _ (by decide) w) y).le.trans u)
  have off := unary_offset_clock 2 rB1 (by decide) m N hN b mv.2 ub
  have step : c (tR 7) ≤ K := by
    have h := (keep _ 7 (natC_writes 2 rB1 N 7 (by decide)) b).trans
      (register_width moveRadius _ (tR rRR) (by decide +kernel) a)
    exact h.le.trans (em.2.2.trans (by rw [wy,hw]; omega))
  have empty : c (tR rRR) = 0 := by
    rw [show c (tR rRR) = b (tR rRR) from keep _ _ (natC_writes 2 rB1 N _ (by decide)) b]
    exact clear_width (out (.cp 7 rRR) a)
  have rep := append_loop_clock 2 rRR (.app rRR 7) m K ((4*K+6)*(2*m+5))
    (fun z => z (tR 7) ≤ K) (fun h h' => (h _).trans h')
    (fun z hz size room => by
      have ap := append_register_clock rRR 7 z hz ((Nat.add_le_add_left size _).trans room)
      exact ⟨ap.1.trans (Nat.mul_le_mul_right _ (by omega)),ap.2.1,
        (keep _ 7 (by decide) z).le.trans size,ap.2.2.trans (Nat.add_le_add_left size _)⟩)
    c off.2.1 step (by rw [empty,zero_add]; exact (Nat.mul_le_mul_right K off.2.2).trans hR)
  have tm : time (radiusC N K r) v = time headA v + time headB x +
      (time (emitBitsC rRR w) y + (time moveRadius a + (time (natC 2 rB1 N) b + time (repAppC 2 rRR 7) c))) := by
    simp only [radiusC,bitsC,headA,headB,moveRadius,x,y,a,b,c,w,seq_time,seq_out,Nat.add_assoc]
  rw [tm]
  rw [hw] at em
  have cl : time headB x ≤ 2*m+5+(2*m+5+(compile (.clr rRR)).flat.tbC*(m+1)^1) :=
    Nat.add_le_add e.1 (Nat.add_le_add f.1 g.1)
  refine ⟨?_,rep.2.1⟩
  simpa only [radiusClock,pow_one,repAppC] using Nat.add_le_add (Nat.add_le_add pre.1 cl)
    (Nat.add_le_add em.1 (Nat.add_le_add mv.1 (Nat.add_le_add off.1
      (rep.1.trans (Nat.add_le_add_right (Nat.mul_le_mul_right _ off.2.2) 2)))))

private def natClock (m j : ℕ) := (24*j+1)*(2*m+5)
private theorem radius_polynomial {m N K : ℕ → ℕ} {a b c : ℕ}
    (hm : PolyCost m a) (hn : PolyCost N b) (hk : PolyCost K c) :
    ∃ d, PolyCost (fun t => radiusClock (m t) (N t) (K t)) d := by
  let k := PolyCost.const
  let one := hm.add (k 1)
  let scan := ((k 2).mul hm).add (k 5)
  let natB {f : ℕ → ℕ} {d : ℕ} (h : PolyCost f d) := ((((k 24).mul h).add (k 1)).mul scan)
  let proof := (((k (compile headA).flat.tbC).mul one).add
    (scan.add (scan.add ((k (compile (.clr rRR)).flat.tbC).mul one)))).add
    (((((k 10).mul hk).add (k 1)).mul scan).add (((k (compile moveRadius).flat.tbC).mul one).add
      ((natB hn).add ((hn.mul (((((k 2).mul hm).add (k 3)).add
        ((((k 4).mul hk).add (k 6)).mul scan)).add (k 1))).add (k 2)))))
  exact ⟨_,proof⟩

/-- The cost of installing the radius depends on its encoded width K. -/
theorem key_radius_resources {N K : ℕ → ℕ} {a b c : ℕ} (hn : PolyCost N b) (hk : PolyCost K c)
    (r : ℕ → ℕ) (v : ℕ → B) (input : PolyCost (fun t => supB (v t)) a)
    (unit : ∀ t, v t (tR rB1) ≤ 1) :
    ∃ d e, PolyCost (fun t => time (radiusC (N t) (K t) (r t)) (v t)) d ∧
      PolyCost (fun t => supB (out (radiusC (N t) (K t) (r t)) (v t))) e := by
  let m t := 1+supB (v t)+N t+K t+N t*K t
  have cap : PolyCost m _ := ((((PolyCost.const 1).add input).add hn).add hk).add (hn.mul hk)
  have run t := radius_clock (N t) (K t) (r t) (v t) (m := m t)
    (fun i => (le_supB _ _).trans (by dsimp [m]; omega)) (by dsimp [m]; omega) (unit t)
    (by dsimp [m]; omega) (by dsimp [m]; omega) (by dsimp [m]; omega)
  obtain ⟨_,clock⟩ := radius_polynomial cap hn hk
  exact ⟨_,_,clock.mono fun t => (run t).1,cap.mono fun t => Finset.sup_le fun i _ => (run t).2 i⟩

private def initClock (m N K L J : ℕ) := radiusClock m N K +
  (natClock m L + (natClock m (K-L) + ((compile (.cp rQa 18)).flat.tbC*(m+1)+natClock m J)))
private noncomputable def boxClock (D : Dims) (m H J : ℕ) := (compile (.clr rDq)).flat.tbC*(m+1) +
  (J*(2*m+3+coordClock D m H+1)+2) + ((compile (.clr rQb)).flat.tbC*(m+1)+(2*m+5))
private noncomputable def acceptClock (D : Dims) (m N K L J W : ℕ) := initClock m N K L J +
  (boxClock D m (K-L) J + (max ((compile .nop).flat.tbC*(m+1)) (natClock m W)+1))

private theorem nat_keep (r : Fin 64) (n : ℕ) (i : Fin 64) (h : i ≠ r) (v : B) :
    out (natC r rB1 n) v (tR i) = v (tR i) := keep _ _ (natC_writes r rB1 n i h) v

theorem key_accept_clock (D : Dims) (L r m : ℕ) (v : B) (shape : BoxBudget.Templates D v) (fit : fits v m) (pos : 1 ≤ m)
    (unit : v (tR rB1) ≤ 1) (hN : D.N ≤ m) (hK : D.K ≤ m) (hR : D.N*D.K ≤ m)
    (hl : L ≤ D.K) (hJ : nPI D ≤ m) (hW : codecSize (keyEnc D) ≤ m) :
    time (acceptC D L r) v ≤ acceptClock D m D.N D.K L (nPI D) (codecSize (keyEnc D)) ∧
      fits (out (acceptC D L r) v) m := by
  let J := nPI D
  let W := codecSize (keyEnc D)
  let x := out (radiusC D.N D.K r) v
  let y := out (natC rTBk rB1 L) x
  let z := out (natC rTKB rB1 (D.K-L)) y
  let a := out (.cp rQa 18) z
  let b := out (natC rQc rB1 J) a
  let c := out boxFamilyC b
  have start := radius_clock D.N D.K r v fit pos unit hN hK hR
  have ux : x (tR rB1) ≤ 1 := (keep _ _ (radiusC_frame _ _ _ _ (by decide)) v).le.trans unit
  have lo := unary_offset_clock rTBk rB1 (by decide) m L (hl.trans hK) x start.2 ux
  have uy := (nat_keep rTBk L rB1 (by decide) x).le.trans ux
  have hi := unary_offset_clock rTKB rB1 (by decide) m (D.K-L) ((Nat.sub_le ..).trans hK) y lo.2.1 uy
  have cp := nongrowing_clock (.cp rQa 18) 1 (by decide +kernel) (by decide +kernel) z hi.2.1
  have same (i : Fin 64) (h : i ≠ rQa) := keep (.cp rQa 18) i (by simp [Code.writes,h.symm]) z
  have ua := (same rB1 (by decide)).le.trans ((nat_keep rTKB _ _ (by decide) y).le.trans uy)
  have count := unary_offset_clock rQc rB1 (by decide) m J hJ a cp.2 ua
  have size (i : Fin 64) (h : i ≠ rQc) := nat_keep rQc J i h a
  have ub := (size _ (by decide)).le.trans ua
  have box := key_box_clock D b (shape.after (acceptInitC D L r)) m L (D.K-L) count.2.1 pos ub
    ((size _ (by decide)).le.trans ((same _ (by decide)).le.trans
      ((nat_keep rTKB _ _ (by decide) y).le.trans lo.2.2)))
    ((size _ (by decide)).le.trans ((same _ (by decide)).le.trans hi.2.2)) (by omega) hK
  have ok := nongrowing_clock .nop 1 (by decide +kernel) (by decide +kernel) c box.2
  have uc := (keep boxFamilyC rB1 (by decide) b).le.trans ub
  have bad := unary_offset_clock 19 rB1 (by decide) m W hW c box.2 uc
  have last : time (.ifb rTx .nop (natC 19 rB1 W)) c ≤ max ((compile .nop).flat.tbC*(m+1)) (natClock m W)+1 :=
    Nat.add_le_add_right (max_le_max (by simpa only [pow_one] using ok.1) bad.1) 1
  have full : time boxFamilyC b ≤ boxClock D m (D.K-L) J := by
    apply box.1.trans
    unfold boxClock
    simp only [pow_one]
    gcongr
    exact count.2.2
  have ini : time (acceptInitC D L r) v ≤ initClock m D.N D.K L J := by
    exact Nat.add_le_add start.1 (Nat.add_le_add lo.1 (Nat.add_le_add hi.1
      (Nat.add_le_add (by simpa only [pow_one] using cp.1) count.1)))
  exact ⟨Nat.add_le_add ini (Nat.add_le_add full last), fun i => max_le (ok.2 i) (bad.2.1 i)⟩

/-- Input to the acceptance test, after the complete correction and assembly programs. -/
noncomputable def keyAcceptanceInput (S : ℕ) (hS : 0 < S) (t : ℕ) : B :=
  let D := dimensions (address S) (t+1)
  out (assembleC D) (out (correctionAppendC D Encode.Enum.list)
    (correctionEntry D (t+1) (boxBits (address S) (t+1)) (keyCandidateInput S hS t)))

private theorem acceptance_unit (S : ℕ) (hS : 0 < S) (t : ℕ) :
    keyAcceptanceInput S hS t (tR rB1) ≤ 1 := by
  let b := address S
  let D := dimensions b (t+1)
  let v := correctionEntry D (t+1) (boxBits b (t+1)) (keyCandidateInput S hS t)
  have h := correctionC_frame D rB1 (by tauto)
  have k := keep (correctionAppendC D Encode.Enum.list) rB1 (Bool.or_eq_false_iff.mp h).2 v
  exact (keep (assembleC D) rB1 (assembleC_frame _ _ (by decide)) _).le.trans
    (k.le.trans (correction_entry_templates D (t+1) (boxBits b (t+1)) (keyCandidateInput S hS t) []).1.le)

attribute [local irreducible] PolyCost
private theorem accept_degree (D : ℕ → Dims) {m N K L J W : ℕ → ℕ} (hm : PolyCost m 11) (hn : PolyCost N 2)
    (hk : PolyCost K 2) (hl : PolyCost L 2) (hj : PolyCost J 4) (hw : PolyCost W 8)
    (digits : PolyCost (fun t => BoxBudget.budget (D t) (m t) true) 20)
    (startCost : PolyCost (fun t => BoxBudget.budget (D t) (m t) false) 22) :
    PolyCost (fun t => acceptClock (D t) (m t) (N t) (K t) (L t) (J t) (W t)) 26 := by
  let k := PolyCost.const
  let one := hm.add (k 1)
  let scan := ((k 2).mul hm).add (k 5)
  let diff := hk.sub L
  let natB {f : ℕ → ℕ} {d : ℕ} (h : PolyCost f d) := ((((k 24).mul h).add (k 1)).mul scan)
  let radius := (((k (compile headA).flat.tbC).mul one).add
    (scan.add (scan.add ((k (compile (.clr rRR)).flat.tbC).mul one)))).add
    (((((k 10).mul hk).add (k 1)).mul scan).add (((k (compile moveRadius).flat.tbC).mul one).add
      ((natB hn).add ((hn.mul (((((k 2).mul hm).add (k 3)).add
        ((((k 4).mul hk).add (k 6)).mul scan)).add (k 1))).add (k 2)))))
  let ini := radius.add ((natB hl).add ((natB diff).add (((k (compile (.cp rQa 18)).flat.tbC).mul one).add (natB hj))))
  let digit := digits.add ((k 10).mul scan)
  let coord := (startCost.add
    ((diff.mul (((((k 2).mul hm).add (k 3)).add digit).add (k 1))).add (k 2))).add
    (scan.add ((k (compile latch).flat.tbC).mul (one.pow 1)))
  let box := (((k (compile (.clr rDq)).flat.tbC).mul one).add
    ((hj.mul (((((k 2).mul hm).add (k 3)).add coord).add (k 1))).add (k 2))).add
    (((k (compile (.clr rQb)).flat.tbC).mul one).add scan)
  exact ini.add (box.add ((((k (compile .nop).flat.tbC).mul one).max (natB hw)).add (k 1)))

/-- One acceptance test on the actual assembled key has an O(n^26) clock and
O(n^11) exit tape lengths, including construction of the zero key on rejection. -/
theorem key_acceptance_clock_upper (S : ℕ) (hS : 0 < S) :
    let b := address S
    let D t := dimensions b (t+1)
    let p t := acceptC (D t) (boxBits b (t+1)) (acceptRadius b (t+1))
    PolyCost (fun t => time (p t) (keyAcceptanceInput S hS t)) 26 ∧
      PolyCost (fun t => supB (out (p t) (keyAcceptanceInput S hS t))) 11 := by
  intro b D p
  let v := keyAcceptanceInput S hS
  let W t := codecSize (keyEnc (D t))
  let m t := 1+supB (v t)+(D t).N+(D t).K+(D t).N*(D t).K+nPI (D t)+W t
  have hu : PolyCost (unitSize b) 1 := by unfold PolyCost; exact ⟨b+16,fun n => by simp [unitSize]⟩
  have hn₀ : PolyCost (fun n => (dimensions b n).N) 2 := by unfold PolyCost; exact ⟨_,ring_size_upper b⟩
  have hn := hn₀.succIndex
  have hk : PolyCost (fun t => (D t).K) 2 := ((PolyCost.const 1024).mul (hu.pow 2)).succIndex
  have hj := (key_coordinate_upper b).succIndex
  have hw : PolyCost W 8 := by
    have count (d : Dims) : (Encode.Enum.list (α := KColt d)).length = nPI d+2^d.b*d.K := by
      simp only [KColt,KCol,BCol,nPI,PIdxD,PIdx,Prog.len_sum,Encode.Enum.length_prod,len_fin]
      ring
    change PolyCost (fun t => (Encode.Enum.list (α := KColt (D t))).length*((D t).N*(D t).K)) 8
    simp only [count]
    exact (hj.add ((PolyCost.const (2^b)).mul hk)).mul (hn.mul hk)
  have hv : PolyCost (fun t => supB (v t)) 11 := (key_assembly_clock_upper S hS).2
  have hm : PolyCost m 11 := ((((((PolyCost.const 1).add hv).add hn).add hk).add (hn.mul hk)).add hj).add hw
  have hl := ((PolyCost.const 256).mul (hu.pow 2)).succIndex
  have shape t : BoxBudget.Templates (D t) (v t) := by
    let d := D t
    let init : CorrectionTemplates d (keyCandidateInput S hS t) := key_candidate_dimension S hS t
    let entry := (((init.after (candidateC d (boxBits b (t+1)))).after (keyDigitsC d (t+1))).after
      (.cp 17 rDq)).after (.clr 18)
    exact fun j lo hi => (((entry.after (correctionAppendC d Encode.Enum.list)).after (assembleC d)) j lo hi).le
  have result t := key_accept_clock (D t) (boxBits b (t+1)) (acceptRadius b (t+1)) (m t) (v t) (shape t)
    (fun i => (le_supB _ i).trans (by dsimp only [m]; omega)) (by dsimp only [m]; omega)
    (acceptance_unit S hS t) (by dsimp only [m]; omega) (by dsimp only [m]; omega)
    (by dsimp only [m]; omega) (by change 256*(unitSize b (t+1))^2 ≤ 1024*(unitSize b (t+1))^2; omega)
    (by dsimp only [m]; omega) (by dsimp only [m,W]; omega)
  exact ⟨(accept_degree D hm hn hk hl hj hw (BoxBudget.degree b m hm true) (BoxBudget.degree b m hm false)).mono fun t => (result t).1,
    hm.mono fun t => Tape.Prog.supB_le_of (result t).2⟩

end AdvancedEncryption.ExpLUT.LayerFamily
