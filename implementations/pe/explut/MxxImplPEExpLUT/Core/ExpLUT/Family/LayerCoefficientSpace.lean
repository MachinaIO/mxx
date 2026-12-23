import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerTraversalSpace
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerDecSize
import SigabaNeoStd.Machines.Prog.WidthSource
import SigabaNeoStd.Machines.Prog.MappedClock
import SigabaNeoStd.Machines.Prog.AppendWCost

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

private def bounded : Code → Bool
  | .op .. | .cp .. | .tl .. | .drop .. | .mv .. | .mvR .. | .clr .. | .nop => true
  | .seq p q | .ifb _ p q => bounded p && bounded q
  | .rep _ p => bounded p
  | _ => false

private theorem no_growth : ∀ p : Code, bounded p = true → (compile p).flat.NoGrow
  | .seq p q,h | .ifb _ p q,h => by
    obtain ⟨a,b⟩ := Bool.and_eq_true_iff.mp h
    exact Bool.and_eq_true_iff.mpr ⟨no_growth p a,no_growth q b⟩
  | .rep _ p,h => no_growth p h
  | .cp d s,_ => by unfold compile; split <;> first | exact noGrow_nopX | rfl
  | .tl _,_ => by rfl
  | .nop,_ => noGrow_nopX
  | .drop d s,_ => by
    unfold compile; split
    · exact noGrow_nopX
    · exact Tape.Prog.NoGrow.map _ (show ValVM.dropPc.NoGrow from rfl)
  | .op o d a b,_ => by
    change (_ && (_ && (_ && (_ && _)))) = true
    simp only [Tape.Prog.noGrowB_map,Bool.and_eq_true]
    exact ⟨rfl,rfl,Tape.Prog.NoGrow.map _ (noGrow_op o),rfl,rfl⟩
  | .mv ..,_ | .mvR ..,_ => by
    unfold compile; split
    · exact noGrow_nopX
    · exact Tape.Prog.NoGrow.map _ (show ValVM.mvPc.NoGrow from rfl)
  | .clr _,_ => by rfl
  | .app ..,h | .eqb ..,h => by cases h

private abbrev Out (p : Code) := (compile p).lenBoundT
private abbrev FitsCap (l : Fin 105 → ℕ) (M : ℕ) := ∀ k, l k ≤ M

private theorem cap (p : Code) (h : bounded p = true) (l) (hl : FitsCap l M) :
    FitsCap (Out p l) M := by
  rw [show Out p l = (compile p).flat.lenBoundT l from (XProg.lenBoundT_flat ..).symm]
  exact Tape.Sym.lenBoundT_le_const _ (no_growth p h) hl

private theorem keep (p : Code) (r : Fin 64) (h : p.writes r = false) (l) :
    Out p l (tR r) = l (tR r) :=
  XProg.lenBoundT_of_preserves _ _ (preserves_compile p r h) l

private theorem copied (d s : Fin 64) (ne : d ≠ s) (l) : Out (.cp d s) l (tR d) = l (tR s) := by
  let e := mkE (fCp d s) (fCp_inj ne)
  rw [show tR d = e 0 from rfl]
  change (compile (.cp d s)).lenBoundT l (e 0) = _
  rw [compile,dif_neg ne]
  change embedF e l _ (e 0) = _
  rw [embedF_apply_self]
  change Function.update (fun j => l (e j)) 0 (l (e 1)) (0 : Fin 2) = _
  rw [Function.update_self]
  rfl

private theorem double_room (r : Fin 64) (l) (hl : FitsCap l M) (room : 2*l (tR r) ≤ M) :
    FitsCap (Out (.app r r) l) M ∧ Out (.app r r) l (tR r) ≤ 2*l (tR r) := by
  let e := mkE (fAp1 r) (fAp1_inj r)
  let a := fun j => l (e j)
  have e0 : a 0 = l (tR r) := rfl
  have ha : a 0 + a 0 ≤ M := by simpa only [e0,two_mul] using room
  have h := (Tape.Prog.appT_bounds (o := (0 : Fin 3)) (x := 0) (a := 1) (b := 2)
    (by decide) (by decide) (by decide) (by decide) (by decide) a (fun j => hl _) ha).2
  change _ ∧ (compile (.app r r)).lenBoundT l (e 0) ≤ _
  simp only [Out,compile,dif_pos rfl,XProg.lenBoundT]
  constructor
  · intro k
    rcases embedF_cases e l ((Tape.Prog.appT 0 0 1 2).lenBoundT a) k with ⟨_,eq⟩ | ⟨j,_,eq⟩
    · exact eq.trans_le (hl k)
    · apply eq.trans_le ((h j).trans _)
      split_ifs <;> first | exact ha | exact hl _ | omega
  · change embedF e l _ (e 0) ≤ _
    rw [embedF_apply_self]
    change (Tape.Prog.appT 0 0 1 2).lenBoundT a 0 ≤ 2*l (tR r)
    simpa only [ite_true,ite_eq_left rfl,two_mul,e0] using h 0

private theorem bit_step (l) (hl : FitsCap l M) (room : 2*l (tR rCnt) ≤ M) :
    FitsCap (Out bitBody l) M ∧ Out bitBody l (tR rCnt) ≤ 2*l (tR rCnt) := by
  let p := Code.ifb rCp .nop (.op .rho rE rE rCnt)
  let q := Code.tl rCp
  let x := Out q (Out p l)
  have eq : x (tR rCnt) = l (tR rCnt) :=
    (keep q _ (by decide) _).trans (keep p _ (by decide) _)
  have h := double_room rCnt x (cap q rfl _ (cap p rfl l hl)) (eq ▸ room)
  exact ⟨h.1,h.2.trans_eq (congrArg (2*·) eq)⟩

private theorem doubling_capacity (i r : Fin 64) (p : Code)
    (stepBound : ∀ v, FitsCap v M → 2*v (tR r) ≤ M → FitsCap (Out p v) M ∧ Out p v (tR r) ≤ 2*v (tR r))
    (bits : ℕ) (l) (hl : FitsCap l M) (init : l (tR r) ≤ 1)
    (count : l (tR i) ≤ bits) (room : 2^bits ≤ M) :
    FitsCap (Out (.rep i p) l) M := by
  let step := fun v => Out p (Tape.tailB (tR i) v)
  have inv (j : ℕ) (hj : j ≤ bits) : FitsCap (step^[j] l) M ∧
      (step^[j] l) (tR r) ≤ 2^j := by
    induction j with
    | zero => exact ⟨hl,init⟩
    | succ j ih =>
      obtain ⟨hc,hn⟩ := ih (by omega)
      have ht := Tape.tailB_le (tR i) (step^[j] l)
      have hdouble : 2 * _ ≤ 2^(j+1) := (Nat.mul_le_mul_left 2 ((ht _).trans hn)).trans_eq
        (by rw [pow_succ,Nat.mul_comm])
      have h := stepBound _ (fun k => (ht k).trans (hc k))
        (hdouble.trans ((Nat.pow_le_pow_right (by decide) hj).trans room))
      rw [Function.iterate_succ_apply']
      exact ⟨h.1,h.2.trans hdouble⟩
  exact Tape.iterSupT_le (g := step) fun j hj => (inv j (hj.trans count)).1

private theorem bits_capacity (bits : ℕ) (l) (hl : FitsCap l M) (init : l (tR rCnt) ≤ 1)
    (count : l (tR rCb) ≤ bits) (room : 2^bits ≤ M) :
    FitsCap (Out (.rep rCb bitBody) l) M :=
  doubling_capacity _ _ _ bit_step bits l hl init count room

private theorem entry_capacity (bits : ℕ) (l) (hl : FitsCap l M) (one : l (tR rBit1) ≤ 1)
    (len : l (tR rTe) ≤ bits) (room : 2^bits ≤ M) : FitsCap (Out uBody l) M := by
  let p := Code.cp rE rPw
  let q := Code.cp rCnt rBit1
  let s := Code.cp rCb rTe
  let v := Out s (Out q (Out p l))
  have hc : v (tR rCnt) ≤ 1 := by
    unfold v
    rw [keep s _ (by decide),copied _ _ (by decide),keep p _ (by decide)]
    exact one
  have hb : v (tR rCb) ≤ bits := by
    unfold v
    rw [copied _ _ (by decide),keep q _ (by decide),keep p _ (by decide)]
    exact len
  exact cap (.seq (.op .add rAl rAl rE) (.op .mul rPw rPw rMu)) rfl _
    (bits_capacity bits v (cap s rfl _ (cap q rfl _ (cap p rfl _ hl))) hc hb room)

private theorem entries_capacity (bits : ℕ) (l) (hl : FitsCap l M) (one : l (tR rBit1) ≤ 1)
    (len : l (tR rTe) ≤ bits) (room : 2^bits ≤ M) : FitsCap (Out (.rep rCu uBody) l) M := by
  let step := fun v => Out uBody (Tape.tailB (tR rCu) v)
  have inv (j : ℕ) : FitsCap (step^[j] l) M ∧ (step^[j] l) (tR rBit1) ≤ 1 ∧
      (step^[j] l) (tR rTe) ≤ bits := by
    induction j with
    | zero => exact ⟨hl,one,len⟩
    | succ j ih =>
      rw [Function.iterate_succ_apply']
      have ht := Tape.tailB_le (tR rCu) (step^[j] l)
      have ho := (ht _).trans ih.2.1
      have he := (ht _).trans ih.2.2
      exact ⟨entry_capacity bits _ (fun k => (ht k).trans (ih.1 k)) ho he room,
        (keep uBody _ (by decide) _).le.trans ho,(keep uBody _ (by decide) _).le.trans he⟩
  exact Tape.iterSupT_le (g := step) fun j _ => (inv j).1

/-- The coefficient interpreter fits in the loaded templates and the largest bit counter. -/
theorem coefficient_capacity (D : Dims) (bits t i j M : ℕ)
    (templates : coefficientCapacity D bits i ≤ M) (room : 2^bits ≤ M) :
    KeepsCapacity (coefficientProgram D bits t i j) M := by
  intro l hl k
  obtain ⟨hv,ho,he⟩ := coefficient_loader_bounds D bits i j M templates l hl
  let v := (coefficientLoader D bits i j).lenBoundT l
  change ((compile (.seq (.drop rCs rTtab) (if i < t then cfA else cfV))).flat.lenBoundT v) _ ≤ _
  rw [XProg.lenBoundT_flat]
  split
  · let p := Code.seq (.drop rCs rTtab) (.seq (.cp rCp rCs) coefPre)
    exact cap (.seq (.op .mul rAl rAl rXc) (.op .rot rAl rAl rTb)) rfl _
      (entries_capacity bits (Out p v) (cap p rfl v hv)
        ((keep p _ (by decide) v).le.trans ho.le) ((keep p _ (by decide) v).le.trans he.le) room) _
  · exact cap (.seq (.drop rCs rTtab) cfV) rfl v hv _

set_option maxRecDepth 12000
set_option maxHeartbeats 1200000

private abbrev P (c : Code) := (compile c).flat
private abbrev cost (c : Code) (l : Fin 105 → ℕ) := (P c).timeBoundT l

private theorem clock_seq (a b : Code) (l : Fin 105 → ℕ) :
    cost (.seq a b) l = cost a l + cost b (Out a l) := by
  change _ + cost b ((compile a).flat.lenBoundT l) = _
  rw [XProg.lenBoundT_flat]

private theorem fixed_clock_pow {d : ℕ} (c : Code) (ok : bounded c = true) (depth : (P c).tbD ≤ d)
    (l : Fin 105 → ℕ) (hl : FitsCap l M) : cost c l ≤ (P c).tbC*(M+1)^d := by
  apply (Tape.Prog.timeBoundT_le_timeBound _ _).trans
  apply (Tape.Prog.timeBound_le _ (no_growth c ok) _).trans
  apply Nat.mul_le_mul_left
  exact (Nat.pow_le_pow_left (Nat.succ_le_succ (Tape.Prog.supB_le_of hl)) _).trans
    (Nat.pow_le_pow_right (by omega) depth)

private theorem fixed_clock (c : Code) (ok : bounded c = true) (depth : (P c).tbD ≤ 6)
    (l : Fin 105 → ℕ) (hl : FitsCap l M) : cost c l ≤ (P c).tbC*(M+1)^6 :=
  fixed_clock_pow c ok depth l hl

private abbrev bitHead : Code := .seq (.ifb rCp .nop (.op .rho rE rE rCnt)) (.tl rCp)

/-- The compiled matrix product, gadget product, and automorphism update only
overwrite or consume tapes. The same capacity suffices after every nested loop. -/
theorem key_matrix_bounds (p : Code)
    (mem : p ∈ [mulPKC,ginvMulC,AdvancedEncryption.ExpLUT.Prog.autStep,stepPre,chPre]) :
    ∃ w : ℕ, ∀ M l, FitsCap l M →
      (compile p).timeBoundT l ≤ w*(M+1)^8 ∧ FitsCap (Out p l) M := by
  have ok : bounded p = true := by
    simp only [List.mem_cons,List.not_mem_nil,or_false] at mem
    rcases mem with rfl|rfl|rfl|rfl|rfl <;> decide +kernel
  have depth : (P p).tbD ≤ 8 := by
    simp only [List.mem_cons,List.not_mem_nil,or_false] at mem
    rcases mem with rfl|rfl|rfl|rfl|rfl <;> decide +kernel
  refine ⟨(P p).tbC,fun M l hl => ⟨?_,cap p ok l hl⟩⟩
  apply (XProg.timeBoundT_le_flat _ _).trans
  apply (Tape.Prog.timeBoundT_le_timeBound _ _).trans
  exact (Tape.Prog.timeBound_le _ (no_growth p ok) _).trans
    (Nat.mul_le_mul_left _ ((Nat.pow_le_pow_left (Nat.succ_le_succ (Tape.Prog.supB_le_of hl)) _).trans
      (Nat.pow_le_pow_right (by omega) depth)))

private theorem bit_time (l : Fin 105 → ℕ) (hl : FitsCap l M) :
    cost bitBody l ≤ ((P bitHead).tbC+30)*(M+1)^6 := by
  let x := Out bitHead l
  have hx := cap bitHead rfl l hl
  let e := fAp1 rCnt
  let a := e 1
  let b := e 2
  let r := e 0
  have h := Tape.Prog.appT_bounds (o := r) (x := r) (a := a) (b := b)
    (by decide) (by decide) (by decide) (by decide) (by decide) x (S := 2*M)
    (fun k => (hx k).trans (by omega)) (by have := hx r; dsimp [x] at *; omega)
  have app : cost (.app rCnt rCnt) x ≤ 30*(M+1)^6 := by
    apply h.1.trans
    have a : 4*x r+6 ≤ 6*(M+1) := by have := hx r; change x r ≤ M at this; omega
    have b : 2*(2*M)+5 ≤ 5*(M+1) := by omega
    calc
      _ ≤ (6*(M+1))*(5*(M+1)) := Nat.mul_le_mul a b
      _ = 30*(M+1)^2 := by ring
      _ ≤ _ := Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) (by decide : 2 ≤ 6))
  have assoc (a b c : Code) (v : Fin 105 → ℕ) :
      cost (.seq a (.seq b c)) v = cost (.seq (.seq a b) c) v := Nat.add_assoc .. |>.symm
  rw [bitBody,assoc,clock_seq,Nat.add_mul]
  exact Nat.add_le_add (fixed_clock bitHead rfl (by decide +kernel) l hl) app

private abbrev roundInput (i : Fin 64) (p : Code) (l : Fin 105 → ℕ) (j : ℕ) :=
  tailB (tR i) ((Tape.Prog.loopStepT (tR i) (P p))^[j] l)

private theorem loop_clock_pow {d : ℕ} (hd : 1 ≤ d) (i : Fin 64) (p : Code) (l : Fin 105 → ℕ) (M k w : ℕ)
    (count : l (tR i) ≤ k) (endCap : FitsCap (Out (.rep i p) l) M)
    (body : ∀ j < l (tR i), FitsCap (roundInput i p l j) M →
      cost p (roundInput i p l j) ≤ w*(M+1)^d) :
    cost (.rep i p) l ≤ (k*(w+6)+2)*(M+1)^d := by
  let L := (M+1)^d
  have scale : M+1 ≤ L := by simpa [L] using Nat.pow_le_pow_right (n := M+1) (by omega) hd
  have rounds j (hj : j < l (tR i)) :
      Tape.Prog.roundTimeT (P p).timeBoundT (tR i) ((Tape.Prog.loopStepT (tR i) (P p))^[j] l)
        ≤ (w+5)*L := by
    let v := ((Tape.Prog.loopStepT (tR i) (P p))^[j] l)
    have fit : FitsCap v M := by
      have out : FitsCap ((Tape.Prog.loop (tR i) (P p)).lenBoundT l) M := by
        change FitsCap ((compile (.rep i p)).flat.lenBoundT l) M
        rw [XProg.lenBoundT_flat]; exact endCap
      exact fun a => (le_iterSupT _ hj.le l a).trans (out a)
    have term := body j hj (fun a => (tailB_le _ v a).trans (fit a))
    change 2*supB v + 3 + cost p (roundInput i p l j) ≤ _
    have hpeak := Tape.Prog.supB_le_of fit
    change cost p (roundInput i p l j) ≤ w*L at term
    rw [Nat.add_mul]; omega
  apply (Tape.Prog.timeBoundT_loop_le (tR i) (P p) l rounds).trans
  have h : (w+5)*L+1 ≤ (w+6)*L := by rw [Nat.add_mul,Nat.add_mul]; omega
  have total := Nat.mul_le_mul count h
  change _ ≤ (k*(w+6)+2)*L
  rw [Nat.add_mul (k*(w+6)) 2,Nat.mul_assoc k]
  omega

private theorem loop_clock (i : Fin 64) (p : Code) (l : Fin 105 → ℕ) (M k w : ℕ)
    (count : l (tR i) ≤ k) (endCap : FitsCap (Out (.rep i p) l) M)
    (body : ∀ j < l (tR i), FitsCap (roundInput i p l j) M →
      cost p (roundInput i p l j) ≤ w*(M+1)^6) :
    cost (.rep i p) l ≤ (k*(w+6)+2)*(M+1)^6 :=
  loop_clock_pow (by decide : 1 ≤ 6) i p l M k w count endCap body

private abbrev uStart : Code := .seq (.cp rE rPw) (.seq (.cp rCnt rBit1) (.cp rCb rTe))
private abbrev uEnd : Code := .seq (.op .add rAl rAl rE) (.op .mul rPw rPw rMu)
private abbrev bitWeight := (P bitHead).tbC+30
private def entryWeight (bits : ℕ) := (P uStart).tbC + (bits*(bitWeight+6)+2) + (P uEnd).tbC

private theorem three_costs {a b c u v w B : ℕ} (ha : a ≤ u*B) (hb : b ≤ v*B) (hc : c ≤ w*B) :
    a+(b+c) ≤ (u+v+w)*B := by
  rw [Nat.add_mul (u+v) w,Nat.add_mul u v,Nat.add_assoc]
  exact Nat.add_le_add ha (Nat.add_le_add hb hc)

private theorem entry_time (bits : ℕ) (l : Fin 105 → ℕ) (hl : FitsCap l M)
    (unit : l (tR rBit1) ≤ 1) (len : l (tR rTe) ≤ bits) (room : 2^bits ≤ M) :
    cost uBody l ≤ entryWeight bits*(M+1)^6 := by
  let v := Out uStart l
  have hv := cap uStart rfl l hl
  have hc : v (tR rCnt) ≤ 1 := by
    change Out (.cp rCb rTe) (Out (.cp rCnt rBit1) (Out (.cp rE rPw) l)) (tR rCnt) ≤ 1
    rw [keep _ _ (by decide),copied _ _ (by decide),keep _ _ (by decide)]
    exact unit
  have hb : v (tR rCb) ≤ bits := by
    change Out (.cp rCb rTe) (Out (.cp rCnt rBit1) (Out (.cp rE rPw) l)) (tR rCb) ≤ bits
    rw [copied _ _ (by decide),keep _ _ (by decide),keep _ _ (by decide)]
    exact len
  have afterBits := bits_capacity bits v hv hc hb room
  have clk := loop_clock rCb bitBody v M bits bitWeight hb afterBits (fun _ _ fit => bit_time _ fit)
  have assoc (a b c d e : Code) (z : Fin 105 → ℕ) :
      cost (.seq a (.seq b (.seq c (.seq d e)))) z =
        cost (.seq (.seq a (.seq b c)) (.seq d e)) z := by simp only [clock_seq,Nat.add_assoc]; rfl
  rw [uBody,assoc,clock_seq,clock_seq (.rep rCb bitBody) uEnd]
  unfold entryWeight
  exact three_costs (fixed_clock uStart rfl (by decide +kernel) l hl) clk
    (fixed_clock uEnd rfl (by decide +kernel) _ afterBits)

private theorem kept_in_round (i r : Fin 64) (p : Code) (ne : tR r ≠ tR i)
    (save : p.writes r = false) (l : Fin 105 → ℕ) (j : ℕ) :
    roundInput i p l j (tR r) = l (tR r) := by
  have h n : ((Tape.Prog.loopStepT (tR i) (P p))^[n] l) (tR r) = l (tR r) := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [Function.iterate_succ_apply',Tape.Prog.loopStepT,XProg.lenBoundT_flat,
        XProg.lenBoundT_of_preserves _ _ (preserves_compile p r save),tailB,Function.update_of_ne ne,ih]
  exact (Function.update_of_ne ne ..).trans (h j)

private abbrev coefStart := Code.seq (.cp rCp rCs) coefPre
private abbrev coefEnd := Code.seq (.op .mul rAl rAl rXc) (.op .rot rAl rAl rTb)
private def alphaWeight (bits width : ℕ) :=
  (P coefStart).tbC + (width*(entryWeight bits+6)+2) + (P coefEnd).tbC

private theorem alpha_body_time (bits width : ℕ) (l : Fin 105 → ℕ) (hl : FitsCap l M)
    (one : l (tR rBit1) ≤ 1) (len : l (tR rTe) ≤ bits) (tw : l (tR rTW) ≤ width)
    (room : 2^bits ≤ M) : cost cfA l ≤ alphaWeight bits width*(M+1)^6 := by
  let v := Out coefStart l
  have hv := cap coefStart rfl l hl
  have h1 := (keep coefStart rBit1 (by decide) l).le.trans one
  have he := (keep coefStart rTe (by decide) l).le.trans len
  have hw : v (tR rCu) ≤ width := by
    change Out (.cp rCu rTW) (Out (.cp rPw rOne) (Out (.cp rAl rZ)
      (Out (.cp rCp rCs) l))) (tR rCu) ≤ width
    rw [copied _ _ (by decide)]
    repeat' rw [keep _ rTW (by decide)]
    exact tw
  have last := entries_capacity bits v hv h1 he room
  have loop := loop_clock rCu uBody v M width (entryWeight bits) hw last (fun j _ fit =>
    entry_time bits _ fit ((kept_in_round rCu rBit1 uBody (by decide) (by decide) v j).le.trans h1)
      ((kept_in_round rCu rTe uBody (by decide) (by decide) v j).le.trans he) room)
  have splitCost : cost cfA l = cost coefStart l +
      (cost (.rep rCu uBody) v + cost coefEnd (Out (.rep rCu uBody) v)) := by
    simp only [cfA,coefAC,coefStart,clock_seq,Nat.add_assoc,v,coefEnd]
    rfl
  rw [splitCost]
  exact three_costs (fixed_clock coefStart rfl (by decide +kernel) l hl) loop
    (fixed_clock coefEnd rfl (by decide +kernel) _ last)

/-- Both coefficient branches of the KeyGen evaluator, run directly on its 105 tapes. -/
theorem key_coefficient_bounds (bits width : ℕ) :
    ∃ w, ∀ (update : Bool) (M : ℕ) (l : Fin 105 → ℕ), FitsCap l M →
      l (tR rBit1) ≤ 1 → l (tR rTe) ≤ bits → l (tR rTW) ≤ width → 2^bits ≤ M →
      let p := if update then cfA else cfV
      (compile p).timeBoundT l ≤ w*(M+1)^6 ∧ FitsCap (Out p l) M := by
  refine ⟨alphaWeight bits width + (P cfV).tbC, ?_⟩
  intro update M l hl one len tw room
  cases update with
  | false =>
    exact ⟨(XProg.timeBoundT_le_flat _ _).trans ((fixed_clock cfV rfl (by decide +kernel) l hl).trans
      (Nat.mul_le_mul_right _ (Nat.le_add_left ..))),cap cfV rfl l hl⟩
  | true =>
    refine ⟨(XProg.timeBoundT_le_flat _ _).trans ((alpha_body_time bits width l hl one len tw room).trans
      (Nat.mul_le_mul_right _ (Nat.le_add_right ..))),?_⟩
    exact cap coefEnd rfl _ (entries_capacity bits (Out coefStart l) (cap coefStart rfl l hl)
      ((keep coefStart _ (by decide) l).le.trans one)
      ((keep coefStart _ (by decide) l).le.trans len) room)

open AdvancedEncryption.PE.TapeBanks in
private theorem lift_clock (p : Code) (l : Fin 352 → ℕ) {M w : ℕ} (hl : ∀ i, l i ≤ M)
    (keepBit : (P p).Preserves (tR rBit1)) (bit : l (Fin.natAdd 247 (tR rBit1)) = 1)
    (clock : cost p (l ∘ Fin.natAdd 247) ≤ w*(M+1)^6) :
    (second 247 (P p)).timeBoundT l ≤ w*(M+1)^7 := by
  let e : Fin 105 ↪ Fin 352 := ⟨Fin.natAdd 247,Fin.natAdd_injective ..⟩
  have ext (t : Fin 352) (_ : ∀ j, e j ≠ t) : l t ≤ (M+1)*l (e (tR rBit1)) := by
    change l t ≤ (M+1)*l (Fin.natAdd 247 (tR rBit1))
    rw [bit,Nat.mul_one]; exact (hl t).trans (Nat.le_succ _)
  apply (Tape.Prog.timeBoundT_map_le_mul e _ (M+1) (by omega) _ keepBit l ext).trans
  exact (Nat.mul_le_mul_left _ clock).trans_eq (by ring)

def coefficientWeight (bits width : ℕ) :=
  24000 + ((P (.drop rCs rTtab)).tbC + alphaWeight bits width) + (P (.seq (.drop rCs rTtab) cfV)).tbC

open AdvancedEncryption.PE.TapeBanks in
/-- Time and output capacity of a coefficient call after embedding in the decryptor.
The outer loop ranges over the fixed LUT width and the inner loop reads one address. -/
theorem coefficient_clock_bound (D : Dims) (bits t i j M : ℕ)
    (room : coefficientCapacity D bits i ≤ M) (hasBits : 2^bits ≤ M) :
    Tape.Prog.UBP (second 247 (coefficientProgram D bits t i j)) M
      (coefficientWeight bits (2^D.b)*(M+1)^7) M := by
  intro l hl
  refine ⟨?_,(coefficient_capacity D bits t i j M room hasBits).right l hl⟩
  let e : Fin 105 ↪ Fin 352 := ⟨Fin.natAdd 247,Fin.natAdd_injective ..⟩
  let load := coefficientLoader D bits i j
  let v := (second 247 load).lenBoundT l
  let localStore := load.lenBoundT (l ∘ e)
  have state : v ∘ Fin.natAdd 247 = localStore := Tape.Prog.lenBoundT_map_comp e load l
  obtain ⟨fit,one,len⟩ := coefficient_loader_bounds D bits i j M room (l ∘ e) (fun k => hl _)
  have globalFit : ∀ k, v k ≤ M := ((show KeepsCapacity load M from fun z hz =>
    (coefficient_loader_bounds D bits i j M room z hz).1).right l hl)
  have bit : v (Fin.natAdd 247 (tR rBit1)) = 1 := (congrFun state _).trans one
  have width := coefficient_loader_width D bits i j (l ∘ e)
  have init := coefficient_loader_clock D bits i j M room l hl
  have initial : (second 247 load).timeBoundT l ≤ 24000*(M+1)^7 :=
    init.trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) (by decide : 2 ≤ 7)))
  change (second 247 load).timeBoundT l + (second 247 (P (.seq (.drop rCs rTtab)
    (if i < t then cfA else cfV)))).timeBoundT v ≤ _
  rw [coefficientWeight,Nat.add_mul,Nat.add_mul]
  split
  · have inner : cost (.seq (.drop rCs rTtab) cfA) localStore ≤
        ((P (.drop rCs rTtab)).tbC + alphaWeight bits (2^D.b))*(M+1)^6 := by
      let drop := Code.drop rCs rTtab
      rw [clock_seq,Nat.add_mul]
      exact Nat.add_le_add (fixed_clock drop rfl (by decide +kernel) _ fit)
        (alpha_body_time bits (2^D.b) _ (cap drop rfl _ fit)
          ((keep drop _ (by decide) _).le.trans one.le)
          ((keep drop _ (by decide) _).le.trans len.le)
          ((keep drop _ (by decide) _).le.trans width.le) hasBits)
    have h := lift_clock (.seq (.drop rCs rTtab) cfA) v globalFit (XProg.preserves_flat _ _ (preserves_compile _ _ (by decide))) bit
      (by rw [state]; exact inner)
    exact (Nat.add_le_add initial h).trans (Nat.le_add_right ..)
  · let p := Code.seq (.drop rCs rTtab) cfV
    have inner := fixed_clock p rfl (by decide +kernel) _ fit
    have h := lift_clock p v globalFit (XProg.preserves_flat _ _ (preserves_compile _ _ (by decide))) bit (by rw [state]; exact inner)
    exact Nat.add_le_add (initial.trans (Nat.le_add_right ..)) h

private abbrev chainHead := Code.seq chPre (.ifb rS2 AdvancedEncryption.ExpLUT.Prog.autStep (.drop rSs rTBlk))
private abbrev chainSetup := Code.seq (.cp rSs rAautW) (.seq (.cp rHs rHW) (.seq (.cp rPw2 rBit1) (.cp rCt rTb)))

private theorem seqOut (p q : Code) (l : Fin 105 → ℕ) : Out (.seq p q) l = Out q (Out p l) := rfl

private theorem chainBodySplit (l : Fin 105 → ℕ) :
    cost chBody l = cost chainHead l + cost (.app rPw2 rPw2) (Out chainHead l) := by
  simp only [chBody,chainHead,clock_seq,seqOut,Nat.add_assoc]

private theorem chainSplit (l : Fin 105 → ℕ) :
    cost chainC l = cost chainSetup l + cost (.rep rCt chBody) (Out chainSetup l) := by
  simp only [chainC,chainSetup,clock_seq,seqOut,Nat.add_assoc]

private def ColumnClock (p : Code) : Prop :=
  ∃ w : ℕ, ∀ M K l, FitsCap l M → l (tR rT2K) ≤ K →
    cost p l ≤ (w*(K+1))*(M+1)^7

private theorem columnLeaf (p : Code) (ng : bounded p = true) (depth : (P p).tbD ≤ 7) :
    ColumnClock p := by
  refine ⟨(P p).tbC, fun M K l fit _ => (fixed_clock_pow p ng depth l fit).trans ?_⟩
  exact Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_right _ (by omega))

private theorem columnSeq (p q : Code) (a : ColumnClock p) (b : ColumnClock q)
    (ng : bounded p = true) (safe : p.writes rT2K = false) : ColumnClock (.seq p q) := by
  obtain ⟨u,first⟩ := a
  obtain ⟨v,last⟩ := b
  refine ⟨u+v,fun M K l fit col => ?_⟩
  rw [clock_seq]
  exact (Nat.add_le_add (first M K l fit col)
    (last M K _ (cap p ng l fit) ((keep p _ safe l).le.trans col))).trans_eq (by ring)

private theorem rowPartColumn (r : Fin 2) : ColumnClock (rPart r) := by
  let pre := rPre r
  let body := MVM.jBody
  let back := Code.cp rS rS2
  have ng : bounded pre = true := by fin_cases r <;> decide +kernel
  have depth : (P pre).tbD ≤ 7 := by fin_cases r <;> decide +kernel
  have source : (P pre).widthSource (tR rCj) = some (tR rT2K) := by fin_cases r <;> decide +kernel
  refine ⟨(P pre).tbC + (P body).tbC+8 + (P back).tbC,fun M K l fit col => ?_⟩
  let v := Out pre l
  have hv := cap pre ng l fit
  have count : v (tR rCj) ≤ K := (((congrFun (XProg.lenBoundT_flat (compile pre) l).symm _).trans
    (Tape.Prog.widthSource_sound _ _ _ _ source)).le).trans col
  have endCap := cap (.rep rCj body) (by decide +kernel) v hv
  have loop := loop_clock_pow (by decide : 1 ≤ 7) rCj body v M K (P body).tbC count endCap
    (fun _ _ hz => fixed_clock_pow body (by decide +kernel) (by decide +kernel) _ hz)
  have start := fixed_clock_pow pre ng depth l fit
  have last := fixed_clock_pow back (by decide +kernel) (by decide +kernel : (P back).tbD ≤ 7)
    (Out (.rep rCj body) v) endCap
  change cost (.seq pre (.seq (.rep rCj body) back)) l ≤ _
  rw [clock_seq,clock_seq]
  apply (Nat.add_le_add start (Nat.add_le_add loop last)).trans
  rw [← Nat.add_mul,← Nat.add_mul]
  apply Nat.mul_le_mul_right
  nlinarith only [Nat.zero_le ((P pre).tbC*K), Nat.zero_le ((P back).tbC*K)]

local macro "narrow_leaf" : tactic => `(tactic| exact columnLeaf _ (by decide +kernel) (by decide +kernel))


private theorem matrixColumn : ColumnClock mulPKC := by
  unfold mulPKC
  apply columnSeq _ _ (by narrow_leaf) _ (by decide +kernel) (by decide)
  apply columnSeq _ _ (rowPartColumn 0) _ (by decide +kernel) (by decide)
  apply columnSeq _ _ (rowPartColumn 1) _ (by decide +kernel) (by decide)
  narrow_leaf

theorem key_step_column_clock : ColumnClock stepPre := by
  unfold stepPre
  apply columnSeq _ _ (by narrow_leaf) _ (by decide +kernel) (by decide)
  apply columnSeq _ _ (by narrow_leaf) _ (by decide +kernel) (by decide)
  apply columnSeq _ _ (matrixColumn) _ (by decide +kernel) (by decide)
  narrow_leaf

private theorem autColumn : ColumnClock AdvancedEncryption.ExpLUT.Prog.autStep := by
  have auto : ColumnClock autPKC := by
    unfold autPKC
    apply columnSeq _ _ (by narrow_leaf) _ (by decide +kernel) (by decide)
    apply columnSeq _ _ (matrixColumn) _ (by decide +kernel) (by decide)
    narrow_leaf
  unfold AdvancedEncryption.ExpLUT.Prog.autStep
  apply columnSeq _ _ (by narrow_leaf) _ (by decide +kernel) (by decide)
  apply columnSeq _ _ (by narrow_leaf) _ (by decide +kernel) (by decide)
  apply columnSeq _ _ (auto) _ (by decide +kernel) (by decide)
  narrow_leaf

private theorem chainColumn : ColumnClock chainHead := by
  unfold chainHead
  apply columnSeq _ _ (by narrow_leaf) _ (by decide +kernel) (by decide)
  obtain ⟨u,whenSet⟩ := autColumn
  let skip := Code.drop rSs rTBlk
  obtain ⟨v,whenClear⟩ := columnLeaf skip (by decide +kernel) (by decide +kernel)
  refine ⟨u+v+1,fun M K l fit col => ?_⟩
  have ha := whenSet M K l fit col
  have hb := whenClear M K l fit col
  let L := (K+1)*(M+1)^7
  have bound : max (u*L) (v*L) + 1 ≤ (u+v+1)*L := by
    rw [Nat.add_mul,Nat.add_mul,one_mul]
    have one : 0 < L := by dsimp [L]; positivity
    omega
  change max (cost AdvancedEncryption.ExpLUT.Prog.autStep l) (cost skip l) + 1 ≤ _
  simp only [Nat.mul_assoc] at ha hb ⊢
  exact (Nat.add_le_add_right (max_le_max ha hb) 1).trans bound

private theorem chainHeadBound : bounded chainHead = true := by decide +kernel

/-- Time and space of the full automorphism chain in one KeyGen table round.
The only growing register doubles once per address bit. -/
theorem key_chain_column_bounds (bits : ℕ) :
    ∃ w, ∀ M K l, FitsCap l M → l (tR rBit1) ≤ 1 → l (tR rTb) ≤ bits → 2^bits ≤ M → l (tR rT2K) ≤ K →
      (compile chainC).timeBoundT l ≤ (w*(K+1))*(M+1)^7 ∧ FitsCap (Out chainC l) M := by
  obtain ⟨u,head⟩ := chainColumn
  let weight := u+30
  refine ⟨(P chainSetup).tbC + (bits*(weight+6)+2),?_⟩
  intro M K l hl one nbits room columns
  let v := Out chainSetup l
  have hv := cap chainSetup rfl l hl
  have hw : v (tR rPw2) ≤ 1 := by
    simp only [v,chainSetup,seqOut]
    rw [keep _ _ (by decide),copied _ _ (by decide),keep _ rBit1 (by decide),keep _ rBit1 (by decide)]
    exact one
  have hc : v (tR rCt) ≤ bits := by
    simp only [v,chainSetup,seqOut]
    rw [copied _ _ (by decide),keep _ rTb (by decide),keep _ rTb (by decide),keep _ rTb (by decide)]
    exact nbits
  have valid : FitsCap (Out (.rep rCt chBody) v) M := by
    apply doubling_capacity rCt rPw2 chBody _ bits v hv hw hc room
    intro z hz space
    let y := Out chainHead z
    have eq : y (tR rPw2) = z (tR rPw2) := keep chainHead _ (by decide) z
    obtain ⟨h1,h2⟩ := double_room rPw2 y (cap chainHead chainHeadBound z hz) (eq ▸ space)
    exact ⟨h1,h2.trans_eq (congrArg (2*·) eq)⟩
  have body (z) (hz : FitsCap z M) (cols : z (tR rT2K) ≤ K) :
      cost chBody z ≤ (weight*(K+1))*(M+1)^7 := by
    let y := Out chainHead z
    have hy := cap chainHead chainHeadBound z hz
    let e := fAp1 rPw2
    have hlen : y (e 0) ≤ M := hy (e 0)
    have app := Tape.Prog.appT_bounds (o := e 0) (x := e 0) (a := e 1) (b := e 2)
      (by decide) (by decide) (by decide) (by decide) (by decide) y (S := 2*M)
      (fun i => (hy i).trans (by omega)) (by omega)
    have h : cost (.app rPw2 rPw2) y ≤ 30*(M+1)^7 := by
      apply app.1.trans
      calc _ ≤ (6*(M+1))*(5*(M+1)) := Nat.mul_le_mul (by omega) (by omega)
           _ = 30*(M+1)^2 := by ring
           _ ≤ _ := Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) (by decide : 2 ≤ 7))
    rw [chainBodySplit]
    apply (Nat.add_le_add (head M K z hz cols) h).trans
    rw [← Nat.add_mul]
    apply Nat.mul_le_mul_right
    dsimp only [weight]
    nlinarith
  have col : v (tR rT2K) ≤ K := (keep chainSetup _ (by decide) l).le.trans columns
  have loop := loop_clock_pow (by decide : 1 ≤ 7) rCt chBody v M bits (weight*(K+1)) hc valid
    (fun j _ hz => body _ hz ((kept_in_round _ _ _ (by decide) (by decide) v j).le.trans col))
  refine ⟨(XProg.timeBoundT_le_flat _ _).trans ?_,valid⟩
  change cost chainC l ≤ _
  rw [chainSplit]
  apply (Nat.add_le_add (fixed_clock_pow chainSetup rfl (by decide +kernel : (P chainSetup).tbD ≤ 7) l hl) loop).trans
  rw [← Nat.add_mul]
  apply Nat.mul_le_mul_right
  nlinarith only [Nat.zero_le ((P chainSetup).tbC*K),Nat.zero_le (bits*K)]

/-- With only a capacity certificate, the column width is at most that capacity. -/
theorem key_chain_bounds (bits : ℕ) :
    ∃ w, ∀ M l, FitsCap l M → l (tR rBit1) ≤ 1 → l (tR rTb) ≤ bits → 2^bits ≤ M →
      (compile chainC).timeBoundT l ≤ w*(M+1)^8 ∧ FitsCap (Out chainC l) M := by
  obtain ⟨w,bound⟩ := key_chain_column_bounds bits
  refine ⟨w,fun M l fit one chain room => ?_⟩
  have h := bound M M l fit one chain room (fit _)
  exact ⟨h.1.trans_eq (by ring),h.2⟩

private abbrev dimsAt (S t : ℕ) := dimensions (address S) (t+1)
private noncomputable abbrev layerInput (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  (front S t).lenBoundT (frontInput S hS t)

private noncomputable def capacityAt (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  supB (layerInput S hS t) + coefficientCapacity (dimsAt S t) (address S) t +
    (1 + 2*(dimsAt S t).N) + 2^(address S)

private theorem capacity_degree (S : ℕ) (hS : 0 < S) : PolyCost (capacityAt S hS) 11 :=
  ((((front_bounds S hS).2.add (coefficient_capacity_degree (address S))).add
    ((PolyCost.const 1).add ((PolyCost.const 2).mul (order_upper (address S))))).add
      (PolyCost.const (2^address S)))

private theorem capacity_parts (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let D := dimsAt S t
    let M := capacityAt S hS t
    (∀ j, layerInput S hS t j ≤ M) ∧ 1+2*D.N ≤ M ∧
      ∀ i ≤ t, ∀ j < 2^D.b, KeepsCapacity (coefficientProgram D (address S) t i j) M := by
  dsimp only
  have nonneg : (0 : ℤ) ≤ ((2^(address S) : ℕ) : ℤ) := Int.natCast_nonneg _
  refine ⟨fun j => (le_supB _ j).trans ?_, ?_, ?_⟩
  · unfold capacityAt; omega
  · unfold capacityAt; omega
  · intro i hi j _
    apply coefficient_capacity
    · have mono : coefficientCapacity (dimsAt S t) (address S) i ≤
          coefficientCapacity (dimsAt S t) (address S) t := by unfold coefficientCapacity; gcongr
      unfold capacityAt; omega
    · unfold capacityAt; omega

/-- Every layer starts with at most degree-eleven tape lengths on all 352 tapes. -/
theorem traversal_space_upper (S : ℕ) (hS : 0 < S) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t+1) :
    PolyCost (fun t => supB ((traverse (dimsAt S t) (address S) t (idx t)).lenBoundT
      (layerInput S hS t))) 11 := by
  apply (capacity_degree S hS).mono
  intro t
  obtain ⟨input,room,coeff⟩ := capacity_parts S hS t
  exact Finset.sup_le fun j _ => traversal_capacity _ _ _ _ room coeff _ (hi t) _ input j

/-- Capacity after final decoding of the actual ciphertext fields. -/
theorem decryption_space_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => supB ((decryptFields (dimsAt S t) (address S) t).lenBoundT
      (layerInput S hS t))) 11 := by
  apply (capacity_degree S hS).mono
  intro t
  obtain ⟨input,room,coeff⟩ := capacity_parts S hS t
  exact Finset.sup_le fun j _ => decryption_capacity _ _ _ _ room coeff _ input j

/-- A variable-index segment read on any actual traversal boundary has clock O(n²³). -/
theorem traversal_segment_upper (S : ℕ) (hS : 0 < S) (src tmpl dst sc : Fin 200)
    (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t) :
    PolyCost (fun t => (AdvancedEncryption.PE.TapeBanks.first 105 (RingVM.compile (segC src tmpl dst sc (idx t))).flat).timeBoundT
      ((traverse (dimsAt S t) (address S) t (idx t)).lenBoundT (layerInput S hS t))) 23 :=
  segment_degree src tmpl dst sc idx hi _ (traversal_space_upper S hS idx (fun t => (hi t).trans (Nat.le_succ t)))

end AdvancedEncryption.ExpLUT.LayerFamily.Address
