import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionPublicRows
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerTableFormat

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.StateWalk

open SigabaNeo SigabaNeo.Tape SigabaNeo.Lattices.Algo PE.BranchingProgram AdvancedEncryption.ExpLUT.Prog
open Tape.Prog
set_option backward.isDefEq.respectTransparency false

/-- Consume a fixed-width field and select a continuation using its bits in tape order. -/
private def readBits {k : ℕ} (j : Fin k) : ℕ → (List Bool → Tape.Prog k) → Tape.Prog k
  | 0, f => f []
  | n+1, f => .ifBit j ((tl j).seq (readBits j n (fun w => f (true::w))))
      ((tl j).seq (readBits j n (fun w => f (false::w))))

private theorem readBits_run {k : ℕ} (j : Fin k) (w tail : List Bool) (s : Store k)
    (f : List Bool → Tape.Prog k) (h : s j = w++tail) :
    (readBits j w.length f).run s = (f w).run (Function.update s j tail) := by
  induction w generalizing f s with
  | nil => simp only [List.nil_append] at h; simp [readBits,←h]
  | cons b w ih =>
    cases b <;> simp only [List.length_cons,readBits,run_ifBit,h,List.cons_append,hd,List.headD_cons,
      Bool.false_eq_true,ite_false,ite_true,run_seq,run_tail,List.tail_cons]
    all_goals rw [ih (s := Function.update s j (w++tail)) (h := by simp),Function.update_idem]

private theorem readBits_ok {k : ℕ} (j : Fin k) (n : ℕ) (f : List Bool → Tape.Prog k)
    (ok : ∀ w, Deterministic (f w)) : Deterministic (readBits j n f) := by
  induction n generalizing f with
  | zero => exact ok []
  | succ n ih =>
    have ht := (Deterministic.prim (.tail j)).seq (ih (fun w => f (true::w)) (fun w => ok _))
    have hf := (Deterministic.prim (.tail j)).seq (ih (fun w => f (false::w)) (fun w => ok _))
    exact ⟨⟨ht.1,hf.1⟩,Bool.and_eq_true_iff.mpr ⟨ht.2,hf.2⟩⟩

/-- Tape 0 holds the current state, tape 1 the unread bytes and tape 2 the unread tables. -/
private def selectInputs (S : ℕ) (body : ℕ → ℕ → Tape.Prog 3) :=
  readBits 0 (address S) fun z => readBits 1 8 fun a => body (val z) (ofBits a)

private theorem index_lt {S : ℕ} (z : Fin S) (a : Symbol w8) : S*a.val+z.val < 2^address S := by
  have h := Nat.mul_le_mul_left S (show a.val+1 ≤ 256 from a.isLt)
  rw [Nat.mul_succ] at h
  exact (by omega : S*a.val+z.val < S*256).trans_le (Nat.le_pow_clog (by decide) _)

private theorem select_run {S : ℕ} (body : ℕ → ℕ → Tape.Prog 3)
    (z : Fin S) (a : Symbol w8) (attr tables : List Bool) :
    (selectInputs S body).run ![toBits (address S) z.val,symbolBits w8 a ++ attr,tables] =
      (body z.val a.val).run ![[],attr,tables] := by
  have lt := index_lt z (0 : Symbol w8)
  simp only [Fin.val_zero,Nat.mul_zero,Nat.zero_add] at lt
  unfold selectInputs
  let st : Store 3 := ![toBits (address S) z.val,symbolBits w8 a ++ attr,tables]
  let f := fun z => readBits (1 : Fin 3) 8 fun a => body (val z) (ofBits a)
  have hz := readBits_run 0 (toBits (address S) z.val) [] st f (by simp [st])
  rw [length_toBits] at hz
  rw [hz]
  let u := Function.update st (0 : Fin 3) []
  have ha := readBits_run 1 (symbolBits w8 a) attr u
    (fun a => body (val (toBits (address S) z.val)) (ofBits a)) (by simp [u,st])
  rw [length_symbolBits,show w8.bits = 8 from rfl] at ha
  change (readBits 1 8 _).run u = _
  rw [ha,val_toBits,Nat.mod_eq_of_lt lt,show ofBits (symbolBits w8 a) = a.val from ofBits_symBits a]
  congr 1
  funext j; fin_cases j <;> rfl

private def lookupRow (S u : ℕ) : Tape.Prog 3 :=
  let b := address S
  (tailsP 2 (u*b)).seq ((appendP 0 2 b).seq (tailsP 2 (2^b*b-(u*b+b))))

def step (S : ℕ) := selectInputs S (fun z a => lookupRow S (S*a+z))

private theorem block_value {S : ℕ} (hS : 0 < S) (f : TableFormat.Transition S) (z : Fin S)
    (a : Symbol w8) : block (address S) (S*a.val+z.val) (TableFormat.transitionWord hS f) =
      toBits (address S) (f z a).val := by
  rw [TableFormat.transitionWord,block_concatN (by simp),ite_eq_left (index_lt z a)]
  have hz : (S*a.val+z.val)%S = z.val := by rw [Nat.mul_add_mod_self_left,Nat.mod_eq_of_lt z.isLt]
  have ha : (S*a.val+z.val)/S = a.val := by rw [Nat.mul_add_div hS,Nat.div_eq_of_lt z.isLt,Nat.add_zero]
  congr 2
  apply congrArg₂ f
  · exact Fin.ext hz
  · apply Fin.ext
    change ((S*a.val+z.val)/S) % _ = _
    rw [ha,Nat.mod_eq_of_lt a.isLt]

theorem step_run {S : ℕ} (hS : 0 < S) (f : TableFormat.Transition S) (z : Fin S) (a : Symbol w8)
    (attr tables : List Bool) :
    (step S).run ![toBits (address S) z.val,symbolBits w8 a ++ attr,TableFormat.transitionWord hS f ++ tables] =
      ![toBits (address S) (f z a).val,attr,tables] := by
  rw [step,select_run,lookupRow,run_seq,run_tailsP,run_seq,run_appendP (by decide),run_tailsP]
  let b := address S
  let u := S*a.val + z.val
  let row := TableFormat.transitionWord hS f
  have len : row.length = 2^b*b := TableFormat.transition_length hS f
  have room := Nat.mul_le_mul_right b (index_lt z a)
  change (u+1)*b ≤ 2^b*b at room
  rw [Nat.succ_mul] at room
  have get : ((row ++ tables).drop (u*b)).take b = toBits b (f z a).val := by
    rw [List.drop_append_of_le_length (by omega),List.take_append_of_le_length (by rw [List.length_drop]; omega)]
    exact block_value hS f z a
  have next : (((row ++ tables).drop (u*b)).drop b).drop (2^b*b-(u*b+b)) = tables := by
    rw [List.drop_drop,List.drop_drop]
    convert List.drop_append_length (l₁ := row) (l₂ := tables) using 2; omega
  funext j
  fin_cases j <;> simp
  all_goals first | exact get | simpa only [List.drop_drop] using next

theorem step_ok (S : ℕ) : Deterministic (step S) := by
  apply readBits_ok; intro z; apply readBits_ok; intro a
  exact Deterministic.seq ⟨wf_tailsP ..,coinFree_tailsP ..⟩
    (Deterministic.seq ⟨wf_appendP ..,coinFree_appendP ..⟩ ⟨wf_tailsP ..,coinFree_tailsP ..⟩)


private def steps (S : ℕ) : ℕ → Tape.Prog 3
  | 0 => nop 0
  | i+1 => (steps S i).seq (step S)

private def attrTail {t : ℕ} (x : Growing.Attribute (t+1)) (i : ℕ) :=
  ((List.ofFn x).drop i).flatMap (symbolBits w8)

private def tableTail {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1)) (i : ℕ) :=
  ((List.ofFn F.step).drop i).flatMap (TableFormat.transitionWord hS) ++ TableFormat.outputWord hS F.out

private theorem attr_succ {t : ℕ} (x : Growing.Attribute (t+1)) (i : Fin (t+1)) :
    attrTail x i = symbolBits w8 (x i) ++ attrTail x (i+1) := by
  simp only [attrTail,List.drop_eq_getElem_cons (show i.val < (List.ofFn x).length by simpa using i.isLt),
    List.flatMap_cons,List.getElem_ofFn]

private theorem table_succ {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1)) (i : Fin t) :
    tableTail hS F i = TableFormat.transitionWord hS (F.step i) ++ tableTail hS F (i+1) := by
  simp only [tableTail,List.drop_eq_getElem_cons (show i.val < (List.ofFn F.step).length by simpa using i.isLt),
    List.flatMap_cons,List.getElem_ofFn,List.append_assoc]

private def current {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1)) (x : Growing.Attribute (t+1))
    (i : ℕ) (hi : i ≤ t) : Fin S :=
  ⟨(GrowingBP.program hS F).state (fun j => (x j).val) i,GrowingBP.state_lt hS F x i hi⟩

private theorem steps_run {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1)) (x : Growing.Attribute (t+1))
    (i : ℕ) (hi : i ≤ t) :
    (steps S i).run ![toBits (address S) 0,Growing.encAttribute (t+1) x,matrixTableWord hS F] =
      ![toBits (address S) (current hS F x i hi).val,attrTail x i,tableTail hS F i] := by
  induction i with
  | zero =>
    rw [steps,run_nop,TableFormat.encode_rows]
    simp [attrTail,tableTail,current,BP.state,Growing.encAttribute]
  | succ i ih =>
    let j : Fin t := ⟨i,by omega⟩
    let m : Fin (t+1) := ⟨i,by omega⟩
    rw [steps,run_seq,ih (by omega),attr_succ x m,table_succ hS F j,step_run]
    have next : (F.step j (current hS F x i (by omega)) (x m)).val = (current hS F x (i+1) hi).val := by
      change _ = (GrowingBP.program hS F).step i (current hS F x i (by omega)).val
        ((x ((GrowingBP.program hS F).read i)).val)
      simp only [GrowingBP.program,dite_eq_left (show i < t by omega),Nat.mod_eq_of_lt (current hS F x i (by omega)).isLt,
        Nat.mod_eq_of_lt (show i < t+1 by omega)]
      change _ = (F.step j _ ⟨(x m).val % _,_⟩).val
      exact congrArg (fun a => (F.step j (current hS F x i (by omega)) a).val) (Fin.ext (Nat.mod_eq_of_lt (x m).isLt).symm)
    rw [next]

/-- Emit the state monomial or the state-and-byte monomial for the requested layer. -/
noncomputable def monomial (D : Dims) (S i : ℕ) (includeByte : Bool) :=
  (putW 0 (toBits (address S) 0)).seq ((steps S i).seq (selectInputs S fun z a =>
    putW 0 ((rEnc D).enc ((setting D).E.X ^ (z + if includeByte then S*a else 0)))))

theorem monomial_run (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (x : Growing.Attribute (t+1)) (i : Fin (t+1)) (includeByte : Bool) :
    let f := GrowingBP.program hS F
    (monomial D S i includeByte).run ![[],Growing.encAttribute (t+1) x,matrixTableWord hS F] 0 =
      (rEnc D).enc ((setting D).E.X ^ (f.state (fun j => (x j).val) i + if includeByte then S*(x i).val else 0)) := by
  intro f
  rw [monomial,run_seq,run_putW]
  have init : Function.update (![[],Growing.encAttribute (t+1) x,matrixTableWord hS F] : Store 3) 0 (toBits (address S) 0) =
      ![toBits (address S) 0,Growing.encAttribute (t+1) x,matrixTableWord hS F] := by funext j; fin_cases j <;> rfl
  rw [init,run_seq,steps_run hS F x i (by have := i.isLt; omega),attr_succ x i,select_run,run_putW,Function.update_self]
  rfl

theorem monomial_ok (D : Dims) (S i : ℕ) (includeByte : Bool) : Deterministic (monomial D S i includeByte) := by
  have hs : Deterministic (steps S i) := by
    induction i with
    | zero => exact Deterministic.prim _
    | succ i ih => exact ih.seq (step_ok S)
  apply Deterministic.seq ⟨wf_putW ..,coinFree_putW ..⟩
  apply hs.seq
  apply readBits_ok; intro z; apply readBits_ok; intro a
  exact ⟨wf_putW ..,coinFree_putW ..⟩

private def lastBit (S z a : ℕ) : Tape.Prog 3 :=
  (tailsP 2 (S*a+z)).seq (.ifBit 2 (putW 0 [false]) (putW 0 [true]))

/-- Read the final table bit and return the authorization bit for a well-formed query. -/
def authorized (S t : ℕ) : Tape.Prog 3 :=
  (putW 0 (toBits (address S) 0)).seq ((steps S t).seq (selectInputs S (lastBit S)))

private theorem lastBit_run {S : ℕ} (hS : 0 < S) (f : TableFormat.Output S) (z : Fin S) (a : Symbol w8)
    (attr : List Bool) :
    (lastBit S z a).run ![[],attr,TableFormat.outputWord hS f] 0 = [!(f z a)] := by
  let u := S*a.val+z.val
  have room := index_lt z a
  have hz : u%S = z.val := by simp [u,Nat.mul_add_mod_self_left,Nat.mod_eq_of_lt z.isLt]
  have ha : u/S = a.val := by simp [u,Nat.mul_add_div hS,Nat.div_eq_of_lt z.isLt]
  have get : (TableFormat.outputWord hS f).getD u false = f z a := by
    rw [List.getD_eq_getElem _ _ (by simpa [u,TableFormat.outputWord] using room)]
    simp only [TableFormat.outputWord,List.getElem_map,List.getElem_range]
    congr 1
    · exact Fin.ext hz
    · apply Fin.ext
      change (u/S)%_ = a.val
      rw [ha,Nat.mod_eq_of_lt a.isLt]
  rw [lastBit,run_seq,run_tailsP,run_ifBit]
  change (if ((TableFormat.outputWord hS f).drop u).headD false then (_ : Store 3) else _) 0 = _
  rw [headD_drop,get]
  cases f z a <;> simp [run_putW]

theorem authorized_run {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1)) (x : Growing.Attribute (t+1)) :
    (authorized S t).run ![[],Growing.encAttribute (t+1) x,matrixTableWord hS F] 0 =
      [!(Growing.output hS (t+1) F x)] := by
  rw [authorized,run_seq,run_putW]
  have init : Function.update (![[],Growing.encAttribute (t+1) x,matrixTableWord hS F] : Store 3) 0 (toBits (address S) 0) =
      ![toBits (address S) 0,Growing.encAttribute (t+1) x,matrixTableWord hS F] := by funext j; fin_cases j <;> rfl
  rw [init,run_seq,steps_run hS F x t le_rfl]
  have last := attr_succ x (Fin.last t)
  simp only [Fin.val_last] at last
  rw [last]
  have tail : tableTail hS F t = TableFormat.outputWord hS F.out := by
    have e : (List.ofFn F.step).drop t = [] := List.drop_eq_nil_iff.mpr (by simp)
    simp [tableTail,e]
  rw [tail,select_run,lastBit_run]
  exact congrArg (fun b => [!b]) (GrowingBP.output_at_last hS F x)

theorem authorized_ok (S t : ℕ) : Deterministic (authorized S t) := by
  have hs : Deterministic (steps S t) := by
    induction t with
    | zero => exact Deterministic.prim _
    | succ t ih => exact ih.seq (step_ok S)
  apply Deterministic.seq ⟨wf_putW ..,coinFree_putW ..⟩
  apply hs.seq
  apply readBits_ok; intro z; apply readBits_ok; intro a
  apply Deterministic.seq ⟨wf_tailsP ..,coinFree_tailsP ..⟩
  exact ⟨⟨wf_putW ..,wf_putW ..⟩,Bool.and_eq_true_iff.mpr ⟨coinFree_putW ..,coinFree_putW ..⟩⟩

private theorem readBits_free {k : ℕ} (j : Fin k) (n : ℕ) (f : List Bool → Tape.Prog k)
    (free : ∀ w, (f w).LoopFree) : (readBits j n f).LoopFree := by
  induction n generalizing f with
  | zero => exact free []
  | succ n ih => exact ⟨⟨trivial,ih _ (fun _ => free _)⟩,trivial,ih _ (fun _ => free _)⟩

private theorem skip_free (m : ℕ) : (tailsP (2 : Fin 3) m).LoopFree := by
  induction m with
  | zero => trivial
  | succ m ih => exact ⟨trivial,ih⟩

private theorem step_free (S : ℕ) : (step S).LoopFree := by
  apply readBits_free; intro z; apply readBits_free; intro a
  exact ⟨skip_free _,loopFree_appendP ..,skip_free _⟩

theorem authorized_free (S t : ℕ) : (authorized S t).LoopFree := by
  have walk : (steps S t).LoopFree := by
    induction t with
    | zero => trivial
    | succ t ih => exact ⟨ih,step_free S⟩
  refine ⟨loopFree_putW ..,walk,?_⟩
  apply readBits_free; intro z; apply readBits_free; intro a
  exact ⟨skip_free _,loopFree_putW ..,loopFree_putW ..⟩

/-- The dispatch on a state and a byte has fixed size for fixed S. Each additional
layer adds one copy of its transition reader to the finite control. -/
theorem authorized_count (S t : ℕ) :
    (authorized S t).pcount = (authorized S 0).pcount+t*(step S).pcount := by
  have walk : (steps S t).pcount = 1+t*(step S).pcount := by
    induction t with
    | zero => simp [steps,nop,pcount]
    | succ t ih => simp only [steps,pcount,ih,Nat.succ_mul]; omega
  simp only [authorized,pcount,walk,steps,nop]
  omega

private theorem readBits_count {k : ℕ} (j : Fin k) (n B : ℕ) (f : List Bool → Tape.Prog k)
    (h : ∀ w, (f w).pcount ≤ B) : (readBits j n f).pcount+3 ≤ 2^n*(B+3) := by
  induction n generalizing f with
  | zero => simpa [readBits] using h []
  | succ n ih =>
    have l := ih (fun w => f (true::w)) (fun w => h _)
    have r := ih (fun w => f (false::w)) (fun w => h _)
    simp only [readBits,Tape.Prog.pcount,tl,pow_succ,Nat.mul_comm (2^n) 2,Nat.mul_assoc]
    omega

noncomputable def monomialBudget (D : Dims) (S t : ℕ) :=
  (putW (0 : Fin 3) (toBits (address S) 0)).pcount + (1+t*(step S).pcount) +
    2^address S*(2^8*(D.N*D.K+4)+3)

/-- Dispatch on a byte and a fixed-width state adds constant fanout. The generated
leaf writes one full encoded ring element, and the state walk visits i layers. -/
theorem monomial_resources (D : Dims) (S t i : ℕ) (bound : i ≤ t) (byte : Bool) :
    (monomial D S i byte).LoopFree ∧ (monomial D S i byte).pcount ≤ monomialBudget D S t := by
  have walk : (steps S i).LoopFree ∧ (steps S i).pcount = 1+i*(step S).pcount := by
    clear bound
    induction i with
    | zero => exact ⟨trivial,by simp [steps,nop,pcount]⟩
    | succ i ih => exact ⟨⟨ih.1,step_free S⟩,by simp only [steps,pcount,ih.2,Nat.succ_mul]; omega⟩
  constructor
  · refine ⟨loopFree_putW ..,walk.1,?_⟩
    apply readBits_free; intro z; apply readBits_free; intro a; exact loopFree_putW ..
  · let leaf (z a : List Bool) := putW (0 : Fin 3) ((rEnc D).enc ((setting D).E.X^
      (val z + if byte then S*ofBits a else 0)))
    have one (z a) : (leaf z a).pcount ≤ D.N*D.K+1 := by simp only [leaf,pcount_putW,(rEnc D).length,Nat.le_refl]
    have body (z) : (readBits 1 8 (leaf z)).pcount ≤ 2^8*(D.N*D.K+4) := by
      have h := readBits_count 1 8 _ (leaf z) (one z)
      omega
    have outer := readBits_count 0 (address S) _ _ body
    have walk_bound := Nat.mul_le_mul_right (step S).pcount bound
    change _ + ((steps S i).pcount + (readBits 0 (address S) (fun z => readBits 1 8 (leaf z))).pcount) ≤ _
    unfold monomialBudget
    rw [walk.2]
    omega

theorem monomial_degree (S : ℕ) :
    PolyCost (fun t => monomialBudget (dimensions (address S) (t+1)) S t) 4 := by
  let b := address S
  let c := PolyCost.const
  have N : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have u : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have K : PolyCost (fun n => (dimensions b n).K) 2 := (c 1024).mul (u.pow 2)
  exact ((c _).add ((c 1).add (PolyCost.index.mul (c _)))).add
    ((c (2^b)).mul (((c (2^8)).mul ((N.mul K).succIndex.add (c 4))).add (c 3)))

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.StateWalk
