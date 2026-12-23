import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyFieldClock

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog
open SigabaNeo.Lattices.Algo

set_option maxRecDepth 8000
set_option maxHeartbeats 1000000

private abbrev B (l : Fin 105 → ℕ) (M : ℕ) := ∀ i, l i ≤ M
private abbrev Out (c : Code) (l : Fin 105 → ℕ) := (compile c).lenBoundT l
private def Units (l : Fin 105 → ℕ) := l (tR 5) ≤ 1 ∧ l (tR rB1) ≤ 1

private theorem saved {p : Code} {l : Fin 105 → ℕ} (u : Units l)
    (a : p.writes 5 = false) (b : p.writes rB1 = false) : Units (Out p l) :=
  ⟨(XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ a) l).le.trans u.1,
   (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ b) l).le.trans u.2⟩

private theorem emit (r : Fin 64) (ne : r ≠ 5) (nf : r ≠ rB1) (M : ℕ) :
    ∀ (bs : List Bool) (l), B l M → Units l → l (tR r)+bs.length ≤ M →
      (compile (emitBitsC r bs)).timeBoundT l ≤ (10*bs.length+1)*(2*M+5) ∧
      B (Out (emitBitsC r bs) l) M := by
  intro bs
  induction bs with
  | nil =>
    intro l hl _ _
    constructor
    · change 2*(supB (fun i : Fin 1 => l (f1 tX0 i))+0)+3 ≤ (10*0+1)*(2*M+5)
      have := Tape.Prog.supB_le_of (fun i : Fin 1 => hl (f1 tX0 i))
      omega
    rw [emitBitsC, Out, ← XProg.lenBoundT_flat]
    exact Tape.Sym.lenBoundT_le_const _ (show (compile .nop).flat.NoGrow from rfl) hl
  | cons x xs ih =>
    intro l hl u room
    let src : Fin 64 := if x then 5 else rB1
    have bit : l (tR src) ≤ 1 := by cases x <;> first | exact u.2 | exact u.1
    have room' : l (tR r)+1+xs.length ≤ M := by simpa [Nat.add_assoc,Nat.add_comm 1] using room
    let p := Code.app r src
    have h := append_register_clock r src l hl (by omega)
    have keep : Units (Out p l) := saved u (by simp [p,Code.writes,ne]) (by simp [p,Code.writes,nf])
    obtain ⟨time,space⟩ := ih _ h.2.1 keep (by
      have := h.2.2
      change (compile (.app r src)).lenBoundT l (tR r) + xs.length ≤ M
      omega)
    refine ⟨(Nat.add_le_add h.1 time).trans ?_,space⟩
    rw [← Nat.add_mul,List.length_cons]
    exact Nat.mul_le_mul_right _ (by omega)

private theorem short_clock (p : Code) (M : ℕ) (l : Fin 105 → ℕ) (hl : B l M)
    (form : p = .nop ∨ ∃ r, p = .clr r) : (compile p).timeBoundT l ≤ 2*M+5 := by
  rcases form with rfl | ⟨r,rfl⟩
  · change 2*(supB (fun i : Fin 1 => l (f1 tX0 i))+0)+3 ≤ _
    have := Tape.Prog.supB_le_of (fun i : Fin 1 => hl (f1 tX0 i)); omega
  · change 2*(supB (fun i : Fin 1 => l (f1 (tR r) i))+0)+3 ≤ _
    have := Tape.Prog.supB_le_of (fun i : Fin 1 => hl (f1 (tR r) i)); omega

private theorem templates (M L : ℕ) (room : L ≤ M) : ∀ (ops : List (Fin 64 × TemplateWord)) (l),
    B l M → Units l → (∀ op ∈ ops, op.1 ≠ 5 ∧ op.1 ≠ rB1 ∧ op.2.value.length ≤ L) →
    (compile (templateOpsC ops)).timeBoundT l ≤
      (ops.length*(24*L+2)+1)*(2*M+5) ∧ B (Out (templateOpsC ops) l) M ∧ Units (Out (templateOpsC ops) l) := by
  intro ops
  induction ops with
  | nil =>
    intro l hl u _
    refine ⟨by simpa [templateOpsC] using short_clock .nop M l hl (Or.inl rfl),?_,saved u rfl rfl⟩
    rw [templateOpsC,Out,← XProg.lenBoundT_flat]
    exact Tape.Sym.lenBoundT_le_const _ (show (compile .nop).flat.NoGrow from rfl) hl
  | cons op ops ih =>
    rintro l hl u valid
    obtain ⟨r,w⟩ := op
    obtain ⟨nt,nf,sz⟩ := valid (r,w) (by simp)
    have hu : Units (Out (w.code r) l) := saved u (w.frame r 5 nt.symm) (w.frame r rB1 nf.symm)
    have head : (compile (w.code r)).timeBoundT l ≤ (24*L+2)*(2*M+5) ∧ B (Out (w.code r) l) M := by
      cases w with
      | zeros n =>
        simp only [TemplateWord.value,List.length_replicate] at sz
        have h := unary_offset_clock r rB1 nf M n (sz.trans room) l hl u.2
        exact ⟨h.1.trans (Nat.mul_le_mul_right _ (by omega)),h.2.1⟩
      | bits bs =>
        change bs.length ≤ L at sz
        let v := Out (.clr r) l
        have hv : B v M := by
          dsimp only [v,Out]; rw [← XProg.lenBoundT_flat]
          exact Tape.Sym.lenBoundT_le_const _ (show (compile (.clr r)).flat.NoGrow from rfl) hl
        have zero : v (tR r) = 0 := by
          let e := mkE (f1 (tR r)) (f1_inj _)
          change embedF e l _ (e 0) = 0
          rw [embedF_apply_self]; rfl
        have h := emit r nt nf M bs v hv (saved u (by simp [Code.writes,nt]) (by simp [Code.writes,nf]))
          (by rw [zero,Nat.zero_add]; exact sz.trans room)
        refine ⟨(Nat.add_le_add (short_clock _ M l hl (Or.inr ⟨r,rfl⟩)) h.1).trans ?_,h.2⟩
        calc _ = (1+(10*bs.length+1))*(2*M+5) := by ring
             _ ≤ _ := Nat.mul_le_mul_right _ (by omega)
    have tail := ih _ head.2 hu (fun op h => valid op (by simp [h]))
    refine ⟨(Nat.add_le_add head.1 tail.1).trans_eq ?_,tail.2⟩
    rw [List.length_cons,Nat.succ_mul]
    ring

private theorem init_units (l : Fin 105 → ℕ) : Units (Out keyInitBits l) := by
  refine ⟨?_,(key_init_unit l).le⟩
  let p := Code.seq (.clr 6) (.seq (.clr 5) (.clr rB1))
  let v := Out p l
  let y := Out (.eqb 5 rB1 6) v
  have h : Out (.eqb rB1 5 6) y (tR 5) = y (tR 5) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ (by rfl)) y
  change Out (.eqb rB1 5 6) y (tR 5) ≤ 1
  rw [h]
  let e := mkE (fEq 5 rB1 6) (fEq_inj (by decide))
  change (compile (.eqb 5 rB1 6)).lenBoundT v (tR 5) ≤ 1
  rw [compile,dite_eq_right (by decide : ¬ ((5 : Fin 64) = rB1 ∨ (5 : Fin 64) = 6 ∨ rB1 = 6))]
  change embedF e v _ (e 2) ≤ 1
  rw [embedF_apply_self]; rfl

private def templateRoom (D : Dims) (bits t : ℕ) :=
  1+2*D.N+D.b+bits+2^D.b+bits*2^bits+t+32*(D.K+1)^3*(D.N*D.K+1)

private theorem valid_templates (D : Dims) (bits t : ℕ) :
    ∀ op ∈ matrixTemplates D bits (bits*2^bits) t,
      op.1 ≠ 5 ∧ op.1 ≠ rB1 ∧ op.2.value.length ≤ templateRoom D bits t := by
  intro op member
  have g : gD D ≤ 1+2*D.N := Nat.add_le_add_left (Nat.div_le_self ..) _
  simp only [matrixTemplates,List.mem_cons,List.not_mem_nil,or_false] at member
  rcases member with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> subst op
  all_goals refine ⟨by dsimp only [Prod.fst]; decide,by dsimp only [Prod.fst]; decide,?_⟩
  all_goals simp only [TemplateWord.value,List.length_replicate,length_encRM,templateRoom]
  all_goals have hz : (0 : ℤ) ≤ ((2^D.b : ℕ) : ℤ) := Int.natCast_nonneg _
  all_goals ring_nf at *; omega

private theorem room_degree (b : ℕ) :
    PolyCost (fun t => templateRoom (dimensions b (t+1)) b t) 10 := by
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hn := (show PolyCost (fun n => (dimensions b n).N) 2 from ⟨_,ring_size_upper b⟩).succIndex
  have hk : PolyCost (fun t => (dimensions b (t+1)).K) 2 :=
    ((PolyCost.const 1024).mul (hu.pow 2)).succIndex
  exact (((((((PolyCost.const 1).add ((PolyCost.const 2).mul hn)).add (PolyCost.const b)).add
    (PolyCost.const b)).add (PolyCost.const (2^b))).add (PolyCost.const (b*2^b))).add PolyCost.index).add
    (((PolyCost.const 32).mul ((hk.add (PolyCost.const 1)).pow 3)).mul ((hn.mul hk).add (PolyCost.const 1)))

theorem matrix_template_lengths (b : ℕ) :
    ∃ m : ℕ → ℕ, PolyCost m 10 ∧ ∀ t op,
      op ∈ matrixTemplates (dimensions b (t+1)) b (b*2^b) t → op.2.value.length ≤ m t :=
  ⟨_, room_degree b, fun t op h => (valid_templates _ b t op h).2.2⟩

/-- Actual tape bounds just before KeyGen starts its four public matrix reads. -/
noncomputable def keyFieldEntry (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  let d := dimensions (address S) (t+1)
  let start := (KeyMachine.enterP d).lenBoundT (keyParserOutput S hS t)
  Out (evalInitC d (address S) t) (Out (keyInputAt d (t+1)) start)

private theorem assoc_out (p q r : Code) (l : Fin 105 → ℕ) :
    Out (.seq p (.seq q r)) l = Out r (Out (.seq p q) l) := rfl

private theorem init_out (D : Dims) (b t : ℕ) (l : Fin 105 → ℕ) :
    Out (evalInitC D b t) l =
      Out (templateOpsC (matrixTemplates D b (b*2^b) t)) (Out keyInitBits l) :=
  assoc_out (.clr 6) (bitsC 5 rB1 6) (templateOpsC (matrixTemplates D b (b*2^b) t)) l

private theorem unary_template_bound (r : Fin 64) (n : ℕ) :
    ∀ (ops : List (Fin 64 × TemplateWord)) (l : Fin 105 → ℕ), (ops.map Prod.fst).Nodup →
      (∀ op ∈ ops, op.1 ≠ rB1) → (r,.zeros n) ∈ ops → l (tR rB1) ≤ 1 →
      Out (templateOpsC ops) l (tR r) ≤ n := by
  intro ops
  induction ops with
  | nil => simp
  | cons op ops ih =>
    obtain ⟨a,w⟩ := op
    intro l unique valid mem unit
    obtain ⟨fresh,rest⟩ := List.nodup_cons.mp unique
    rcases List.mem_cons.mp mem with eq | tail
    · cases eq
      let p := natC r rB1 n
      have frame := templateOpsC_frame r ops (by
        intro op h eq
        exact fresh (List.mem_map.mpr ⟨op,h,eq.symm⟩))
      apply (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ frame) (Out p l)).le.trans
      exact (unary_offset_clock r rB1 (valid (r,.zeros n) List.mem_cons_self) (max n (supB l)) n
        (Nat.le_max_left ..) l (fun i => (le_supB l i).trans (Nat.le_max_right ..)) unit).2.2
    · apply ih (Out (w.code a) l) rest (fun op h => valid op (List.mem_cons_of_mem _ h)) tail
      exact (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _
        (w.frame a rB1 (valid (a,w) (by simp)).symm)) l).le.trans unit

theorem eval_init_unary_bound (D : Dims) (b t : ℕ) (l : Fin 105 → ℕ) (r : Fin 64) (n : ℕ)
    (mem : (r,.zeros n) ∈ matrixTemplates D b (b*2^b) t) :
    Out (evalInitC D b t) l (tR r) ≤ n := by
  rw [init_out]
  apply unary_template_bound r n
  · change ([rKc,rBit1,rTb,rTBlk,rTK,rTK1,rZ,rT2K,rTKNK,rT2KNK,rT4KNK,rOne,
      rMu0,rT4K,rTW,rTtab,rXc,rTe,rTransitions] : List (Fin 64)).Nodup
    decide
  · intro op h
    exact (valid_templates _ _ _ op h).2.1
  · exact mem
  · exact (init_units _).2

/-- Every unary template retains its own individual bound in the physical length calculation. -/
theorem key_field_unary_bound (S : ℕ) (hS : 0 < S) (t : ℕ) (r : Fin 64) (n : ℕ)
    (mem : (r,.zeros n) ∈ matrixTemplates (dimensions (address S) (t+1)) (address S)
      (address S*2^address S) t) : keyFieldEntry S hS t (tR r) ≤ n :=
  eval_init_unary_bound _ _ _ _ _ _ mem

theorem key_field_transition_count (S : ℕ) (hS : 0 < S) (t : ℕ) :
    keyFieldEntry S hS t (tR rTransitions) ≤ t :=
  key_field_unary_bound S hS t _ _ (by simp [matrixTemplates])

private theorem init_free : (compile keyInitBits).flat.LoopFree := by repeat constructor

private theorem assoc_time (p q r : Code) (v : Fin 105 → ℕ) :
    (compile (.seq p (.seq q r))).timeBoundT v = (compile (.seq p q)).timeBoundT v +
      (compile r).timeBoundT (Out (.seq p q) v) := (Nat.add_assoc ..).symm

/-- Largest candidate-decoder template is bounded by the sum of its field widths. -/
def candidateTemplateLimit (D : Dims) (bits : ℕ) :=
  bits+D.K+D.N+D.N*D.K+nPI D

private theorem candidate_templates_valid (D : Dims) (bits : ℕ) :
    ∀ op ∈ candidateInitOps D bits, op.1 ≠ 5 ∧ op.1 ≠ rB1 ∧
      op.2.value.length ≤ candidateTemplateLimit D bits := by
  intro op mem
  simp only [candidateInitOps,List.mem_cons,List.not_mem_nil,or_false] at mem
  rcases mem with h|h|h|h|h|h <;> subst op
  all_goals refine ⟨by dsimp only [Prod.fst]; decide,by dsimp only [Prod.fst]; decide,?_⟩
  all_goals simp only [TemplateWord.value,List.length_replicate,length_encRM,candidateTemplateLimit]; omega

/-- Compiled clock, tape capacity and individual unary counters after initializing
the candidate decoder at an arbitrary input store. -/
theorem key_candidate_templates (D : Dims) (bits : ℕ) (l : Fin 105 → ℕ) :
    let z := (compile keyInitBits).flat.pcount
    let L := candidateTemplateLimit D bits
    let M := supB l+z+L
    let p := candidateInitC D bits
    (compile p).timeBoundT l ≤ (z+(6*(24*L+2)+1))*(2*M+5) ∧
      B (Out p l) M ∧ ∀ r n, (r,.zeros n) ∈ candidateInitOps D bits → Out p l (tR r) ≤ n := by
  intro z L M p
  let v := Out keyInitBits l
  have hv : B v M := by
    intro j
    change (compile keyInitBits).lenBoundT l j ≤ M
    rw [← XProg.lenBoundT_flat]
    exact (Tape.Prog.lenBoundT_le_pcount _ init_free l (le_supB _) j).trans (Nat.le_add_right ..)
  have c := templates M L (Nat.le_add_left ..) (candidateInitOps D bits) v hv (init_units l)
    (candidate_templates_valid D bits)
  have time := (XProg.timeBoundT_le_flat (compile keyInitBits) l).trans
    (Tape.Prog.timeBoundT_le_pcount _ init_free l (le_supB _))
  have state : Out p l = Out (templateOpsC (candidateInitOps D bits)) v := assoc_out _ _ _ _
  have clk : (compile p).timeBoundT l = (compile keyInitBits).timeBoundT l + (compile (templateOpsC (candidateInitOps D bits))).timeBoundT v := assoc_time _ _ _ _
  rw [state,clk,Nat.add_mul]
  refine ⟨Nat.add_le_add (time.trans (Nat.mul_le_mul_left _ (by dsimp [M,z]; omega))) c.1,c.2.1,?_⟩
  intro r n mem
  apply unary_template_bound r n _ v _ (fun op hm => (candidate_templates_valid D bits op hm).2.1) mem (init_units l).2
  change ([rTBk,rTKmB,rTN,rC2,rDqn,rZ] : List (Fin 64)).Nodup
  decide

private theorem init_time (D : Dims) (b t : ℕ) (l : Fin 105 → ℕ) :
    (compile (evalInitC D b t)).timeBoundT l = (compile keyInitBits).timeBoundT l +
      (compile (templateOpsC (matrixTemplates D b (b*2^b) t))).timeBoundT (Out keyInitBits l) :=
  assoc_time (.clr 6) (bitsC 5 rB1 6) _ l

attribute [local irreducible] matrixTemplates templateOpsC keyInputAt KeyMachine.enterP
  evalInitC dimensions keyParserOutput PolyCost

/-- Matrix template setup has polynomial resources for every polynomial input width.
The final one-bit literal is available for the public-key field reads. -/
theorem eval_init_resources (b : ℕ) (l : ℕ → Fin 105 → ℕ) {a : ℕ}
    (input : PolyCost (fun t => supB (l t)) a) :
    let p t := compile (evalInitC (dimensions b (t+1)) b t)
    PolyCost (fun t => (p t).timeBoundT (l t)) (10 + max a 10) ∧
      PolyCost (fun t => supB ((p t).lenBoundT (l t))) (max a 10) ∧
      ∀ t, Units ((p t).lenBoundT (l t)) := by
  let d t := dimensions b (t+1)
  let z := (compile keyInitBits).flat.pcount
  let M t := supB (l t)+z+templateRoom (d t) b t
  have hm : PolyCost M (max a 10) := by simpa using ((input.add (PolyCost.const z)).add (room_degree b))
  let lim t := templateRoom (d t) b t
  let use t := (19*(24*lim t+2)+1)*(2*M t+5)
  have result t : (compile (evalInitC (d t) b t)).timeBoundT (l t) ≤ z*(2*M t+5)+use t ∧ B (Out (evalInitC (d t) b t) (l t)) (M t) ∧ Units (Out (evalInitC (d t) b t) (l t)) := by
    have before : B (Out keyInitBits (l t)) (M t) := by
      intro i
      change (compile keyInitBits).lenBoundT (l t) i ≤ M t
      rw [← XProg.lenBoundT_flat]
      exact (Tape.Prog.lenBoundT_le_pcount (compile keyInitBits).flat init_free (l t) (le_supB _) i).trans
        (Nat.le_add_right ..)
    have bounded := templates (M t) (lim t) (Nat.le_add_left (lim t) (supB (l t)+z)) (matrixTemplates (d t) b (b*2^b) t)
      (Out keyInitBits (l t)) before (init_units _) (valid_templates (d t) b t)
    have count : (matrixTemplates (d t) b (b*2^b) t).length = 19 := by unfold matrixTemplates; rfl
    rw [count] at bounded
    have start := (XProg.timeBoundT_le_flat (compile keyInitBits) (l t)).trans
      (Tape.Prog.timeBoundT_le_pcount _ init_free (l t) (le_supB _))
    refine ⟨?_,?_⟩
    · rw [init_time]
      exact Nat.add_le_add (start.trans (Nat.mul_le_mul_left _ (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (Nat.le_add_right ..)) 5))) bounded.1
    · rw [init_out]
      exact bounded.2
  have sweep := ((PolyCost.const 2).mul hm).add (PolyCost.const 5)
  have total := ((((PolyCost.const 19).mul (((PolyCost.const 24).mul (room_degree b)).add (PolyCost.const 2))).add (PolyCost.const 1)).mul sweep)
  refine ⟨?_, hm.mono (fun t => Finset.sup_le fun i _ => (result t).2.1 i),fun t => (result t).2.2⟩
  simpa [Nat.max_eq_right (show max a 10 ≤ 10 + max a 10 from Nat.le_add_left ..)] using ((((PolyCost.const z).mul sweep).add total).mono (fun t => (result t).1))

private theorem field_entry_bounds (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t =>
      let D := dimensions (address S) (t+1)
      (compile (evalInitC D (address S) t)).timeBoundT
        (Out (keyInputAt D (t+1)) ((KeyMachine.enterP D).lenBoundT (keyParserOutput S hS t)))) 21 ∧
    PolyCost (fun t => supB (keyFieldEntry S hS t)) 11 ∧
    ∀ t, Units (keyFieldEntry S hS t) :=
  eval_init_resources _ _ (key_master_read_upper S hS).2

theorem key_template_clock_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t =>
      let D := dimensions (address S) (t+1)
      (compile (evalInitC D (address S) t)).timeBoundT
        (Out (keyInputAt D (t+1)) ((KeyMachine.enterP D).lenBoundT (keyParserOutput S hS t)))) 21 :=
  (field_entry_bounds S hS).1

theorem key_field_entry (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => supB (keyFieldEntry S hS t)) 11 ∧
    ∀ t, Units (keyFieldEntry S hS t) := (field_entry_bounds S hS).2

/-- The clock charged for the complete public-field extraction at its actual
entry in the submitted KeyGen, for every positive layer count. -/
noncomputable def keyFieldClock (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  (compile (evalFieldsC (dimensions (address S) (t+1)) (t+1))).timeBoundT (keyFieldEntry S hS t)

private theorem out_fits (D : Dims) (p : Code) (w : St) (l : Fin 105 → ℕ)
    (h : Fits (enc D.N D.K w) l) :
    Fits (enc D.N D.K (exec D.N D.K p w)) (Out p l) := by
  apply (compile p).lenBoundT_spec l _ h
  rw [law_compile D.N_pos D.K_pos]; simp

private theorem extraction_floor (b n : ℕ) (D : Dims) (eqD : D = dimensions b n)
    (w : St) (l : Fin 105 → ℕ) (t : ℕ) (fit : Fits (enc D.N D.K w) l) :
    let p := keyInputAt D n
    let q := evalInitC D b t
    n^22 ≤ (compile (evalFieldsC D n)).timeBoundT (Out q (Out p l)) := by
  subst D
  let D := dimensions b n
  let input := keyInputAt D n
  let init := evalInitC D b t
  let u := exec D.N D.K input w
  exact key_fields_lower b n (exec D.N D.K init u) (evalInitC_bit D b t u) _
    (out_fits D init u _ (out_fits D input w l fit))

private theorem field_floor_at (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^22 ≤ keyFieldClock S hS t := by
  let b := address S
  let D := dimensions b (t+1)
  let a := keyParserOutput S hS t
  let w := KeyMachine.initialState [] []
  have start : Fits (enc D.N D.K w) ((KeyMachine.enterP D).lenBoundT a) := by
    let blank : Store 105 := fun _ => []
    apply (KeyMachine.enterP D).lenBoundT_spec a blank (fun _ => Nat.zero_le _)
    rw [KeyMachine.law_enterP]; simp [blank,w]
  exact extraction_floor b (t+1) D rfl w _ t start

private theorem field_template_lower (S : ℕ) (hS : 0 < S) (t : ℕ) (r : Fin 64) (n : ℕ)
    (value : ∀ w, let D := dimensions (address S) (t+1)
      (exec D.N D.K (evalInitC D (address S) t) w r).length = n) :
    n ≤ keyFieldEntry S hS t (tR r) := by
  let D := dimensions (address S) (t+1)
  let w := KeyMachine.initialState [] []
  let l := (KeyMachine.enterP D).lenBoundT (keyParserOutput S hS t)
  have start : Fits (enc D.N D.K w) l := by
    let blank : Store 105 := fun _ => []
    apply (KeyMachine.enterP D).lenBoundT_spec _ blank (fun _ => Nat.zero_le _)
    rw [KeyMachine.law_enterP]; simp [blank,w]
  let p := keyInputAt D (t+1)
  let q := evalInitC D (address S) t
  have h := out_fits D q (exec D.N D.K p w) _ (out_fits D p w l start) (tR r)
  change n ≤ Out q (Out p l) (tR r)
  rw [← value (exec D.N D.K p w)]
  simpa only [MVM.enc,encX_tR] using h

/-- The compiler length on the update counter is exact, including index zero. -/
theorem key_field_transition_exact (S : ℕ) (hS : 0 < S) (t : ℕ) :
    keyFieldEntry S hS t (tR rTransitions) = t := by
  apply Nat.le_antisymm (key_field_transition_count S hS t)
  apply field_template_lower
  intro w
  simp only [(evalInitC_ready (dimensions (address S) (t+1)) (address S) t w).transitions,List.length_replicate]

theorem key_field_width_exact (S : ℕ) (hS : 0 < S) (t : ℕ) :
    keyFieldEntry S hS t (tR rTW) = 2^address S := by
  apply Nat.le_antisymm (key_field_unary_bound S hS t _ _ (by simp [matrixTemplates,dimensions]))
  apply field_template_lower
  intro w
  intro D
  rw [(evalInitC_ready D (address S) t w).tw,List.length_replicate]
  simp only [D,dimensions]

private theorem real_floor {t x : ℕ} (h : t^22 ≤ x) : (t : ℝ)^((22 : ℚ) : ℝ) ≤ (x : ℝ) := by
  convert (show (t : ℝ)^22 ≤ (x : ℝ) from by exact_mod_cast h) using 1
  norm_num

theorem key_field_clock_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (keyFieldClock S hS) 22 := by
  let b := address S
  let d t := dimensions b (t+1)
  let l := keyFieldEntry S hS
  obtain ⟨space,units⟩ := key_field_entry S hS
  obtain ⟨c,time⟩ := key_field_clock_uniform
  have peak := space.max (public_degree b).succIndex
  have upper : PolyCost (keyFieldClock S hS) 22 := by
    apply ((PolyCost.const c).mul ((peak.add (PolyCost.const 1)).pow 2)).mono
    intro t
    exact time (d t) (t+1) _ (l t) (Nat.le_max_right ..)
      (fun j => (le_supB _ j).trans (Nat.le_max_left ..)) (units t).2
  exact upper

theorem key_field_clock_tight (S : ℕ) (hS : 0 < S) :
    TightCost (keyFieldClock S hS) (.polynomial 22 (by decide)) := by
  have upper := key_field_clock_upper S hS
  apply TightCost.of_polynomial _ (upper.costLe (by decide)) 1
  apply Filter.Eventually.of_forall
  intro t
  have low := (Nat.pow_le_pow_left (Nat.le_succ t) 22).trans (field_floor_at S hS t)
  rw [one_mul]
  exact real_floor (x := keyFieldClock S hS t) low

end AdvancedEncryption.ExpLUT.LayerFamily
