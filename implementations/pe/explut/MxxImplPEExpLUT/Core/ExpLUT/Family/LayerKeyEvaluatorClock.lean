import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyMatrixClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyPrefixClock

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

set_option maxRecDepth 16000
set_option maxHeartbeats 2500000

private abbrev Out (p : Code) := (compile p).lenBoundT
private abbrev T (p : Code) := (compile p).timeBoundT
private abbrev Fit (l : Fin 105 → ℕ) (M : ℕ) := ∀ i, l i ≤ M
private def slots : List (Fin 105) := [37,tR rBit1,tR rTb,tR rTe,tR rTW,tR rTK,tR rT4K,tR rTKNK,tR rT2K]

private structure Widths (b K R : ℕ) (l : Fin 105 → ℕ) : Prop where
  word : l 37 ≤ R
  unit : l (tR rBit1) ≤ 1
  chain : l (tR rTb) ≤ b
  bits : l (tR rTe) ≤ b
  table : l (tR rTW) ≤ 2^b
  rows : l (tR rTK) ≤ K
  rows4 : l (tR rT4K) ≤ 4*K
  rows2 : l (tR rT2K) ≤ 2*K
  segment : l (tR rTKNK) ≤ K*R

private theorem widths_mono {l v : Fin 105 → ℕ} (h : Widths b K R l)
    (le : ∀ i ∈ slots, v i ≤ l i) : Widths b K R v :=
  ⟨(le _ (by decide)).trans h.word,(le _ (by decide)).trans h.unit,
   (le _ (by decide)).trans h.chain,(le _ (by decide)).trans h.bits,
   (le _ (by decide)).trans h.table,(le _ (by decide)).trans h.rows,
   (le _ (by decide)).trans h.rows4,(le _ (by decide)).trans h.rows2,(le _ (by decide)).trans h.segment⟩

private def saves (p : Code) : Bool := slots.all fun i => (compile p).flat.widthSource i == some i

private theorem width (p : Code) (i j : Fin 105) (h : (compile p).flat.widthSource i = some j) l :
    Out p l i = l j :=
  (congrFun (XProg.lenBoundT_flat (compile p) l).symm i).trans
    (Tape.Prog.widthSource_sound _ _ _ _ h)

private theorem saved (p : Code) (ok : saves p = true) (l) (h : Widths b K R l) :
    Widths b K R (Out p l) := widths_mono h fun i hi => (width p i i
      (eq_of_beq (List.all_eq_true.mp ok i hi)) l).le

private def call (K M : ℕ) := (2*K+1)*(M+1)^7

private def Phase (b : ℕ) (input output : Bool) (p : Code) : Prop :=
  ∃ w, ∀ K R M l, 4*(K*R) ≤ M → 2^b ≤ M → Fit l M → Widths b K R l →
    (input = true → l (tR rAl) ≤ R) →
    T p l ≤ w*call K M ∧ Fit (Out p l) M ∧ Widths b K R (Out p l) ∧
    (output = true → Out p l (tR rAl) ≤ R)

private theorem serial {p q : Code} (hp : Phase b a c p) (hq : Phase b c d q) :
    Phase b a d (.seq p q) := by
  obtain ⟨u,first⟩ := hp
  obtain ⟨v,second⟩ := hq
  refine ⟨u+v,?_⟩
  intro K R M l room bits fit sizes alpha
  obtain ⟨t1,f1,s1,a1⟩ := first K R M l room bits fit sizes alpha
  obtain ⟨t2,f2,s2,a2⟩ := second K R M _ room bits f1 s1 a1
  exact ⟨(Nat.add_le_add t1 t2).trans_eq (Nat.add_mul ..).symm,f2,s2,a2⟩

private theorem scaled {x w K M : ℕ} (h : x ≤ w*(M+1)^7) : x ≤ w*call K M := by
  unfold call
  exact h.trans (Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_left _ (by omega)))

private theorem fixed (p : Code) (ng : (compile p).flat.NoGrow)
    (depth : (compile p).flat.tbD ≤ 7) (save : saves p = true)
    (alpha : (compile p).flat.widthSource (tR rAl) = some (tR rAl)) : Phase b a a p := by
  refine ⟨(compile p).flat.tbC,?_⟩
  intro K R M l _ _ fit sizes h
  let q := (compile p).flat
  have cap : Fit (Out p l) M := by
    rw [show Out p l = q.lenBoundT l from (XProg.lenBoundT_flat ..).symm]
    exact Tape.Sym.lenBoundT_le_const q ng fit
  refine ⟨scaled ((XProg.timeBoundT_le_flat _ _).trans ((Tape.Prog.timeBoundT_le_timeBound q _).trans
    ((Tape.Prog.timeBound_le q ng _).trans (Nat.mul_le_mul_left _
      ((Nat.pow_le_pow_left (Nat.succ_le_succ (Tape.Prog.supB_le_of fit)) _).trans
        (Nat.pow_le_pow_right (by omega) depth)))))),cap,saved p save l sizes,?_⟩
  exact fun ha => (width p _ _ alpha l).le.trans (h ha)

private theorem coefficient (b : ℕ) (u : Bool) : Phase b false true (if u then cfA else cfV) := by
  obtain ⟨w,cert⟩ := Address.key_coefficient_bounds b (2^b)
  refine ⟨w,?_⟩
  intro K R M l room bits fit sizes _
  have h := cert u M l fit sizes.unit sizes.bits sizes.table bits
  refine ⟨scaled (h.1.trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) (by decide : 6 ≤ 7)))),
    h.2,saved _ (by cases u <;> decide +kernel) l sizes,fun _ => ?_⟩
  exact (key_coefficient_word_width u l).le.trans sizes.word

private theorem chain (b : ℕ) : Phase b true true chainC := by
  obtain ⟨w,cert⟩ := Address.key_chain_column_bounds b
  refine ⟨w,?_⟩
  intro K R M l room bits fit sizes h
  obtain ⟨time,space⟩ := cert M (2*K) l fit sizes.unit sizes.chain bits sizes.rows2
  have fixedReg (r : Fin 64) (k : chainC.writes r = false) : Out chainC l (tR r) = l (tR r) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ k) l
  have fixedWidths : Widths b K R (Out chainC l) := by
    apply widths_mono sizes
    intro i hi
    simp only [slots,List.mem_cons,List.not_mem_nil,or_false] at hi
    rcases hi with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
    · exact (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word chainC) l).le
    all_goals exact (fixedReg _ (by decide +kernel)).le
  exact ⟨time.trans_eq (Nat.mul_assoc ..),space,fixedWidths,fun ha =>
    (fixedReg rAl (by decide +kernel)).le.trans (h ha)⟩

private theorem matrices (b : ℕ) (g : Bool) : Phase b true true (if g then agC else matAddC) := by
  obtain ⟨w,cert⟩ := key_gadget_and_add_bounds g
  refine ⟨w,?_⟩
  intro K R M l room bits fit sizes h
  obtain ⟨time,space⟩ := cert M K R l fit sizes.word (h rfl) sizes.rows sizes.rows4 sizes.segment room
  have budget : (K+1)*(M+1)^4 ≤ call K M := Nat.mul_le_mul (by omega : K+1 ≤ 2*K+1)
    (Nat.pow_le_pow_right (by omega) (by decide : 4 ≤ 7))
  exact ⟨time.trans ((Nat.mul_assoc ..).le.trans (Nat.mul_le_mul_left _ budget)),space,saved _ (by cases g <;> decide +kernel) l sizes,
    fun ha => (width _ (tR rAl) (tR rAl) (by cases g <;> decide +kernel) l).le.trans (h ha)⟩

private theorem forget {p : Code} (h : Phase b a true p) : Phase b a false p := by
  obtain ⟨w,c⟩ := h
  exact ⟨w,fun K R M l hr hb hf hs ha =>
    let b := c K R M l hr hb hf hs ha
    ⟨b.1,b.2.1,b.2.2.1,by simp⟩⟩

private theorem tableRound (b : ℕ) (u : Bool) : Phase b false false (jBodyK (if u then cfA else cfV)) := by
  apply forget
  unfold jBodyK
  apply serial (coefficient b u)
  apply serial (fixed _ (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel))
  apply serial (chain b)
  apply serial (fixed _ (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel))
  apply serial (matrices b true)
  apply serial (fixed _ (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel))
  apply serial (matrices b false)
  exact fixed _ (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)

private theorem repeats {p : Code} (hp : Phase b false false p) (counter : Fin 64) :
    ∃ w, ∀ K R M l, 4*(K*R) ≤ M → 2^b ≤ M → Fit l M → Widths b K R l →
      let n := l (tR counter)
      T (.rep counter p) l ≤ (n*(w+6)+2)*call K M ∧ Fit (Out (.rep counter p) l) M ∧
      Widths b K R (Out (.rep counter p) l) := by
  obtain ⟨w,body⟩ := hp
  refine ⟨w,?_⟩
  intro K R M l room bits fit init n
  let step := XProg.loopStepT (tR counter) (compile p)
  have after (v : Fin 105 → ℕ) (hv : Fit v M) (hs : Widths b K R v) :=
    let cut := tailB_le (tR counter) v
    body K R M (tailB (tR counter) v) room bits (fun i => (cut i).trans (hv i))
      (widths_mono hs (fun i _ => cut i)) (by simp)
  have inv j : Fit (step^[j] l) M ∧ Widths b K R (step^[j] l) := by
    induction j with
    | zero => exact ⟨fit,init⟩
    | succ j ih =>
      rw [Function.iterate_succ_apply']
      have h := after _ ih.1 ih.2
      exact ⟨h.2.1,h.2.2.1⟩
  have scale : M+1 ≤ call K M := by
    unfold call
    have h : M+1 ≤ (M+1)^7 := by simpa using Nat.pow_le_pow_right (n := M+1) (by omega) (by decide : 1 ≤ 7)
    exact h.trans (Nat.le_mul_of_pos_left _ (by omega))
  have time := XProg.timeBoundT_loop_le (tR counter) (compile p) l (R := (w+5)*call K M)
    (fun j _ => by
      let v := step^[j] l
      have hs : supB v ≤ M := Tape.Prog.supB_le_of (inv j).1
      have ht : T p (tailB (tR counter) v) ≤ w*call K M := (after v (inv j).1 (inv j).2).1
      change 2*supB v+3+T p (tailB (tR counter) v) ≤ _
      rw [Nat.add_mul]; omega)
  have result : Widths b K R (Out (.rep counter p) l) := by
    constructor
    all_goals
      change (Finset.range (n+1)).sup _ ≤ _
      apply Finset.sup_le
      intro j _
      first | exact (inv j).2.word | exact (inv j).2.unit | exact (inv j).2.chain |
        exact (inv j).2.bits | exact (inv j).2.table | exact (inv j).2.rows |
        exact (inv j).2.rows4 | exact (inv j).2.rows2 | exact (inv j).2.segment
  refine ⟨time.trans ?_,Tape.iterSupT_le (g := step) (fun j _ => (inv j).1),result⟩
  have h : (w+5)*call K M+1 ≤ (w+6)*call K M := by rw [Nat.add_mul,Nat.add_mul]; omega
  have := Nat.mul_le_mul_left n h
  change n * (_+1)+2 ≤ _
  rw [Nat.add_mul (n*(w+6)) 2,Nat.mul_assoc n]; omega

private theorem layer (b : ℕ) (u : Bool) : Phase b false false (stepK (if u then cfA else cfV)) := by
  let cf := if u then cfA else cfV
  let loop := Code.rep rCj2 (jBodyK cf)
  let finish := Code.seq (.cp rA rAccL) (.drop rCs rTtab)
  have start : Phase b false false stepPre := by
    obtain ⟨a,bound⟩ := Address.key_step_column_clock
    refine ⟨a,fun K R M l _ _ fit sizes _ => ?_⟩
    have space := Address.key_matrix_bounds stepPre (by simp)
    obtain ⟨_,cap⟩ := space
    exact ⟨(XProg.timeBoundT_le_flat _ _).trans ((bound M (2*K) l fit sizes.rows2).trans_eq
      (Nat.mul_assoc ..)),(cap M l fit).2,saved _ (by decide +kernel) l sizes,by simp⟩
  obtain ⟨a,front⟩ := start
  obtain ⟨w,rounds⟩ := repeats (tableRound b u) rCj2
  obtain ⟨z,back⟩ := fixed (b := b) (a := false) finish (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel)
  refine ⟨a+(2^b*(w+6)+2)+z,?_⟩
  intro K R M l room bits fit init _
  let v := Out stepPre l
  let y := Out loop v
  have h := front K R M l room bits fit init (by simp)
  have hcount : v (tR rCj2) ≤ 2^b := (width stepPre _ _ (by decide +kernel) l).le.trans init.table
  obtain ⟨time,space,sy⟩ := rounds K R M v room bits h.2.1 h.2.2.1
  have e := back K R M y room bits space sy (by simp)
  refine ⟨?_,e.2.1,e.2.2.1,e.2.2.2⟩
  change T stepPre l + (T loop v + T finish y) ≤ _
  have ht : T loop v ≤ (2^b*(w+6)+2)*call K M := time.trans (by gcongr)
  exact (Nat.add_le_add h.1 (Nat.add_le_add ht e.1)).trans_eq (by ring)

private abbrev outerLoop := Code.rep rCst (stepK cfA)
private abbrev outerLoad := Code.cp rCst rTransitions
noncomputable def keyFinalLayerInput (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  Out outerLoop (Out outerLoad (keyEvalInput S hS t))

private theorem evaluator (b : ℕ) :
    ∃ w, ∀ K R M l, 4*(K*R) ≤ M → 2^b ≤ M → Fit l M → Widths b K R l →
      T evalC l ≤ w*(l (tR rTransitions)+1)*call K M ∧ Fit (Out evalC l) M ∧ Fit (Out outerLoop (Out outerLoad l)) M := by
  let load := Code.cp rCst rTransitions
  let loop := Code.rep rCst (stepK cfA)
  obtain ⟨a,front⟩ := fixed (b := b) (a := false) load (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel)
  obtain ⟨w,rounds⟩ := repeats (layer b true) rCst
  obtain ⟨z,back⟩ := layer b false
  refine ⟨a+(w+6)+2+z,?_⟩
  intro K R M l room bits fit init
  let v := Out load l
  let y := Out loop v
  have h := front K R M l room bits fit init (by simp)
  have count : v (tR rCst) = l (tR rTransitions) := width load _ _ (by decide +kernel) l
  obtain ⟨time,space,sy⟩ := rounds K R M v room bits h.2.1 h.2.2.1
  have e := back K R M y room bits space sy (by simp)
  refine ⟨?_,e.2.1,space⟩
  change T load l + (T loop v + T (stepK cfV) y) ≤ _
  have ht : T loop v ≤ (l (tR rTransitions)*(w+6)+2)*call K M := count ▸ time
  apply (Nat.add_le_add h.1 (Nat.add_le_add ht e.1)).trans
  rw [← Nat.add_mul,← Nat.add_mul]
  apply Nat.mul_le_mul_right
  generalize l (tR rTransitions) = n
  nlinarith only [Nat.zero_le (n*a),Nat.zero_le (n*z)]

/-- The public evaluator also runs on the scratch tapes left by simulated
row reconstruction. Only the address and table widths must stay fixed. -/
theorem eval_resources (b : ℕ) (l : ℕ → Fin 105 → ℕ) {a : ℕ}
    (input : PolyCost (fun t => supB (l t)) a)
    (small : ∀ t, l t (tR rBit1) ≤ 1 ∧ l t (tR rTb) ≤ b ∧
      l t (tR rTe) ≤ b ∧ l t (tR rTW) ≤ 2^b) :
    ∃ c d, PolyCost (fun t => T evalC (l t)) c ∧ PolyCost (fun t => supB (Out evalC (l t))) d := by
  let size t := supB (l t)+1
  let cap t := 4*(size t*size t)+2^b+size t
  have sizeBound : PolyCost size (max a 0) := input.add (PolyCost.const 1)
  let capacity := (((PolyCost.const 4).mul (sizeBound.mul sizeBound)).add (PolyCost.const (2^b))).add sizeBound
  obtain ⟨w,run⟩ := evaluator b
  have result t : T evalC (l t) ≤ w*size t*call (size t) (cap t) ∧ Fit (Out evalC (l t)) (cap t) := by
    have fit (i : Fin 105) : l t i ≤ size t := (le_supB _ i).trans (Nat.le_add_right ..)
    obtain ⟨unit,tb,te,tw⟩ := small t
    have dims : Widths b (size t) (size t) (l t) :=
      ⟨fit _,unit,tb,te,tw,fit _,(fit _).trans (Nat.le_mul_of_pos_left _ (by decide)),
        (fit _).trans (Nat.le_mul_of_pos_left _ (by decide)),(fit _).trans (Nat.le_mul_of_pos_left _ (Nat.succ_pos _))⟩
    have h := run _ _ (cap t) (l t) ((Nat.le_add_right ..).trans (Nat.le_add_right ..))
      ((Nat.le_add_left ..).trans (Nat.le_add_right ..)) (fun i => (fit i).trans (Nat.le_add_left ..)) dims
    exact ⟨h.1.trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left w (Nat.succ_le_succ (le_supB _ _)))),h.2.1⟩
  let work := ((PolyCost.const w).mul sizeBound).mul ((((PolyCost.const 2).mul sizeBound).add (PolyCost.const 1)).mul
    ((capacity.add (PolyCost.const 1)).pow 7))
  exact ⟨_,_,work.mono fun t => (result t).1,capacity.mono fun t => Finset.sup_le fun i _ => (result t).2 i⟩

/-- The full growing-layer public-matrix evaluator of the submitted KeyGen,
including all update and terminal table rounds, at its actual entry tape lengths. -/
theorem key_evaluator_stage_bounds (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => T evalC (keyEvalInput S hS t)) 80 ∧
    PolyCost (fun t => supB (Out evalC (keyEvalInput S hS t))) 11 ∧
    PolyCost (fun t => supB (keyFinalLayerInput S hS t)) 11 := by
  let b := address S
  let K t := (dimensions b (t+1)).K
  let l := keyEvalInput S hS
  let N t := (dimensions b (t+1)).N
  let R t := N t*K t
  let M t := 4*(K t*R t) + 2^b + supB (l t)
  have hK : PolyCost K 2 := ((PolyCost.const 1024).mul ((show PolyCost (unitSize b) 1 from
    ⟨b+16,fun n => by simp [unitSize]⟩).pow 2)).succIndex
  have hN : PolyCost N 2 := (show PolyCost (fun n => (dimensions b n).N) 2 from ⟨_,ring_size_upper b⟩).succIndex
  have hR : PolyCost R 4 := hN.mul hK
  have hM : PolyCost M 11 := (((PolyCost.const 4).mul (hK.mul hR)).add (PolyCost.const (2^b))).add (key_eval_prefix S hS).2
  obtain ⟨w,cert⟩ := evaluator b
  have bound t :
      T evalC (l t) ≤ w*(t+1)*call (K t) (M t) ∧ Fit (Out evalC (l t)) (M t) ∧ Fit (keyFinalLayerInput S hS t) (M t) := by
    have templates (r : Fin 64) (n : ℕ) (hr : r ∈ [rBit1,rTe,rTW,rTb,rTK,rT4K,rTKNK,rT2K,rTK1,rZ,rKc,rTtab])
        (member : (r,.zeros n) ∈ matrixTemplates (dimensions b (t+1)) b (b*2^b) t) :
        l t (tR r) ≤ n := (key_eval_template S hS t r hr).le.trans
          (key_field_unary_bound S hS t r n member)
    have sizes : Widths b (K t) (R t) (l t) := by
      refine ⟨(key_eval_word S hS t).le,?_,?_,?_,?_,?_,?_,?_,?_⟩
      all_goals apply templates <;> first | decide | simp [matrixTemplates,dimensions,K,R,N]
    have time := cert (K t) (R t) (M t) (l t)
      ((Nat.le_add_right ..).trans (Nat.le_add_right ..)) ((Nat.le_add_left ..).trans (Nat.le_add_right ..))
      (fun i => (le_supB _ i).trans (Nat.le_add_left ..)) sizes
    have count : l t (tR rTransitions) = t := key_eval_transition_exact S hS t
    rw [count] at time
    exact time
  refine ⟨?_,hM.mono (fun t => Tape.Prog.supB_le_of (bound t).2.1),
    hM.mono (fun t => Tape.Prog.supB_le_of (bound t).2.2)⟩
  have n1 : PolyCost (fun t : ℕ => t+1) 1 := ⟨1,by simp⟩
  exact (((PolyCost.const w).mul n1).mul ((((PolyCost.const 2).mul hK).add (PolyCost.const 1)).mul
    ((hM.add (PolyCost.const 1)).pow 7))).mono fun t => (bound t).1

theorem key_evaluator_bounds (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => T evalC (keyEvalInput S hS t)) 80 ∧
    PolyCost (fun t => supB (Out evalC (keyEvalInput S hS t))) 11 :=
  ⟨(key_evaluator_stage_bounds S hS).1,(key_evaluator_stage_bounds S hS).2.1⟩

/-- Physical tapes after the loop counter is popped at a selected update. -/
noncomputable def keyLayerInput (S : ℕ) (hS : 0 < S) (t j : ℕ) :=
  tailB (tR rCst) ((XProg.loopStepT (tR rCst) (compile (stepK cfA)))^[j]
    (Out outerLoad (keyEvalInput S hS t)))

private theorem iteration_le_output {k} (p : XProg k) (i : Fin k) (v : Fin k → ℕ)
    (j : ℕ) (hj : j ≤ v i) (a : Fin k) :
    tailB i ((XProg.loopStepT i p)^[j] v) a ≤ (XProg.loop i p).lenBoundT v a := by
  apply (tailB_le _ _ a).trans
  exact Finset.le_sup (f := fun h => ((XProg.loopStepT i p)^[h] v) a)
    (Finset.mem_range.mpr (Nat.lt_succ_of_le hj))

theorem key_layer_space (S : ℕ) (hS : 0 < S) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t) :
    PolyCost (fun t => supB (keyLayerInput S hS t (idx t))) 11 := by
  apply (key_evaluator_stage_bounds S hS).2.2.mono
  intro t
  let l := Out outerLoad (keyEvalInput S hS t)
  have count : l (tR rCst) = t := (width outerLoad _ _ (by decide +kernel) _).trans
    (key_eval_transition_exact S hS t)
  exact Finset.sup_le fun k _ => (iteration_le_output (compile (stepK cfA)) (tR rCst) l
    (idx t) (by rw [count]; exact hi t) k).trans (le_supB (keyFinalLayerInput S hS t) k)

end AdvancedEncryption.ExpLUT.LayerFamily
