import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCorrectionEntry
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCorrectionBudget

import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerGatherBudget
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyDigitsSpace

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

private abbrev Bounds := Fin 105 → ℕ
private abbrev out (p : Code) := (compile p).lenBoundT
private abbrev time (p : Code) := (compile p).timeBoundT
private abbrev fits (l : Bounds) (M : ℕ) := ∀ j, l j ≤ M

private theorem seq_out (p q : Code) (l : Bounds) : out (.seq p q) l = out q (out p l) := rfl
private theorem seq_time (p q : Code) (l : Bounds) : time (.seq p q) l = time p l + time q (out p l) := rfl
private theorem kept (p : Code) (r : Fin 64) (h : p.writes r = false) (l : Bounds) :
    out p l (tR r) = l (tR r) := XProg.lenBoundT_of_preserves _ _ (preserves_compile p r h) _
private theorem word (p : Code) (l : Bounds) : out p l 37 = l 37 :=
  XProg.lenBoundT_of_preserves _ _ (compile_preserves_word p) _

private theorem clear_output (v : Bounds) : out (.clr 18) v (tR 18) = 0 := by
  change Function.update v (tR 18) 0 (tR 18) = 0
  exact Function.update_self ..

set_option maxHeartbeats 900000
attribute [local irreducible] MVM.compile XProg.timeBoundT XProg.lenBoundT loadFamilyC

/-- After all three gathers the automorphism queue holds at most K input words. -/
theorem correction_load_queue (D : Dims) (i : Fin (setting D).E.W) (row : Wb D) (l : Bounds) :
    out (correctionLoadC D i row) l (tR rQa) ≤ D.K*l (tR rZ) := by
  classical
  let ts := (Enum.list (α := Fin D.K)).map fun c => Enum.index (row,c)
  let zs := (Enum.list (α := Fin (setting D).τ)).map fun c => Enum.index (i,c)
  let coord : PIdxD D := .inl (i,row)
  let a := loadFamilyC D.N D.K 16 rQa ts
  let b := loadFamilyC D.N D.K 17 rQb zs
  let c := loadFamilyC D.N D.K 9 rIa [Enum.index coord]
  have eq : correctionLoadC D i row = .seq a (.seq b c) := by
    unfold correctionLoadC a b c ts zs coord
    congr 8
  have hb : b.writes rQa = false := by apply loadFamilyC_frame <;> decide
  have hc : c.writes rQa = false := by apply loadFamilyC_frame <;> decide
  rw [eq,seq_out,seq_out,kept c _ hc,kept b _ hb]
  have h := load_output_length D.N D.K 16 rQa (by decide) ts l
  simpa only [show ts.length = D.K by simp [ts,Enum.list]] using h

/-- A single capacity covers every intermediate bound, independently of how many
previous coordinates have already been processed. -/
def correctionRoom (D : Dims) (M : ℕ) : Prop :=
  D.mb*D.K*(D.N*D.K) ≤ M ∧ (setting D).E.W*(setting D).τ*(D.N*D.K) ≤ M ∧
  nPI D*(D.N*D.K) ≤ M ∧ 2*(D.K*(D.N*D.K)) ≤ M ∧ D.K ≤ M ∧ 2*D.N ≤ M

structure CorrectionReads (D : Dims) (l : Bounds) (U : ℕ) : Prop where
  positive : 1 ≤ U
  room : correctionRoom D U
  ringSize : D.N * D.K ≤ U
  sources : ∀ r : Fin 64, r = 16 ∨ r = 17 ∨ r = 9 → l (tR r) ≤ U
  workspace : l tX0 ≤ U

noncomputable def correctionRowClock (D : Dims) (M U : ℕ) : ℕ :=
  (loadBudget M U D.K + (loadBudget M U (setting D).τ + loadBudget M U 1)) +
    ((24*D.K+1)*(2*M+5) + ((24*(2*D.N)+1)*(2*M+5) + correctionDotBudget D M))

theorem correction_row_clock (D : Dims) (i : Fin (setting D).E.W) (row : Wb D)
    (M U : ℕ) (l : Bounds) (shape : CorrectionTemplates D l) (fit : fits l M) (room : correctionRoom D M) (lim : U ≤ M) (reads : CorrectionReads D l U)
    (unit : l (tR rB1) ≤ 1) (zero : l (tR rZ) ≤ D.N*D.K) (hw : l 37 ≤ D.N*D.K) :
    time (correctionInlC D i row) l ≤ correctionRowClock D M U ∧
      fits (out (correctionInlC D i row) l) M := by
  let R := D.N*D.K
  let load := correctionLoadC D i row
  let count := natC rQc rB1 D.K
  let exponent := natC rQk rB1 (rowExponent D i.val)
  let u := out load l
  let v := out count u
  let x := out exponent v
  obtain ⟨ht,hd,hp,hr,hk,hn⟩ := room
  obtain ⟨tl,fl⟩ := correction_load_budget D i row M U l fit reads.positive lim reads.sources reads.workspace
    (hw.trans reads.ringSize) unit zero reads.ringSize reads.room.1 reads.room.2.1 reads.room.2.2.1
  have one : u (tR rB1) ≤ 1 := (kept load _ (correctionLoadC_frame _ _ _ _ (by decide)) l).le.trans unit
  obtain ⟨tc,fc,nc⟩ := unary_offset_clock rQc rB1 (by decide) M D.K hk u fl one
  have vunit := (kept count _ (natC_writes _ _ _ _ (by decide : rB1 ≠ rQc)) u).le.trans one
  have he := (rowExponent_lt D i.val).le
  obtain ⟨te,fe,ne⟩ := unary_offset_clock rQk rB1 (by decide) M _ (he.trans hn) v fc vunit
  have nq : x (tR rQc) ≤ D.K := (kept exponent _ (natC_writes _ _ _ _ (by decide : rQc ≠ rQk)) v).le.trans nc
  have queue : x (tR rQa) ≤ D.K*R := by
    rw [show x (tR rQa) = v (tR rQa) from kept exponent _ (natC_writes _ _ _ _ (by decide : rQa ≠ rQk)) v,
      show v (tR rQa) = u (tR rQa) from kept count _ (natC_writes _ _ _ _ (by decide : rQa ≠ rQc)) u]
    exact (correction_load_queue D i row l).trans (Nat.mul_le_mul_left _ zero)
  have bits : x 37 ≤ R := ((word exponent v).trans ((word count u).trans (word load l))).le.trans hw
  have space : x (tR rQa)+x (tR rQc)*R ≤ M :=
    (Nat.add_le_add queue (Nat.mul_le_mul_right R nq)).trans (by simpa only [two_mul] using hr)
  obtain ⟨td,fd⟩ := correction_aut_dot M R x fe bits space
  have xzero : x (tR rZ) ≤ R :=
    ((kept exponent _ (natC_writes _ _ _ _ (by decide)) v).trans
      ((kept count _ (natC_writes _ _ _ _ (by decide)) u).trans
        (kept load _ (correctionLoadC_frame _ _ _ _ (by decide)) l))).le.trans zero
  have dot := correction_dot_le_budget D M x (((shape.after load).after count).after exponent)
    fe xzero nq (ne.trans he)
  have expTime := te.trans (Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_left 24 he) 1))
  simp only [correctionInlC,seq_time,seq_out]
  exact ⟨Nat.add_le_add tl (Nat.add_le_add tc (Nat.add_le_add expTime dot)),fd⟩

private def directClock (M : ℕ) := (1*gatherWeight+14)*(M+1)^2

private theorem coordinate_clock (D : Dims) (q : PIdx (Wb D) (Jh D) (setting D).τ (setting D).E.W) (M U : ℕ) (l : Bounds)
    (shape : CorrectionTemplates D l) (fit : fits l M) (room : correctionRoom D M) (lim : U ≤ M) (reads : CorrectionReads D l U) (unit : l (tR rB1) ≤ 1)
    (zero : l (tR rZ) ≤ D.N*D.K) (hw : l 37 ≤ D.N*D.K) :
    time (correctionCoordC D q) l ≤ max (correctionRowClock D M U) (directClock M) ∧
    fits (out (correctionCoordC D q) l) M := by
  rcases q with ⟨i,row⟩|q
  · obtain ⟨t,h⟩ := correction_row_clock D i row M U l shape fit room lim reads unit zero hw
    exact ⟨t.trans (Nat.le_max_left ..),h⟩
  · have direct (j : ℕ) (off : j*(D.N*D.K) ≤ M) :
        time (loadFamilyC D.N D.K 9 rIa [j]) l ≤ max (correctionRowClock D M U) (directClock M) ∧
        fits (out (loadFamilyC D.N D.K 9 rIa [j]) l) M := by
      obtain ⟨t,h⟩ := load_family_clock_upper D.N D.K M 9 rIa [j] l fit
        (fun k hk => by simpa only [List.mem_singleton.mp hk] using off) unit
        (by simpa using fit (tR rZ))
      exact ⟨t.trans (Nat.le_max_right ..),h⟩
    unfold correctionCoordC
    apply direct
    apply Nat.le_trans _ room.2.2.1
    apply Nat.mul_le_mul_right
    apply Nat.le_of_lt
    exact @Enum.index_lt (PIdx (Wb D) (Jh D) (setting D).τ (setting D).E.W) _
      (fun a b => Classical.propDecidable (a = b)) (.inr q)

noncomputable def correctionStepClock (D : Dims) (M U : ℕ) :=
  max (correctionRowClock D M U) (directClock M) + (4*(D.N*D.K)+6)*(2*M+5)

/-- The finite list is executed on a shared store. The clock sums one coordinate and
one append per item, while the same capacity remains valid after every iteration. -/
theorem correction_pass_clock (D : Dims) (qs : List (PIdxD D)) (M U : ℕ) (l : Bounds)
    (shape : CorrectionTemplates D l) (fit : fits l M) (room : correctionRoom D M) (lim : U ≤ M) (reads : CorrectionReads D l U) (unit : l (tR rB1) ≤ 1)
    (zero : l (tR rZ) ≤ D.N*D.K) (hw : l 37 ≤ D.N*D.K)
    (space : l (tR 18)+qs.length*(D.N*D.K) ≤ M) :
    time (correctionAppendC D qs) l ≤
      qs.length*correctionStepClock D M U + (compile .nop).flat.tbC*(M+1) ∧
    fits (out (correctionAppendC D qs) l) M := by
  induction qs generalizing l with
  | nil =>
    obtain ⟨t,h⟩ := nongrowing_clock .nop 1 (by decide +kernel) (by decide +kernel) l fit
    simpa only [correctionAppendC,List.length_nil,Nat.zero_mul,Nat.zero_add,pow_one] using And.intro t h
  | cons q qs ih =>
    let p := correctionCoordC D q
    let v := out p l
    let app := Code.app 18 rIa
    let u := out app v
    have keep (r : Fin 64) (hr : r = 18 ∨ r = rB1 ∨ r = rZ) :
        v (tR r) = l (tR r) := kept p r (correctionCoordC_frame D q r (by tauto)) l
    have same (r : Fin 64) (hr : r = rB1 ∨ r = rZ) : u (tR r) = l (tR r) :=
      (kept app r (by rcases hr with rfl|rfl <;> decide) v).trans (keep r (Or.inr hr))
    obtain ⟨tc,fc⟩ := coordinate_clock D q M U l shape fit room lim reads unit zero hw
    let R := D.N*D.K
    have width : v (tR rIa) ≤ R := correction_coordinate_width D q l R zero hw
    have next : v (tR 18)+v (tR rIa) ≤ l (tR 18)+R :=
      Nat.add_le_add (keep _ (Or.inl rfl)).le width
    rw [List.length_cons,Nat.succ_mul] at space
    obtain ⟨ta,fa,len⟩ := append_register_clock 18 rIa v fc (next.trans (by dsimp [R]; omega))
    have appTime := ta.trans (Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_left 4 width) 6))
    have tailSpace : u (tR 18)+qs.length*R ≤ M := by
      have := len.trans next
      change u (tR 18) ≤ l (tR 18)+R at this
      change l (tR 18)+(qs.length*R+R) ≤ M at space
      omega
    have nextReads : CorrectionReads D u U := { reads with
      sources := fun r hr => ((kept app r (by rcases hr with rfl|rfl|rfl <;> decide) v).trans
        (kept p r (correctionCoordC_frame D q r (by tauto)) l)).le.trans (reads.sources r hr)
      workspace := (compile_workspace_le app v).trans ((compile_workspace_le p l).trans reads.workspace) }
    obtain ⟨tt,ft⟩ := ih u ((shape.after p).after app) fa nextReads ((same _ (Or.inl rfl)).le.trans unit)
      ((same _ (Or.inr rfl)).le.trans zero) (((word app v).trans (word p l)).le.trans hw) tailSpace
    simp only [correctionAppendC,seq_time,seq_out,List.length_cons,Nat.succ_mul]
    refine ⟨(Nat.add_le_add tc (Nat.add_le_add appTime tt)).trans_eq ?_,ft⟩
    dsimp only [correctionStepClock,R]
    ac_rfl

/-- Capacity reserved for the indexed input arrays, both unary counters and the
automorphism queue in the full correction pass. -/
noncomputable def correctionSpace (D : Dims) : ℕ :=
  let R := D.N*D.K
  D.mb*D.K*R + (setting D).E.W*(setting D).τ*R + nPI D*R + 2*(D.K*R) + D.K + 2*D.N

private theorem hasRoom (D : Dims) (m : ℕ) : correctionRoom D (m + correctionSpace D) := by
  unfold correctionRoom correctionSpace
  dsimp only
  exact ⟨by omega,by omega,by omega,by omega,by omega,by omega⟩

private noncomputable def readSpace (D : Dims) (v : Bounds) :=
  1 + v (tR 16) + v (tR 17) + v (tR 9) + correctionSpace D

/-- The clock and exit capacity for the full enumeration at the actual submitted
KeyGen entry. No hypotheses about the lengths of intermediate coordinate stores are required. -/
theorem key_correction_pass (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let n := t+1
    let b := address S
    let D := dimensions b n
    let v := correctionEntry D n (boxBits b n) (keyCandidateInput S hS t)
    let U := readSpace D v
    let M := supB v + U
    time (correctionAppendC D Enum.list) v ≤ nPI D*correctionStepClock D M U +
      (compile .nop).flat.tbC*(M+1) ∧ fits (out (correctionAppendC D Enum.list) v) M := by
  intro n b D v U M
  let input := keyCandidateInput S hS t
  have temps := correction_entry_templates D n (boxBits b n) input []
  have hw : v 37 ≤ D.N*D.K := by
    simp only [v,correctionEntry,word]
    exact (key_candidate_word S hS t).le
  have empty : v (tR 18) = 0 := by
    let prior := out (.cp 17 rDq) (out (keyDigitsC D n) (out (candidateC D (boxBits b n)) input))
    exact clear_output prior
  have lim : U ≤ M := Nat.le_add_left ..
  have small : correctionRoom D U := hasRoom D _
  have room : correctionRoom D M := ⟨small.1.trans lim,small.2.1.trans lim,
    small.2.2.1.trans lim,small.2.2.2.1.trans lim,small.2.2.2.2.1.trans lim,small.2.2.2.2.2.trans lim⟩
  have workspace : v tX0 ≤ 0 :=
    (compile_workspace_le (.clr 18) _).trans ((compile_workspace_le (.cp 17 rDq) _).trans
      ((compile_workspace_le (keyDigitsC D n) _).trans ((compile_workspace_le (candidateC D (boxBits b n)) _).trans
        (key_candidate_workspace S hS t))))
  have ringSize : D.N*D.K ≤ U :=
    (Nat.le_mul_of_pos_left _ D.K_pos).trans ((Nat.le_mul_of_pos_left _ (by decide : 0 < 2)).trans small.2.2.2.1)
  have reads : CorrectionReads D v U := ⟨by dsimp only [U,readSpace]; omega,small,ringSize,
    by intro r hr; rcases hr with rfl|rfl|rfl <;> dsimp only [U,readSpace] <;> omega, by omega⟩
  have entryShape : CorrectionTemplates D input := key_candidate_dimension S hS t
  have shape := ((((entryShape.after (candidateC D (boxBits b n))).after (keyDigitsC D n)).after
    (.cp 17 rDq)).after (.clr 18))
  apply correction_pass_clock D Enum.list M U v shape (fun i => (le_supB v i).trans (Nat.le_add_right ..))
    room lim reads temps.1.le temps.2 hw
  rw [empty,Nat.zero_add]
  exact room.2.2.1

theorem correction_space_upper (b : ℕ) : PolyCost (fun n => correctionSpace (dimensions b n)) 10 := by
  let D := dimensions b
  have hn : PolyCost (fun n => (D n).N) 2 := by
    unfold PolyCost
    exact ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := by
    unfold PolyCost
    exact ⟨b+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun n => (D n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  have hm : PolyCost (fun n => (D n).mb) 4 :=
    ((PolyCost.const 3).mul (hn.mul hk)).add ((PolyCost.const 408).mul hu)
  let w := PolyCost.const (2^b)
  have hR := hn.mul hk
  exact (((((((hm.mul hk).mul hR).add ((w.mul hk).mul hR)).add ((key_coordinate_upper b).mul hR)).add
    ((PolyCost.const 2).mul (hk.mul hR))).add hk).add ((PolyCost.const 2).mul hn))

attribute [local irreducible] PolyCost

private theorem step_clock_upper (b : ℕ) (cap stream : ℕ → ℕ) (hc : PolyCost cap 11) (hs : PolyCost stream 10) :
    PolyCost (fun t => correctionStepClock (dimensions b (t+1)) (cap t) (stream t)) 22 := by
  let D t := dimensions b (t+1)
  have hn₀ : PolyCost (fun n => (dimensions b n).N) 2 := by
    unfold PolyCost
    exact ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := by
    unfold PolyCost
    exact ⟨b+16,fun n => by simp [unitSize]⟩
  have hn : PolyCost (fun t => (D t).N) 2 := hn₀.succIndex
  have hk : PolyCost (fun t => (D t).K) 2 := ((PolyCost.const 1024).mul (hu.pow 2)).succIndex
  let k := PolyCost.const
  have hR := hn.mul hk
  have m := hc.add (k 1)
  have scan := ((k 2).mul hc).add (k 5)
  have addWord := (((k 4).mul hR).add (k 6)).mul scan
  have dot := correction_dot_budget_degree b cap hc
  have many := load_budget_degree cap stream _ hc hs hk
  have single := load_budget_degree cap stream _ hc hs ((k 1).weaken (by decide))
  have loads := many.add (many.add single)
  have count := ((((k 24).mul hk).add (k 1))).mul scan
  have exponent := ((((k 24).mul ((k 2).mul hn)).add (k 1))).mul scan
  have row := loads.add (count.add (exponent.add dot))
  exact (row.max ((k (1*gatherWeight+14)).mul (m.pow 2))).add addWord

/-- A degree-eleven bound at the single entry to the correction pass suffices for a
degree-26 clock and degree-eleven exit space for the actual KeyGen enumeration. -/
theorem key_correction_pass_upper (S : ℕ) (hS : 0 < S) :
    let b := address S
    let D t := dimensions b (t+1)
    let v t := correctionEntry (D t) (t+1) (boxBits b (t+1)) (keyCandidateInput S hS t)
    PolyCost (fun t => supB (v t)) 11 →
      PolyCost (fun t => time (correctionAppendC (D t) Enum.list) (v t)) 26 ∧
      PolyCost (fun t => supB (out (correctionAppendC (D t) Enum.list) (v t))) 11 := by
  intro b D v hv
  let U t := readSpace (D t) (v t)
  let M t := supB (v t)+U t
  have trap : PolyCost (fun t => v t (tR 16)) 10 := key_correction_trap_space S hS (fun _ => 0)
  have digits : PolyCost (fun t => v t (tR 17)) 6 := key_correction_digit_space S hS (fun _ => 0)
  have cand : PolyCost (fun t => v t (tR 9)) 8 := key_correction_candidate_space S hS (fun _ => 0)
  have hu : PolyCost U 10 := ((((PolyCost.const 1).add trap).add digits).add cand).add (correction_space_upper b).succIndex
  have hm : PolyCost M 11 := hv.add hu
  have h := key_correction_pass S hS
  have clocks := ((key_coordinate_upper b).succIndex.mul (step_clock_upper b M U hm hu)).add
    ((PolyCost.const (compile .nop).flat.tbC).mul (hm.add (PolyCost.const 1)))
  exact ⟨clocks.mono fun t => (h t).1,
    hm.mono fun t => Tape.Prog.supB_le_of (h t).2⟩

end AdvancedEncryption.ExpLUT.LayerFamily
