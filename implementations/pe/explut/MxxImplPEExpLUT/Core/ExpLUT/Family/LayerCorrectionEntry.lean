import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyReadTapes
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyCandidateEntry
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCorrectionArithmetic

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

set_option maxHeartbeats 900000
set_option maxRecDepth 10000

private abbrev Bounds := Fin 105 → ℕ
private abbrev out (p : Code) := (compile p).lenBoundT
private abbrev time (p : Code) := (compile p).timeBoundT

private theorem kept (p : Code) (r : Fin 64) (h : p.writes r = false) (l : Bounds) :
    out p l (tR r) = l (tR r) :=
  XProg.lenBoundT_of_preserves _ _ (preserves_compile p r h) l

/-- The entry store of the first correction coordinate in candidateTryC, starting
at the input to the candidate decoder. -/
noncomputable def correctionEntry (D : Dims) (layers bits : ℕ) (l : Bounds) :=
  out (.clr 18) (out (.cp 17 rDq) (out (keyDigitsC D layers) (out (candidateC D bits) l)))

/-- Carry the actual compiler length bounds through a prefix of correction coordinates. -/
noncomputable def correctionPrefix (D : Dims) (qs : List (PIdxD D)) (l : Bounds) :=
  qs.foldl (fun v q => out (.app 18 rIa) (out (correctionCoordC D q) v)) l

private theorem prefix_templates (D : Dims) (qs : List (PIdxD D)) (l : Bounds)
    (r : Fin 64) (hr : r = rB1 ∨ r = rZ) : correctionPrefix D qs l (tR r) = l (tR r) := by
  induction qs generalizing l with
  | nil => rfl
  | cons q qs ih =>
    change correctionPrefix D qs _ _ = _
    exact (ih _).trans ((kept (.app 18 rIa) r (by rcases hr with rfl|rfl <;> decide) _).trans
      (kept (correctionCoordC D q) r (correctionCoordC_frame D q r (by tauto)) l))

private theorem single_load (D : Dims) (j : ℕ) (v : Bounds) :
    out (loadFamilyC D.N D.K 9 rIa [j]) v (tR rIa) ≤ v (tR rZ) := by
  simpa only [List.length_singleton,Nat.one_mul] using
    load_output_length D.N D.K 9 rIa (by decide) [j] v

private theorem seq_out (p q : Code) (v : Bounds) : out (.seq p q) v = out q (out p v) := rfl

section
attribute [local irreducible] MVM.compile XProg.lenBoundT loadFamilyC

/-- Every correction coordinate, including the inner product branch, contributes at
most one word to the output queue under the compiler's length semantics. -/
theorem correction_coordinate_width (D : Dims) (q : PIdxD D) (l : Bounds) (R : ℕ)
    (hz : l (tR rZ) ≤ R) (hw : l 37 ≤ R) : out (correctionCoordC D q) l (tR rIa) ≤ R := by
  classical
  rcases q with ⟨i,row⟩ | q
  · let ts := (Enum.list (α := Fin D.K)).map fun c => Enum.index (row,c)
    let zs := (Enum.list (α := Fin (setting D).τ)).map fun c => Enum.index (i,c)
    let rows := Code.seq (loadFamilyC D.N D.K 16 rQa ts) (loadFamilyC D.N D.K 17 rQb zs)
    let v := out rows l
    let u := out (correctionLoadC D i row) l
    let counters := Code.seq (natC rQc rB1 D.K) (natC rQk rB1 (rowExponent D i.val))
    let x := out counters u
    have z : v (tR rZ) = l (tR rZ) := kept rows rZ (by
      simp only [rows,Code.writes,loadFamilyC_frame _ _ _ _ _ _ (by decide : rZ ≠ 0)
        (by decide : rZ ≠ 1) (by decide : rZ ≠ 2) (by decide : rZ ≠ 3) (by decide : rZ ≠ 4)
        (by decide : rZ ≠ rQa),loadFamilyC_frame _ _ _ _ _ _ (by decide : rZ ≠ 0)
        (by decide : rZ ≠ 1) (by decide : rZ ≠ 2) (by decide : rZ ≠ 3) (by decide : rZ ≠ 4)
        (by decide : rZ ≠ rQb),Bool.or_self]) _
    let coord : PIdxD D := .inl (i,row)
    let a := loadFamilyC D.N D.K 16 rQa ts
    let b := loadFamilyC D.N D.K 17 rQb zs
    let c := loadFamilyC D.N D.K 9 rIa [Enum.index coord]
    have load : correctionLoadC D i row = .seq a (.seq b c) := by
      unfold correctionLoadC a b c ts zs coord
      congr 8
    have eqv : v = out b (out a l) := seq_out a b l
    have equ : u = out c v := by simp only [u,load,seq_out,eqv]
    have acc : u (tR rIa) ≤ R := by
      rw [equ]
      exact (single_load D (Enum.index coord) v).trans (z.le.trans hz)
    have saved : x (tR rIa) = u (tR rIa) := kept counters rIa (by
      simp [counters,Code.writes,natC_writes _ _ _ _ (by decide : rIa ≠ rQc),
        natC_writes _ _ _ _ (by decide : rIa ≠ rQk)]) _
    have bits (p : Code) (v : Bounds) : out p v 37 = v 37 :=
      XProg.lenBoundT_of_preserves _ _ (compile_preserves_word p) v
    change out (correctionInlC D i row) l _ ≤ _
    simp only [correctionInlC,seq_out]
    have ex : x = out (natC rQk rB1 (rowExponent D i.val)) (out (natC rQc rB1 D.K) u) := seq_out _ _ _
    have result := correction_aut_dot_width x R (saved.le.trans acc)
      ((bits counters u).le.trans ((bits (correctionLoadC D i row) l).le.trans hw))
    simpa only [ex,u] using result
  · unfold correctionCoordC
    apply (single_load D _ l).trans hz

end

/-- Register 18 accumulates at most one ring word per processed coordinate,
including when a correction performs a counted automorphism or inner product. -/
theorem correction_prefix_output (D : Dims) (qs : List (PIdxD D)) (l : Bounds) (R : ℕ)
    (hz : l (tR rZ) ≤ R) (hw : l 37 ≤ R) :
    correctionPrefix D qs l (tR 18) ≤ l (tR 18) + qs.length*R := by
  induction qs generalizing l with
  | nil => simp [correctionPrefix]
  | cons q qs ih =>
    let p := correctionCoordC D q
    let v := out p l
    let u := out (.app 18 rIa) v
    have word := correction_coordinate_width D q l R hz hw
    have same : v (tR 18) = l (tR 18) := kept p 18 (correctionCoordC_frame D q 18 (by tauto)) _
    let M := supB v + (v (tR 18) + v (tR rIa))
    have fit i : v i ≤ M := (le_supB v i).trans (Nat.le_add_right ..)
    have append := (append_register_clock 18 rIa v fit (Nat.le_add_left ..)).2.2
    have len : u (tR 18) ≤ l (tR 18)+R := append.trans (Nat.add_le_add same.le word)
    have uz : u (tR rZ) = l (tR rZ) := (kept (.app 18 rIa) _ (by rfl) _).trans
      (kept p _ (correctionCoordC_frame D q rZ (by tauto)) _)
    have uw : u 37 = l 37 := XProg.lenBoundT_of_preserves _ _
      (compile_preserves_word (.seq p (.app 18 rIa))) _
    apply (ih u (uz.le.trans hz) (uw.le.trans hw)).trans
    rw [List.length_cons,Nat.succ_mul]
    omega

/-- At every correction coordinate the unit occupies one bit and the zero-ring template
fits NK bits. These facts hold for every input tape bound and every executed prefix. -/
theorem correction_entry_templates (D : Dims) (layers bits : ℕ) (l : Bounds) (qs : List (PIdxD D)) :
    let v := correctionPrefix D qs (correctionEntry D layers bits l)
    v (tR rB1) = 1 ∧ v (tR rZ) ≤ D.N*D.K := by
  let ops := candidateInitOps D bits
  let u := out (candidateInitC D bits) l
  have init : u = out (templateOpsC ops) (out keyInitBits l) := rfl
  have hunit : u (tR rB1) = 1 := by
    rw [init,kept _ _ (templateOpsC_frame rB1 ops (by
      intro op h; simp only [ops,candidateInitOps,List.mem_cons,List.not_mem_nil,or_false] at h
      rcases h with rfl|rfl|rfl|rfl|rfl|rfl <;> dsimp only [Prod.fst] <;> decide))]
    exact key_init_unit l
  have hz := (key_candidate_templates D bits l).2.2 rZ (D.N*D.K) (by simp [candidateInitOps])
  have same (r : Fin 64) (hr : r = rB1 ∨ r = rZ) :
      correctionPrefix D qs (correctionEntry D layers bits l) (tR r) = u (tR r) := by
    rw [prefix_templates _ _ _ _ hr]
    unfold correctionEntry
    rw [kept (.clr 18) r (by rcases hr with rfl|rfl <;> decide),
      kept (.cp 17 rDq) r (by rcases hr with rfl|rfl <;> decide),
      kept _ r (keyDigitsC_frame D layers r (by tauto))]
    exact kept (.seq decQC (.cp 9 rDq)) r (by rcases hr with rfl|rfl <;> decide) u
  exact ⟨(same _ (Or.inl rfl)).trans hunit,(same _ (Or.inr rfl)).le.trans hz⟩

/-- For the submitted parameters the accumulated correction tape has degree at most
eight after any prefix, including the complete correction enumeration. -/
theorem key_correction_output_upper (S : ℕ) (hS : 0 < S) (count : ℕ → ℕ) :
    PolyCost (fun t => let n := t+1; let D := dimensions (address S) n
      correctionPrefix D (Enum.list.take (count t))
        (correctionEntry D n (boxBits (address S) n) (keyCandidateInput S hS t)) (tR 18)) 8 := by
  let b := address S
  have hn : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun n => (dimensions b n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  apply ((key_coordinate_upper b).mul (hn.mul hk)).succIndex.mono
  intro t
  let D := dimensions b (t+1)
  let input := keyCandidateInput S hS t
  let v := correctionEntry D (t+1) (boxBits b (t+1)) input
  let R := D.N*D.K
  let qs := (Enum.list (α := PIdxD D)).take (count t)
  have hz : v (tR rZ) ≤ R := (correction_entry_templates D (t+1) (boxBits b (t+1)) input []).2
  have keep (p : Code) (l : Bounds) : out p l 37 = l 37 :=
    XProg.lenBoundT_of_preserves _ _ (compile_preserves_word p) l
  have hw : v 37 ≤ R := by
    simp only [v,correctionEntry,keep]
    exact (key_candidate_word S hS t).le
  have zero : v (tR 18) = 0 := by
    let prior := out (.cp 17 rDq) (out (keyDigitsC D (t+1)) (out (candidateC D (boxBits b (t+1))) input))
    change Function.update prior (tR 18) 0 (tR 18) = 0
    exact Function.update_self ..
  have size : qs.length ≤ nPI D := by simp [qs,nPI]
  have h := correction_prefix_output D qs v R hz hw
  rw [zero,Nat.zero_add] at h
  exact h.trans (Nat.mul_le_mul_right _ size)

/-- Splitting the coordinate list recovers exactly the tape bounds used by the
compiled suffix. The prefix charge counts both computation and appending the result. -/
theorem correction_prefix_clock (D : Dims) (pre suffix : List (PIdxD D)) (l : Bounds) :
    ∃ charge, time (correctionAppendC D (pre ++ suffix)) l =
      charge + time (correctionAppendC D suffix) (correctionPrefix D pre l) := by
  induction pre generalizing l with
  | nil => exact ⟨0,(Nat.zero_add _).symm⟩
  | cons q qs ih =>
    let v := out (correctionCoordC D q) l
    obtain ⟨charge,h⟩ := ih (out (.app 18 rIa) v)
    refine ⟨time (correctionCoordC D q) l + time (.app 18 rIa) v + charge,?_⟩
    change _ + (_ + time (correctionAppendC D (qs ++ suffix)) _) = _
    rw [h]; simp only [Nat.add_assoc]; rfl

/-- Length bounds at the trapdoor coordinate (i,r), in enumeration order. For
every positive index this starts at the candidate input of the submitted KeyGen. -/
noncomputable def keyCorrectionReadEntry (S : ℕ) (hS : 0 < S) (n : ℕ)
    (i : Fin (2^address S)) (r : Wb (dimensions (address S) n)) : Bounds :=
  let D := dimensions (address S) n
  let q : PIdxD D := .inl (i,r)
  correctionPrefix D (Enum.list.take (Enum.index q))
    (correctionEntry D n (boxBits (address S) n) (keyCandidateInput S hS (n-1)))

/-- The remaining space obligation for charging all three gathers only concerns
active tapes. Array lengths, unit width and zero width are discharged for the actual program. -/
theorem key_correction_reads_upper (S : ℕ) (hS : 0 < S) (cap : ℕ → ℕ)
    (hc : PolyCost cap 10)
    (fit : ∀ n i r j, correctionReadTape j → keyCorrectionReadEntry S hS n i r j ≤ cap n) :
    PolyCost (fun t => ∑ i : Fin (2^address S), ∑ r : Wb (dimensions (address S) (t+1)),
      (compile (correctionLoadC (dimensions (address S) (t+1)) i r)).timeBoundT
        (keyCorrectionReadEntry S hS (t+1) i r)) 26 := by
  have h n i r := correction_entry_templates (dimensions (address S) n) n (boxBits (address S) n)
    (keyCandidateInput S hS (n-1))
    (Enum.list.take (Enum.index (.inl (i,r) : PIdxD (dimensions (address S) n))))
  exact (correction_active_reads_upper (address S) cap hc (keyCorrectionReadEntry S hS) fit
    (fun n i r => (h n i r).1.le) (fun n i r => (h n i r).2)).succIndex

end AdvancedEncryption.ExpLUT.LayerFamily
