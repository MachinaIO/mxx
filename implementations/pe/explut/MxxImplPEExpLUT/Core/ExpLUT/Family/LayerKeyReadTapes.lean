import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyFetchClock

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

/-- Physical tapes used by the compiled trapdoor-row loader. -/
def rowTape (j : Fin 105) : Prop :=
  j.val < 41 ∨ j = tR 0 ∨ j = tR 1 ∨ j = tR 2 ∨ j = tR 3 ∨ j = tR 4 ∨
    j = tR 16 ∨ j = tR rQa ∨ j = tR rB1 ∨ j = tR rZ

instance (j : Fin 105) : Decidable (rowTape j) := by unfold rowTape; infer_instance

private abbrev scopedTo (s : Fin k → Prop) : XProg k → Prop
  | .frame e _ => ∀ i, s (e i)
  | .seq p q => scopedTo s p ∧ scopedTo s q
  | _ => False

private def decideScope {s : Fin k → Prop} [DecidablePred s] : (p : XProg k) → Decidable (scopedTo s p)
  | .frame e _ => inferInstanceAs (Decidable (∀ i, s (e i)))
  | .seq p q =>
    letI := decideScope (s := s) p
    letI := decideScope (s := s) q
    inferInstanceAs (Decidable (scopedTo s p ∧ scopedTo s q))
  | .prog _ | .ifBlank .. | .ifBit .. | .loop .. => isFalse id

local instance {s : Fin k → Prop} [DecidablePred s] (p : XProg k) : Decidable (scopedTo s p) := decideScope p

private theorem scoped_congr {s : Fin k → Prop} {p : XProg k} (h : scopedTo s p)
    {l v : Fin k → ℕ} (eq : ∀ i, s i → l i = v i) :
    p.timeBoundT l = p.timeBoundT v ∧ ∀ i, s i → p.lenBoundT l i = p.lenBoundT v i := by
  induction p with
  | frame e p =>
    have inner : (fun i => l (e i)) = (fun i => v (e i)) := funext fun i => eq _ (h i)
    constructor
    · simp only [XProg.timeBoundT_frame,inner]
    · intro i hi
      change embedF e l _ i = embedF e v _ i
      unfold embedF
      rw [inner,eq i hi]
  | seq p q ih jh =>
    obtain ⟨a,b⟩ := ih h.1 eq
    obtain ⟨c,d⟩ := jh h.2 b
    exact ⟨congrArg₂ Nat.add a c,d⟩
  | _ => contradiction

private abbrev localCode (p : Code) := scopedTo rowTape (compile p)
private theorem scoped_offset : ∀ n, localCode (natC 2 rB1 n)
  | 0 => by rw [natC]; decide +kernel
  | n+1 => by
    rw [natC]
    refine ⟨⟨scoped_offset ((n+1)/2),?_⟩,?_⟩
    · decide +kernel
    · split <;> decide +kernel
  decreasing_by omega

private theorem scoped_fetch (N K j : ℕ) : localCode (fetchRingC N K j) :=
  ⟨scoped_offset _,by decide +kernel⟩

private theorem scoped_row (N K : ℕ) (js : List ℕ) : localCode (loadFamilyC N K 16 rQa js) := by
  have gathers : ∀ is : List ℕ, localCode (gatherAppendC N K is) := by
    intro is
    induction is with
    | nil => exact (by decide +kernel : localCode .nop)
    | cons j is ih => exact ⟨scoped_fetch N K j,by decide +kernel,ih⟩
  exact ⟨by decide +kernel,⟨by decide +kernel,gathers js⟩,by decide +kernel⟩

/-- The gather loop uses a single source, four work registers and the shared VM temporaries. -/
def gatherTape (j : Fin 105) : Prop :=
  j = tX0 ∨ j = 37 ∨ j = 39 ∨ j = 40 ∨ (41 ≤ j.val ∧ j.val ≤ 45) ∨ j = tR rB1 ∨ j = tR rZ

instance (j : Fin 105) : Decidable (gatherTape j) := by unfold gatherTape; infer_instance

private theorem literal_scoped : ∀ n, scopedTo gatherTape (compile (natC 2 rB1 n))
  | 0 => by rw [natC]; decide +kernel
  | n+1 => by
    rw [natC]
    refine ⟨⟨literal_scoped ((n+1)/2),?_⟩,?_⟩
    · decide +kernel
    · split <;> decide +kernel
  decreasing_by omega

private theorem gather_scope (N K : ℕ) (js : List ℕ) : scopedTo gatherTape (compile (gatherAppendC N K js)) := by
  induction js with
  | nil => exact (by decide +kernel : scopedTo gatherTape (compile .nop))
  | cons j js ih => exact ⟨⟨literal_scoped _,by decide +kernel⟩,by decide +kernel,ih⟩

theorem gather_suffix_project (N K : ℕ) (js : List ℕ) (v : Fin 105 → ℕ) :
    let p := compile (.seq (.app 4 3) (gatherAppendC N K js))
    p.timeBoundT v = p.timeBoundT (fun j => if gatherTape j then v j else 0) := by
  intro p
  have scope : scopedTo gatherTape p := ⟨by decide +kernel,gather_scope N K js⟩
  exact (scoped_congr scope (fun j hj => (ite_eq_left hj).symm)).1

/-- Physical tapes touched by any of the three gathers for a trapdoor coordinate. -/
def correctionReadTape (j : Fin 105) : Prop :=
  rowTape j ∨ j = tR 17 ∨ j = tR rQb ∨ j = tR 9 ∨ j = tR rIa

instance (j : Fin 105) : Decidable (correctionReadTape j) := by
  unfold correctionReadTape
  infer_instance

private theorem scope_mono {s v : Fin k → Prop} (h : ∀ j, s j → v j) (p : XProg k)
    (hp : scopedTo s p) : scopedTo v p := by
  induction p with
  | frame _ _ => exact fun i => h _ (hp i)
  | seq _ _ ih jh => exact ⟨ih h hp.1,jh h hp.2⟩
  | _ => contradiction

private theorem scoped_correction_load (D : Dims) (i : Fin (setting D).E.W) (r : Wb D) :
    scopedTo correctionReadTape (compile (correctionLoadC D i r)) := by
  let localP := fun p : Code => scopedTo correctionReadTape (compile p)
  have gather (js : List ℕ) : localP (gatherAppendC D.N D.K js) := by
    induction js with
    | nil => exact (by decide +kernel : scopedTo correctionReadTape (compile .nop))
    | cons j js ih =>
      refine ⟨scope_mono (fun _ h => Or.inl h) _ (scoped_fetch D.N D.K j),?_,ih⟩
      decide +kernel
  have load {src dst : Fin 64} (js : List ℕ) (cp : localP (.cp 0 src)) (save : localP (.cp dst 4)) :
      localP (loadFamilyC D.N D.K src dst js) := ⟨cp,⟨by decide +kernel,gather js⟩,save⟩
  refine ⟨load _ ?_ ?_,load _ ?_ ?_,load _ ?_ ?_⟩ <;> decide +kernel

/-- The aggregate bound for the complete three-gather loader only depends on its active
tapes. In particular, it permits the degree-eleven public key retained on register 14. -/
theorem correction_active_reads_upper (b : ℕ) (cap : ℕ → ℕ) (hc : PolyCost cap 10)
    (l : (n : ℕ) → Fin (2^b) → Wb (dimensions b n) → Fin 105 → ℕ)
    (hl : ∀ n i r j, correctionReadTape j → l n i r j ≤ cap n)
    (one : ∀ n i r, l n i r (tR rB1) ≤ 1)
    (word : ∀ n i r, l n i r (tR rZ) ≤ (dimensions b n).N*(dimensions b n).K) :
    PolyCost (fun n => ∑ i : Fin (2^b), ∑ r : Wb (dimensions b n),
      (compile (correctionLoadC (dimensions b n) i r)).timeBoundT (l n i r)) 26 := by
  let v n i r j := if correctionReadTape j then l n i r j else 0
  have fit n i r j : v n i r j ≤ cap n := by
    dsimp only [v]; split <;> first | apply hl; assumption | omega
  have hb : correctionReadTape (tR rB1) := by decide
  have hz : correctionReadTape (tR rZ) := by decide
  apply (correction_loads_upper b cap hc v fit
    (fun n i r => by simpa only [v,ite_eq_left hb] using one n i r)
    (fun n i r => by simpa only [v,ite_eq_left hz] using word n i r)).mono
  intro n
  refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun r _ => ?_
  exact (scoped_congr (scoped_correction_load (dimensions b n) i r)
    (fun j hj => (ite_eq_left (t := l n i r j) (e := 0) hj).symm)).1.le

/-- Changing the lengths of inactive tapes, including the retained MPK,
does not change the trapdoor-row clock. -/
theorem row_clock_project (N K : ℕ) (js : List ℕ) (l : Fin 105 → ℕ) :
    let v i := if rowTape i then l i else 0
    (compile (loadFamilyC N K 16 rQa js)).timeBoundT l =
      (compile (loadFamilyC N K 16 rQa js)).timeBoundT v :=
  (scoped_congr (scoped_row N K js) (fun _ hi => (ite_eq_left hi).symm)).1

open SigabaNeo.Encode in
/-- The combined read bound charges only the tapes accessed by the row loader. -/
theorem trapdoor_active_reads_upper (b : ℕ) (cap : ℕ → ℕ) (hc : PolyCost cap 10)
    (l : (n : ℕ) → Fin (2^b) → Wb (dimensions b n) → Fin 105 → ℕ)
    (hl : ∀ n i r j, rowTape j → l n i r j ≤ cap n)
    (one : ∀ n i r, l n i r (tR rB1) ≤ 1)
    (word : ∀ n i r, l n i r (tR rZ) ≤ (dimensions b n).N*(dimensions b n).K) :
    PolyCost (fun n => ∑ i : Fin (2^b), ∑ r : Wb (dimensions b n),
      let D := dimensions b n
      let js := (Enum.list (α := Fin D.K)).map fun c => Enum.index (r,c)
      (compile (loadFamilyC D.N D.K 16 rQa js)).timeBoundT (l n i r)) 26 := by
  let v n i r j := if rowTape j then l n i r j else 0
  have vbound n i r j : v n i r j ≤ cap n := by
    dsimp only [v]; split <;> first | apply hl; assumption | omega
  have hb : rowTape (tR rB1) := by decide
  have hz : rowTape (tR rZ) := by decide
  have bounds := trapdoor_reads_upper b cap hc v vbound
    (fun n i r => by simpa only [v,ite_eq_left hb] using one n i r)
    (fun n i r => by simpa only [v,ite_eq_left hz] using word n i r)
  apply bounds.mono
  intro n
  apply Finset.sum_le_sum
  intro i _
  apply Finset.sum_le_sum
  intro r _
  exact (row_clock_project _ _ _ _).le

end AdvancedEncryption.ExpLUT.LayerFamily
