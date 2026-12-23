import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerSegmentLower
import SigabaNeoStd.Machines.Prog.FirstRoundLower

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address
open SigabaNeo SigabaNeo.Tape Tape.Prog Tape.RingVM AdvancedEncryption.PE.TapeBanks
open AdvancedEncryption.ExpLUT.Prog

set_option maxRecDepth 80000
set_option maxHeartbeats 3000000

private abbrev bank (j : Fin 247) := Fin.castAdd 105 j
private abbrev placed (c : Code) := first 105 (compile c).flat

/-- The external matrix determines the cost of a sweep. The other four tapes
bound the inner ring dimensions and the two outer matrix dimensions. -/
private def seed (j : Fin 352) : ℕ := if j = bank (tWd 183) then 12 else
  if j = bank tN ∨ j = bank tK ∨ j = bank (tWd 4) ∨ j = bank (tWd 8) then 3 else 0

private abbrev fits (n : ℕ) (l : Fin 352 → ℕ) := ∀ j, FirstRound.value n (seed j) ≤ l j
private abbrev witness := Code.seq (deintCall 120 122 123) (accCall 177 122 124)

private theorem accumulator_grade :
    26 ≤ (FirstRound.analyzeAt (bank (tWd 183)) (placed witness) seed).1 := by decide +kernel

private theorem witness_lower (n : ℕ) (hn : 1 ≤ n) (l : Fin 352 → ℕ) (h : fits n l) :
    n^25 ≤ (placed witness).timeBoundT l := by
  obtain ⟨d,eq⟩ := Nat.exists_eq_add_of_le accumulator_grade
  have hi := (FirstRound.soundAt (bank (tWd 183)) hn (placed witness) seed l h).1
  rw [eq,show 26+d = (25+d)+1 by omega] at hi
  change n^(25+d) ≤ _ at hi
  exact (Nat.pow_le_pow_right hn (by omega : 25 ≤ 25+d)).trans hi

def accumulatorTemplates : List (Fin 247) :=
  [tWd 183,tN,tK,tNK,tOn,tWd 0,tWd 1,tWd 2,tWd 4,tWd 6,tWd 8,tWd 9,tWd 56,tWd 5,tWd 12,tWd 17,tWd 18,tWd 74]

private abbrev refs := tWd 76 :: accumulatorTemplates

private def Keeps (p : Tape.Prog 352) := ∀ r ∈ refs, ∀ l, p.lenBoundT l (bank r) = l (bank r)

private theorem seq_keeps {p q : Tape.Prog 352} (hp : Keeps p) (hq : Keeps q) : Keeps (p.seq q) :=
  fun r hr l => (hq r hr _).trans (hp r hr l)

private theorem checked {p : Tape.Prog 352}
    (h : refs.all (fun r => p.widthSource (bank r) == some (bank r)) = true) : Keeps p :=
  fun r hr l => widthSource_sound p l _ _ (beq_iff_eq.mp (List.all_eq_true.mp h r hr))

local macro "fixed_keeps" : tactic => `(tactic| exact checked (by decide +kernel))

private theorem keep_read (a b c d : Fin 200)
    (cp : Keeps (placed (.cp d a))) (drop : Keeps (placed (.drop d b)))
    (last : Keeps (placed (ofList [.cp c b,.mv c d b]))) (i : ℕ) :
    Keeps (placed (segC a b c d i)) := by
  have ds : ∀ j, Keeps (placed (dropsC d b j)) := by
    intro j
    induction j with
    | zero => change Keeps (placed .nop); fixed_keeps
    | succ j ih => exact seq_keeps ih drop
  exact seq_keeps cp (seq_keeps (ds i) last)

private theorem fits_after {n} {p : Tape.Prog 352} (h : Keeps p) (l : Fin 352 → ℕ)
    (f : fits n l) : fits n (p.lenBoundT l) := by
  intro j
  unfold seed
  split
  · rename_i eq; subst j; exact (f _).trans (h (tWd 183) (by decide) l).ge
  · split
    · rename_i eq
      rcases eq with rfl | rfl | rfl | rfl
      all_goals first | exact (f _).trans (h tN (by decide) l).ge | exact (f _).trans (h tK (by decide) l).ge | exact (f _).trans (h (tWd 4) (by decide) l).ge | exact (f _).trans (h (tWd 8) (by decide) l).ge
    · exact Nat.zero_le _

/-- Tape bounds after the first indexed read in multiplication layer i.
The deinterleave and first accumulator calls start at this store. -/
noncomputable def accumulatorInput (S : ℕ) (hS : 0 < S) (t i : ℕ) :=
  (placed (segC 62 77 120 121 i)).lenBoundT
    ((traverse (dimensions (address S) (t+1)) (address S) t i).lenBoundT
      ((front S t).lenBoundT (frontInput S hS t)))

private theorem read_keeps (i : ℕ) : Keeps (placed (segC 62 77 120 121 i)) :=
  keep_read _ _ _ _ (checked (by decide +kernel)) (checked (by decide +kernel))
    (checked (by decide +kernel)) i

private theorem mul_lower (n : ℕ) (hn : 1 ≤ n) (i : ℕ) (l : Fin 352 → ℕ) (f : fits n l) :
    n^25 ≤ (placed (mulC i)).timeBoundT l := by
  let p := placed (segC 62 77 120 121 i)
  have k : Keeps p := read_keeps i
  have h := witness_lower n hn _ (fits_after k l f)
  have include_pair (x y z a : Tape.Prog 352) (v : Fin 352 → ℕ) :
      (y.seq z).timeBoundT (x.lenBoundT v) ≤ (x.seq (y.seq (z.seq a))).timeBoundT v := by
    simp only [timeBoundT_seq]; omega
  exact h.trans (include_pair p _ _ _ l)

private theorem mul_keeps (i : ℕ) : Keeps (placed (mulC i)) := by
  unfold mulC
  repeat' first | fixed_keeps | apply seq_keeps (keep_read _ _ _ _ (checked (by decide +kernel))
    (checked (by decide +kernel)) (checked (by decide +kernel)) i) | apply seq_keeps

private theorem put_keeps (w : List Bool) : Keeps (first 105 (Tape.Prog.putW (tWd 20) w)) := by
  induction w with
  | nil => fixed_keeps
  | cons x xs ih =>
    apply seq_keeps ih
    cases x <;> fixed_keeps

private theorem round_keeps : Keeps (placed roundC) := by
  unfold roundC
  repeat' first | apply seq_keeps (checked (by decide +kernel)) | fixed_keeps

private theorem product_keeps (D : Dims) (j : ℕ) : Keeps (first 105 (productAddress D j)) := by
  have rounds' (k : ℕ) : Keeps (first 105 (rounds D j k)) := by
    induction k with
    | zero => simp only [rounds]; fixed_keeps
    | succ k ih =>
      refine seq_keeps ih (seq_keeps (checked (by decide +kernel)) ?_)
      unfold addressRound
      split
      · exact seq_keeps (put_keeps _) round_keeps
      · fixed_keeps
  exact seq_keeps (checked (by decide +kernel)) (seq_keeps (checked (by decide +kernel)) (rounds' _))

private theorem accumulate_keeps : Keeps (placed accumulate) := by
  unfold accumulate
  repeat' first | apply seq_keeps (checked (by decide +kernel)) | fixed_keeps

private theorem layer_keeps (D : Dims) (bits t i : ℕ) : Keeps (layer D bits t i) := by
  have add (j : ℕ) : Keeps (addAddress D bits t i j) := by
    refine seq_keeps (product_keeps D j) (seq_keeps (checked (by decide +kernel))
      (seq_keeps ?_ (seq_keeps (checked (by decide +kernel)) accumulate_keeps)))
    intro r _ l
    have pr := Tape.Prog.preserves_map_of_not_mem (u := Fin.natAdd 247)
      (t := bank r) (fun k eq => by have h := congrArg Fin.val eq; simp [bank] at h; omega)
      (coefficientProgram D bits t i j)
    exact Tape.Prog.lenBoundT_of_preserves _ _ pr l
  have sums (j : ℕ) : Keeps (addressSum D bits t i j) := by
    induction j with
    | zero => simp only [addressSum]; fixed_keeps
    | succ j ih => exact seq_keeps ih (add j)
  exact seq_keeps (seq_keeps (mul_keeps i) (checked (by decide +kernel)))
    (seq_keeps (sums _) (checked (by decide +kernel)))

private theorem traverse_keeps (D : Dims) (bits t k : ℕ) : Keeps (traverse D bits t k) := by
  induction k with
  | zero => simp only [traverse]; fixed_keeps
  | succ k ih => exact seq_keeps ih (layer_keeps D bits t k)

theorem multiply_input_template (S : ℕ) (hS : 0 < S) (t i : ℕ) (r : Fin 247)
    (hr : r ∈ accumulatorTemplates) :
    let D := dimensions (address S) (t+1)
    let l := (traverse D (address S) t i).lenBoundT ((front S t).lenBoundT (frontInput S hS t))
    l (bank r) = (encO D.N D.K (fun _ => []) (templates D (t+1)) r).length := by
  intro D l
  have data : ∀ r ∈ accumulatorTemplates, r ∈ initialized ∧ (compile splitFields).flat.preservesB r = true := by decide +kernel
  exact ((traverse_keeps D (address S) t i) r (List.mem_cons_of_mem _ hr) _).trans
    (front_template_length S t _ _ (data r hr).1 (preserves_of_preservesB (data r hr).2))

private theorem split_counter (l : Fin 352 → ℕ) :
    (placed splitFields).lenBoundT l (bank (tWd 76)) = l (bank (tWd 188)) :=
  widthSource_sound _ _ _ _ (by decide +kernel)

private theorem installed_counter (D : Dims) (n : ℕ) (l : Fin 352 → ℕ) :
    let store := encO D.N D.K (fun _ => []) (templates D n)
    (first 105 (setTapes store initialized)).lenBoundT l (bank (tWd 188)) = 4*D.K := by
  intro store
  let e : Fin 247 ↪ Fin 352 := ⟨Fin.castAdd 105,Fin.castAdd_injective ..⟩
  rw [show (first 105 (setTapes store initialized)).lenBoundT l (bank (tWd 188)) = _ from
    lenBoundT_map_apply e (setTapes store initialized) l (tWd 188),setTapes_lengths]
  simp only [ite_eq_left (by decide +kernel : tWd 188 ∈ initialized)]
  exact List.length_replicate ..

private theorem seq_store (p q : Tape.Prog 352) (l : Fin 352 → ℕ) :
    (p.seq q).lenBoundT l = q.lenBoundT (p.lenBoundT l) := rfl

private theorem front_counter (S t : ℕ) (l : Fin 352 → ℕ) :
    (front S t).lenBoundT l (bank (tWd 76)) = 4*(dimensions (address S) (t+1)).K := by
  rw [front,seq_store,seq_store]
  exact (split_counter ((decTemplates S t).lenBoundT (parseD.lenBoundT l))).trans
    (installed_counter (dimensions (address S) (t+1)) (t+1) (parseD.lenBoundT l))

/-- The splitter replaces the serialized-key length with the 4K matrix-row counter. -/
theorem multiply_row_counter (S : ℕ) (hS : 0 < S) (t i : ℕ) :
    let D := dimensions (address S) (t+1)
    let l := (traverse D (address S) t i).lenBoundT ((front S t).lenBoundT (frontInput S hS t))
    l (bank (tWd 76)) = 4*D.K :=
  ((traverse_keeps _ _ _ i) (tWd 76) (by decide) _).trans (front_counter S t (frontInput S hS t))

theorem accumulator_input_layout (S : ℕ) (hS : 0 < S) (t i : ℕ) :
    let D := dimensions (address S) (t+1)
    let l := accumulatorInput S hS t i
    l (bank tN) = D.N ∧ l (bank tK) = D.K ∧ l (bank tNK) = D.N*D.K ∧
    (t+1)^11 ≤ l (bank (tWd 183)) ∧ (t+1)^2 ≤ l (bank (tWd 4)) ∧ (t+1)^2 ≤ l (bank (tWd 8)) := by
  intro D l
  let v := (front S t).lenBoundT (frontInput S hS t)
  have h (r : Fin 247) (hr : r ∈ refs) : l (bank r) = v (bank r) :=
    ((read_keeps i) r hr _).trans ((traverse_keeps D (address S) t i) r hr _)
  have ht (r : Fin 247) (hr : r ∈ refs) (hm : r ∈ initialized)
      (hp : (compile splitFields).flat.Preserves r) :
      l (bank r) = (encO D.N D.K (fun _ => []) (templates D (t+1)) r).length :=
    (h r hr).trans (front_template_length S t _ _ hm hp)
  refine ⟨?_,?_,?_,(matrix_tape_floor S t _).trans_eq (h _ (by decide)).symm,?_,?_⟩
  all_goals rw [ht _ (by decide) (by decide +kernel) (Tape.Prog.preserves_of_preservesB (by decide +kernel))]
  · rw [encO_tN,List.length_replicate]
  · rw [encO_tK,List.length_replicate]
  · rw [encO_tNK,List.length_replicate]
  · rw [encO_tWd]; change _ ≤ (List.replicate D.K false).length
    exact ((Nat.le_succ _).trans (dimension_floors S hS (t+1)).2).trans_eq (List.length_replicate ..).symm
  · rw [encO_tWd]; change _ ≤ (List.replicate (2*D.K) false).length
    rw [List.length_replicate]
    exact ((Nat.le_succ _).trans (dimension_floors S hS (t+1)).2).trans (Nat.le_mul_of_pos_left _ (by decide))

theorem accumulator_input_capacity (S : ℕ) (hS : 0 < S) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t+1) :
    PolyCost (fun t => supB (accumulatorInput S hS t (idx t))) 11 :=
  (traversal_space_upper S hS idx hi).mono fun t =>
    supB_le_of (Tape.Sym.lenBoundT_le_const _ (Tape.Prog.NoGrow.map _ (noGrow_flat_compile _)) (le_supB _))

private theorem traversal_lower (D : Dims) (bits t n : ℕ) (hn : 1 ≤ n) (l : Fin 352 → ℕ)
    (f : fits n l) (k : ℕ) : k*n^25 ≤ (traverse D bits t k).timeBoundT l ∧
      fits n ((traverse D bits t k).lenBoundT l) := by
  induction k with
  | zero => simp only [traverse,Nat.zero_mul]; exact ⟨Nat.zero_le _,fits_after (checked (by decide +kernel)) l f⟩
  | succ k ih =>
    obtain ⟨cost,fit⟩ := ih
    have mul := mul_lower n hn k _ fit
    rw [Nat.succ_mul]
    exact ⟨Nat.add_le_add cost ((mul.trans (Nat.le_add_right ..)).trans (Nat.le_add_right ..)),
      fits_after (layer_keeps D bits t k) _ fit⟩

private theorem front_fits (S : ℕ) (hS : 0 < S) (t : ℕ) (l : Fin 352 → ℕ) :
    fits (t+1) ((front S t).lenBoundT l) := by
  let D := dimensions (address S) (t+1)
  obtain ⟨hn,hk⟩ := dimension_floors S hS (t+1)
  have n : (t+1)^2 ≤ D.N := hn
  have k : (t+1)^2 ≤ D.K := (Nat.le_succ _).trans hk
  have height (r : Fin 247) (mem : r ∈ initialized) (keep : (compile splitFields).flat.Preserves r) :
      (front S t).lenBoundT l (bank r) = ((encO D.N D.K (fun _ => []) (templates D (t+1))) r).length :=
    front_template_length S t l r mem keep
  intro j
  unfold seed
  split
  · rename_i eq; subst j; exact matrix_tape_floor S t l
  · split
    · rename_i eq
      rcases eq with rfl | rfl | rfl | rfl
      all_goals rw [height _ (by decide +kernel) (Tape.Prog.preserves_of_preservesB (by decide +kernel))]
      · simpa only [FirstRound.value,encO_tN,List.length_replicate] using n
      · simpa only [FirstRound.value,encO_tK,List.length_replicate] using k
      · rw [encO_tWd]; change _ ≤ (List.replicate D.K false).length
        simpa only [FirstRound.value,List.length_replicate] using k
      · rw [encO_tWd]; change _ ≤ (List.replicate (2*D.K) false).length
        rw [List.length_replicate]; exact k.trans (Nat.le_mul_of_pos_left _ (by decide))
    · exact Nat.zero_le _

theorem multiply_clock_lower (S : ℕ) (hS : 0 < S) (t i : ℕ) :
    (t+1)^25 ≤ multiplyClocks S hS t i :=
  mul_lower _ (Nat.succ_pos t) i _ (fits_after (traverse_keeps _ _ _ i) _ (front_fits S hS t _))

/-- One full matrix accumulator in every layer contributes degree 26 per Dec call. -/
theorem decryption_accumulator_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^26 ≤ (machine S hS t).time := by
  let n := t+1
  have h := (traversal_lower (dimensions (address S) n) (address S) t n
    (Nat.succ_pos t) _ (front_fits S hS t (frontInput S hS t)) n).1
  exact (pow_succ' n 25).le.trans (h.trans ((Nat.le_add_right _ (decryptionRemainder S hS t)).trans_eq
    (decryption_clock_split S hS t).symm))

theorem charged_decryption_accumulator_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^27 ≤ (t+1)*(machine S hS t).time :=
  (pow_succ' (t+1) 26).le.trans (Nat.mul_le_mul_left _ (decryption_accumulator_lower S hS t))

end AdvancedEncryption.ExpLUT.LayerFamily.Address
