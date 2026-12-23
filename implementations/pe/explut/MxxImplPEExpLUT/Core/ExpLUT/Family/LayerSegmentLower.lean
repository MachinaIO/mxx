import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerAddressClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerArithmeticLower
import SigabaNeoStd.Machines.Prog.LoopCostLower

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address
set_option maxHeartbeats 1600000
set_option maxRecDepth 12000
open AdvancedEncryption.ExpLUT.Prog
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM AdvancedEncryption.PE.TapeBanks

/-- A drop scans the external storage once per template cell. Tape `b` is
outside the temporary loop counter, so its width is present on the first scan. -/
private theorem scan_lower {k : ℕ} (x c w b : Fin k) (apart : b ≠ c) (l : Fin k → ℕ) :
    l w * l b ≤ (((Tape.Prog.cp c w).seq (.loop c (Tape.Prog.tl x))).seq (Tape.Prog.clr c)).timeBoundT l := by
  let v := Function.update l c (l w)
  have h := Tape.Prog.loop_entry_lower c (Tape.Prog.tl x) v
  have width : v c = l w := Function.update_self ..
  have peak : l b ≤ supB v := (Function.update_of_ne apart ..).symm.le.trans (le_supB v b)
  have scan : l b ≤ Tape.Prog.roundTimeT (Tape.Prog.tl x).timeBoundT c v := by
    unfold Tape.Prog.roundTimeT; omega
  rw [width] at h
  exact ((Nat.mul_le_mul_left _ scan).trans h).trans ((Nat.le_add_left ..).trans (Nat.le_add_right ..))

private abbrev wire (r : Fin 200) := Fin.castAdd 105 (tWd r)
private abbrev physical (p : Code) := first 105 (compile p).flat

private theorem drop_floor (l : Fin 352 → ℕ) :
    l (wire 10) * l (wire 183) ≤ (physical (.drop 121 10)).timeBoundT l :=
  scan_lower (wire 121) (Fin.castAdd 105 tX1) (wire 10) (wire 183) (by decide) l

private theorem preserved (p : Code) (r : Fin 200) (safe : r ∉ wr p) (l : Fin 352 → ℕ) :
    (physical p).lenBoundT l (wire r) = l (wire r) := by
  let e : Fin 247 ↪ Fin 352 := ⟨Fin.castAdd 105,Fin.castAdd_injective ..⟩
  exact (Tape.Prog.lenBoundT_map_apply e _ l _).trans
    (Tape.Prog.lenBoundT_of_preserves _ _ (XProg.preserves_flat _ _ (preserves_compile _ _ safe)) _)

private theorem drops_safe (r : Fin 200) (ne : r ≠ 121) (i : ℕ) : r ∉ wr (dropsC 121 10 i) := by
  induction i with
  | zero => simp [dropsC,wr]
  | succ i rest => simp [dropsC,wr,rest,ne]

theorem cipher_segment_drops_lower (i : ℕ) (l : Fin 352 → ℕ) :
    i * (l (wire 10)*l (wire 183)) ≤ (physical (dropsC 121 10 i)).timeBoundT l := by
  induction i with
  | zero => simp
  | succ i ih =>
    let p := dropsC 121 10 i
    have pull := drop_floor ((physical p).lenBoundT l)
    rw [preserved p 10 (drops_safe _ (by decide) i),preserved p 183 (drops_safe _ (by decide) i)] at pull
    exact (Nat.succ_mul ..).le.trans (Nat.add_le_add ih pull)

/-- The indexed ciphertext-family read inside each Mul performs this many
scans before the selected segment has even been copied to its destination. -/
theorem cipher_segment_clock_lower (i : ℕ) (l : Fin 352 → ℕ) :
    i * (l (wire 10)*l (wire 183)) ≤ (physical (segC 70 10 126 121 i)).timeBoundT l := by
  let p := Code.cp 121 70
  have scan := cipher_segment_drops_lower i ((physical p).lenBoundT l)
  rw [preserved p 10 (by decide),preserved p 183 (by decide)] at scan
  exact (scan.trans (Nat.le_add_right ..)).trans (Nat.le_add_left ..)

private def Protected (r : Fin 200) : Prop := r = 10 ∨ r = 183

private theorem keep_seg {r a b c d : Fin 200} (hd : r ≠ d) (hc : r ≠ c) (i : ℕ) :
    r ∉ wr (segC a b c d i) := by
  have h : r ∉ wr (dropsC d b i) := by
    induction i with
    | zero => simp [dropsC,wr]
    | succ i ih => simp [dropsC,wr,ih,hd]
  simp [segC,wr_ofList,wr,h,hd,hc]

private def beforeRead (i : ℕ) := ofList [segC 62 77 120 121 i, deintCall 120 122 123,
  accCall 177 122 124, accCall 177 123 125, joinC 124 125 160]

private theorem safe_before (r : Fin 200) (hr : Protected r) (i : ℕ) :
    r ∉ wr (beforeRead i) := by
  rcases hr with rfl | rfl <;>
    simp only [beforeRead,wr_ofList,List.flatMap_cons,List.flatMap_nil,List.mem_append,not_or]
  all_goals exact ⟨keep_seg (by decide) (by decide) _,by decide⟩

private theorem before_bound (i : ℕ) (l : Fin 352 → ℕ) :
    let x := (physical (beforeRead i)).lenBoundT l
    (physical (segC 70 10 126 121 i)).timeBoundT x ≤ (physical (mulC i)).timeBoundT l := by
  intro x
  let v := (physical (joinC 124 125 160)).lenBoundT
    ((physical (accCall 177 123 125)).lenBoundT ((physical (accCall 177 122 124)).lenBoundT
      ((physical (deintCall 120 122 123)).lenBoundT ((physical (segC 62 77 120 121 i)).lenBoundT l))))
  have idn : x = v := by
    change Function.update v (Fin.castAdd 105 tX0) (v (Fin.castAdd 105 tX0)) = v
    exact Function.update_eq_self ..
  rw [idn]
  exact (Nat.le_add_right ..).trans ((Nat.le_add_left ..).trans ((Nat.le_add_left ..).trans
    ((Nat.le_add_left ..).trans ((Nat.le_add_left ..).trans (Nat.le_add_left ..)))))

theorem multiply_seek_lower (i : ℕ) (l : Fin 352 → ℕ) :
    i*(l (wire 10)*l (wire 183)) ≤ (physical (mulC i)).timeBoundT l := by
  have h := cipher_segment_clock_lower i ((physical (beforeRead i)).lenBoundT l)
  rw [preserved _ 10 (safe_before _ (Or.inl rfl) i),preserved _ 183 (safe_before _ (Or.inr rfl) i)] at h
  exact h.trans (before_bound i l)

private theorem safe_mul (r : Fin 200) (hr : Protected r) (i : ℕ) : r ∉ wr (mulC i) := by
  rcases hr with rfl | rfl <;>
    simp only [mulC,wr_ofList,List.flatMap_cons,List.flatMap_nil,List.mem_append,not_or]
  all_goals repeat' first | exact keep_seg (by decide) (by decide) _ | decide | constructor

private theorem code_safe {p : Code} {r : Fin 200} (hp : r ∉ wr p) :
    (compile p).flat.Preserves (tWd r) := XProg.preserves_flat _ _ (preserves_compile _ _ hp)

private theorem literal_safe {a b : Fin k} (ne : b ≠ a) (w : List Bool) :
    (Tape.Prog.putW a w).Preserves b := by
  induction w with
  | nil => simpa [Tape.Prog.putW,Tape.Prog.Preserves,Prim.writes] using ne
  | cons x xs ih => exact ⟨ih,by simpa [Tape.Prog.Preserves,Prim.writes] using ne⟩

private theorem safe_product (D : Dims) (j : ℕ) (r : Fin 200) (hr : Protected r) :
    (productAddress D j).Preserves (tWd r) := by
  have rounds' (k : ℕ) : (rounds D j k).Preserves (tWd r) := by
    induction k with
    | zero => simp only [rounds]; rcases hr with rfl | rfl <;> apply Tape.Prog.preserves_of_preservesB <;> decide
    | succ k ih =>
      refine ⟨ih,code_safe (p := loadOperands) (by rcases hr with rfl | rfl <;> decide),?_⟩
      unfold addressRound
      split
      · exact ⟨literal_safe (by rcases hr with rfl | rfl <;> decide) _,
          code_safe (by rcases hr with rfl | rfl <;> decide)⟩
      · rcases hr with rfl | rfl <;> apply Tape.Prog.preserves_of_preservesB <;> decide
  exact ⟨code_safe (by rcases hr with rfl | rfl <;> decide),
    code_safe (by rcases hr with rfl | rfl <;> decide),rounds' _⟩

private theorem keep_layer (D : Dims) (bits t i : ℕ) (r : Fin 200) (hr : Protected r) :
    (layer D bits t i).Preserves (wire r) := by
  have lift (p : Tape.Prog 247) (h : p.Preserves (tWd r)) : (first 105 p).Preserves (wire r) :=
    (Tape.Prog.preserves_map (Fin.castAdd_injective 247 105) _ _).2 h
  have add (j : ℕ) : (addAddress D bits t i j).Preserves (wire r) := by
    refine ⟨lift _ (safe_product D j r hr),?_,?_,?_,lift _ (code_safe (by rcases hr with rfl | rfl <;> decide))⟩
    · rcases hr with rfl | rfl <;> apply Tape.Prog.preserves_of_preservesB <;> decide
    · exact Tape.Prog.preserves_map_of_not_mem (fun k e => by have h := congrArg Fin.val e; simp [wire,tWd] at h; omega) _
    · rcases hr with rfl | rfl <;> apply Tape.Prog.preserves_of_preservesB <;> decide
  have sums (j : ℕ) : (addressSum D bits t i j).Preserves (wire r) := by
    induction j with
    | zero => simp only [addressSum]; rcases hr with rfl | rfl <;> apply Tape.Prog.preserves_of_preservesB <;> decide
    | succ j ih => exact ⟨ih,add j⟩
  exact ⟨lift _ ⟨code_safe (safe_mul r hr i),code_safe (by rcases hr with rfl | rfl <;> decide)⟩,
    sums _,lift _ (code_safe (by rcases hr with rfl | rfl <;> decide))⟩

private theorem traversal_keeps (D : Dims) (bits t k : ℕ) (r : Fin 200) (hr : Protected r) :
    (traverse D bits t k).Preserves (wire r) := by
  induction k with
  | zero => simp only [traverse]; rcases hr with rfl | rfl <;> apply Tape.Prog.preserves_of_preservesB <;> decide
  | succ k ih => exact ⟨ih,keep_layer D bits t k r hr⟩

theorem traversal_seek_lower (D : Dims) (bits t k : ℕ) (l : Fin 352 → ℕ) :
    (∑ i ∈ Finset.range k, i)*(l (wire 10)*l (wire 183)) ≤ (traverse D bits t k).timeBoundT l := by
  induction k with
  | zero => simp
  | succ k ih =>
    let p := traverse D bits t k
    have h := multiply_seek_lower k (p.lenBoundT l)
    rw [Tape.Prog.lenBoundT_of_preserves _ _ (traversal_keeps D bits t k 10 (Or.inl rfl)),
      Tape.Prog.lenBoundT_of_preserves _ _ (traversal_keeps D bits t k 183 (Or.inr rfl))] at h
    rw [Finset.sum_range_succ,Nat.add_mul]
    exact Nat.add_le_add ih ((h.trans (Nat.le_add_right ..)).trans (Nat.le_add_right ..))

private theorem template_ten_word (D : Dims) (n : ℕ) :
    ((RingVM.enc D.N D.K (templates D n)) (tWd 10)).length =
      2*(2*D.K)*D.K*(2*D.K*(D.N*D.K)) := by
  rw [RingVM.enc, encO_tWd]
  exact List.length_replicate ..

private theorem split_keeps_ten : (compile splitFields).flat.Preserves (tWd 10) :=
  code_safe (by decide)

private theorem template_ten (S t : ℕ) (v : Fin 352 → ℕ) :
    let D := dimensions (address S) (t+1)
    (front S t).lenBoundT v (wire 10) = 2*(2*D.K)*D.K*(2*D.K*(D.N*D.K)) :=
  (front_template_length S t v (tWd 10) (by decide +kernel) split_keeps_ten).trans
    (template_ten_word (dimensions (address S) (t+1)) (t+1))

private theorem segment_floor_arith {n N K total wide : ℕ} (hn : 2 ≤ n)
    (hN : n^2 ≤ N) (hK : n^2 ≤ K) (hw : n^11 ≤ wide)
    (h : (∑ i ∈ Finset.range n, i)*((2*(2*K)*K*(2*K*(N*K)))*wide) ≤ total) : n^23 ≤ total := by
  let s := ∑ i ∈ Finset.range n, i
  have eq : s*2 = n*(n-1) := Finset.sum_range_id_mul_two n
  have count : n^2 ≤ s*4 := by
    have hh : n ≤ 2*(n-1) := by omega
    calc n^2 = n*n := pow_two _
         _ ≤ n*(2*(n-1)) := Nat.mul_le_mul_left _ hh
         _ = 2*(n*(n-1)) := by ring
         _ = s*4 := by rw [← eq]; ring
  have size := Nat.mul_le_mul hN (Nat.pow_le_pow_left hK 4)
  calc n^23 = n^2*(n^2*(n^2)^4)*n^11 := by ring
       _ ≤ (s*4)*(N*K^4)*wide := Nat.mul_le_mul (Nat.mul_le_mul count size) hw
       _ ≤ s*((2*(2*K)*K*(2*K*(N*K)))*wide) := by ring_nf; omega
       _ ≤ total := h

/-- Across the n layers, retaining the public matrix charges a degree-eleven
scan for each of the template cells skipped by the ciphertext-family reads. -/
theorem decryption_seek_degree_lower (S : ℕ) (hS : 0 < S) (t : ℕ) (ht : 1 ≤ t) :
    (t+1)^23 ≤ (machine S hS t).time := by
  let n := t+1
  let D := dimensions (address S) n
  let l := (front S t).lenBoundT (frontInput S hS t)
  have h := traversal_seek_lower D (address S) t n l
  rw [show l (wire 10) = _ from template_ten S t (frontInput S hS t)] at h
  obtain ⟨hN,hK⟩ := dimension_floors S hS n
  have floor := segment_floor_arith (n := n) (N := D.N) (K := D.K) (by dsimp [n]; omega)
    hN ((Nat.le_succ _).trans hK) (matrix_tape_floor S t (frontInput S hS t)) h
  exact floor.trans ((Nat.le_add_right _ (decryptionRemainder S hS t)).trans_eq (decryption_clock_split S hS t).symm)

theorem charged_decryption_seek_lower (S : ℕ) (hS : 0 < S) (t : ℕ) (ht : 1 ≤ t) :
    (t+1)^24 ≤ (t+1)*(machine S hS t).time := by
  calc (t+1)^24 = (t+1)*(t+1)^23 := pow_succ' ..
       _ ≤ _ := Nat.mul_le_mul_left _ (decryption_seek_degree_lower S hS t ht)

private theorem cap_after (p : Code) (M : ℕ) (l : Fin 352 → ℕ) (fits : ∀ j, l j ≤ M) :
    ∀ j, (physical p).lenBoundT l j ≤ M := by
  apply Tape.Sym.lenBoundT_le_const _ _ fits
  simpa only [physical,first,Tape.Prog.NoGrow,Tape.Prog.noGrowB_map] using noGrow_flat_compile p

private theorem drop_upper (l : Fin 352 → ℕ) (M : ℕ) (fits : ∀ j, l j ≤ M) :
    (physical (.drop 121 10)).timeBoundT l ≤ (l (wire 10)+1)*(4*M+8) := by
  let c := Fin.castAdd 105 tX1
  let v := Function.update l c (l (wire 10))
  let body := Tape.Prog.tl (wire 121)
  let cap : Fin 352 → ℕ := fun _ => M
  have fv : v ≤ cap := by
    intro j
    by_cases eq : j = c <;> simp [v,cap,eq,fits]
  have inv : Tape.Prog.loopStepT c body cap ≤ cap := by
    apply Tape.Sym.lenBoundT_le_const _ (by rfl)
    exact tailB_le c cap
  have out := Tape.Prog.lenBoundT_loop_le_of_inv c body fv inv
  have clk := Tape.Prog.timeBoundT_loop_le_of_inv c body fv inv
  have cnt : v c = l (wire 10) := Function.update_self ..
  rw [cnt] at clk
  have rt := Tape.Prog.roundTimeT_le body c cap
  have peak := Tape.Prog.supB_le_of (S := M) (fun j => le_rfl : ∀ j, cap j ≤ M)
  change _ ≤ 2*supB cap+3 + (2*(supB cap+0)+3) at rt
  have rc : Tape.Prog.roundTimeT body.timeBoundT c cap+1 ≤ 4*M+7 := by omega
  have loop := clk.trans (Nat.add_le_add_right (Nat.mul_le_mul_left _ rc) 2)
  have fs := Tape.Prog.supB_le_of fits
  have fo := Tape.Prog.supB_le_of (S := M) out
  change (2*(supB l+0)+3 + (.loop c body : Tape.Prog 352).timeBoundT v) +
    (2*(supB ((.loop c body : Tape.Prog 352).lenBoundT v)+0)+3) ≤ _
  rw [Nat.add_mul]
  have h := Nat.mul_le_mul_left (l (wire 10)) (by omega : 4*M+7 ≤ 4*M+8)
  omega

private theorem drops_upper (i M : ℕ) (l : Fin 352 → ℕ) (fit : ∀ j, l j ≤ M) :
    (physical (dropsC 121 10 i)).timeBoundT l ≤ (2*M+3)+i*((l (wire 10)+1)*(4*M+8)) := by
  induction i with
  | zero =>
    change 2*(supB l+0)+3 ≤ _
    have := Tape.Prog.supB_le_of fit; omega
  | succ i ih =>
    let p := dropsC 121 10 i
    have step := drop_upper ((physical p).lenBoundT l) M (cap_after p M l fit)
    rw [preserved p 10 (drops_safe 10 (by decide) i)] at step
    rw [Nat.succ_mul i,←Nat.add_assoc]
    exact Nat.add_le_add ih step

private noncomputable abbrev layerEntry (S : ℕ) (hS : 0 < S) (t i : ℕ) :=
  (traverse (dimensions (address S) (t+1)) (address S) t i).lenBoundT
    ((front S t).lenBoundT (frontInput S hS t))

private def readPrefix (i : ℕ) := Code.seq (beforeRead i) (.cp 121 70)

private theorem safe_prefix (i : ℕ) (r : Fin 200) (hr : Protected r) : r ∉ wr (readPrefix i) := by
  simp only [readPrefix,wr,List.mem_append,not_or]
  exact ⟨safe_before r hr i,by rcases hr with rfl | rfl <;> decide⟩

/-- Clock of the repeated template drops inside the ciphertext-family read,
measured after the preceding operations of the same multiplication layer. -/
noncomputable def ciphertextSeekClock (S : ℕ) (hS : 0 < S) (t i : ℕ) :=
  (physical (dropsC 121 10 i)).timeBoundT ((physical (readPrefix i)).lenBoundT (layerEntry S hS t i))

private theorem template_at_seek (S : ℕ) (hS : 0 < S) (t i : ℕ) (r : Fin 200) (hr : Protected r) :
    (physical (readPrefix i)).lenBoundT (layerEntry S hS t i) (wire r) =
      (front S t).lenBoundT (frontInput S hS t) (wire r) :=
  (preserved _ r (safe_prefix i r hr) _).trans
    (Tape.Prog.lenBoundT_of_preserves _ _ (traversal_keeps _ _ _ _ r hr) _)

theorem ciphertext_seek_total_bounds (S : ℕ) (hS : 0 < S) :
    ∃ C : ℕ, ∀ t : ℕ, 1 ≤ t →
      let n := t+1
      let cost := ∑ i ∈ Finset.range n, ciphertextSeekClock S hS t i
      n^23 ≤ cost ∧ cost ≤ C*n^23 := by
  let d t := dimensions (address S) (t+1)
  let tpl t := 2*(2*(d t).K)*(d t).K*(2*(d t).K*((d t).N*(d t).K))
  have hn : PolyCost (fun t => (d t).N) 2 := (show PolyCost (fun n => (dimensions (address S) n).N) 2
    from ⟨_,ring_size_upper _⟩).succIndex
  have hu : PolyCost (unitSize (address S)) 1 := ⟨address S+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun t => (d t).K) 2 := ((PolyCost.const 1024).mul (hu.pow 2)).succIndex
  have template : PolyCost tpl 10 :=
    (((PolyCost.const 2).mul ((PolyCost.const 2).mul hk)).mul hk).mul
      (((PolyCost.const 2).mul hk).mul (hn.mul hk))
  let cost := ciphertextSeekClock S hS
  have ex t := Finset.exists_mem_eq_sup (Finset.range (t+1))
    (⟨0,Finset.mem_range.mpr (Nat.zero_lt_succ _)⟩) (cost t)
  choose idx hi hm using ex
  have idx_le t : idx t ≤ t := Nat.le_of_lt_succ (Finset.mem_range.mp (hi t))
  let M t := supB (layerEntry S hS t (idx t))
  have capacity : PolyCost M 11 := traversal_space_upper S hS idx (fun t => (idx_le t).trans (Nat.le_succ t))
  have point : PolyCost (fun t => cost t (idx t)) 22 := by
    apply ((((PolyCost.const 2).mul capacity).add (.const 3)).add
      (PolyCost.index.mul ((template.add (.const 1)).mul (((PolyCost.const 4).mul capacity).add (.const 8))))).mono
    intro t
    have h := drops_upper (idx t) (M t) _ (cap_after (readPrefix (idx t)) (M t) _ (le_supB _))
    rw [template_at_seek S hS t (idx t) 10 (Or.inl rfl),template_ten] at h
    exact h.trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ (idx_le t)) _)
  obtain ⟨C,upper⟩ := (PolyCost.index.add (PolyCost.const 1)).mul point
  refine ⟨C,fun t ht => ⟨?_,?_⟩⟩
  · obtain ⟨n,k⟩ := dimension_floors S hS (t+1)
    apply segment_floor_arith (by omega) n ((Nat.le_succ _).trans k) (matrix_tape_floor S t (frontInput S hS t))
    rw [Finset.sum_mul]
    apply Finset.sum_le_sum
    intro i _
    have h := cipher_segment_drops_lower i ((physical (readPrefix i)).lenBoundT (layerEntry S hS t i))
    rw [template_at_seek S hS t i 10 (Or.inl rfl),template_at_seek S hS t i 183 (Or.inr rfl),template_ten] at h
    exact h
  · apply le_trans _ (upper t)
    calc _ ≤ ∑ _i ∈ Finset.range (t+1), cost t (idx t) := Finset.sum_le_sum fun i m =>
            (Finset.le_sup (f := cost t) m).trans_eq (hm t)
         _ = _ := by simp

/-- Full ciphertext-family read, including the copy of the selected segment. -/
noncomputable def ciphertextReadClock (S : ℕ) (hS : 0 < S) (t i : ℕ) :=
  (physical (segC 70 10 126 121 i)).timeBoundT
    ((physical (beforeRead i)).lenBoundT (layerEntry S hS t i))

private theorem read_prefix_bound (i : ℕ) (v : Fin 352 → ℕ) :
    (physical (readPrefix i)).lenBoundT v =
      (physical (.cp 121 70)).lenBoundT ((physical (beforeRead i)).lenBoundT v) := rfl

private theorem segment_split (S : ℕ) (hS : 0 < S) (t i : ℕ) :
    ciphertextSeekClock S hS t i ≤ ciphertextReadClock S hS t i ∧
    ciphertextReadClock S hS t i ≤ ciphertextSeekClock S hS t i +
      segmentWeight 70 10 126 121 * (supB (layerEntry S hS t i)+1)^2 := by
  let m := supB (layerEntry S hS t i)
  let l := layerEntry S hS t i
  have h := segment_without_drops 70 10 126 121 i m ((physical (beforeRead i)).lenBoundT l)
    (cap_after (beforeRead i) m l (le_supB l))
  unfold ciphertextSeekClock
  rw [read_prefix_bound]
  exact h

private theorem sum_with_overhead
    (skip full width : ℕ → ℕ → ℕ) (w : ℕ)
    (split : ∀ t i, skip t i ≤ full t i ∧ full t i ≤ skip t i + w*(width t i+1)^2)
    (capacity : ∀ idx : ℕ → ℕ, (∀ t, idx t < t+1) → PolyCost (fun t => width t (idx t)) 11)
    (seeks : ∃ C : ℕ, ∀ t : ℕ, 1 ≤ t → (t+1)^23 ≤ (∑ i ∈ Finset.range (t+1), skip t i) ∧
      (∑ i ∈ Finset.range (t+1), skip t i) ≤ C*(t+1)^23) :
    ∃ C : ℕ, ∀ t : ℕ, 1 ≤ t → (t+1)^23 ≤ (∑ i ∈ Finset.range (t+1), full t i) ∧
      (∑ i ∈ Finset.range (t+1), full t i) ≤ C*(t+1)^23 := by
  let overhead t i := w*(width t i+1)^2
  have ex t := Finset.exists_mem_eq_sup (Finset.range (t+1))
    (⟨0,Finset.mem_range.mpr (Nat.zero_lt_succ _)⟩) (overhead t)
  choose idx mem peak using ex
  have cap : PolyCost (fun t => width t (idx t)) 11 :=
    capacity idx fun t => Finset.mem_range.mp (mem t)
  have plus := PolyCost.add cap (PolyCost.const 1)
  have sq := PolyCost.pow plus 2
  have weighted := PolyCost.mul (PolyCost.const w) sq
  have maxCost : PolyCost (fun t => overhead t (idx t)) 22 := weighted
  obtain ⟨D,upper⟩ := (PolyCost.index.add (PolyCost.const 1)).mul maxCost
  obtain ⟨C,seek⟩ := seeks
  refine ⟨C+D,fun t ht => ⟨(seek t ht).1.trans (Finset.sum_le_sum fun i _ => (split t i).1),?_⟩⟩
  have h : (∑ i ∈ Finset.range (t+1), full t i) ≤ ∑ i ∈ Finset.range (t+1), (skip t i + overhead t i) :=
    Finset.sum_le_sum fun i _ => (split t i).2
  rw [Finset.sum_add_distrib] at h
  have oh : (∑ i ∈ Finset.range (t+1), overhead t i) ≤ D*(t+1)^23 := by
    apply le_trans _ (upper t)
    calc _ ≤ ∑ _i ∈ Finset.range (t+1), overhead t (idx t) :=
            Finset.sum_le_sum fun i m => (Finset.le_sup (f := overhead t) m).trans_eq (peak t)
         _ = _ := by simp
  exact h.trans ((Nat.add_le_add (seek t ht).2 oh).trans_eq (Nat.add_mul ..).symm)

theorem ciphertext_read_total_bounds (S : ℕ) (hS : 0 < S) :
    ∃ C : ℕ, ∀ t : ℕ, 1 ≤ t →
      let n := t+1
      let cost := ∑ i ∈ Finset.range n, ciphertextReadClock S hS t i
      n^23 ≤ cost ∧ cost ≤ C*n^23 :=
  sum_with_overhead (ciphertextSeekClock S hS) (ciphertextReadClock S hS)
    (fun t i => supB (layerEntry S hS t i)) (segmentWeight 70 10 126 121)
    (segment_split S hS) (fun idx hi => traversal_space_upper S hS idx fun t => (hi t).le)
    (ciphertext_seek_total_bounds S hS)

end AdvancedEncryption.ExpLUT.LayerFamily.Address
