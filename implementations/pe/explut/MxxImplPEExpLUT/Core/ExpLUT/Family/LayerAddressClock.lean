import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerAccumulatorClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM AdvancedEncryption.ExpLUT.Prog
open AdvancedEncryption.PE.TapeBanks

/-- A physical program running on the decryptor's shared 352 tapes. -/
private def AtCapacity (p : Tape.Prog 352) (M w : ℕ) :=
  Tape.Prog.UBP p M (w*(M+1)^8) M

private theorem seq {p q : Tape.Prog 352} {M a b : ℕ}
    (h : AtCapacity p M a) (k : AtCapacity q M b) : AtCapacity (p.seq q) M (a+b) := by
  simpa only [AtCapacity,Nat.add_mul] using h.seq k

private abbrev weight (p : Code) := (compile p).flat.tbC

private theorem fixedDegree (p : Code) {e : ℕ} (d : (compile p).flat.tbD ≤ e) (M : ℕ) :
    Tape.Prog.UBP (first 105 (compile p).flat) M (weight p*(M+1)^e) M := by
  apply (Tape.Prog.ubp_global _ M).mono
  · rw [first,Tape.Prog.timeBound_map]
    exact (Tape.Prog.timeBound_le _ (noGrow_flat_compile p) _).trans
      (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) d))
  · rw [first,Tape.Prog.lenBound_map,Tape.Prog.lenBound_eq _ (noGrow_flat_compile p)]

private theorem fixed (p : Code) (d : (compile p).flat.tbD ≤ 8) (M : ℕ) :
    AtCapacity (first 105 (compile p).flat) M (weight p) := fixedDegree p d M

private theorem copy (M : ℕ) : AtCapacity (first 105 (.prim (.copy (0 : Fin 247) 0))) M 3 := by
  apply (Tape.Prog.ubp_global _ M).mono
  · rw [first,Tape.Prog.timeBound_map]
    change 2*(M+0)+3 ≤ _
    have h := Nat.pow_le_pow_right (n := M+1) (by omega) (by decide : 1 ≤ 8)
    rw [pow_one] at h
    omega
  · rw [first,Tape.Prog.lenBound_map]; exact le_rfl

private theorem literal {e : ℕ} (degree : 2 ≤ e) (w : List Bool) (M : ℕ) (room : w.length ≤ M) :
    Tape.Prog.UBP (first 105 (Tape.Prog.putW (tWd 20) w)) M (7*(M+1)^e) M := by
  intro l hl
  refine ⟨?_,(KeepsCapacity.literal _ _ room).left l hl⟩
  have cap : supB l ≤ M := Finset.sup_le fun j _ => hl j
  apply (Tape.Prog.timeBoundT_le_timeBound _ _).trans
  rw [first,Tape.Prog.timeBound_map]
  apply (Tape.Prog.timeBound_le_pcount _ (Tape.Prog.loopFree_putW _ _) _).trans
  rw [Tape.Prog.pcount_putW]
  have a : w.length+1 ≤ M+1 := by omega
  have b : 2*(supB l+(w.length+1))+5 ≤ 7*(M+1) := by omega
  calc
    _ ≤ (M+1)*(7*(M+1)) := Nat.mul_le_mul a b
    _ = 7*(M+1)^2 := by ring
    _ ≤ _ := Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) degree)

private def roundWeight := weight loadOperands + (7 + weight roundC)

private theorem round_bound (D : Dims) (j b M : ℕ) (room : 2*D.N ≤ M) :
    AtCapacity (first 105 (addressRound D j b)) M (7 + weight roundC) := by
  unfold addressRound
  split
  · exact seq (literal (by decide) _ _ (by rw [List.length_replicate]; exact
      (Nat.mod_lt _ (by have := D.N_pos; omega)).le.trans room)) (fixed roundC (by decide +kernel) M)
  · exact (copy M).mono (Nat.mul_le_mul_right _ (by omega)) le_rfl

private theorem rounds_bound (D : Dims) (j M : ℕ) (room : 2*D.N ≤ M) (b : ℕ) :
    AtCapacity (first 105 (rounds D j b)) M (3+b*roundWeight) := by
  induction b with
  | zero => simpa only [rounds,Nat.zero_mul,Nat.add_zero] using copy M
  | succ b ih =>
    rw [Nat.succ_mul,← Nat.add_assoc]
    exact seq ih (seq (fixed loadOperands (by decide +kernel) M) (round_bound D j b M room))

private def addressWeight (b : ℕ) := weight seedAddress + (weight rewind + (3+b*roundWeight))

/-- Uniform time and capacity at each public address, including selector installation in each set-bit round. -/
theorem product_address_bound (D : Dims) (j M : ℕ) (room : 2*D.N ≤ M) :
    Tape.Prog.UBP (first 105 (productAddress D j)) M (addressWeight D.b*(M+1)^8) M :=
  seq (fixed seedAddress (by decide +kernel) M)
    (seq (fixed rewind (by decide +kernel) M) (rounds_bound D j M room D.b))

/-- At fixed state count the address and layer indices may vary freely. -/
theorem product_address_upper (b : ℕ) (j M : ℕ → ℕ) (hM : PolyCost M 11)
    (room : ∀ t, 2*(dimensions b (t+1)).N ≤ M t) (l : ℕ → Fin 352 → ℕ)
    (cap : ∀ t i, l t i ≤ M t) :
    PolyCost (fun t => (first 105 (productAddress (dimensions b (t+1)) (j t))).timeBoundT (l t)) 88 := by
  have h := (PolyCost.const (addressWeight b)).mul ((hM.add (PolyCost.const 1)).pow 8)
  exact h.mono fun t => (product_address_bound _ (j t) (M t) (room t) _ (cap t)).1

private theorem copy_at (a b : Fin 352) (M : ℕ) :
    AtCapacity (Tape.Prog.cp a b) M 3 := by
  intro l hl
  refine ⟨?_,KeepsCapacity.copy a b M l hl⟩
  change 2*(supB l+0)+3 ≤ _
  have h := Finset.sup_le (s := Finset.univ) (f := l) (fun i _ => hl i)
  have p := Nat.pow_le_pow_right (n := M+1) (by omega) (by decide : 1 ≤ 8)
  rw [pow_one] at p
  change supB l ≤ M at h
  omega

private def addWeight (b : ℕ) := addressWeight b + 3 + 3 + weight accumulate

private theorem add_bound (D : Dims) (bits t i j M C : ℕ) (room : 2*D.N ≤ M)
    (coeff : Tape.Prog.UBP (second 247 (coefficientProgram D bits t i j)) M C M) :
    Tape.Prog.UBP (addAddress D bits t i j) M (addWeight D.b*(M+1)^8+C) M := by
  have clock := (product_address_bound D j M room).seq ((copy_at (Fin.natAdd 247 (MVM.tR rCs)) (Fin.castAdd 105 (tWd 73)) M).seq
    (coeff.seq ((copy_at (Fin.castAdd 105 (tWd 142)) (Fin.natAdd 247 (MVM.tR rAl)) M).seq (fixed accumulate (by decide +kernel) M))))
  apply clock.mono _ le_rfl
  unfold addWeight
  ring_nf
  exact le_rfl

private theorem sum_bound (D : Dims) (bits t i M C : ℕ) (room : 2*D.N ≤ M)
    (coeff : ∀ j < 2^D.b, Tape.Prog.UBP (second 247 (coefficientProgram D bits t i j)) M C M) :
    ∀ k ≤ 2^D.b, Tape.Prog.UBP (addressSum D bits t i k) M
      (3*(M+1)^8+k*(addWeight D.b*(M+1)^8+C)) M := by
  intro k
  induction k with
  | zero => intro _; simpa only [AtCapacity,Tape.Prog.cp,addressSum,Nat.zero_mul,Nat.add_zero] using copy_at 0 0 M
  | succ k ih =>
    intro hk
    rw [Nat.succ_mul k,← Nat.add_assoc]
    exact (ih (by omega)).seq (add_bound D bits t i k M C room (coeff k (by omega)))

/-- The traversal charges one coefficient computation at each public address in every
layer. Its other instructions share a single bound independent of the layer count. -/
theorem traversal_clock_bound : ∃ w : ℕ → ℕ, ∀ (D : Dims) (bits t M C : ℕ),
    2*D.N ≤ M → t ≤ M →
    (∀ i ≤ t, ∀ j < 2^D.b, Tape.Prog.UBP (second 247 (coefficientProgram D bits t i j)) M C M) →
    Tape.Prog.UBP (traverse D bits t (t+1)) M
      (3*(M+1)^8+(t+1)*(w D.b*(M+1)^8+2^D.b*C)) M := by
  obtain ⟨mulW,mulTime⟩ := multiply_bound
  let w b := mulW + weight zeroSum + 3 + 2^b*addWeight b + weight finishLayer
  refine ⟨w,?_⟩
  intro D bits t M C room size coeff
  have layerTime i (hi : i ≤ t) : Tape.Prog.UBP (layer D bits t i) M
      (w D.b*(M+1)^8+2^D.b*C) M := by
    have beginLayer := (mulTime i M (hi.trans size)).seq (fixed zeroSum (by decide +kernel) M)
    have endLayer := (sum_bound D bits t i M C room (coeff i hi) _ le_rfl).seq
      (fixed finishLayer (by decide +kernel) M)
    apply (beginLayer.seq endLayer).mono _ le_rfl
    unfold w
    ring_nf
    exact le_rfl
  suffices ∀ k ≤ t+1, Tape.Prog.UBP (traverse D bits t k) M
      (3*(M+1)^8+k*(w D.b*(M+1)^8+2^D.b*C)) M from this _ le_rfl
  intro k
  induction k with
  | zero => intro _; simpa only [AtCapacity,Tape.Prog.cp,traverse,Nat.zero_mul,Nat.add_zero] using copy_at 0 0 M
  | succ k ih =>
    intro hk
    rw [Nat.succ_mul k,← Nat.add_assoc]
    exact (ih (by omega)).seq (layerTime k (by omega))

private abbrev columnsSlot := Fin.castAdd 105 (tWd 8)
private abbrev bank : Fin 247 ↪ Fin 352 := ⟨Fin.castAdd 105,Fin.castAdd_injective ..⟩

private theorem column_lift {p : Tape.Prog 352} {M K w}
    (cost : Tape.Prog.UBP p M (w*(M+1)^7) M)
    (keep : ∀ l, p.lenBoundT l columnsSlot = l columnsSlot) : ColumnPhase p M K w := by
  intro l fit h8
  have h := cost l fit
  exact ⟨h.1.trans (Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_left _ (by omega))),
    h.2,(keep l).le.trans h8⟩

private theorem column_fixed (p : Code) (depth : (compile p).flat.tbD ≤ 7)
    (safe : (8 : Fin 200) ∉ wr p) (M K) :
    ColumnPhase (first 105 (compile p).flat) M K (weight p) := by
  apply column_lift (fixedDegree p depth M)
  exact fun l => (Tape.Prog.lenBoundT_map_apply bank _ l _).trans
    (Tape.Prog.lenBoundT_of_preserves _ _ (XProg.preserves_flat _ _ (preserves_compile _ _ safe)) _)

private theorem column_copy (a b : Fin 352) (ne : columnsSlot ≠ a ∨ a = b) (M K) :
    ColumnPhase (Tape.Prog.cp a b) M K 3 := by
  apply column_lift
  · intro l fit
    refine ⟨?_,KeepsCapacity.copy a b M l fit⟩
    change 2*(supB l+0)+3 ≤ _
    have := Tape.Prog.supB_le_of fit
    have h := Nat.pow_le_pow_right (n := M+1) (by omega) (by decide : 1 ≤ 7)
    rw [pow_one] at h
    omega
  · intro l
    change Function.update l a (l b) columnsSlot = _
    rcases ne with h | rfl
    · exact Function.update_of_ne h ..
    · rw [Function.update_eq_self]

private theorem column_round (D : Dims) (j b M K u : ℕ) (room : 2*D.N ≤ M)
    (round : ColumnPhase (first 105 (compile roundC).flat) M K u) :
    ColumnPhase (first 105 (addressRound D j b)) M K (7+u) := by
  unfold addressRound
  split
  · apply ColumnPhase.seq _ round
    apply column_lift (literal (by decide : 2 ≤ 7) _ M (by
      rw [List.length_replicate]
      exact (Nat.mod_lt _ (by have := D.N_pos; omega)).le.trans room))
    intro l
    exact (Tape.Prog.lenBoundT_map_apply bank _ l (tWd 8)).trans (by
      rw [Tape.Prog.lenBoundT_putW,Function.update_of_ne (by decide : tWd 8 ≠ tWd 20)]; rfl)
  · exact (column_copy 0 0 (Or.inr rfl) M K).mono (by omega)

private theorem column_product (D : Dims) (j M K u : ℕ) (room : 2*D.N ≤ M)
    (round : ColumnPhase (first 105 (compile roundC).flat) M K u) :
    ColumnPhase (first 105 (productAddress D j)) M K
      (weight seedAddress+(weight rewind+(3+D.b*(weight loadOperands+(7+u))))) := by
  apply ColumnPhase.seq (column_fixed _ (by decide +kernel) (by decide) M K)
  apply ColumnPhase.seq (column_fixed _ (by decide +kernel) (by decide) M K)
  suffices ∀ b, ColumnPhase (first 105 (rounds D j b)) M K (3+b*(weight loadOperands+(7+u))) from this D.b
  intro b
  induction b with
  | zero => simp only [Nat.zero_mul,Nat.add_zero]; exact column_copy 0 0 (Or.inr rfl) M K
  | succ b ih =>
    rw [Nat.succ_mul,← Nat.add_assoc]
    exact ih.seq ((column_fixed _ (by decide +kernel) (by decide) M K).seq (column_round D j b M K u room round))

/-- Across the traversal, the column template stays bounded by K on the physical
bank. Each compiled layer costs one O((K+1)(M+1)^7) term at fixed address width. -/
theorem traversal_column_bound : ∃ w : ℕ → ℕ, ∀ (D : Dims) (bits t M K : ℕ),
    bits = D.b → 2*D.N ≤ M → t ≤ M → 2^bits ≤ M → coefficientCapacity D bits t ≤ M →
    ColumnPhase (traverse D bits t (t+1)) M K (3+(t+1)*w bits) := by
  obtain ⟨mu,mul⟩ := multiply_column_bound
  obtain ⟨u,v,pair⟩ := round_column_phases
  let prod b := weight seedAddress+(weight rewind+(3+b*(weight loadOperands+(7+u))))
  let addr b := prod b + (3+(coefficientWeight b (2^b)+(3+v)))
  let per b := (mu+weight zeroSum)+((3+2^b*addr b)+weight finishLayer)
  refine ⟨per,?_⟩
  intro D bits t M K eq room size bitsRoom template
  subst bits
  obtain ⟨round,acc⟩ := pair M K
  have take i (hi : i ≤ t) j : ColumnPhase (addAddress D D.b t i j) M K (addr D.b) := by
    apply (column_product D j M K u room round).seq
    apply (column_copy _ _ (Or.inl (by decide)) M K).seq
    apply ColumnPhase.seq _ ((column_copy _ _ (Or.inl (by decide)) M K).seq acc)
    apply column_lift (coefficient_clock_bound D D.b t i j M (le_trans ?_ template) bitsRoom)
    · intro l
      exact Tape.Prog.lenBoundT_of_preserves columnsSlot _ (Tape.Prog.preserves_map_of_not_mem
        (u := Fin.natAdd 247) (fun i h => by have e : 247+i.val = 55 := congrArg Fin.val h; omega) _) l
    · unfold coefficientCapacity; gcongr
  have sum i (hi : i ≤ t) : ∀ j, ColumnPhase (addressSum D D.b t i j) M K (3+j*addr D.b) := by
    intro j
    induction j with
    | zero => simp only [Nat.zero_mul,Nat.add_zero]; exact column_copy 0 0 (Or.inr rfl) M K
    | succ j ih => rw [Nat.succ_mul,← Nat.add_assoc]; exact ih.seq (take i hi j)
  have one i (hi : i ≤ t) : ColumnPhase (layer D D.b t i) M K (per D.b) :=
    (ColumnPhase.seq (fun l => mul i M K l (hi.trans size)) (column_fixed _ (by decide +kernel) (by decide) M K)).seq
      ((sum i hi _).seq (column_fixed _ (by decide +kernel) (by decide) M K))
  suffices ∀ i ≤ t+1, ColumnPhase (traverse D D.b t i) M K (3+i*per D.b) from this _ le_rfl
  intro i
  induction i with
  | zero => intro _; simp only [Nat.zero_mul,Nat.add_zero]; exact column_copy 0 0 (Or.inr rfl) M K
  | succ i ih => intro h; rw [Nat.succ_mul,← Nat.add_assoc]; exact (ih (by omega)).seq (one i (by omega))

private noncomputable abbrev actualDims (S t : ℕ) := dimensions (address S) (t+1)
private noncomputable abbrev frontOutput (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  (front S t).lenBoundT (frontInput S hS t)
private noncomputable abbrev traversal (S t : ℕ) :=
  traverse (actualDims S t) (address S) t (t+1)
private noncomputable abbrev traversalOutput (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  (traversal S t).lenBoundT (frontOutput S hS t)

/-- Cost of final conjugate sums and threshold decoding at the actual traversal output. -/
theorem finish_clock_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (first 105 (finish (actualDims S t))).timeBoundT (traversalOutput S hS t)) 77 := by
  let M t := max (supB (traversalOutput S hS t)) (1+2*(actualDims S t).N)
  have space := traversal_space_upper S hS (fun t => t+1) (fun _ => le_rfl)
  have hm : PolyCost M 11 := space.max ((PolyCost.const 1).add ((PolyCost.const 2).mul (order_upper (address S))))
  have time := (PolyCost.const (7 + weight finC)).mul ((hm.add (PolyCost.const 1)).pow 7)
  apply time.mono
  intro t
  let D := actualDims S t
  have room : EncW.gD D ≤ M t := (Nat.add_le_add_left (Nat.div_le_self ..) _).trans (Nat.le_max_right ..)
  have init := literal (by decide : 2 ≤ 7) (List.replicate (EncW.gD D) false) (M t)
    (by simpa only [List.length_replicate] using room)
  have prog := init.seq (fixedDegree finC (by decide +kernel : (compile finC).flat.tbD ≤ 7) (M t))
  rw [Nat.add_mul]
  exact (prog _ (fun i => (le_supB _ i).trans (Nat.le_max_left ..))).1

private noncomputable abbrev bodyOutput (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  (decryptFields (actualDims S t) (address S) t).lenBoundT (frontOutput S hS t)

private theorem output_clock (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => outputBit.timeBoundT (bodyOutput S hS t)) 11 := by
  have cap := decryption_space_upper S hS
  let c := outputBit.pcount
  have free : outputBit.LoopFree := by
    exact ⟨Tape.Prog.loopFree_putW ..,Tape.Prog.loopFree_putW ..⟩
  exact ((PolyCost.const c).mul (((PolyCost.const 2).mul (cap.add (PolyCost.const c))).add
    (PolyCost.const 5))).mono fun t => Tape.Prog.timeBoundT_le_pcount _ free _ (le_supB _)

/-- All costs outside the n-layer traversal, including both transfers of the submitted machine. -/
noncomputable def decryptionRemainder (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  (2*decInputSize S hS t+2) + (front S t).timeBoundT (frontInput S hS t) +
    (first 105 (finish (actualDims S t))).timeBoundT (traversalOutput S hS t) +
    outputBit.timeBoundT (bodyOutput S hS t) + 8

/-- Clock of the layer traversal at the actual output of the input parser. -/
noncomputable def traversalClock (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  (traversal S t).timeBoundT (frontOutput S hS t)

theorem decryption_clock_split (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (machine S hS t).time = (traversal S t).timeBoundT (frontOutput S hS t) + decryptionRemainder S hS t := by
  rw [clock_from_front]
  have regroup (a b c d e : ℕ) : a+(b+((c+d)+e))+8 = c+(a+b+d+e+8) := by omega
  exact regroup _ _ ((traversal S t).timeBoundT (frontOutput S hS t))
    ((first 105 (finish (actualDims S t))).timeBoundT (traversalOutput S hS t)) _

attribute [local irreducible] PolyCost front decInputSize outputBit finish decryptFields

theorem decryption_remainder_of_finish (S : ℕ) (hS : 0 < S) {d : ℕ}
    (h : PolyCost (fun t => (first 105 (finish (actualDims S t))).timeBoundT (traversalOutput S hS t)) d) :
    PolyCost (decryptionRemainder S hS) (max 22 d) := by
  have input := ((PolyCost.const 2).mul (dec_input_upper S hS)).add (PolyCost.const 2)
  have total := (((input.add (front_bounds S hS).1).add h).add (output_clock S hS)).add (PolyCost.const 8)
  exact total.weaken (show max (max (max 22 d) 11) 0 ≤ max 22 d by omega)

theorem decryption_remainder_upper (S : ℕ) (hS : 0 < S) : PolyCost (decryptionRemainder S hS) 77 :=
  decryption_remainder_of_finish S hS (finish_clock_upper S hS)

/-- A uniform physical coefficient clock of degree d gives a bound for a complete
decryption, with one coefficient call per address per layer. -/
theorem decryption_clock_upper_of_coefficients (S : ℕ) (hS : 0 < S) (M C : ℕ → ℕ) (d : ℕ)
    (hm : PolyCost M 11) (hc : PolyCost C d)
    (room : ∀ t, 2*(actualDims S t).N ≤ M t) (size : ∀ t, t ≤ M t)
    (cap : ∀ t i, frontOutput S hS t i ≤ M t)
    (coeff : ∀ t i, i ≤ t → ∀ j < 2^address S,
      Tape.Prog.UBP (second 247 (coefficientProgram (actualDims S t) (address S) t i j))
        (M t) (C t) (M t)) :
    PolyCost (fun t => (machine S hS t).time) (max 89 (d+1)) := by
  obtain ⟨w,bound⟩ := traversal_clock_bound
  have mon := (hm.add (PolyCost.const 1)).pow 8
  have other := (PolyCost.const (w (address S))).mul mon
  have per := other.add ((PolyCost.const (2^address S)).mul hc)
  have total := ((PolyCost.const 3).mul mon).add ((PolyCost.index.add (PolyCost.const 1)).mul per)
  have traverseTime := total.mono (f := fun t => (traversal S t).timeBoundT (frontOutput S hS t))
    (fun t => (bound (actualDims S t) (address S) t _ _ (room t) (size t) (coeff t)
      _ (cap t)).1)
  apply ((traverseTime.add (decryption_remainder_upper S hS)).weaken (by omega)).mono
  intro t
  exact (decryption_clock_split S hS t).le

/-- The physical traversal charges at most n layers with O(n²) columns and an
O(n¹¹) maximum tape length. -/
theorem traversal_clock_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (traversal S t).timeBoundT (frontOutput S hS t)) 80 := by
  let b := address S
  let D := actualDims S
  let M t := supB (frontOutput S hS t) + coefficientCapacity (D t) b t + 2*(D t).N + 2^b + t
  have hm : PolyCost M 11 := ((((front_bounds S hS).2.add (coefficient_capacity_degree b)).add
    ((PolyCost.const 2).mul (order_upper b))).add (PolyCost.const (2^b))).add PolyCost.index
  have hk : PolyCost (fun t => 2*(D t).K) 2 := (PolyCost.const 2).mul
    (((PolyCost.const 1024).mul ((show PolyCost (unitSize b) 1 from
      by unfold PolyCost; exact ⟨b+16,fun n => by simp [unitSize]⟩).pow 2)).succIndex)
  obtain ⟨w,cert⟩ := traversal_column_bound
  have layers := (PolyCost.const 3).add ((PolyCost.index.add (PolyCost.const 1)).mul (PolyCost.const (w b)))
  apply (layers.mul ((hk.add (PolyCost.const 1)).mul ((hm.add (PolyCost.const 1)).pow 7))).mono
  intro t
  have h8 := front_template_length S t (frontInput S hS t) (tWd 8) (by decide +kernel)
    (Tape.Prog.preserves_of_preservesB (by decide +kernel))
  have z : frontOutput S hS t columnsSlot = 2*(D t).K := by
    refine h8.trans ?_
    change (List.replicate _ false).length = _
    rw [List.length_replicate]
  have nonneg : (0:ℤ) ≤ ((2^b : ℕ):ℤ) := Int.natCast_nonneg _
  exact (cert (D t) b t (M t) (2*(D t).K) rfl (by dsimp only [M]; omega)
    (by dsimp only [M]; omega) (by dsimp only [M]; omega) (by dsimp only [M]; omega)
    _ (fun i => (le_supB _ i).trans (by dsimp only [M]; omega)) z.le).1

/-- Complete decryption clock on the growing-layer family. -/
theorem decryption_clock_upper (S : ℕ) (hS : 0 < S) : PolyCost (fun t => (machine S hS t).time) 80 :=
  ((traversal_clock_upper S hS).add (decryption_remainder_upper S hS)).mono
    fun t => (decryption_clock_split S hS t).le

/-- At n invocations Dec contributes at most degree 81, including its single description. -/
theorem decryption_charged_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (t+1)*(machine S hS t).time+(machine S hS t).descLen) 81 := by
  have clock := (PolyCost.index.add (PolyCost.const 1)).mul (decryption_clock_upper S hS)
  have cost := Machine.polyCost_bitLength (M := machine S hS) (k := 352) (fun _ => rfl)
    (decryption_clock_upper S hS) (machine_states_upper S hS)
  exact clock.add (cost.mono fun t => Nat.le_add_left ..)

end AdvancedEncryption.ExpLUT.LayerFamily.Address
