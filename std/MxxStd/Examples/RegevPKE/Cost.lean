import MxxStd.Examples.RegevPKE.ExecutionBounds
import MxxStd.Machines.ClockDegree

/-!
# Tight executed costs of the Regev machines

The matrix and unary response cap have leading degree 6. Building the cap
by successive appends gives degree 12. In encryption the right matrix is read
by columns, so skipping intervening entries adds a degree-3 factor. Decryption
uses only vector-sized tapes. The clock supplies an upper bound in each case.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Tape SigabaNeo.Tape.Prog Code
open scoped LeadingDegree

theorem degree_width : LeadingDegree width 0 := by
  unfold width
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem degree_dim : LeadingDegree dim 3 := by
  unfold dim
  exact (LeadingDegree.index.add (.const 1)).pow 3

theorem degree_rows : LeadingDegree rows 3 := by
  have hd := degree_dim
  have hw := degree_width
  unfold rows
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem degree_matrix : LeadingDegree matrixBits 6 := by
  have hd := degree_dim
  have hw := degree_width
  have hr := degree_rows
  unfold matrixBits
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem matrix_lower (κ : ℕ) : κ^6 ≤ matrixBits κ := by
  have hK := width_ge κ
  have h : κ^3 ≤ dim κ := Nat.pow_le_pow_left (Nat.le_succ κ) 3
  have hm : dim κ ≤ rows κ := by
    have := Nat.le_mul_of_pos_right (dim κ+1) (show 0 < width κ by omega)
    unfold rows
    omega
  rw [show 6 = 3+3 by decide, pow_add]
  exact (Nat.mul_le_mul (h.trans hm) h).trans (Nat.le_mul_of_pos_right _ (by omega))

private theorem request_lower (κ : ℕ) : κ^6 ≤ (request κ (matrixBits κ)).size := by
  have h := matrix_lower κ
  rw [request, size_seq, size_seq, size_writeTail, List.length_replicate]
  omega

private theorem degree_request : LeadingDegree (fun κ ↦ (request κ (matrixBits κ)).size) 6 := by
  have := degree_matrix
  simp only [request, writeFixed, size_iter, size_seq, size_prim, Prim.pad, size_writeTail,
    List.length_replicate]
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem degree_key_pre : LeadingDegree (fun κ ↦ (keyPlan κ).before.size) 6 := by
  have := degree_request
  simp only [keyPlan, keyPre, drawMany, drawWord, size_iter, size_seq, size_prim,
    size_ifBit, size_coin, size_writeTail, Prim.pad, List.length_cons, List.length_nil]
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem degree_enc_pre : LeadingDegree (fun κ ↦ (encPlan κ).before.size) 6 := by
  have := degree_request
  simp only [encPlan, encPre, readFixed, size_dropN, size_iter, size_seq, size_prim,
    size_ifBit, Prim.pad]
  apply LeadingDegree.weaken
  · leading_degree
  · decide

private theorem degree_noise : LeadingDegree noise 1 := by
  unfold noise
  apply LeadingDegree.weaken
  · leading_degree
  · decide

set_option maxHeartbeats 450000 in
theorem degree_key_post : LeadingDegree (fun κ ↦ (keyPlan κ).after.size) 6 := by
  have hd := degree_dim
  have hw := degree_width
  have hr := degree_rows
  have he := degree_noise
  simp only [keyPlan, keyPost, sampleError, keyOutput, drawMany, drawWord, bitWord, writeFixed,
    size_iter, size_seq, size_ifBit, size_prim, size_coin, Prim.pad, size_writeTail,
    List.length_cons, List.length_nil, word_length, size_putW, vector_length, size_mulP,
    size_zipP, size_appendP]
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem degree_enc_post : LeadingDegree (fun κ ↦ (encPlan κ).after.size) 6 := by
  have hd := degree_dim
  have hw := degree_width
  have hr := degree_rows
  simp only [encPlan, encPost, readFixed, writeFixed, size_encryptP, size_iter, size_seq,
    size_ifBit, size_prim, Prim.pad]
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem degree_dec : LeadingDegree (fun κ ↦ (decCode κ).size) 3 := by
  have hd := degree_dim
  have hw := degree_width
  simp only [decCode, decP, unpack, recover, size_seq, size_dropN, size_mulP, size_zipP,
    size_putW, word_length, readFixed, writeFixed, size_iter, size_ifBit, size_prim, Prim.pad]
  have hsub : LeadingDegree (fun κ ↦ width κ - 1) 0 := hw.mono fun _ ↦ Nat.sub_le ..
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem degree_dec_bound : LeadingDegree decBound 3 := by
  have hd := degree_dim
  have hw := degree_width
  unfold decBound
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem query_price (κ : ℕ) (q : Fin 2 × List Bool) : oracle.queryCost κ q = κ + q.2.length := by
  rcases q with ⟨i,w⟩
  fin_cases i <;> rfl

set_option maxHeartbeats 800000 in
private theorem tight_query (p : ℕ → SingleQuery 84 2) (valid : ∀ κ, (p κ).Valid)
    (hw : ∀ κ, (p κ).width = κ) (hl : ∀ κ, (p κ).limit = matrixBits κ)
    (ho : ∀ κ, (p κ).op = 0) (hp : ∀ κ, (p κ).ports = ports)
    (cap : LeadingDegree (fun κ ↦ (p κ).cap) 6)
    (pre : LeadingDegree (fun κ ↦ (p κ).before.size) 6)
    (post : LeadingDegree (fun κ ↦ (p κ).after.size) 6)
    (d e factor : ℕ) (he : 6 ≤ e) (hd : e+6 ≤ d)
    (extra : LeadingDegree (fun κ ↦ (p κ).extra) e)
    (lower : ∀ κ, κ^d ≤ factor * (p κ).machine.pathCost (oracle.queryCost κ)) :
    TightCost (fun κ ↦ (p κ).machine.executionCost (oracle.queryCost κ))
      (.polynomial d (by exact_mod_cast (show 0 < d by omega))) := by
  apply Machine.tightExecution_of_clock (a := 6) (d := d) (k := 84)
    (fun κ ↦ (p κ).machine) oracle.queryCost (by omega) (by omega) (fun _ ↦ rfl) _ _ _ factor lower
  · simp only [SingleQuery.states, ho, hp]
    apply LeadingDegree.weaken
    · leading_degree
    · decide
  · change LeadingDegree (fun κ ↦ (p κ).clock) d
    have hm := degree_matrix
    simp only [SingleQuery.clock, SingleQuery.frontTime, SingleQuery.queryTime,
      SingleQuery.backTime, SingleQuery.space, hw, hl]
    apply LeadingDegree.weaken
    · leading_degree
    · omega
  · apply (LeadingDegree.index.add .index).weaken (by omega : max 1 1 ≤ d) |>.mono
    intro κ
    apply SingleQuery.oracleCost _ (valid κ)
    intro w h
    rw [hw] at h
    rw [query_price]
    exact Nat.add_le_add_left h _

set_option maxHeartbeats 1200000 in
theorem tight_key : TightCost (fun κ ↦ (keyPlan κ).machine.executionCost (oracle.queryCost κ))
    (.polynomial 12 (by decide)) := by
  refine tight_query keyPlan valid_key (fun _ ↦ rfl) (fun _ ↦ rfl)
    (fun _ ↦ rfl) (fun _ ↦ rfl) ?_ degree_key_pre degree_key_post
    12 6 2 (by decide) (by decide) ?_ ?_
  · exact (((LeadingDegree.const 2).mul .index).add (.const 1)).weaken (by decide)
  · have hr := degree_rows
    have hd := degree_dim
    have hw := degree_width
    have hn := degree_noise
    simp only [keyPlan, keySweeps, productSweeps, zipSweeps]
    apply LeadingDegree.weaken
    · leading_degree
    · decide
  · intro κ
    apply key_path κ _ _ (matrix_lower κ)
    have hs : κ^6 ≤ (keyPlan κ).before.size :=
      (request_lower κ).trans (Nat.le_add_left ..)
    have ht : κ^6 ≤ 2*(keyPlan κ).space+5 := by unfold SingleQuery.space; omega
    have h := Nat.mul_le_mul hs ht
    rw [← pow_add] at h
    unfold SingleQuery.clock SingleQuery.frontTime
    exact h.trans ((Nat.le_add_left ..).trans ((Nat.le_add_right ..).trans (Nat.le_add_right ..)))

set_option maxHeartbeats 1200000 in
theorem tight_enc : TightCost (fun κ ↦ (encPlan κ).machine.executionCost (oracle.queryCost κ))
    (.polynomial 15 (by decide)) := by
  have hr := degree_rows
  have hw := degree_width
  have hd := degree_dim
  refine tight_query encPlan valid_enc (fun _ ↦ rfl) (fun _ ↦ rfl)
    (fun _ ↦ rfl) (fun _ ↦ rfl) ?_ degree_enc_pre degree_enc_post
    15 9 1 (by decide) (by decide) ?_ ?_
  · change LeadingDegree encBound _
    unfold encBound
    apply LeadingDegree.weaken
    · leading_degree
    · decide
  · simp only [encPlan, encSweeps, productSweeps, zipSweeps]
    apply LeadingDegree.weaken
    · leading_degree
    · decide
  · intro κ
    rw [one_mul]
    have d : κ^3 ≤ dim κ := Nat.pow_le_pow_left (Nat.le_succ κ) _
    have r : κ^3 ≤ rows κ := by
      have := Nat.le_mul_of_pos_right (dim κ+1) (show 0 < width κ by
        have := width_ge κ; omega)
      unfold rows
      omega
    apply enc_path κ _ _ (matrix_lower κ) d r
    have hm : κ^6 ≤ (encPlan κ).limit := matrix_lower κ
    have h₁ : κ^9 ≤ (encPlan κ).after.size + (encPlan κ).extra := by
      have h := Nat.mul_le_mul r (Nat.pow_le_pow_left d 2)
      rw [← pow_mul, ← pow_add] at h
      have hx : rows κ * dim κ^2 ≤ 1 * rows κ * dim κ ^ 2 * (3 * width κ + 4) := by
        rw [one_mul]
        exact Nat.le_mul_of_pos_right _ (by omega)
      simp only [encPlan, encSweeps, productSweeps]
      exact h.trans (hx.trans (by omega))
    have h₂ : κ^6 ≤ 2*((encPlan κ).space+(encPlan κ).limit+(encPlan κ).after.size)+5 := by omega
    have h := Nat.mul_le_mul h₁ h₂
    rw [← pow_add] at h
    exact h.trans ((Nat.le_add_right ..).trans (Nat.le_add_left ..))

set_option maxHeartbeats 800000 in
theorem tight_dec : TightCost (fun κ ↦ ((decoder κ).liftOps 2).executionCost (oracle.queryCost κ))
    (.polynomial 6 (by decide)) := by
  refine Machine.tightExecution_of_clock (a := 3) (d := 6) (k := 84)
    (fun κ ↦ (decoder κ).liftOps 2) oracle.queryCost (by decide) (by decide) (fun _ ↦ rfl) ?_ ?_ ?_ 2 ?_
  · have st (κ : ℕ) : ((decoder κ).liftOps 2).states = (decCode κ).size+4 := by
      change ((XProg.prog (decCode κ)).toMachineT 4 6 0).states = _
      rw [XProg.states_toMachineT, XProg.card_state, XProg.size_prog]
    simp only [st]
    have hs := degree_dec
    apply LeadingDegree.weaken
    · leading_degree
    · decide
  · have hs := degree_dec
    have hb := degree_dec_bound
    change LeadingDegree decClock 6
    have hd := degree_dim
    have hw := degree_width
    unfold decClock decSweeps productSweeps zipSweeps
    apply LeadingDegree.weaken
    · leading_degree
    · decide
  · apply ((LeadingDegree.const 0).weaken (show 0 ≤ 6 by decide)).mono
    intro κ
    exact le_of_eq (Machine.oracleCost_liftOps (decoder κ) 2 (oracle.queryCost κ))
  · intro κ
    have hK := width_ge κ
    have hd : κ^3 ≤ dim κ * width κ :=
      (Nat.pow_le_pow_left (Nat.le_succ κ) _).trans (Nat.le_mul_of_pos_right _ (by omega))
    have sz : κ^3 ≤ (decCode κ).size := by
      simp only [decCode, decP, unpack, size_seq, readFixed, size_iter, size_ifBit,
        size_prim, Prim.pad]
      omega
    have h₁ := sz.trans (Nat.le_add_right _ (decSweeps (dim κ) (width κ)))
    have h₂ : κ^3 ≤ 2*(decBound κ+(decCode κ).size)+5 := by omega
    have h := Nat.mul_le_mul h₁ h₂
    rw [← pow_add] at h
    have hc : κ^6 ≤ decClock κ :=
      h.trans ((Nat.le_add_left ..).trans (Nat.le_add_right ..))
    exact dec_path κ _ hc hd

end SigabaNeo.Examples.RegevPKE
