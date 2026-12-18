import LHLut

/-!
# Column actions from the exported facts

A three-row column action is exported as a parallel loop of `c + c` lanes (each lane's facts give
its three outputs as the placed lane value, `LHLanes_*`; their `castRow` is the identity at the
concrete sizes), the static reads of lanes `0` and `1`, their sums as the initial value of a
member-sum loop, and the loop, whose iteration `i` adds lane `i + 2` (`LHSums_*`). `action3_slice` reads a block of one of the three summed rows
as the stacked product of `column_action3`, from those facts as the export names them.
-/

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut RefreshTopProof.Gen RefreshTopProof.GenFinal

variable {q n m c : Nat}

theorem familyGetStatic_eq {α : Type} {K : Nat} {f : Fin K → α} {k : Nat} (hk : k < K) {x : α}
    (h : familyGetStatic f (k : Int) x) : x = f ⟨k, hk⟩ := by
  obtain ⟨position, hposition, rfl⟩ := h
  congr 1
  exact Fin.ext (by exact_mod_cast hposition)

/-- **A column action from its exported facts**: block `b` of row `t` of the summed rows. -/
theorem action3_slice (hc : 1 ≤ c) (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    (left right : Fin 3 → ExactMatrix q n 1 m) (a₀ a₁ : Fin 2 → ExactMatrix q n 1 c)
    {F₀ F₁ F₂ : Fin (c + c) → ExactMatrix q n 1 (c + c)}
    (hlane : ∀ i : Fin (c + c), ∀ t : Fin 3,
      ![F₀ i, F₁ i, F₂ i] t = placeCol (c + c) i (laneAt dec (left t) (right t) a₀ a₁ i))
    {x₀₀ x₀₁ x₁₀ x₁₁ x₂₀ x₂₁ : ExactMatrix q n 1 (c + c)}
    (g₀₀ : familyGetStatic F₀ 0 x₀₀) (g₀₁ : familyGetStatic F₀ 1 x₀₁)
    (g₁₀ : familyGetStatic F₁ 0 x₁₀) (g₁₁ : familyGetStatic F₁ 1 x₁₁)
    (g₂₀ : familyGetStatic F₂ 0 x₂₀) (g₂₁ : familyGetStatic F₂ 1 x₂₁)
    {body : Nat → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → Prop}
    (hstep : ∀ i current next (hi : i + 2 < c + c), body i current next →
      next = current + (F₀ ⟨i + 2, hi⟩, F₁ ⟨i + 2, hi⟩, F₂ ⟨i + 2, hi⟩, ()))
    {final : ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      Unit}
    (hloop : MxxIR.IterRuns body (c + c - 2) (x₀₀ + x₀₁, x₁₀ + x₁₁, x₂₀ + x₂₁, ()) final)
    (t : Fin 3) (b : Fin 2) {S : ExactMatrix q n 1 c}
    (hS : sliceMatrix (![final.1, final.2.1, final.2.2.1] t) 0 1 ((b.val * c : Nat) : Int)
      ((b.val * c + c : Nat) : Int) S) :
    S = MxxExponentLut.pairMul ![left t, right t] (stackDigits dec (a₀ b) (a₁ b)) := by
  have h0 : 0 < c + c := by omega
  have h1 : 1 < c + c := by omega
  rw [familyGetStatic_eq (k := 0) h0 g₀₀, familyGetStatic_eq (k := 1) h1 g₀₁,
    familyGetStatic_eq (k := 0) h0 g₁₀, familyGetStatic_eq (k := 1) h1 g₁₁,
    familyGetStatic_eq (k := 0) h0 g₂₀, familyGetStatic_eq (k := 1) h1 g₂₁] at hloop
  refine action_slice hc dec left right a₀ a₁ (f₀ := F₀) (f₁ := F₁) (f₂ := F₂)
    (fun j t ↦ ?_) rfl (fun i current next hi h ↦ hstep i current next (by omega) h) hloop t b hS
  have e : ![F₀, F₁, F₂] t j = ![F₀ j, F₁ j, F₂ j] t := by fin_cases t <;> rfl
  rw [e]
  exact hlane j t

/-- **A public multiplication site from its exported facts** (`mul_public_cols` on the blocks of
the column action of the left key rows and row by the stacked digits of the right key). -/
theorem mul_public_facts (hn : 0 < n) (hq : 1 < q) (hc : 1 ≤ c) {backend : BackendContext}
    {base digits : Int} (L : RegularLayout q) (hL : backend.regularLayout q n = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = m)
    {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    {sm α : ErrorPoly n} {K : Nat} (hα : SmulGain α K)
    {Aa : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {ca : Fin 2 → ExactMatrix q n 1 m} {Ba : Nat}
    (ha : Rel sm Aa (fun j ↦ reducePoly q n (α * unitPair sm j) • G) ca Ba)
    {As : Fin 2 → Fin 2 → ExactMatrix q n 1 c} {ts cs : Fin 2 → ExactMatrix q n 1 c} {Bs : Nat}
    (hs : Rel sm As ts cs Bs)
    {payload : ExactMatrix q n 1 1} (hpayload : payload = fun _ _ ↦ reducePoly q n α)
    {F₀ F₁ F₂ : Fin (c + c) → ExactMatrix q n 1 (c + c)}
    (hlane : ∀ i : Fin (c + c), ∀ t : Fin 3,
      ![F₀ i, F₁ i, F₂ i] t = placeCol (c + c) i (laneAt (decOf L hm)
        (![Aa 0 0, Aa 1 0, ca 0] t) (![Aa 0 1, Aa 1 1, ca 1] t) (As 0) (As 1) i))
    {x₀₀ x₀₁ x₁₀ x₁₁ x₂₀ x₂₁ : ExactMatrix q n 1 (c + c)}
    (g₀₀ : familyGetStatic F₀ 0 x₀₀) (g₀₁ : familyGetStatic F₀ 1 x₀₁)
    (g₁₀ : familyGetStatic F₁ 0 x₁₀) (g₁₁ : familyGetStatic F₁ 1 x₁₁)
    (g₂₀ : familyGetStatic F₂ 0 x₂₀) (g₂₁ : familyGetStatic F₂ 1 x₂₁)
    {body : Nat → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → Prop}
    (hstep : ∀ i current next (hi : i + 2 < c + c), body i current next →
      next = current + (F₀ ⟨i + 2, hi⟩, F₁ ⟨i + 2, hi⟩, F₂ ⟨i + 2, hi⟩, ()))
    {final : ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      Unit}
    (hloop : MxxIR.IterRuns body (c + c - 2) (x₀₀ + x₀₁, x₁₀ + x₁₁, x₂₀ + x₂₁, ()) final)
    {A' : Fin 2 → Fin 2 → ExactMatrix q n 1 c} {Y c' : Fin 2 → ExactMatrix q n 1 c}
    (hA' : ∀ k b, sliceMatrix (![final.1, final.2.1] k) 0 1 ((b.val * c : Nat) : Int)
      ((b.val * c + c : Nat) : Int) (A' k b))
    (hY : ∀ b, sliceMatrix final.2.2.1 0 1 ((b.val * c : Nat) : Int) ((b.val * c + c : Nat) : Int)
      (Y b))
    (hc' : ∀ b, c' b = Y b + matrixMulScalarRight (cs b) payload) :
    Rel sm A' (fun j ↦ reducePoly q n α • ts j) c' ((m + m) * n * Ba * (L.base / 2) + K * Bs) := by
  have hact := action3_slice hc (decOf L hm) ![Aa 0 0, Aa 1 0, ca 0] ![Aa 0 1, Aa 1 1, ca 1]
    (As 0) (As 1) hlane g₀₀ g₀₁ g₁₀ g₁₁ g₂₀ g₂₁ hstep hloop
  refine mul_public_cols hn hq L hL hexact hm hG hα ha hs hpayload (fun k b ↦ ?_) (fun b ↦ ?_)
  · have := hact (![0, 1] k) b (S := A' k b) (by fin_cases k <;> exact hA' _ b)
    rw [this]
    fin_cases k <;> simp [pair_eta]
  · rw [hc' b, hact 2 b (hY b)]
    simp [pair_eta]

/-- **A private multiplication site from its exported facts** (`mul_private_cols` on the blocks of
the column action of the key rows and row by the stacked digits of the RHS `(top, bot)`). -/
theorem mul_private_facts (hn : 0 < n) (hq : 1 < q) (hc : 1 ≤ c) {backend : BackendContext}
    {base digits : Int} (L : RegularLayout q) (hL : backend.regularLayout q n = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = m)
    {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    {sm sp μ : ErrorPoly n} {A : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    {x : Fin 2 → ExactMatrix q n 1 m} {B : Nat}
    (henc : Rel sm A (fun j ↦ reducePoly q n (μ * unitPair sp j) • G) x B)
    {top bot : Fin 2 → ExactMatrix q n 1 c} {T : Fin 2 → ExactMatrix q n 1 c}
    {eB : Fin 2 → ErrorMatrix n 1 c} {BB : Nat}
    (hrhs : ∀ j, reducePoly q n sp • top j + bot j = T j + reduceMatrix q n 1 c (eB j))
    (heB : ∀ j, CoeffBound (eB j) BB) (hμ : polyNorm μ ≤ 1)
    {F₀ F₁ F₂ : Fin (c + c) → ExactMatrix q n 1 (c + c)}
    (hlane : ∀ i : Fin (c + c), ∀ t : Fin 3,
      ![F₀ i, F₁ i, F₂ i] t = placeCol (c + c) i (laneAt (decOf L hm)
        (![A 0 0, A 1 0, x 0] t) (![A 0 1, A 1 1, x 1] t) top bot i))
    {x₀₀ x₀₁ x₁₀ x₁₁ x₂₀ x₂₁ : ExactMatrix q n 1 (c + c)}
    (g₀₀ : familyGetStatic F₀ 0 x₀₀) (g₀₁ : familyGetStatic F₀ 1 x₀₁)
    (g₁₀ : familyGetStatic F₁ 0 x₁₀) (g₁₁ : familyGetStatic F₁ 1 x₁₁)
    (g₂₀ : familyGetStatic F₂ 0 x₂₀) (g₂₁ : familyGetStatic F₂ 1 x₂₁)
    {body : Nat → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → Prop}
    (hstep : ∀ i current next (hi : i + 2 < c + c), body i current next →
      next = current + (F₀ ⟨i + 2, hi⟩, F₁ ⟨i + 2, hi⟩, F₂ ⟨i + 2, hi⟩, ()))
    {final : ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      Unit}
    (hloop : MxxIR.IterRuns body (c + c - 2) (x₀₀ + x₀₁, x₁₀ + x₁₁, x₂₀ + x₂₁, ()) final)
    {A' : Fin 2 → Fin 2 → ExactMatrix q n 1 c} {x' : Fin 2 → ExactMatrix q n 1 c}
    (hA' : ∀ k b, sliceMatrix (![final.1, final.2.1] k) 0 1 ((b.val * c : Nat) : Int)
      ((b.val * c + c : Nat) : Int) (A' k b))
    (hx' : ∀ b, sliceMatrix final.2.2.1 0 1 ((b.val * c : Nat) : Int) ((b.val * c + c : Nat) : Int)
      (x' b)) :
    Rel sm A' (fun j ↦ reducePoly q n μ • T j) x' ((m + m) * n * B * (L.base / 2) + n * 1 * BB) := by
  have hact := action3_slice hc (decOf L hm) ![A 0 0, A 1 0, x 0] ![A 0 1, A 1 1, x 1]
    top bot hlane g₀₀ g₀₁ g₁₀ g₁₁ g₂₀ g₂₁ hstep hloop
  refine mul_private_cols hn hq L hL hexact hm hG henc hrhs heB hμ (fun k b ↦ ?_) (fun b ↦ ?_)
  · have := hact (![0, 1] k) b (S := A' k b) (by fin_cases k <;> exact hA' _ b)
    rw [this]
    fin_cases k <;> simp [pair_eta]
  · rw [hact 2 b (hx' b)]
    simp [pair_eta]

/-! ## Member sums of encodings -/

/-- The key blocks of a carried six-matrix state (two key rows of two blocks, then the row). -/
def keyOf {r : Nat} (st : ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r ×
    ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r × Unit) :
    Fin 2 → Fin 2 → ExactMatrix q n 1 r :=
  ![![st.1, st.2.1], ![st.2.2.1, st.2.2.2.1]]

/-- The row components of a carried six-matrix state. -/
def rowOf {r : Nat} (st : ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r ×
    ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r × Unit) :
    Fin 2 → ExactMatrix q n 1 r :=
  ![st.2.2.2.2.1, st.2.2.2.2.2.1]

/-- A loop invariant with the iteration bound. -/
theorem iterRuns_bounded {State : Type} {body : Nat → State → State → Prop} {N : Nat}
    {P : Nat → State → Prop} {init : State} (h0 : P 0 init)
    (hstep : ∀ i current next, i < N → P i current → body i current next → P (i + 1) next) :
    ∀ {count final}, MxxIR.IterRuns body count init final → count ≤ N → P count final := by
  intro count final h
  induction h with
  | zero => intro _; exact h0
  | step _ run ih => intro hle; exact hstep _ _ _ (by omega) (ih h0 (by omega)) run

/-- **A sequential member sum of encodings.** The initial state encodes member `0`, iteration
`i` adds an encoding of member `i + 1`: the final state encodes the sum of the members. -/
theorem rel_sum_loop {r : Nat} {sm : ErrorPoly n}
    {body : Nat → (ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r ×
      ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r × Unit) →
      (ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r ×
      ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r × Unit) → Prop}
    {count : Nat} {init final : ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r ×
      ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r × Unit}
    (T : Nat → Fin 2 → ExactMatrix q n 1 r) {B : Nat}
    (hinit : Rel sm (keyOf init) (T 0) (rowOf init) B)
    (hstep : ∀ i current next, i < count → body i current next →
      ∃ (Km : Fin 2 → Fin 2 → ExactMatrix q n 1 r) (Rm : Fin 2 → ExactMatrix q n 1 r),
        Rel sm Km (T (i + 1)) Rm B ∧ keyOf next = keyOf current + Km ∧
          rowOf next = rowOf current + Rm)
    (hloop : MxxIR.IterRuns body count init final) :
    Rel sm (keyOf final) (∑ m : Fin (count + 1), T m) (rowOf final) ((count + 1) * B) := by
  refine iterRuns_bounded (N := count)
    (P := fun i st ↦ Rel sm (keyOf st) (∑ m : Fin (i + 1), T m) (rowOf st) ((i + 1) * B))
    (by simpa using hinit) (fun i current next hi hP hb ↦ ?_) hloop le_rfl
  obtain ⟨Km, Rm, hm, hk, hr⟩ := hstep i current next hi hb
  rw [hk, hr, Fin.sum_univ_castSucc]
  simp only [Fin.val_castSucc, Fin.val_last]
  exact (hP.add hm).mono (le_of_eq (by ring))

/-! ## The branch loop of a LUT -/

/-- The state a LUT branch loop carries: the row sums, the key sums and the next branch's
switching ciphertext. -/
abbrev LutState (q n r : Nat) :=
  ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r ×
    ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r × ExactMatrix q n 1 r ×
    ExactMatrix q n 1 r × ExactMatrix q n 1 r × Unit

def LutState.rows {r : Nat} (st : LutState q n r) : Fin 2 → ExactMatrix q n 1 r :=
  ![st.1, st.2.1]

def LutState.keys {r : Nat} (st : LutState q n r) : Fin 2 → Fin 2 → ExactMatrix q n 1 r :=
  ![![st.2.2.1, st.2.2.2.1], ![st.2.2.2.2.1, st.2.2.2.2.2.1]]

def LutState.next {r : Nat} (st : LutState q n r) : Fin 2 → Fin 2 → ExactMatrix q n 1 r :=
  ![![st.2.2.2.2.2.2.1, st.2.2.2.2.2.2.2.1], ![st.2.2.2.2.2.2.2.2.1, st.2.2.2.2.2.2.2.2.2.1]]

/-- **The branch loop of a LUT.** It starts from zero sums and the first switching ciphertext;
iteration `i` adds an encoding of branch `i` and reads the ciphertext of branch `i + 1`. -/
theorem lut_loop {r : Nat} {sm : ErrorPoly n} {body : Nat → LutState q n r → LutState q n r → Prop}
    {count : Nat} {init final : LutState q n r} (bAt : Nat → Fin 2 → Fin 2 → ExactMatrix q n 1 r)
    (T : Nat → Fin 2 → ExactMatrix q n 1 r) {B : Nat}
    (hrows : init.rows = 0) (hkeys : init.keys = 0) (hnext : init.next = bAt 0)
    (hstep : ∀ i current next, i < count → current.next = bAt i → body i current next →
      ∃ (K : Fin 2 → Fin 2 → ExactMatrix q n 1 r) (R : Fin 2 → ExactMatrix q n 1 r),
        Rel sm K (T i) R B ∧ next.keys = current.keys + K ∧ next.rows = current.rows + R ∧
          next.next = bAt (i + 1))
    (hloop : MxxIR.IterRuns body count init final) :
    Rel sm final.keys (∑ m : Fin count, T m) final.rows (count * B) ∧ final.next = bAt count := by
  refine iterRuns_bounded (N := count)
    (P := fun i st ↦ Rel sm st.keys (∑ m : Fin i, T m) st.rows (i * B) ∧ st.next = bAt i)
    ⟨?_, hnext⟩ (fun i current next hi hP hb ↦ ?_) hloop le_rfl
  · rw [hkeys, hrows]
    simpa using (Rel.zero (q := q) (m := r) (sm := sm))
  obtain ⟨K, R, hm, hk, hr, hb'⟩ := hstep i current next hi hP.2 hb
  refine ⟨?_, hb'⟩
  rw [hk, hr, Fin.sum_univ_castSucc]
  simp only [Fin.val_castSucc, Fin.val_last]
  exact (hP.1.add hm).mono (le_of_eq (by ring))

/-- **A LUT branch from its exported facts**: the routed input acts through the switching
ciphertext `b` (first column action, blocks `M`, `X`), the helper through the digits of `M`
(second column action, row blocks `Y`); the branch row `Y + X` encodes
`σ(μ) (σ(sp) b₀ + b₁)` under the key `P · D(M)`. -/
theorem lut_branch_facts (hn : 0 < n) (hq : 1 < q) (hc : 1 ≤ m) {backend : BackendContext}
    {base digits : Int} (L : RegularLayout q) (hL : backend.regularLayout q n = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = m)
    {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    {log : Nat} (hpow : n = 2 ^ log) {index : Int} (hodd : Odd index.toNat)
    {sm sp μ : ErrorPoly n} {A : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    {x : Fin 2 → ExactMatrix q n 1 m} {B : Nat}
    (henc : Rel sm A (fun j ↦ reducePoly q n (μ * unitPair sp j) • G) x B)
    {rA : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {rx : Fin 2 → ExactMatrix q n 1 m}
    (hrA : ∀ k i, ringAutomorphismRuns index (A k i) (rA k i))
    (hrx : ∀ i, ringAutomorphismRuns index (x i) (rx i))
    (b : Fin 2 → Fin 2 → ExactMatrix q n 1 m)
    {h : Fin 2 → ExactMatrix q n 1 m} {P : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {Bh : Nat}
    (hhelp : Rel sm P (fun j ↦ reducePoly q n (unitPair (substitution index.toNat hodd sm) j) • G)
      h Bh)
    -- The switching action.
    {F₀ F₁ F₂ : Fin (m + m) → ExactMatrix q n 1 (m + m)}
    (hlane : ∀ i : Fin (m + m), ∀ t : Fin 3,
      ![F₀ i, F₁ i, F₂ i] t = placeCol (m + m) i (laneAt (decOf L hm)
        (![rA 0 0, rA 1 0, rx 0] t) (![rA 0 1, rA 1 1, rx 1] t) (b 0) (b 1) i))
    {x₀₀ x₀₁ x₁₀ x₁₁ x₂₀ x₂₁ : ExactMatrix q n 1 (m + m)}
    (g₀₀ : familyGetStatic F₀ 0 x₀₀) (g₀₁ : familyGetStatic F₀ 1 x₀₁)
    (g₁₀ : familyGetStatic F₁ 0 x₁₀) (g₁₁ : familyGetStatic F₁ 1 x₁₁)
    (g₂₀ : familyGetStatic F₂ 0 x₂₀) (g₂₁ : familyGetStatic F₂ 1 x₂₁)
    {body : Nat → ExactMatrix q n 1 (m + m) × ExactMatrix q n 1 (m + m) ×
      ExactMatrix q n 1 (m + m) × Unit → ExactMatrix q n 1 (m + m) × ExactMatrix q n 1 (m + m) ×
      ExactMatrix q n 1 (m + m) × Unit → Prop}
    (hstep : ∀ i current next (hi : i + 2 < m + m), body i current next →
      next = current + (F₀ ⟨i + 2, hi⟩, F₁ ⟨i + 2, hi⟩, F₂ ⟨i + 2, hi⟩, ()))
    {final : ExactMatrix q n 1 (m + m) × ExactMatrix q n 1 (m + m) × ExactMatrix q n 1 (m + m) ×
      Unit}
    (hloop : MxxIR.IterRuns body (m + m - 2) (x₀₀ + x₀₁, x₁₀ + x₁₁, x₂₀ + x₂₁, ()) final)
    {M : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {X : Fin 2 → ExactMatrix q n 1 m}
    (hM : ∀ k j, sliceMatrix (![final.1, final.2.1] k) 0 1 ((j.val * m : Nat) : Int)
      ((j.val * m + m : Nat) : Int) (M k j))
    (hX : ∀ j, X j = MxxExponentLut.pairMul ![rx 0, rx 1] (stackDigits (decOf L hm) (b 0 j) (b 1 j)))
    -- The mask action.
    {E₀ E₁ E₂ : Fin (m + m) → ExactMatrix q n 1 (m + m)}
    (hlane' : ∀ i : Fin (m + m), ∀ t : Fin 3,
      ![E₀ i, E₁ i, E₂ i] t = placeCol (m + m) i (laneAt (decOf L hm)
        (![P 0 0, P 1 0, h 0] t) (![P 0 1, P 1 1, h 1] t) (M 0) (M 1) i))
    {y₀₀ y₀₁ y₁₀ y₁₁ y₂₀ y₂₁ : ExactMatrix q n 1 (m + m)}
    (e₀₀ : familyGetStatic E₀ 0 y₀₀) (e₀₁ : familyGetStatic E₀ 1 y₀₁)
    (e₁₀ : familyGetStatic E₁ 0 y₁₀) (e₁₁ : familyGetStatic E₁ 1 y₁₁)
    (e₂₀ : familyGetStatic E₂ 0 y₂₀) (e₂₁ : familyGetStatic E₂ 1 y₂₁)
    {body' : Nat → ExactMatrix q n 1 (m + m) × ExactMatrix q n 1 (m + m) ×
      ExactMatrix q n 1 (m + m) × Unit → ExactMatrix q n 1 (m + m) × ExactMatrix q n 1 (m + m) ×
      ExactMatrix q n 1 (m + m) × Unit → Prop}
    (hstep' : ∀ i current next (hi : i + 2 < m + m), body' i current next →
      next = current + (E₀ ⟨i + 2, hi⟩, E₁ ⟨i + 2, hi⟩, E₂ ⟨i + 2, hi⟩, ()))
    {final' : ExactMatrix q n 1 (m + m) × ExactMatrix q n 1 (m + m) ×
      ExactMatrix q n 1 (m + m) × Unit}
    (hloop' : MxxIR.IterRuns body' (m + m - 2) (y₀₀ + y₀₁, y₁₀ + y₁₁, y₂₀ + y₂₁, ()) final')
    {Y : Fin 2 → ExactMatrix q n 1 m}
    (hY : ∀ j, Y j = MxxExponentLut.pairMul ![h 0, h 1] (stackDigits (decOf L hm) (M 0 j) (M 1 j))) :
    Rel sm (fun k j ↦ MxxExponentLut.pairMul (P k) (stackDigits (decOf L hm) (M 0 j) (M 1 j)))
      (fun j ↦ reducePoly q n (substitution index.toNat hodd μ) •
        (reducePoly q n (substitution index.toNat hodd sp) • b 0 j + b 1 j))
      (fun j ↦ Y j + X j)
      ((m + m) * n * Bh * (L.base / 2) + (m + m) * n * B * (L.base / 2)) := by
  have hact := action3_slice hc (decOf L hm) ![rA 0 0, rA 1 0, rx 0] ![rA 0 1, rA 1 1, rx 1]
    (b 0) (b 1) hlane g₀₀ g₀₁ g₁₀ g₁₁ g₂₀ g₂₁ hstep hloop
  refine lut_branch_site hn hq L hL hexact hm hG hpow hodd henc hrA hrx b hhelp
    (fun k j ↦ ?_) hX hY
  have := hact (![0, 1] k) j (S := M k j) (by fin_cases k <;> exact hM _ j)
  rw [this]
  fin_cases k <;> rfl

/-- Member `z` of a family, zero outside it. -/
def familyAtInt {α : Type} [Zero α] {K : Nat} (f : Fin K → α) (z : Int) : α :=
  if h : 0 ≤ z ∧ z.toNat < K then f ⟨z.toNat, h.2⟩ else 0

theorem familyGetDynamic_at {α : Type} [Zero α] {K : Nat} {f : Fin K → α} {z : Int} {x : α}
    (h : familyGetDynamic f z x) : x = familyAtInt f z := by
  obtain ⟨position, hposition, rfl⟩ := h
  have h0 : 0 ≤ z := by rw [← hposition]; exact Int.natCast_nonneg _
  have h1 : z.toNat < K := by rw [← hposition]; simp
  rw [familyAtInt, dif_pos ⟨h0, h1⟩]
  congr 1
  apply Fin.ext
  show position.val = z.toNat
  omega

theorem familyGetDynamic_pos {α : Type} {K : Nat} {f : Fin K → α} {z : Int} {x : α}
    (h : familyGetDynamic f z x) : ∃ pos : Fin K, ((pos : Nat) : Int) = z ∧ x = f pos :=
  h

/-- **A LUT**: the branch loop over the first `W - 1` branches and the last branch after it. -/
theorem lut_total {r : Nat} {sm : ErrorPoly n} {body : Nat → LutState q n r → LutState q n r → Prop}
    {W : Nat} {init final : LutState q n r} (bAt : Nat → Fin 2 → Fin 2 → ExactMatrix q n 1 r)
    (T : Nat → Fin 2 → ExactMatrix q n 1 r) {B : Nat}
    (hrows : init.rows = 0) (hkeys : init.keys = 0) (hnext : init.next = bAt 0)
    (hstep : ∀ i current next, i < W - 1 → current.next = bAt i → body i current next →
      ∃ (K : Fin 2 → Fin 2 → ExactMatrix q n 1 r) (R : Fin 2 → ExactMatrix q n 1 r),
        Rel sm K (T i) R B ∧ next.keys = current.keys + K ∧ next.rows = current.rows + R ∧
          next.next = bAt (i + 1))
    (hloop : MxxIR.IterRuns body (W - 1) init final) (hW : 1 ≤ W)
    {Klast : Fin 2 → Fin 2 → ExactMatrix q n 1 r} {Rlast rows : Fin 2 → ExactMatrix q n 1 r}
    (hlast : final.next = bAt (W - 1) → Rel sm Klast (T (W - 1)) Rlast B)
    (hrowsum : rows = final.rows + Rlast) :
    Rel sm (final.keys + Klast) (∑ i : Fin W, T i) rows (W * B) := by
  obtain ⟨hsum, hb⟩ := lut_loop bAt T hrows hkeys hnext hstep hloop
  have h := hsum.add (hlast hb)
  obtain ⟨W', rfl⟩ : ∃ W', W = W' + 1 := ⟨W - 1, by omega⟩
  simp only [Nat.add_sub_cancel] at h
  rw [hrowsum, Fin.sum_univ_castSucc]
  simp only [Fin.val_castSucc, Fin.val_last]
  exact h.mono (le_of_eq (by ring))

/-- The substitution `X ↦ X^k` for an odd `k`, the identity otherwise. -/
noncomputable def substT (k : Nat) : ErrorPoly n →+* ErrorPoly n :=
  if h : Odd k then substitution k h else RingHom.id _

theorem substT_eq {k : Nat} (h : Odd k) : (substT k : ErrorPoly n →+* ErrorPoly n) =
    substitution k h := by
  simp [substT, h]

/-- The target of a LUT branch with routing index `index` and switching ciphertext `b`. -/
noncomputable def branchTarget (index : Int) (sp μ : ErrorPoly n) (b : Fin 2 → Fin 2 → ExactMatrix q n 1 m) :
    Fin 2 → ExactMatrix q n 1 m :=
  fun j ↦ reducePoly q n (substT index.toNat μ) • (reducePoly q n (substT index.toNat sp) • b 0 j + b 1 j)

theorem branchTarget_eq {index : Int} (hodd : Odd index.toNat) (sp μ : ErrorPoly n)
    (b : Fin 2 → Fin 2 → ExactMatrix q n 1 m) :
    (fun j ↦ reducePoly q n (substitution index.toNat hodd μ) •
      (reducePoly q n (substitution index.toNat hodd sp) • b 0 j + b 1 j)) =
      branchTarget index sp μ b := by
  funext j
  rw [branchTarget, substT_eq hodd]

/-- `lut_total` with the branch targets read from the carried switching ciphertexts. -/
theorem lut_total' {r : Nat} {sm : ErrorPoly n} {body : Nat → LutState q n r → LutState q n r → Prop}
    {W : Nat} {init final : LutState q n r} (bAt : Nat → Fin 2 → Fin 2 → ExactMatrix q n 1 r)
    (index : Nat → Int) (sp μ : ErrorPoly n) {B : Nat}
    (hrows : init.rows = 0) (hkeys : init.keys = 0) (hnext : init.next = bAt 0)
    (hstep : ∀ i current next, i < W - 1 → body i current next →
      ∃ (K : Fin 2 → Fin 2 → ExactMatrix q n 1 r) (R : Fin 2 → ExactMatrix q n 1 r),
        Rel sm K (branchTarget (index i) sp μ current.next) R B ∧ next.keys = current.keys + K ∧
          next.rows = current.rows + R ∧ next.next = bAt (i + 1))
    (hloop : MxxIR.IterRuns body (W - 1) init final) (hW : 1 ≤ W)
    {Klast : Fin 2 → Fin 2 → ExactMatrix q n 1 r} {Rlast rows : Fin 2 → ExactMatrix q n 1 r}
    (hlast : Rel sm Klast (branchTarget (index (W - 1)) sp μ final.next) Rlast B)
    (hrowsum : rows = final.rows + Rlast) :
    Rel sm (final.keys + Klast) (∑ i : Fin W, branchTarget (index i) sp μ (bAt i)) rows (W * B) := by
  refine lut_total bAt (fun i ↦ branchTarget (index i) sp μ (bAt i)) hrows hkeys hnext
    (fun i current next hi hcur hb ↦ ?_) hloop hW (fun hb ↦ ?_) hrowsum
  · obtain ⟨K, R, hrel, h1, h2, h3⟩ := hstep i current next hi hb
    refine ⟨K, R, ?_, h1, h2, h3⟩
    show Rel sm K (branchTarget (index i) sp μ (bAt i)) R B
    rw [← hcur]
    exact hrel
  · show Rel sm Klast (branchTarget (index (W - 1)) sp μ (bAt (W - 1))) Rlast B
    rw [← hb]
    exact hlast

/-- **The end of a LUT**, from its summed branch targets (`lut_finish_one` with the branch
substitutions `substT`). -/
theorem lut_finish_branches {W : Nat} (hn : 0 < n) {sm sp μ ν Δ : ErrorPoly n}
    (index : Nat → Int) (hσμ : ∀ i : Fin W, polyNorm (substT (index i).toNat μ) ≤ 1)
    (bAt : Nat → Fin 2 → Fin 2 → ExactMatrix q n 1 m)
    {K : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {R : Fin 2 → ExactMatrix q n 1 m} {Bs : Nat}
    (hsum : Rel sm K (∑ i : Fin W, branchTarget (index i) sp μ (bAt i)) R Bs)
    {G : ExactMatrix q n 1 m} {C : Fin W → ExactPoly q n} {eB : Fin W → Fin 2 → ErrorMatrix n 1 m}
    {BB : Nat} (hswitch : ∀ (i : Fin W) j, reducePoly q n (substT (index i).toNat sp) • bAt i 0 j +
      bAt i 1 j = (C i * reducePoly q n (Δ * unitPair sp j)) • G + reduceMatrix q n 1 m (eB i j))
    (heB : ∀ i j, CoeffBound (eB i j) BB)
    (hwalsh : ∑ i : Fin W, reducePoly q n (substT (index i).toNat μ) * C i = reducePoly q n ν) :
    Rel sm K (fun j ↦ reducePoly q n (Δ * ν * unitPair sp j) • G) R (Bs + W * (n * 1 * BB)) := by
  refine lut_finish_one hn (fun i x ↦ substT (index i).toNat x) hσμ ?_ hswitch heB hwalsh
  refine Rel.target_eq hsum (funext fun j ↦ ?_)
  simp only [Finset.sum_apply, branchTarget]

/-- **The key blocks of a column action** from its exported facts: block `b` of key row `k` is
the stacked product of the left key row `k` with the block's stacked digits. -/
theorem action_key_facts (hc : 1 ≤ c) (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    (A : Fin 2 → Fin 2 → ExactMatrix q n 1 m) (x : Fin 2 → ExactMatrix q n 1 m)
    (a₀ a₁ : Fin 2 → ExactMatrix q n 1 c)
    {F₀ F₁ F₂ : Fin (c + c) → ExactMatrix q n 1 (c + c)}
    (hlane : ∀ i : Fin (c + c), ∀ t : Fin 3,
      ![F₀ i, F₁ i, F₂ i] t = placeCol (c + c) i (laneAt dec (![A 0 0, A 1 0, x 0] t)
        (![A 0 1, A 1 1, x 1] t) a₀ a₁ i))
    {x₀₀ x₀₁ x₁₀ x₁₁ x₂₀ x₂₁ : ExactMatrix q n 1 (c + c)}
    (g₀₀ : familyGetStatic F₀ 0 x₀₀) (g₀₁ : familyGetStatic F₀ 1 x₀₁)
    (g₁₀ : familyGetStatic F₁ 0 x₁₀) (g₁₁ : familyGetStatic F₁ 1 x₁₁)
    (g₂₀ : familyGetStatic F₂ 0 x₂₀) (g₂₁ : familyGetStatic F₂ 1 x₂₁)
    {body : Nat → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → Prop}
    (hstep : ∀ i current next (hi : i + 2 < c + c), body i current next →
      next = current + (F₀ ⟨i + 2, hi⟩, F₁ ⟨i + 2, hi⟩, F₂ ⟨i + 2, hi⟩, ()))
    {final : ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      Unit}
    (hloop : MxxIR.IterRuns body (c + c - 2) (x₀₀ + x₀₁, x₁₀ + x₁₁, x₂₀ + x₂₁, ()) final)
    {A' : Fin 2 → Fin 2 → ExactMatrix q n 1 c}
    (hA' : ∀ k b, sliceMatrix (![final.1, final.2.1] k) 0 1 ((b.val * c : Nat) : Int)
      ((b.val * c + c : Nat) : Int) (A' k b)) :
    A' = fun k b ↦ MxxExponentLut.pairMul (A k) (stackDigits dec (a₀ b) (a₁ b)) := by
  have hact := action3_slice hc dec ![A 0 0, A 1 0, x 0] ![A 0 1, A 1 1, x 1] a₀ a₁ hlane
    g₀₀ g₀₁ g₁₀ g₁₁ g₂₀ g₂₁ hstep hloop
  funext k b
  have := hact (![0, 1] k) b (S := A' k b) (by fin_cases k <;> exact hA' _ b)
  rw [this]
  fin_cases k <;> simp [pair_eta]

end LHProof
