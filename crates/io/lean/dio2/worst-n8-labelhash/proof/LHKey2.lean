import LHSite
import LHColumn2

/-!
# Key-only column actions

The obfuscation lowers a Program step in key-only form: its column action has two rows (the key
rows) instead of three. `action_key_facts2` is the key-only counterpart of
`LHProof.action_key_facts`: the summed key blocks are the stacked products of the left key rows,
in the same canonical form, so the keys of a step agree between the two stages when their
operands do.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut RefreshTopProof.Gen

variable {q n m c : Nat}

/-- A key-only column action from its exported facts: block `b` of key row `t`. -/
theorem action2_slice (hc : 1 ≤ c) (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    (left right : Fin 2 → ExactMatrix q n 1 m) (a₀ a₁ : Fin 2 → ExactMatrix q n 1 c)
    {F₀ F₁ : Fin (c + c) → ExactMatrix q n 1 (c + c)}
    (hlane : ∀ i : Fin (c + c), ∀ t : Fin 2,
      ![F₀ i, F₁ i] t = placeCol (c + c) i (laneAt dec (left t) (right t) a₀ a₁ i))
    {x₀₀ x₀₁ x₁₀ x₁₁ : ExactMatrix q n 1 (c + c)}
    (g₀₀ : familyGetStatic F₀ 0 x₀₀) (g₀₁ : familyGetStatic F₀ 1 x₀₁)
    (g₁₀ : familyGetStatic F₁ 0 x₁₀) (g₁₁ : familyGetStatic F₁ 1 x₁₁)
    {body : Nat → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × Unit →
      ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × Unit → Prop}
    (hstep : ∀ i current next (hi : i + 2 < c + c), body i current next →
      next = current + (F₀ ⟨i + 2, hi⟩, F₁ ⟨i + 2, hi⟩, ()))
    {final : ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × Unit}
    (hloop : MxxIR.IterRuns body (c + c - 2) (x₀₀ + x₀₁, x₁₀ + x₁₁, ()) final)
    (t : Fin 2) (b : Fin 2) {S : ExactMatrix q n 1 c}
    (hS : sliceMatrix (![final.1, final.2.1] t) 0 1 ((b.val * c : Nat) : Int)
      ((b.val * c + c : Nat) : Int) S) :
    S = MxxExponentLut.pairMul ![left t, right t] (stackDigits dec (a₀ b) (a₁ b)) := by
  have h0 : 0 < c + c := by omega
  have h1 : 1 < c + c := by omega
  rw [familyGetStatic_eq (k := 0) h0 g₀₀, familyGetStatic_eq (k := 1) h1 g₀₁,
    familyGetStatic_eq (k := 0) h0 g₁₀, familyGetStatic_eq (k := 1) h1 g₁₁] at hloop
  funext r k
  rw [Subsingleton.elim r 0, slice_block b hS k]
  refine column_action2 hc dec left right a₀ a₁ (f₀ := F₀) (f₁ := F₁) (fun j t ↦ ?_) rfl
    (fun i current next hi h ↦ hstep i current next (by omega) h) hloop t b k
  have e : ![F₀, F₁] t j = ![F₀ j, F₁ j] t := by fin_cases t <;> rfl
  rw [e]
  exact hlane j t

/-- **The key blocks of a key-only column action**: block `b` of key row `k` is the stacked
product of the left key row `k` with the block's stacked digits. -/
theorem action_key_facts2 (hc : 1 ≤ c) (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    (A : Fin 2 → Fin 2 → ExactMatrix q n 1 m) (a₀ a₁ : Fin 2 → ExactMatrix q n 1 c)
    {F₀ F₁ : Fin (c + c) → ExactMatrix q n 1 (c + c)}
    (hlane : ∀ i : Fin (c + c), ∀ t : Fin 2,
      ![F₀ i, F₁ i] t = placeCol (c + c) i (laneAt dec (![A 0 0, A 1 0] t)
        (![A 0 1, A 1 1] t) a₀ a₁ i))
    {x₀₀ x₀₁ x₁₀ x₁₁ : ExactMatrix q n 1 (c + c)}
    (g₀₀ : familyGetStatic F₀ 0 x₀₀) (g₀₁ : familyGetStatic F₀ 1 x₀₁)
    (g₁₀ : familyGetStatic F₁ 0 x₁₀) (g₁₁ : familyGetStatic F₁ 1 x₁₁)
    {body : Nat → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × Unit →
      ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × Unit → Prop}
    (hstep : ∀ i current next (hi : i + 2 < c + c), body i current next →
      next = current + (F₀ ⟨i + 2, hi⟩, F₁ ⟨i + 2, hi⟩, ()))
    {final : ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × Unit}
    (hloop : MxxIR.IterRuns body (c + c - 2) (x₀₀ + x₀₁, x₁₀ + x₁₁, ()) final)
    {A' : Fin 2 → Fin 2 → ExactMatrix q n 1 c}
    (hA' : ∀ k b, sliceMatrix (![final.1, final.2.1] k) 0 1 ((b.val * c : Nat) : Int)
      ((b.val * c + c : Nat) : Int) (A' k b)) :
    A' = fun k b ↦ MxxExponentLut.pairMul (A k) (stackDigits dec (a₀ b) (a₁ b)) := by
  funext k b
  rw [action2_slice hc dec ![A 0 0, A 1 0] ![A 0 1, A 1 1] a₀ a₁ hlane g₀₀ g₀₁ g₁₀ g₁₁ hstep
    hloop k b (hA' k b)]
  fin_cases k <;> simp [pair_eta]

/-- **The canonical key of a LUT branch**: the input key `A` routed by the automorphism `index`
and switched by the branch's ciphertext `b` (`M`), then masked by the helper key `P`. -/
noncomputable def lutBranchKey (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1) (index : Int)
    (A b P : Fin 2 → Fin 2 → ExactMatrix q n 1 m) : Fin 2 → Fin 2 → ExactMatrix q n 1 m :=
  fun k j ↦ MxxExponentLut.pairMul (P k) (stackDigits dec
    (MxxExponentLut.pairMul (fun i ↦ ringAutomorphism index.toNat (A 0 i))
      (stackDigits dec (b 0 j) (b 1 j)))
    (MxxExponentLut.pairMul (fun i ↦ ringAutomorphism index.toNat (A 1 i))
      (stackDigits dec (b 0 j) (b 1 j))))

theorem routed_eq {index : Int} {A rA : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    (hrA : ∀ k i, ringAutomorphismRuns index (A k i) (rA k i)) (k : Fin 2) :
    ![rA k 0, rA k 1] = fun i ↦ ringAutomorphism index.toNat (A k i) := by
  funext i
  fin_cases i
  · exact (hrA k 0).2.2.2
  · exact (hrA k 1).2.2.2

/-- **The key of a key-only LUT branch** from its two key-only column actions (the switching
action of the routed key `rA` by `b`, and the mask action of the helper key `P` by its blocks). -/
theorem lut_branch_keys2 (hc : 1 ≤ m) (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    {index : Int} {A rA : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    (hrA : ∀ k i, ringAutomorphismRuns index (A k i) (rA k i))
    (b P : Fin 2 → Fin 2 → ExactMatrix q n 1 m)
    {F₀ F₁ : Fin (m + m) → ExactMatrix q n 1 (m + m)}
    (hlane : ∀ i : Fin (m + m), ∀ t : Fin 2,
      ![F₀ i, F₁ i] t = placeCol (m + m) i (laneAt dec (![rA 0 0, rA 1 0] t)
        (![rA 0 1, rA 1 1] t) (b 0) (b 1) i))
    {x₀₀ x₀₁ x₁₀ x₁₁ : ExactMatrix q n 1 (m + m)}
    (g₀₀ : familyGetStatic F₀ 0 x₀₀) (g₀₁ : familyGetStatic F₀ 1 x₀₁)
    (g₁₀ : familyGetStatic F₁ 0 x₁₀) (g₁₁ : familyGetStatic F₁ 1 x₁₁)
    {body : Nat → ExactMatrix q n 1 (m + m) × ExactMatrix q n 1 (m + m) × Unit →
      ExactMatrix q n 1 (m + m) × ExactMatrix q n 1 (m + m) × Unit → Prop}
    (hstep : ∀ i current next (hi : i + 2 < m + m), body i current next →
      next = current + (F₀ ⟨i + 2, hi⟩, F₁ ⟨i + 2, hi⟩, ()))
    {final : ExactMatrix q n 1 (m + m) × ExactMatrix q n 1 (m + m) × Unit}
    (hloop : MxxIR.IterRuns body (m + m - 2) (x₀₀ + x₀₁, x₁₀ + x₁₁, ()) final)
    {M : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    (hM : ∀ k j, sliceMatrix (![final.1, final.2.1] k) 0 1 ((j.val * m : Nat) : Int)
      ((j.val * m + m : Nat) : Int) (M k j))
    {E₀ E₁ : Fin (m + m) → ExactMatrix q n 1 (m + m)}
    (hlane' : ∀ i : Fin (m + m), ∀ t : Fin 2,
      ![E₀ i, E₁ i] t = placeCol (m + m) i (laneAt dec (![P 0 0, P 1 0] t)
        (![P 0 1, P 1 1] t) (M 0) (M 1) i))
    {y₀₀ y₀₁ y₁₀ y₁₁ : ExactMatrix q n 1 (m + m)}
    (e₀₀ : familyGetStatic E₀ 0 y₀₀) (e₀₁ : familyGetStatic E₀ 1 y₀₁)
    (e₁₀ : familyGetStatic E₁ 0 y₁₀) (e₁₁ : familyGetStatic E₁ 1 y₁₁)
    {body' : Nat → ExactMatrix q n 1 (m + m) × ExactMatrix q n 1 (m + m) × Unit →
      ExactMatrix q n 1 (m + m) × ExactMatrix q n 1 (m + m) × Unit → Prop}
    (hstep' : ∀ i current next (hi : i + 2 < m + m), body' i current next →
      next = current + (E₀ ⟨i + 2, hi⟩, E₁ ⟨i + 2, hi⟩, ()))
    {final' : ExactMatrix q n 1 (m + m) × ExactMatrix q n 1 (m + m) × Unit}
    (hloop' : MxxIR.IterRuns body' (m + m - 2) (y₀₀ + y₀₁, y₁₀ + y₁₁, ()) final')
    {K : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    (hK : ∀ k j, sliceMatrix (![final'.1, final'.2.1] k) 0 1 ((j.val * m : Nat) : Int)
      ((j.val * m + m : Nat) : Int) (K k j)) :
    K = lutBranchKey dec index A b P := by
  have eM := action_key_facts2 hc dec rA (b 0) (b 1) hlane g₀₀ g₀₁ g₁₀ g₁₁ hstep hloop hM
  have eK := action_key_facts2 hc dec P (M 0) (M 1) hlane' e₀₀ e₀₁ e₁₀ e₁₁ hstep' hloop' hK
  rw [eK, eM]
  funext k j
  simp only [lutBranchKey]
  rw [show rA 0 = ![rA 0 0, rA 0 1] from (pair_eta _).symm,
    show rA 1 = ![rA 1 0, rA 1 1] from (pair_eta _).symm, routed_eq hrA 0, routed_eq hrA 1]

/-- **The key of a LUT branch of an encoding lowering** (three-row column actions; the third row
carries the ciphertext and does not enter the key). -/
theorem lut_branch_keys3 (hc : 1 ≤ m) (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    {index : Int} {A rA : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    (hrA : ∀ k i, ringAutomorphismRuns index (A k i) (rA k i)) (rx : Fin 2 → ExactMatrix q n 1 m)
    (b P : Fin 2 → Fin 2 → ExactMatrix q n 1 m) (h : Fin 2 → ExactMatrix q n 1 m)
    {F₀ F₁ F₂ : Fin (m + m) → ExactMatrix q n 1 (m + m)}
    (hlane : ∀ i : Fin (m + m), ∀ t : Fin 3,
      ![F₀ i, F₁ i, F₂ i] t = placeCol (m + m) i (laneAt dec (![rA 0 0, rA 1 0, rx 0] t)
        (![rA 0 1, rA 1 1, rx 1] t) (b 0) (b 1) i))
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
    {M : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    (hM : ∀ k j, sliceMatrix (![final.1, final.2.1] k) 0 1 ((j.val * m : Nat) : Int)
      ((j.val * m + m : Nat) : Int) (M k j))
    {E₀ E₁ E₂ : Fin (m + m) → ExactMatrix q n 1 (m + m)}
    (hlane' : ∀ i : Fin (m + m), ∀ t : Fin 3,
      ![E₀ i, E₁ i, E₂ i] t = placeCol (m + m) i (laneAt dec (![P 0 0, P 1 0, h 0] t)
        (![P 0 1, P 1 1, h 1] t) (M 0) (M 1) i))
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
    {K : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    (hK : ∀ k j, sliceMatrix (![final'.1, final'.2.1] k) 0 1 ((j.val * m : Nat) : Int)
      ((j.val * m + m : Nat) : Int) (K k j)) :
    K = lutBranchKey dec index A b P := by
  have eM := action_key_facts hc dec rA rx (b 0) (b 1) hlane g₀₀ g₀₁ g₁₀ g₁₁ g₂₀ g₂₁ hstep hloop hM
  have eK := action_key_facts hc dec P h (M 0) (M 1) hlane' e₀₀ e₀₁ e₁₀ e₁₁ e₂₀ e₂₁ hstep' hloop' hK
  rw [eK, eM]
  funext k j
  simp only [lutBranchKey]
  rw [show rA 0 = ![rA 0 0, rA 0 1] from (pair_eta _).symm,
    show rA 1 = ![rA 1 0, rA 1 1] from (pair_eta _).symm, routed_eq hrA 0, routed_eq hrA 1]

/-- A loop that adds `g i` to `f` at step `i` adds their sum. -/
theorem iterRuns_add_sum {S M : Type} [AddCommMonoid M] {body : Nat → S → S → Prop} (f : S → M)
    (g : Nat → M) {N : Nat} (hstep : ∀ i cur next, i < N → body i cur next → f next = f cur + g i)
    {init final : S} (h : MxxIR.IterRuns body N init final) :
    f final = f init + ∑ i ∈ Finset.range N, g i := by
  induction N generalizing final with
  | zero => cases h; simp
  | succ N ih =>
    obtain ⟨cur, h0, h1⟩ := MxxIR.IterRuns.step_of_succ h
    rw [hstep N cur final (by omega) h1, ih (fun i c nx hi hb ↦ hstep i c nx (by omega) hb) h0,
      Finset.sum_range_succ, add_assoc]

/-- **The keys of a LUT**: the branch loop adds branch `i`'s key `g i b` for the carried
switching ciphertext `b = bAt i`; the last branch adds `g (W - 1) (bAt (W - 1))`. -/
theorem lut_keys_total {r : Nat} {body : Nat → LutState q n r → LutState q n r → Prop} {W : Nat}
    {init final : LutState q n r} (bAt : Nat → Fin 2 → Fin 2 → ExactMatrix q n 1 r)
    (g : Nat → (Fin 2 → Fin 2 → ExactMatrix q n 1 r) → Fin 2 → Fin 2 → ExactMatrix q n 1 r)
    (hkeys : init.keys = 0) (hnext : init.next = bAt 0)
    (hstep : ∀ i current next, i < W - 1 → body i current next →
      next.keys = current.keys + g i current.next ∧ next.next = bAt (i + 1))
    (hloop : MxxIR.IterRuns body (W - 1) init final) (hW : 1 ≤ W)
    {Klast : Fin 2 → Fin 2 → ExactMatrix q n 1 r} (hlast : Klast = g (W - 1) final.next) :
    final.keys + Klast = ∑ i : Fin W, g i (bAt i) := by
  have key : ∀ N, N ≤ W - 1 → ∀ st, MxxIR.IterRuns body N init st →
      st.keys = ∑ i ∈ Finset.range N, g i (bAt i) ∧ st.next = bAt N := by
    intro N
    induction N with
    | zero => intro _ st h; cases h; exact ⟨by simpa using hkeys, hnext⟩
    | succ N ih =>
      intro hN st h
      obtain ⟨cur, h0, h1⟩ := MxxIR.IterRuns.step_of_succ h
      obtain ⟨hk, hn⟩ := ih (by omega) cur h0
      obtain ⟨hk', hn'⟩ := hstep N cur st (by omega) h1
      refine ⟨?_, hn'⟩
      rw [hk', hk, hn, Finset.sum_range_succ]
  obtain ⟨hk, hn⟩ := key (W - 1) le_rfl final hloop
  rw [hk, hlast, hn, ← Finset.sum_range_succ, Nat.sub_add_cancel hW,
    Finset.sum_range (fun i ↦ g i (bAt i))]

/-- **Two loops in lockstep**: a relation between their states that the bodies preserve holds
between their final states. -/
theorem iterRuns_rel2 {S T : Type} {be : Nat → S → S → Prop} {bo : Nat → T → T → Prop}
    (R : S → T → Prop) {N : Nat} {ie fe : S} {io fo : T}
    (he : MxxIR.IterRuns be N ie fe) (ho : MxxIR.IterRuns bo N io fo) (h0 : R ie io)
    (hstep : ∀ i se so se' so', i < N → R se so → be i se se' → bo i so so' → R se' so') :
    R fe fo := by
  induction N generalizing fe fo with
  | zero => cases he; cases ho; exact h0
  | succ N ih =>
    obtain ⟨ce, he0, he1⟩ := MxxIR.IterRuns.step_of_succ he
    obtain ⟨co, ho0, ho1⟩ := MxxIR.IterRuns.step_of_succ ho
    exact hstep N ce co fe fo (by omega)
      (ih he0 ho0 (fun i a b a' b' hi ↦ hstep i a b a' b' (by omega))) he1 ho1

end LHProof
