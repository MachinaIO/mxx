import LHColumn
import ExponentLut

/-!
# A Static LUT of the label-hash evaluation

`EncodingLowering::static_lut` (`crates/exponent-lut/src/rns_bgg/encoding/lowering.rs`) sums one
branch per automorphism `σ`: the routed input `σ(A, c)` acts through the stacked digits of the
switching ciphertext `b_σ` (`multiply_row_and_public_by_columns`), giving the switched key `M`
and row `X`; the helper `h` of `σ` then acts through the stacked digits of `M`, giving the key `K`
and row `Y`; the branch row is `Y + X`. The toy evaluation runs at one modulus, so the switched
key is decomposed as it is (no ModDown) and every rebase is the identity.

The helper encodes `(σ(sm), 1) G` under the mask `(sm, 1)`, so its action cancels the switched
mask `σ(sm)`: the branch is an encoding under the original mask `sm` of
`σ(μ) (σ(sp) b_{0j} + b_{1j})`, and the switching ciphertexts turn the sum of the branches into the
table's output.
-/

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut RefreshTopProof.Gen RefreshTopProof.GenFinal
open scoped BigOperators

variable {q n m c : Nat}

/-- The gadget is fixed by every substitution. -/
theorem substituteMatrix_gadget {backend : BackendContext} {base digits : Int}
    {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G) {index : Nat}
    (hodd : Odd index) : substituteMatrix index hodd G = G := by
  funext i j
  obtain ⟨x, hx⟩ := gadgetMatrixRuns_constant hG i j
  simp only [substituteMatrix, hx, substitution_algebraMap]

/-- **Mask switching.** A relation under the switched mask `σ(sm)` with key `M` plus a relation
under `sm` whose target is `σ(sm) M₀ + M₁` is a relation under `sm`. -/
theorem rel_switch {sm smσ : ErrorPoly n} {M K : Fin 2 → Fin 2 → ExactMatrix q n 1 c}
    {tc X Y : Fin 2 → ExactMatrix q n 1 c} {Bc Bh : Nat} (hc : Rel smσ M tc X Bc)
    (hh : Rel sm K (fun j ↦ reducePoly q n smσ • M 0 j + M 1 j) Y Bh) :
    Rel sm K tc (fun j ↦ Y j + X j) (Bh + Bc) := by
  obtain ⟨ec, hec, hX⟩ := hc
  obtain ⟨eh, heh, hY⟩ := hh
  refine ⟨fun j ↦ eh j + ec j, fun j ↦ coeffBound_add (heh j) (hec j), fun j ↦ ?_⟩
  beta_reduce at hY ⊢
  rw [hY j, hX j, reduceMatrix_add]
  abel

/-- **One LUT branch through column actions.** The input encodes `μ (sp, 1) G` under `(sm, 1)`;
the routed input acts through the stacked digits of the switching ciphertext `b`, the helper
(an encoding of `(σ(sm), 1) G`) through the stacked digits of the switched key `M`. The branch
row `Y + X` encodes `σ(μ) (σ(sp) b₀ + b₁)` under the helper key `K`. -/
theorem lut_branch_cols (hn : 0 < n) (hq : 1 < q) {backend : BackendContext} {base digits : Int}
    (L : RegularLayout q) (hL : backend.regularLayout q n = some L) (hexact : L.droppedModuli = 0)
    (hm : 1 * L.digitCount = m) {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    {log : Nat} (hpow : n = 2 ^ log) {index : Nat} (hodd : Odd index)
    {sm sp μ : ErrorPoly n} {A : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    {x : Fin 2 → ExactMatrix q n 1 m} {B : Nat}
    (henc : Rel sm A (fun j ↦ reducePoly q n (μ * unitPair sp j) • G) x B)
    (b : Fin 2 → Fin 2 → ExactMatrix q n 1 m)
    {h : Fin 2 → ExactMatrix q n 1 m} {Ad : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {Bh : Nat}
    (hhelp : Rel sm Ad (fun j ↦ reducePoly q n (unitPair (substitution index hodd sm) j) • G) h Bh)
    {M K : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {X Y : Fin 2 → ExactMatrix q n 1 m}
    (hM : ∀ k j, M k j = MxxExponentLut.pairMul (fun i ↦ substituteMatrix index hodd (A k i))
      (stackDigits (decOf L hm) (b 0 j) (b 1 j)))
    (hX : ∀ j, X j = MxxExponentLut.pairMul (fun i ↦ substituteMatrix index hodd (x i))
      (stackDigits (decOf L hm) (b 0 j) (b 1 j)))
    (hK : ∀ k j, K k j = MxxExponentLut.pairMul (Ad k) (stackDigits (decOf L hm) (M 0 j) (M 1 j)))
    (hY : ∀ j, Y j = MxxExponentLut.pairMul h (stackDigits (decOf L hm) (M 0 j) (M 1 j))) :
    Rel sm K (fun j ↦ reducePoly q n (substitution index hodd μ) •
        (reducePoly q n (substitution index hodd sp) • b 0 j + b 1 j))
      (fun j ↦ Y j + X j)
      ((m + m) * n * Bh * (L.base / 2) + (m + m) * n * B * (L.base / 2)) := by
  have hcop : n.Coprime index := by rw [hpow]; exact coprime_of_odd_pow_two hodd
  -- The routed input through the switching digits.
  have hsub := henc.substitute hn hodd hcop
  have hact := column_rel hq hn L hm hsub (b 0) (b 1)
  have htc : ∀ j, MxxExponentLut.pairMul
      (fun i ↦ substituteMatrix index hodd (reducePoly q n (μ * unitPair sp i) • G))
      (stackDigits (decOf L hm) (b 0 j) (b 1 j)) =
      reducePoly q n (substitution index hodd μ) •
        (reducePoly q n (substitution index hodd sp) • b 0 j + b 1 j) := by
    intro j
    simp only [substituteMatrix_smul, substituteMatrix_gadget hG]
    simp only [MxxExponentLut.pairMul, topRows_stackDigits, bottomRows_stackDigits, Matrix.smul_mul,
      gadget_colDigits hq hn L hL hexact hm hG, unitPair, Matrix.cons_val_zero,
      Matrix.cons_val_one, map_mul, mul_one, smul_add, smul_smul]
  simp only [htc] at hact
  -- The helper through the digits of the switched key.
  have hhact := column_rel hq hn L hm hhelp (M 0) (M 1)
  have hth : ∀ j, MxxExponentLut.pairMul
      (fun i ↦ reducePoly q n (unitPair (substitution index hodd sm) i) • G)
      (stackDigits (decOf L hm) (M 0 j) (M 1 j)) =
      reducePoly q n (substitution index hodd sm) • M 0 j + M 1 j := by
    intro j
    simp only [MxxExponentLut.pairMul, topRows_stackDigits, bottomRows_stackDigits,
      Matrix.smul_mul, gadget_colDigits hq hn L hL hexact hm hG, unitPair, Matrix.cons_val_zero,
      Matrix.cons_val_one]
    simp
  simp only [hth] at hhact
  have hMfun : (fun k j ↦ MxxExponentLut.pairMul (fun i ↦ substituteMatrix index hodd (A k i))
      (stackDigits (decOf L hm) (b 0 j) (b 1 j))) = M := funext fun k ↦ funext fun j ↦ (hM k j).symm
  rw [hMfun] at hact
  have hKfun : (fun k j ↦ MxxExponentLut.pairMul (Ad k)
      (stackDigits (decOf L hm) (M 0 j) (M 1 j))) = K := funext fun k ↦ funext fun j ↦ (hK k j).symm
  rw [hKfun] at hhact
  have hYfun : (fun j ↦ MxxExponentLut.pairMul h (stackDigits (decOf L hm) (M 0 j) (M 1 j))) = Y :=
    funext fun j ↦ (hY j).symm
  rw [hYfun] at hhact
  have hXfun : (fun j ↦ MxxExponentLut.pairMul (fun i ↦ substituteMatrix index hodd (x i))
      (stackDigits (decOf L hm) (b 0 j) (b 1 j))) = X := funext fun j ↦ (hX j).symm
  rw [hXfun] at hact
  exact rel_switch hact hhact

/-- **The end of a LUT** at one modulus. The summed branches encode
`Σ_i σ_i(μ) (σ_i(sp) b^i_0 + b^i_1)`; the switching ciphertexts satisfy
`σ_i(sp) b^i_{0j} + b^i_{1j} = (C_i Δ (sp, 1)_j) G + e^i_j`, and `Σ_i σ_i(μ) C_i = ν`: the sum
encodes `Δ ν (sp, 1) G`. -/
theorem lut_finish_one {W : Nat} (hn : 0 < n) {sm sp μ ν Δ : ErrorPoly n}
    (σ : Fin W → ErrorPoly n → ErrorPoly n) (hσμ : ∀ i, polyNorm (σ i μ) ≤ 1)
    {bsw : Fin W → Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    {K : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {R : Fin 2 → ExactMatrix q n 1 m} {Bs : Nat}
    (hsum : Rel sm K (fun j ↦ ∑ i, reducePoly q n (σ i μ) •
      (reducePoly q n (σ i sp) • bsw i 0 j + bsw i 1 j)) R Bs)
    {G : ExactMatrix q n 1 m} {C : Fin W → ExactPoly q n} {eB : Fin W → Fin 2 → ErrorMatrix n 1 m}
    {BB : Nat} (hswitch : ∀ i j, reducePoly q n (σ i sp) • bsw i 0 j + bsw i 1 j =
      (C i * reducePoly q n (Δ * unitPair sp j)) • G + reduceMatrix q n 1 m (eB i j))
    (heB : ∀ i j, CoeffBound (eB i j) BB)
    (hwalsh : ∑ i, reducePoly q n (σ i μ) * C i = reducePoly q n ν) :
    Rel sm K (fun j ↦ reducePoly q n (Δ * ν * unitPair sp j) • G) R (Bs + W * (n * 1 * BB)) := by
  let f : Fin 2 → ErrorMatrix n 1 m := fun j ↦ ∑ i, σ i μ • eB i j
  have htarget : ∀ j, (∑ i, reducePoly q n (σ i μ) •
      (reducePoly q n (σ i sp) • bsw i 0 j + bsw i 1 j)) =
      reducePoly q n (Δ * ν * unitPair sp j) • G + reduceMatrix q n 1 m (f j) := by
    intro j
    simp only [hswitch]
    funext row column
    simp only [Matrix.sum_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, reduceMatrix, f]
    have hterm : ∀ i ∈ (Finset.univ : Finset (Fin W)), reducePoly q n (σ i μ) *
        (C i * reducePoly q n (Δ * unitPair sp j) * G row column +
          reducePoly q n (eB i j row column)) =
        (reducePoly q n (σ i μ) * C i) * (reducePoly q n (Δ * unitPair sp j) * G row column) +
          reducePoly q n (σ i μ * eB i j row column) := by
      intro i _
      simp only [map_mul]
      ring
    rw [Finset.sum_congr rfl hterm, Finset.sum_add_distrib, ← Finset.sum_mul, hwalsh, map_sum]
    simp only [map_mul]
    ring
  have hf : ∀ j, CoeffBound (f j) (W * (n * 1 * BB)) := by
    intro j
    have := coeffBound_sum (s := Finset.univ) (fun i _ ↦ coeffBound_smul hn (hσμ i) (heB i j))
    simpa [f, Finset.sum_const, Finset.card_univ] using this
  simp only [htarget] at hsum
  exact hsum.absorb hf

/-! ## From the exported atoms -/

/-- A block of one row of a three-row column action, sliced out of the member sum: the stacked
product of the row's components with the block's stacked digits. -/
theorem action_slice (hc : 1 ≤ c) (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    (left right : Fin 3 → ExactMatrix q n 1 m) (a₀ a₁ : Fin 2 → ExactMatrix q n 1 c)
    {f₀ f₁ f₂ : Fin (c + c) → ExactMatrix q n 1 (c + c)}
    (hlane : ∀ (j : Fin (c + c)) (t : Fin 3), ![f₀, f₁, f₂] t j =
      placeCol (c + c) j (laneAt dec (left t) (right t) a₀ a₁ j))
    {body : Nat → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → Prop}
    {init final : ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit}
    (hinit : init = (f₀ ⟨0, by omega⟩ + f₀ ⟨1, by omega⟩, f₁ ⟨0, by omega⟩ + f₁ ⟨1, by omega⟩,
      f₂ ⟨0, by omega⟩ + f₂ ⟨1, by omega⟩, ()))
    (hstep : ∀ i current next (hi : i < c + c - 2), body i current next →
      next = current + (f₀ ⟨i + 2, by omega⟩, f₁ ⟨i + 2, by omega⟩, f₂ ⟨i + 2, by omega⟩, ()))
    (hloop : MxxIR.IterRuns body (c + c - 2) init final) (t : Fin 3) (b : Fin 2)
    {S : ExactMatrix q n 1 c}
    (hS : sliceMatrix (![final.1, final.2.1, final.2.2.1] t) 0 1 ((b.val * c : Nat) : Int)
      ((b.val * c + c : Nat) : Int) S) :
    S = MxxExponentLut.pairMul ![left t, right t] (stackDigits dec (a₀ b) (a₁ b)) := by
  funext r k
  rw [Subsingleton.elim r 0, slice_block b hS k]
  exact column_action3 hc dec left right a₀ a₁ hlane hinit hstep hloop t b k

/-- Two routed entries are the substituted pair. -/
theorem routed_pair (hq : 1 < q) (hn : 0 < n) {index : Int} (hodd : Odd index.toNat)
    {u : Fin 2 → ExactMatrix q n 1 m} {v₀ v₁ : ExactMatrix q n 1 m}
    (h₀ : ringAutomorphismRuns index (u 0) v₀) (h₁ : ringAutomorphismRuns index (u 1) v₁) :
    ![v₀, v₁] = fun i ↦ substituteMatrix index.toNat hodd (u i) := by
  obtain ⟨_, e₀⟩ := ringAutomorphismRuns_eq hq hn h₀
  obtain ⟨_, e₁⟩ := ringAutomorphismRuns_eq hq hn h₁
  funext i
  fin_cases i
  · exact e₀
  · exact e₁

/-- **A LUT branch from its atoms.** The routed key rows `rA k` and row `rx` (ring automorphisms
of the input), the switching action's key and row blocks `M`, `X` and the helper action's row
blocks `Y`, each a stacked product as `action_slice` reads it: the branch row `Y + X` encodes
`σ(μ) (σ(sp) b₀ + b₁)` under the helper key `K`. -/
theorem lut_branch_site (hn : 0 < n) (hq : 1 < q) {backend : BackendContext} {base digits : Int}
    (L : RegularLayout q) (hL : backend.regularLayout q n = some L) (hexact : L.droppedModuli = 0)
    (hm : 1 * L.digitCount = m) {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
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
    {M : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {X Y : Fin 2 → ExactMatrix q n 1 m}
    (hM : ∀ k j, M k j = MxxExponentLut.pairMul ![rA k 0, rA k 1]
      (stackDigits (decOf L hm) (b 0 j) (b 1 j)))
    (hX : ∀ j, X j = MxxExponentLut.pairMul ![rx 0, rx 1] (stackDigits (decOf L hm) (b 0 j) (b 1 j)))
    (hY : ∀ j, Y j = MxxExponentLut.pairMul ![h 0, h 1] (stackDigits (decOf L hm) (M 0 j) (M 1 j))) :
    Rel sm (fun k j ↦ MxxExponentLut.pairMul (P k) (stackDigits (decOf L hm) (M 0 j) (M 1 j)))
      (fun j ↦ reducePoly q n (substitution index.toNat hodd μ) •
        (reducePoly q n (substitution index.toNat hodd sp) • b 0 j + b 1 j))
      (fun j ↦ Y j + X j)
      ((m + m) * n * Bh * (L.base / 2) + (m + m) * n * B * (L.base / 2)) := by
  refine lut_branch_cols hn hq L hL hexact hm hG hpow hodd henc b hhelp (fun k j ↦ ?_) (fun j ↦ ?_)
    (fun _ _ ↦ rfl) (fun j ↦ ?_)
  · rw [hM k j, routed_pair hq hn hodd (hrA k 0) (hrA k 1)]
  · rw [hX j, routed_pair hq hn hodd (hrx 0) (hrx 1)]
  · rw [hY j, pair_eta]

end LHProof
