import LHColumn

/-!
# The two-row column action of the label-hash obfuscation

The obfuscation stage acts on key rows only: its column-action lanes
(`ColumnDecomposition::right_multiply_rows_pair`, `crates/exponent-lut/src/rns_bgg/mod.rs`) place
two row products (the two key rows) instead of the three of the evaluation stage, and the member
sums that follow carry two rows. This file restates the three-row lemmas of `LHColumn` for two
rows: `lane2` / `lane2'` (one lane), `member_step2` (one member-sum step) and `column_action2`
(the whole action, block `b` of each final row the stacked product `pairMul`).
-/

set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut RefreshTopProof.Gen RefreshTopProof.GenFinal
open scoped BigOperators

variable {q n m c : Nat}

/-- **One lane of a two-row column action** (`lane3` with two rows), from the atoms of the
exported lane: the top entry columns `a₀ b`, the bottom entry columns `a₁ b`, their selection by
the lane's block, decomposition and same-modulus rebase, and the two placed products. -/
theorem lane2 {c : Nat} (hc : 0 < c) {backend : BackendContext} {L : RegularLayout q}
    (hL : backend.regularLayout q n = some L) (hm : 1 * L.digitCount = m) (hn : 0 < n)
    (hq : 1 < q) {base digits : Int} {bound j : Nat} (hj : j < c + c)
    {a₀ a₁ : Fin 2 → ExactMatrix q n 1 c} {left right : Fin 2 → ExactMatrix q n 1 m}
    {top₀ top₁ top bot₀ bot₁ bot : ExactMatrix q n 1 1}
    {dTop dTop' dBot dBot' : ExactMatrix q n m 1}
    {out : Fin 2 → ExactMatrix q n (1 * 1) ((c + c) * 1)}
    (ht₀ : sliceMatrix (a₀ 0) 0 1 (Int.fmod (Int.ofNat j) c) (1 + Int.fmod (Int.ofNat j) c) top₀)
    (ht₁ : sliceMatrix (a₀ 1) 0 1 (Int.fmod (Int.ofNat j) c) (1 + Int.fmod (Int.ofNat j) c) top₁)
    (htop : select (Int.fdiv (Int.ofNat j) c) [top₀, top₁] top)
    (hdTop : gadgetDecomposeRuns backend base digits top dTop)
    (hdTop' : compactCenteredRebaseRuns bound dTop dTop')
    (hb₀ : sliceMatrix (a₁ 0) 0 1 (Int.fmod (Int.ofNat j) c) (1 + Int.fmod (Int.ofNat j) c) bot₀)
    (hb₁ : sliceMatrix (a₁ 1) 0 1 (Int.fmod (Int.ofNat j) c) (1 + Int.fmod (Int.ofNat j) c) bot₁)
    (hbot : select (Int.fdiv (Int.ofNat j) c) [bot₀, bot₁] bot)
    (hdBot : gadgetDecomposeRuns backend base digits bot dBot)
    (hdBot' : compactCenteredRebaseRuns bound dBot dBot')
    (hout : ∀ t, tensorRuns (unitRow (j : Int) : ExactMatrix q n 1 (c + c))
      (left t * dTop' + right t * dBot') (out t)) :
    ∀ t, castRow (out t) = placeCol (c + c) j
      (laneValue (decOf L hm) (left t) (right t) a₀ a₁ ⟨j / c, (lane_indices hc hj).2.2.1⟩
        ⟨j % c, (lane_indices hc hj).2.2.2⟩) := by
  obtain ⟨hdiv, hmod, hblock, hcol⟩ := lane_indices hc hj
  rw [hmod] at ht₀ ht₁ hb₀ hb₁
  rw [hdiv] at htop hbot
  have hb0 : (0 : Int) ≤ ((j / c : Nat) : Int) := Int.natCast_nonneg _
  have hb1 : ((j / c : Nat) : Int) < 2 := by exact_mod_cast hblock
  have hs := select_two hb0 hb1 htop
  have hs' := select_two hb0 hb1 hbot
  rw [compactRebase_self_gen hn hq hdTop', decompose_eq hL hm hdTop] at hout
  rw [compactRebase_self_gen hn hq hdBot', decompose_eq hL hm hdBot] at hout
  intro t
  funext r w
  rw [Subsingleton.elim r 0]
  have hplace := tensor_unitRow_place (hout t) ⟨w.val, by simp⟩
  simp only [castRow, placeCol]
  rw [hplace]
  simp only [Int.toNat_natCast] at hs hs'
  split_ifs with hw
  · rw [hs, hs', slice_colOf hcol ht₀, slice_colOf hcol ht₁, slice_colOf hcol hb₀,
      slice_colOf hcol hb₁]
    simp only [laneValue]
    rcases (show j / c = 0 ∨ j / c = 1 by omega) with h0 | h1
    · simp [h0]
    · simp [h1]
  · rfl

/-- `lane2` with the lane as a function of its index. -/
theorem lane2' {c : Nat} (hc : 0 < c) {backend : BackendContext} {L : RegularLayout q}
    (hL : backend.regularLayout q n = some L) (hm : 1 * L.digitCount = m) (hn : 0 < n)
    (hq : 1 < q) {base digits : Int} {bound j : Nat} (hj : j < c + c)
    {a₀ a₁ : Fin 2 → ExactMatrix q n 1 c} {left right : Fin 2 → ExactMatrix q n 1 m}
    {top₀ top₁ top bot₀ bot₁ bot : ExactMatrix q n 1 1}
    {dTop dTop' dBot dBot' : ExactMatrix q n m 1}
    {out : Fin 2 → ExactMatrix q n (1 * 1) ((c + c) * 1)}
    (ht₀ : sliceMatrix (a₀ 0) 0 1 (Int.fmod (Int.ofNat j) c) (1 + Int.fmod (Int.ofNat j) c) top₀)
    (ht₁ : sliceMatrix (a₀ 1) 0 1 (Int.fmod (Int.ofNat j) c) (1 + Int.fmod (Int.ofNat j) c) top₁)
    (htop : select (Int.fdiv (Int.ofNat j) c) [top₀, top₁] top)
    (hdTop : gadgetDecomposeRuns backend base digits top dTop)
    (hdTop' : compactCenteredRebaseRuns bound dTop dTop')
    (hb₀ : sliceMatrix (a₁ 0) 0 1 (Int.fmod (Int.ofNat j) c) (1 + Int.fmod (Int.ofNat j) c) bot₀)
    (hb₁ : sliceMatrix (a₁ 1) 0 1 (Int.fmod (Int.ofNat j) c) (1 + Int.fmod (Int.ofNat j) c) bot₁)
    (hbot : select (Int.fdiv (Int.ofNat j) c) [bot₀, bot₁] bot)
    (hdBot : gadgetDecomposeRuns backend base digits bot dBot)
    (hdBot' : compactCenteredRebaseRuns bound dBot dBot')
    (hout : ∀ t, tensorRuns (unitRow (Int.ofNat j) : ExactMatrix q n 1 (c + c))
      (left t * dTop' + right t * dBot') (out t)) :
    ∀ t, castRow (out t) = placeCol (c + c) j
      (laneAt (decOf L hm) (left t) (right t) a₀ a₁ j) := by
  intro t
  rw [laneAt_eq _ _ _ _ _ hj]
  exact lane2 hc hL hm hn hq hj ht₀ ht₁ htop hdTop hdTop' hb₀ hb₁ hbot hdBot hdBot' hout t

/-- **The member-sum step of two families.** Iteration `i` adds member `i + 2` of each. -/
theorem member_step2 {α : Type} [Add α] {K i : Nat} (hi : i + 2 < K)
    {f₀ f₁ : Fin K → α} {c₀ c₁ x₀ x₁ : α} {next : α × α × Unit}
    (h₀ : familyGetDynamic f₀ (Int.ofNat i + 2) x₀)
    (h₁ : familyGetDynamic f₁ (Int.ofNat i + 2) x₁)
    (hnext : next = (c₀ + x₀, c₁ + x₁, ())) :
    next = (c₀ + f₀ ⟨i + 2, hi⟩, c₁ + f₁ ⟨i + 2, hi⟩, ()) := by
  rw [hnext, read_shift hi h₀, read_shift hi h₁]

/-- **A two-row column action.** The lanes place `laneAt` values, the loop's initial value adds
lanes `0` and `1`, and iteration `i` adds lane `i + 2`: block `b` of each final row is the stacked
product `pairMul (left t, right t) D_b`. -/
theorem column_action2 (hc : 1 ≤ c) (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    (left right : Fin 2 → ExactMatrix q n 1 m) (a₀ a₁ : Fin 2 → ExactMatrix q n 1 c)
    {f₀ f₁ : Fin (c + c) → ExactMatrix q n 1 (c + c)}
    (hlane : ∀ (j : Fin (c + c)) (t : Fin 2), ![f₀, f₁] t j =
      placeCol (c + c) j (laneAt dec (left t) (right t) a₀ a₁ j))
    {body : Nat → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × Unit →
      ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × Unit → Prop}
    {init final : ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × Unit}
    (hinit : init = (f₀ ⟨0, by omega⟩ + f₀ ⟨1, by omega⟩, f₁ ⟨0, by omega⟩ + f₁ ⟨1, by omega⟩, ()))
    (hstep : ∀ i current next (hi : i < c + c - 2), body i current next →
      next = current + (f₀ ⟨i + 2, by omega⟩, f₁ ⟨i + 2, by omega⟩, ()))
    (hloop : MxxIR.IterRuns body (c + c - 2) init final) (t : Fin 2) (b : Fin 2) (k : Fin c) :
    ![final.1, final.2.1] t 0 (laneOf b k) =
      MxxExponentLut.pairMul ![left t, right t] (stackDigits dec (a₀ b) (a₁ b)) 0 k := by
  let F : Fin (c + c) → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) × Unit :=
    fun j ↦ (f₀ j, f₁ j, ())
  have hsum := block_sum_gen F 0 (c + c) (by omega) (by omega) (body := body)
    (by rw [hinit]; rfl) (fun i current next hi h ↦ by
      rw [hstep i current next (by omega) h]
      simp only [F, Nat.zero_add, Nat.one_mul]
      have e : ∀ x : Fin (c + c), x = ⟨2 + i, by omega⟩ → ∀ g : Fin (c + c) → ExactMatrix q n 1 (c + c),
          g x = g ⟨2 + i, by omega⟩ := fun x hx g ↦ by rw [hx]
      rw [e ⟨i + 2, by omega⟩ (Fin.ext (by simp; omega)) f₀,
        e ⟨i + 2, by omega⟩ (Fin.ext (by simp; omega)) f₁]) hloop
  have hcomp : ![final.1, final.2.1] t =
      ∑ j : Fin (c + c), placeCol (c + c) j (laneAt dec (left t) (right t) a₀ a₁ j) := by
    rw [hsum]
    simp only [zero_add, F]
    rw [← Finset.sum_congr rfl (fun j _ ↦ hlane j t)]
    fin_cases t <;> simp [Prod.fst_sum, Prod.snd_sum]
  rw [hcomp]
  exact column_action dec (left t) (right t) a₀ a₁ _
    (fun b k ↦ laneAt_laneOf dec (left t) (right t) a₀ a₁ b k) b k

end LHProof
