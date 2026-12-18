import GenLoop
import GenFinal
import ExponentPublic

/-!
# The two-block column action of the label-hash evaluation

`ColumnDecomposition::right_multiply_rows_pair` (`crates/exponent-lut/src/rns_bgg/mod.rs`) acts on
rows `(left, right)` (`1 x m` each) with the decomposition of a `2 x 2` block key `A`: a parallel
loop over the `2 c` columns of the two blocks, lane `j` of block `j / c` and column `j % c`, places
`left · dec(A₀(j / c), j % c) + right · dec(A₁(j / c), j % c)` at column `j`, and the member sum
adds the lanes. Block `b` of the result is the stacked product `pairMul (left, right) D_b`
(`ExponentEncoding.pairMul`), whose digits `D_b` stack the column digits of `A₀ b` over those of
`A₁ b`; `Rel.action` then carries the encoding relation through it.
-/

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut RefreshTopProof.Gen RefreshTopProof.GenFinal
open scoped BigOperators

variable {q n m c : Nat}

/-- The digits of every column of a `1 x c` entry: column `k` is `dec` of entry column `k`. -/
def colDigits (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1) (A : ExactMatrix q n 1 c) :
    ExactMatrix q n m c :=
  fun i k ↦ dec (colOf A k) i 0

/-- The digits of the top entry stacked over those of the bottom entry. -/
def stackDigits (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1) (top bottom : ExactMatrix q n 1 c) :
    ExactMatrix q n (m + m) c :=
  Matrix.of fun i k ↦ Fin.addCases (fun i ↦ colDigits dec top i k) (fun i ↦ colDigits dec bottom i k) i

theorem topRows_stackDigits (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    (top bottom : ExactMatrix q n 1 c) :
    MxxExponentLut.topRows (stackDigits dec top bottom) = colDigits dec top := by
  funext i k
  simp [MxxExponentLut.topRows, stackDigits]

theorem bottomRows_stackDigits (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    (top bottom : ExactMatrix q n 1 c) :
    MxxExponentLut.bottomRows (stackDigits dec top bottom) = colDigits dec bottom := by
  funext i k
  simp only [MxxExponentLut.bottomRows, stackDigits, Matrix.submatrix_apply, Matrix.of_apply, id,
    Fin.addCases_right]

/-- Lane `b c + k` of the action: block `b`, column `k`. -/
def laneOf (b : Fin 2) (k : Fin c) : Fin (c + c) :=
  ⟨b.val * c + k.val, by have := b.isLt; have := k.isLt; interval_cases b.val <;> omega⟩

/-- The value lane `j = b c + k` places: `left · dec(A₀ b, k) + right · dec(A₁ b, k)`. -/
noncomputable def laneValue (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1) (left right : ExactMatrix q n 1 m)
    (A₀ A₁ : Fin 2 → ExactMatrix q n 1 c) (b : Fin 2) (k : Fin c) : ExactMatrix q n 1 1 :=
  left * dec (colOf (A₀ b) k) + right * dec (colOf (A₁ b) k)

/-- One placed lane read at column `k` of block `b`. -/
theorem placed_entry (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    (left right : ExactMatrix q n 1 m) (A₀ A₁ : Fin 2 → ExactMatrix q n 1 c)
    (v : Fin (c + c) → ExactMatrix q n 1 1)
    (hv : ∀ b k, v (laneOf b k) = laneValue dec left right A₀ A₁ b k) (b : Fin 2) (k : Fin c) :
    (∑ j : Fin (c + c), placeCol (c + c) j (v j)) 0 (laneOf b k) =
      laneValue dec left right A₀ A₁ b k 0 0 := by
  rw [Matrix.sum_apply, Finset.sum_eq_single (laneOf b k)]
  · simp [placeCol, hv]
  · intro j _ hne
    simp only [placeCol]
    rw [if_neg]
    intro h
    exact hne (Fin.ext h.symm)
  · simp

/-- **The column action.** Block `b` of the member sum of the placed lanes is the stacked product
`pairMul (left, right) D_b`. -/
theorem column_action (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    (left right : ExactMatrix q n 1 m) (A₀ A₁ : Fin 2 → ExactMatrix q n 1 c)
    (v : Fin (c + c) → ExactMatrix q n 1 1)
    (hv : ∀ b k, v (laneOf b k) = laneValue dec left right A₀ A₁ b k) (b : Fin 2) (k : Fin c) :
    (∑ j : Fin (c + c), placeCol (c + c) j (v j)) 0 (laneOf b k) =
      MxxExponentLut.pairMul ![left, right] (stackDigits dec (A₀ b) (A₁ b)) 0 k := by
  rw [placed_entry dec left right A₀ A₁ v hv b k]
  simp only [MxxExponentLut.pairMul, topRows_stackDigits, bottomRows_stackDigits, laneValue,
    Matrix.add_apply, Matrix.vecCons, Fin.cons_zero, Fin.cons_one]
  simp [Matrix.mul_apply, colDigits]

/-! ## The atoms of one lane -/

/-- The regular decomposition of a `1 x 1` entry into its `m` digits. -/
noncomputable def decOf (L : RegularLayout q) (hm : 1 * L.digitCount = m) :
    ExactMatrix q n 1 1 → ExactMatrix q n m 1 :=
  fun x ↦ castMatrixRows hm (regularDecomposeMatrix L x)

/-- The runtime's decomposition of a `1 x 1` entry is `decOf` of the backend's layout. -/
theorem decompose_eq {backend : BackendContext} {L : RegularLayout q}
    (hL : backend.regularLayout q n = some L) (hm : 1 * L.digitCount = m) {base digits : Int}
    {x : ExactMatrix q n 1 1} {D : ExactMatrix q n m 1}
    (h : gadgetDecomposeRuns backend base digits x D) : D = decOf L hm x := by
  obtain ⟨layout, hlayout, -, -, hwidth, hD, -⟩ := h
  rw [hL] at hlayout
  cases hlayout
  rw [hD]
  rfl

/-- A one-column slice at column `k` of a row is its column `k`. -/
theorem slice_colOf {X : ExactMatrix q n 1 c} {s : ExactMatrix q n 1 1} {k : Nat} (hk : k < c)
    (h : sliceMatrix X 0 1 (k : Int) (1 + (k : Int)) s) : s = colOf X ⟨k, hk⟩ := by
  obtain ⟨-, -, -, -, -, -, -, -, hentries⟩ := h
  funext r w
  rw [Subsingleton.elim r 0, Subsingleton.elim w 0, hentries 0 0 (by simp) (by simp; omega)]
  simp [colOf]

/-- A two-way selection with an index in range is the indexed choice. -/
theorem select_two {α : Type} {b : Int} {x y z : α} (hb0 : 0 ≤ b) (hb1 : b < 2)
    (h : select b [x, y] z) : z = ![x, y] ⟨b.toNat, by omega⟩ := by
  obtain ⟨position, hposition, rfl⟩ := h
  have hlen : position.val < 2 := position.isLt
  have hval : position.val = b.toNat := by omega
  rcases (show position.val = 0 ∨ position.val = 1 by omega) with h0 | h1
  · have hb : b.toNat = 0 := by omega
    simp only [hb]
    rw [show position = ⟨0, by simp⟩ from Fin.ext h0]
    rfl
  · have hb : b.toNat = 1 := by omega
    simp only [hb]
    rw [show position = ⟨1, by simp⟩ from Fin.ext h1]
    rfl

/-- The block and column of lane `j < c + c`, as the exported indices `fdiv` and `fmod`. -/
theorem lane_indices {c j : Nat} (hc : 0 < c) (hj : j < c + c) :
    Int.fdiv (Int.ofNat j) (c : Int) = ((j / c : Nat) : Int) ∧
      Int.fmod (Int.ofNat j) (c : Int) = ((j % c : Nat) : Int) ∧ j / c < 2 ∧ j % c < c := by
  refine ⟨?_, fmod_ofNat j c, ?_, Nat.mod_lt _ hc⟩
  · rw [Int.fdiv_eq_ediv_of_nonneg _ (by omega)]
    simp
  · exact (Nat.div_lt_iff_lt_mul hc).2 (by omega)

/-- **One lane of a three-row column action**, from the atoms of the exported lane: the top entry
columns `a₀ b` (block `b`), the bottom entry columns `a₁ b`, their selection by the lane's
block, decomposition and same-modulus rebase, and the three placed products. -/
theorem lane3 {c : Nat} (hc : 0 < c) {backend : BackendContext} {L : RegularLayout q}
    (hL : backend.regularLayout q n = some L) (hm : 1 * L.digitCount = m) (hn : 0 < n)
    (hq : 1 < q) {base digits : Int} {bound j : Nat} (hj : j < c + c)
    {a₀ a₁ : Fin 2 → ExactMatrix q n 1 c} {left right : Fin 3 → ExactMatrix q n 1 m}
    {top₀ top₁ top bot₀ bot₁ bot : ExactMatrix q n 1 1}
    {dTop dTop' dBot dBot' : ExactMatrix q n m 1}
    {out : Fin 3 → ExactMatrix q n (1 * 1) ((c + c) * 1)}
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

/-- Lane `j` of a `c + c`-lane action as a function of `j` (zero outside the lanes). -/
noncomputable def laneAt (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    (left right : ExactMatrix q n 1 m) (a₀ a₁ : Fin 2 → ExactMatrix q n 1 c) (j : Nat) :
    ExactMatrix q n 1 1 :=
  if hj : j < c + c then
    laneValue dec left right a₀ a₁ ⟨j / c, (lane_indices (by omega) hj).2.2.1⟩
      ⟨j % c, (lane_indices (by omega) hj).2.2.2⟩
  else 0

theorem laneAt_eq (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    (left right : ExactMatrix q n 1 m) (a₀ a₁ : Fin 2 → ExactMatrix q n 1 c) {j : Nat}
    (hj : j < c + c) :
    laneAt dec left right a₀ a₁ j = laneValue dec left right a₀ a₁
      ⟨j / c, (lane_indices (by omega) hj).2.2.1⟩ ⟨j % c, (lane_indices (by omega) hj).2.2.2⟩ := by
  simp [laneAt, hj]

/-- `lane3` with the lane as a function of its index. -/
theorem lane3' {c : Nat} (hc : 0 < c) {backend : BackendContext} {L : RegularLayout q}
    (hL : backend.regularLayout q n = some L) (hm : 1 * L.digitCount = m) (hn : 0 < n)
    (hq : 1 < q) {base digits : Int} {bound j : Nat} (hj : j < c + c)
    {a₀ a₁ : Fin 2 → ExactMatrix q n 1 c} {left right : Fin 3 → ExactMatrix q n 1 m}
    {top₀ top₁ top bot₀ bot₁ bot : ExactMatrix q n 1 1}
    {dTop dTop' dBot dBot' : ExactMatrix q n m 1}
    {out : Fin 3 → ExactMatrix q n (1 * 1) ((c + c) * 1)}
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
  exact lane3 hc hL hm hn hq hj ht₀ ht₁ htop hdTop hdTop' hb₀ hb₁ hbot hdBot hdBot' hout t

/-! ## Member sums -/

/-- A dynamic read at `i + 2` of a family of `K` members. -/
theorem read_shift {α : Type} {K i : Nat} {family : Fin K → α} {x : α} (hi : i + 2 < K)
    (h : familyGetDynamic family (Int.ofNat i + 2) x) : x = family ⟨i + 2, hi⟩ := by
  obtain ⟨position, hposition, rfl⟩ := h
  congr 1
  apply Fin.ext
  show position.val = i + 2
  simp only [Int.ofNat_eq_natCast] at hposition
  omega

/-- **The member-sum step of three families.** Iteration `i` adds member `i + 2` of each. -/
theorem member_step3 {α : Type} [Add α] {K i : Nat} (hi : i + 2 < K)
    {f₀ f₁ f₂ : Fin K → α} {c₀ c₁ c₂ x₀ x₁ x₂ : α} {next : α × α × α × Unit}
    (h₀ : familyGetDynamic f₀ (Int.ofNat i + 2) x₀)
    (h₁ : familyGetDynamic f₁ (Int.ofNat i + 2) x₁)
    (h₂ : familyGetDynamic f₂ (Int.ofNat i + 2) x₂)
    (hnext : next = (c₀ + x₀, c₁ + x₁, c₂ + x₂, ())) :
    next = (c₀ + f₀ ⟨i + 2, hi⟩, c₁ + f₁ ⟨i + 2, hi⟩, c₂ + f₂ ⟨i + 2, hi⟩, ()) := by
  rw [hnext, read_shift hi h₀, read_shift hi h₁, read_shift hi h₂]

/-- `laneAt` at lane `b c + k` is the lane value of block `b`, column `k`. -/
theorem laneAt_laneOf (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
    (left right : ExactMatrix q n 1 m) (a₀ a₁ : Fin 2 → ExactMatrix q n 1 c) (b : Fin 2)
    (k : Fin c) :
    laneAt dec left right a₀ a₁ (laneOf b k).val = laneValue dec left right a₀ a₁ b k := by
  have hk := k.isLt
  have hb := b.isLt
  have hj : (laneOf b k).val < c + c := (laneOf b k).isLt
  rw [laneAt_eq _ _ _ _ _ hj]
  have hdiv : (b.val * c + k.val) / c = b.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hk, zero_add]
  have hmod : (b.val * c + k.val) % c = k.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
  congr 1
  · exact Fin.ext hdiv
  · exact Fin.ext hmod

/-- **A three-row column action.** The lanes place `laneAt` values, the loop's initial value adds
lanes `0` and `1`, and iteration `i` adds lane `i + 2`: block `b` of each final row is the stacked
product `pairMul (left t, right t) D_b`. -/
theorem column_action3 (hc : 1 ≤ c) (dec : ExactMatrix q n 1 1 → ExactMatrix q n m 1)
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
    (hloop : MxxIR.IterRuns body (c + c - 2) init final) (t : Fin 3) (b : Fin 2) (k : Fin c) :
    ![final.1, final.2.1, final.2.2.1] t 0 (laneOf b k) =
      MxxExponentLut.pairMul ![left t, right t] (stackDigits dec (a₀ b) (a₁ b)) 0 k := by
  let F : Fin (c + c) → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit := fun j ↦ (f₀ j, f₁ j, f₂ j, ())
  have hsum := block_sum_gen F 0 (c + c) (by omega) (by omega) (body := body)
    (by rw [hinit]; rfl) (fun i current next hi h ↦ by
      rw [hstep i current next (by omega) h]
      simp only [F, Nat.zero_add, Nat.one_mul]
      have e : ∀ x : Fin (c + c), x = ⟨2 + i, by omega⟩ → ∀ g : Fin (c + c) → ExactMatrix q n 1 (c + c),
          g x = g ⟨2 + i, by omega⟩ := fun x hx g ↦ by rw [hx]
      rw [e ⟨i + 2, by omega⟩ (Fin.ext (by simp; omega)) f₀, e ⟨i + 2, by omega⟩ (Fin.ext (by simp; omega)) f₁,
        e ⟨i + 2, by omega⟩ (Fin.ext (by simp; omega)) f₂]) hloop
  have hcomp : ![final.1, final.2.1, final.2.2.1] t =
      ∑ j : Fin (c + c), placeCol (c + c) j (laneAt dec (left t) (right t) a₀ a₁ j) := by
    rw [hsum]
    simp only [zero_add, F]
    rw [← Finset.sum_congr rfl (fun j _ ↦ hlane j t)]
    fin_cases t <;> simp [Prod.fst_sum, Prod.snd_sum]
  rw [hcomp]
  exact column_action dec (left t) (right t) a₀ a₁ _
    (fun b k ↦ laneAt_laneOf dec (left t) (right t) a₀ a₁ b k) b k

/-! ## The encoding relation through a column action -/

/-- The digits of one entry are small. -/
theorem decOf_within (hq : 1 < q) (hn : 0 < n) (L : RegularLayout q) (hm : 1 * L.digitCount = m)
    (x : ExactMatrix q n 1 1) : PreimageWithin (decOf L hm x) (L.base / 2) := by
  subst hm
  exact regularDecomposeMatrix_bounded L x hq hn

/-- The stacked digits of two entries are small. -/
theorem stackDigits_within (hq : 1 < q) (hn : 0 < n) (L : RegularLayout q)
    (hm : 1 * L.digitCount = m) (top bottom : ExactMatrix q n 1 c) :
    PreimageWithin (stackDigits (decOf L hm) top bottom) (L.base / 2) := by
  classical
  have hentry : ∀ (i : Fin (m + m)) (k : Fin c), ∃ e : ErrorPoly n,
      stackDigits (decOf L hm) top bottom i k = reducePoly q n e ∧
        ∀ j, (Negacyclic.coeff e j).natAbs ≤ L.base / 2 := by
    intro i k
    refine Fin.addCases (fun i ↦ ?_) (fun i ↦ ?_) i
    · obtain ⟨w, hw, hb⟩ := decOf_within hq hn L hm (colOf top k)
      refine ⟨w i 0, ?_, fun j ↦ hb i 0 j⟩
      simp only [stackDigits, Matrix.of_apply, Fin.addCases_left, colDigits]
      rw [hw]
      rfl
    · obtain ⟨w, hw, hb⟩ := decOf_within hq hn L hm (colOf bottom k)
      refine ⟨w i 0, ?_, fun j ↦ hb i 0 j⟩
      simp only [stackDigits, Matrix.of_apply, Fin.addCases_right, colDigits]
      rw [hw]
      rfl
  choose e he hb using hentry
  exact ⟨fun i k ↦ e i k, funext fun i ↦ funext fun k ↦ he i k, fun i k j ↦ hb i k j⟩

/-- **An encoding through a column action.** If the rows `c` encode `t` under the key `A`, block
`b` of the action (`pairMul _ D_b`, the stacked digits of the entries `a₀ b`, `a₁ b`) encodes
`pairMul t D_b` under the acted key, with the digit gain `(m + m) n B_digit`. -/
theorem column_rel (hq : 1 < q) (hn : 0 < n) (L : RegularLayout q) (hm : 1 * L.digitCount = m)
    {sm : ErrorPoly n} {A : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {t x : Fin 2 → ExactMatrix q n 1 m}
    {B : Nat} (h : Rel sm A t x B) (a₀ a₁ : Fin 2 → ExactMatrix q n 1 c) :
    Rel sm (fun k b ↦ MxxExponentLut.pairMul (A k) (stackDigits (decOf L hm) (a₀ b) (a₁ b)))
      (fun b ↦ MxxExponentLut.pairMul t (stackDigits (decOf L hm) (a₀ b) (a₁ b)))
      (fun b ↦ MxxExponentLut.pairMul x (stackDigits (decOf L hm) (a₀ b) (a₁ b)))
      ((m + m) * n * B * (L.base / 2)) := by
  choose d hd hbound using fun b : Fin 2 ↦ stackDigits_within hq hn L hm (a₀ b) (a₁ b)
  have := Rel.action hn h d hbound
  simpa only [← hd] using this

/-! ## Public multiplication -/

/-- The gadget times the digits of every column of a row is the row. -/
theorem gadget_colDigits (hq : 1 < q) (hn : 0 < n) {backend : BackendContext} {base digits : Int}
    (L : RegularLayout q) (hL : backend.regularLayout q n = some L) (hexact : L.droppedModuli = 0)
    (hm : 1 * L.digitCount = m) {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    (A : ExactMatrix q n 1 c) : G * colDigits (decOf L hm) A = A := by
  obtain ⟨layout, hl, _, _, hw, hG⟩ := hG
  rw [hL] at hl
  cases hl
  funext row k
  have hrec := congrFun (congrFun (regularGadgetMatrix_reconstruct (rows := 1) L (colOf A k) hq hn
    hexact) row) 0
  rw [Subsingleton.elim row 0] at hrec ⊢
  simp only [colOf] at hrec
  rw [← hrec]
  simp only [Matrix.mul_apply, hG, colDigits, decOf, castMatrixColumns_apply, castMatrixRows_apply]
  exact Fintype.sum_equiv (finCongr hw) _ _ (fun k ↦ rfl)

/-- **Public multiplication through a column action** (`mul_public_gain` with the digits of the
right key stacked per column, as `right_multiply_rows_pair` computes them). The left encoding is
public of `α` (target `α (sm, 1) G`), the right one any encoding; block `j` of the action on the
left rows plus the right row times the payload encodes `α t_j` under the acted left key. -/
theorem mul_public_cols (hn : 0 < n) (hq : 1 < q) {backend : BackendContext} {base digits : Int}
    (L : RegularLayout q) (hL : backend.regularLayout q n = some L) (hexact : L.droppedModuli = 0)
    (hm : 1 * L.digitCount = m) {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    {sm α : ErrorPoly n} {K : Nat} (hα : SmulGain α K)
    {Aa : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {ca : Fin 2 → ExactMatrix q n 1 m} {Ba : Nat}
    (ha : Rel sm Aa (fun j ↦ reducePoly q n (α * unitPair sm j) • G) ca Ba)
    {As : Fin 2 → Fin 2 → ExactMatrix q n 1 c} {ts cs : Fin 2 → ExactMatrix q n 1 c} {Bs : Nat}
    (hs : Rel sm As ts cs Bs)
    {payload : ExactMatrix q n 1 1} (hpayload : payload = fun _ _ ↦ reducePoly q n α)
    {A' : Fin 2 → Fin 2 → ExactMatrix q n 1 c} {c' : Fin 2 → ExactMatrix q n 1 c}
    (hA' : ∀ k j, A' k j = MxxExponentLut.pairMul (Aa k)
      (stackDigits (decOf L hm) (As 0 j) (As 1 j)))
    (hc' : ∀ j, c' j = MxxExponentLut.pairMul ca (stackDigits (decOf L hm) (As 0 j) (As 1 j)) +
      matrixMulScalarRight (cs j) payload) :
    Rel sm A' (fun j ↦ reducePoly q n α • ts j) c' ((m + m) * n * Ba * (L.base / 2) + K * Bs) := by
  have hact := column_rel hq hn L hm ha (fun j ↦ As 0 j) (fun j ↦ As 1 j)
  have ht : ∀ j, MxxExponentLut.pairMul (fun i ↦ reducePoly q n (α * unitPair sm i) • G)
      (stackDigits (decOf L hm) (As 0 j) (As 1 j)) =
      reducePoly q n α • (reducePoly q n sm • As 0 j + As 1 j) := by
    intro j
    simp only [MxxExponentLut.pairMul, topRows_stackDigits, bottomRows_stackDigits,
      Matrix.smul_mul, gadget_colDigits hq hn L hL hexact hm hG, unitPair,
      Matrix.cons_val_zero, Matrix.cons_val_one, map_mul, mul_one, smul_add, smul_smul, mul_comm]
  obtain ⟨ea, hea, hca⟩ := hact
  obtain ⟨es, hes, hcs⟩ := hs
  beta_reduce at hca
  refine ⟨fun j ↦ ea j + α • es j, fun j ↦ coeffBound_add (hea j) (hα (hes j)), fun j ↦ ?_⟩
  beta_reduce
  rw [hc' j, hca j, ht j, matrixMulScalarRight_smul, hcs j, hpayload, hA' 0 j, hA' 1 j,
    reduceMatrix_add, reduceMatrix_smul]
  simp only [smul_add, smul_sub]
  abel

/-- Block `b` of a two-block row, sliced at columns `b c` to `b c + c`. -/
theorem slice_block {X : ExactMatrix q n 1 (c + c)} {Y : ExactMatrix q n 1 c} (b : Fin 2)
    (h : sliceMatrix X 0 1 ((b.val * c : Nat) : Int) ((b.val * c + c : Nat) : Int) Y) :
    ∀ k : Fin c, Y 0 k = X 0 (laneOf b k) := by
  obtain ⟨-, -, -, -, -, -, -, -, hentries⟩ := h
  intro k
  rw [hentries 0 k (by simp) (by have := k.isLt; have := b.isLt; interval_cases b.val <;> simp <;> omega)]
  congr 1

/-- **A public multiplication site.** The three-row column action of the left key rows and row
(`left`, `right` their components) by the stacked digits of the right key `As`, sliced into its
two blocks, with the right row times the payload added to the row: the result encodes `α t`. -/
theorem mul_public_site (hn : 0 < n) (hq : 1 < q) (hc : 1 ≤ c) {backend : BackendContext}
    {base digits : Int} (L : RegularLayout q) (hL : backend.regularLayout q n = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = m)
    {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    {sm α : ErrorPoly n} {K : Nat} (hα : SmulGain α K)
    {Aa : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {ca : Fin 2 → ExactMatrix q n 1 m} {Ba : Nat}
    (ha : Rel sm Aa (fun j ↦ reducePoly q n (α * unitPair sm j) • G) ca Ba)
    {As : Fin 2 → Fin 2 → ExactMatrix q n 1 c} {ts cs : Fin 2 → ExactMatrix q n 1 c} {Bs : Nat}
    (hs : Rel sm As ts cs Bs)
    {payload : ExactMatrix q n 1 1} (hpayload : payload = fun _ _ ↦ reducePoly q n α)
    {f₀ f₁ f₂ : Fin (c + c) → ExactMatrix q n 1 (c + c)}
    (hlane : ∀ (j : Fin (c + c)) (t : Fin 3), ![f₀, f₁, f₂] t j =
      placeCol (c + c) j (laneAt (decOf L hm) (![Aa 0 0, Aa 1 0, ca 0] t) (![Aa 0 1, Aa 1 1, ca 1] t)
        (fun b ↦ As 0 b) (fun b ↦ As 1 b) j))
    {body : Nat → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit → Prop}
    {init final : ExactMatrix q n 1 (c + c) × ExactMatrix q n 1 (c + c) ×
      ExactMatrix q n 1 (c + c) × Unit}
    (hinit : init = (f₀ ⟨0, by omega⟩ + f₀ ⟨1, by omega⟩, f₁ ⟨0, by omega⟩ + f₁ ⟨1, by omega⟩,
      f₂ ⟨0, by omega⟩ + f₂ ⟨1, by omega⟩, ()))
    (hstep : ∀ i current next (hi : i < c + c - 2), body i current next →
      next = current + (f₀ ⟨i + 2, by omega⟩, f₁ ⟨i + 2, by omega⟩, f₂ ⟨i + 2, by omega⟩, ()))
    (hloop : MxxIR.IterRuns body (c + c - 2) init final)
    {A' : Fin 2 → Fin 2 → ExactMatrix q n 1 c} {Y c' : Fin 2 → ExactMatrix q n 1 c}
    (hA' : ∀ k b, sliceMatrix (![final.1, final.2.1] k) 0 1 ((b.val * c : Nat) : Int)
      ((b.val * c + c : Nat) : Int) (A' k b))
    (hY : ∀ b, sliceMatrix final.2.2.1 0 1 ((b.val * c : Nat) : Int) ((b.val * c + c : Nat) : Int)
      (Y b))
    (hc' : ∀ b, c' b = Y b + matrixMulScalarRight (cs b) payload) :
    Rel sm A' (fun j ↦ reducePoly q n α • ts j) c' ((m + m) * n * Ba * (L.base / 2) + K * Bs) := by
  have hact := column_action3 hc (decOf L hm) ![Aa 0 0, Aa 1 0, ca 0] ![Aa 0 1, Aa 1 1, ca 1]
    (fun b ↦ As 0 b) (fun b ↦ As 1 b) hlane hinit hstep hloop
  refine mul_public_cols hn hq L hL hexact hm hG hα ha hs hpayload (fun k b ↦ ?_) (fun b ↦ ?_)
  · funext r k'
    rw [Subsingleton.elim r 0, slice_block b (hA' k b) k']
    have := hact (![0, 1] k) b k'
    fin_cases k <;> simpa [MxxExponentLut.pairMul, pair_eta] using this
  · rw [hc' b]
    congr 1
    funext r k'
    rw [Subsingleton.elim r 0, slice_block b (hY b) k']
    have := hact 2 b k'
    simpa [MxxExponentLut.pairMul, pair_eta] using this

/-! ## Private multiplication -/

/-- **Private multiplication through a column action** (`ExponentLut.mul_private` with the digits
of the RHS ciphertext stacked per column). An encoding of `μ` under the payload `(sp, 1)` acted on
by the digits of the RHS `(top, bot)`, whose payload relation is `sp top_j + bot_j = T_j + e_B`,
encodes `μ T_j`. -/
theorem mul_private_cols (hn : 0 < n) (hq : 1 < q) {backend : BackendContext} {base digits : Int}
    (L : RegularLayout q) (hL : backend.regularLayout q n = some L) (hexact : L.droppedModuli = 0)
    (hm : 1 * L.digitCount = m) {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    {sm sp μ : ErrorPoly n} {A : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    {x : Fin 2 → ExactMatrix q n 1 m} {B : Nat}
    (henc : Rel sm A (fun j ↦ reducePoly q n (μ * unitPair sp j) • G) x B)
    {top bot : Fin 2 → ExactMatrix q n 1 c} {T : Fin 2 → ExactMatrix q n 1 c}
    {eB : Fin 2 → ErrorMatrix n 1 c} {BB : Nat}
    (hrhs : ∀ j, reducePoly q n sp • top j + bot j = T j + reduceMatrix q n 1 c (eB j))
    (heB : ∀ j, CoeffBound (eB j) BB) (hμ : polyNorm μ ≤ 1)
    {A' : Fin 2 → Fin 2 → ExactMatrix q n 1 c} {x' : Fin 2 → ExactMatrix q n 1 c}
    (hA' : ∀ k j, A' k j = MxxExponentLut.pairMul (A k) (stackDigits (decOf L hm) (top j) (bot j)))
    (hx' : ∀ j, x' j = MxxExponentLut.pairMul x (stackDigits (decOf L hm) (top j) (bot j))) :
    Rel sm A' (fun j ↦ reducePoly q n μ • T j) x' ((m + m) * n * B * (L.base / 2) + n * 1 * BB) := by
  have hact := column_rel hq hn L hm henc top bot
  have ht : ∀ j, MxxExponentLut.pairMul (fun i ↦ reducePoly q n (μ * unitPair sp i) • G)
      (stackDigits (decOf L hm) (top j) (bot j)) =
      reducePoly q n μ • T j + reduceMatrix q n 1 c (μ • eB j) := by
    intro j
    simp only [MxxExponentLut.pairMul, topRows_stackDigits, bottomRows_stackDigits,
      Matrix.smul_mul, gadget_colDigits hq hn L hL hexact hm hG, unitPair,
      Matrix.cons_val_zero, Matrix.cons_val_one, map_mul, mul_one]
    rw [reduceMatrix_smul, ← smul_add, ← hrhs j, smul_add, smul_smul]
  simp only [ht] at hact
  have hx'' : x' = fun j ↦ MxxExponentLut.pairMul x (stackDigits (decOf L hm) (top j) (bot j)) :=
    funext hx'
  have hA'' : A' = fun k j ↦ MxxExponentLut.pairMul (A k)
      (stackDigits (decOf L hm) (top j) (bot j)) := funext fun k ↦ funext (hA' k)
  rw [hx'', hA'']
  exact hact.absorb (f := fun j ↦ μ • eB j) (F := n * 1 * BB)
    (fun j ↦ coeffBound_smul hn hμ (heB j))

end LHProof
