import LHKey2
import LHSite
import LHDecoderStep

/-!
# The sum of a column's CRT terms

A column scope of a refresh decoder (`scope_105` for `scope_97`) runs its decoder once per prime
(`w_81`, five terms) and sums the terms: the first two, then a loop adding term `i + 2` at
iteration `i` (`scope_1101`). `part_sum_105`: the sum is `Σ_i w_81 i`.
-/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof RefreshTopProof RefreshTopProof.GenFinal GenDecode
open scoped BigOperators

/-- **A `K`-term sum**: the first two terms, then a loop adding term `i + 2` at iteration `i`. -/
theorem sumK {M : Type} [AddCommMonoid M] [Zero M] {K : Nat} (hK : 2 ≤ K) {f : Fin K → M} {a b d : M}
    {body : Nat → M → M → Prop} (ha : familyGetStatic f (0 : Int) a) (hb : familyGetStatic f (1 : Int) b)
    (hstep : ∀ i cur next, body i cur next → next = cur + familyAtInt f ((i : Int) + 2))
    {N : Nat} (hN : N + 2 = K) (hrun : MxxIR.IterRuns body N (a + b) d) : d = ∑ i : Fin K, f i := by
  subst hN
  have h0 := familyGetStatic_eq (K := N + 2) (k := 0) (by omega) ha
  have h1 := familyGetStatic_eq (K := N + 2) (k := 1) (by omega) hb
  have hs := iterRuns_add_sum (f := id) (g := fun i ↦ familyAtInt f ((i : Int) + 2))
    (fun i cur next _ h ↦ hstep i cur next h) hrun
  simp only [id] at hs
  rw [hs, h0, h1, Fin.sum_univ_succ, Fin.sum_univ_succ, add_assoc]
  congr 2
  rw [Finset.sum_range (fun i ↦ familyAtInt f ((i : Int) + 2))]
  refine Finset.sum_congr rfl (fun i _ ↦ ?_)
  rw [familyAtInt, dif_pos ⟨by positivity, by omega⟩]
  congr 1

/-- **A five-term sum**: the first two terms, then a loop adding term `i + 2` at iteration `i`. -/
theorem sum5 {M : Type} [AddCommMonoid M] [Zero M] {f : Fin 5 → M} {a b d : M}
    {body : Nat → M → M → Prop} (ha : familyGetStatic f (0 : Int) a) (hb : familyGetStatic f (1 : Int) b)
    (hstep : ∀ i cur next, body i cur next → next = cur + familyAtInt f ((i : Int) + 2))
    (hrun : MxxIR.IterRuns body (Int.toNat 3) (a + b) d) : d = ∑ i : Fin 5, f i := by
  have h0 := familyGetStatic_eq (K := 5) (k := 0) (by norm_num) ha
  have h1 := familyGetStatic_eq (K := 5) (k := 1) (by norm_num) hb
  have hs := iterRuns_add_sum (f := id) (g := fun i ↦ familyAtInt f ((i : Int) + 2))
    (fun i cur next _ h ↦ hstep i cur next h) hrun
  simp only [id] at hs
  rw [hs, h0, h1, Fin.sum_univ_five, show Int.toNat 3 = 3 from rfl]
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add]
  have hat : ∀ k : Nat, (hk : k < 5) → familyAtInt f (k : Int) = f ⟨k, hk⟩ := fun k hk ↦ by
    rw [familyAtInt, dif_pos ⟨by positivity, by simpa using hk⟩]
    rfl
  rw [show ((0 : Nat) : Int) + 2 = ((2 : Nat) : Int) by norm_num,
    show ((1 : Nat) : Int) + 2 = ((3 : Nat) : Int) by norm_num,
    show ((2 : Nat) : Int) + 2 = ((4 : Nat) : Int) by norm_num,
    hat 2 (by norm_num), hat 3 (by norm_num), hat 4 (by norm_num)]
  simp only [Fin.zero_eta, Fin.mk_one, add_assoc]
  rfl

/-- **A column's prime sum** is the sum of its five CRT terms. -/
theorem part_sum_105 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 : Nat}
    (ctx : scope_105.Ctx backend hashModel params i_0 i_1 i_2 i_3) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_105.body backend hashModel params i_0 i_1 i_2 i_3 ctx.inputs outputs ctx.witness) :
    scope_105.w_85_0 ctx = ∑ i : Fin 5, scope_105.w_81_0 ctx i := by
  have F := (scope_105.facts ctx hbody).c0
  exact sum5 F.h82_0 F.h83_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast]) F.h85_0

/-- The prime sum of decoder `scope_98`'s column. -/
theorem part_sum_98 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 : Nat}
    (ctx : scope_106.Ctx backend hashModel params i_0 i_1 i_2 i_3) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_106.body backend hashModel params i_0 i_1 i_2 i_3 ctx.inputs outputs ctx.witness) :
    scope_106.w_85_0 ctx = ∑ i : Fin 5, scope_106.w_81_0 ctx i := by
  have F := (scope_106.facts ctx hbody).c0
  exact sum5 F.h82_0 F.h83_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast]) F.h85_0

/-- The prime sum of decoder `scope_99`'s column. -/
theorem part_sum_99 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 : Nat}
    (ctx : scope_107.Ctx backend hashModel params i_0 i_1 i_2 i_3) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_107.body backend hashModel params i_0 i_1 i_2 i_3 ctx.inputs outputs ctx.witness) :
    scope_107.w_115_0 ctx = ∑ i : Fin 5, scope_107.w_111_0 ctx i := by
  have F := (scope_107.facts ctx hbody).c1
  exact sum5 F.h112_0 F.h113_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast]) F.h115_0

/-- The prime sum of decoder `scope_100`'s column. -/
theorem part_sum_100 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 : Nat}
    (ctx : scope_108.Ctx backend hashModel params i_0 i_1 i_2 i_3) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_108.body backend hashModel params i_0 i_1 i_2 i_3 ctx.inputs outputs ctx.witness) :
    scope_108.w_115_0 ctx = ∑ i : Fin 5, scope_108.w_111_0 ctx i := by
  have F := (scope_108.facts ctx hbody).c1
  exact sum5 F.h112_0 F.h113_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast]) F.h115_0

/-- The prime sum of decoder `scope_103`'s column. -/
theorem part_sum_103 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 : Nat}
    (ctx : scope_109.Ctx backend hashModel params i_0 i_1 i_2 i_3) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_109.body backend hashModel params i_0 i_1 i_2 i_3 ctx.inputs outputs ctx.witness) :
    scope_109.w_149_0 ctx = ∑ i : Fin 5, scope_109.w_145_0 ctx i := by
  have F := (scope_109.facts ctx hbody).c5
  exact sum5 F.h146_0 F.h147_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast]) F.h149_0

/-- The prime sum of decoder `scope_104`'s column. -/
theorem part_sum_104 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 : Nat}
    (ctx : scope_110.Ctx backend hashModel params i_0 i_1 i_2 i_3) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_110.body backend hashModel params i_0 i_1 i_2 i_3 ctx.inputs outputs ctx.witness) :
    scope_110.w_83_0 ctx = ∑ i : Fin 5, scope_110.w_79_0 ctx i := by
  have F := (scope_110.facts ctx hbody).c0
  exact sum5 F.h80_0 F.h81_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast]) F.h83_0

/-- The prime sum of decoder `scope_353`'s column. -/
theorem part_sum_353 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_781.Ctx backend hashModel params i_0 i_1) {outputs : _}
    (hbody : parallel_sequential_generatedRoot_79_781.body backend hashModel params i_0 i_1 ctx.inputs outputs ctx.witness) :
    parallel_sequential_generatedRoot_79_781.w_87_0 ctx = ∑ i : Fin 5, parallel_sequential_generatedRoot_79_781.w_83_0 ctx i := by
  have F := (parallel_sequential_generatedRoot_79_781.facts ctx hbody).c0
  have F1 := (parallel_sequential_generatedRoot_79_781.facts ctx hbody).c1
  exact sum5 F.h84_0 F.h85_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast]) F1.h87_0

/-- The column sum of `scope_125`: its 25 columns' rows added up. -/
theorem row_sum_125 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_125.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_125.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness) :
    scope_125.w_77_0 ctx = ∑ i : Fin 25, scope_125.w_73_0 ctx i := by
  have F := (scope_125.facts ctx hbody).c0
  exact sumK (by norm_num) F.h74_0 F.h75_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast])
    (show 23 + 2 = 25 from rfl) F.h77_0

/-- The column sum of `scope_126`: its 25 columns' rows added up. -/
theorem row_sum_126 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_126.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_126.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness) :
    scope_126.w_77_0 ctx = ∑ i : Fin 25, scope_126.w_73_0 ctx i := by
  have F := (scope_126.facts ctx hbody).c0
  exact sumK (by norm_num) F.h74_0 F.h75_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast])
    (show 23 + 2 = 25 from rfl) F.h77_0

/-- The column sum of `scope_306`: its 25 columns' rows added up. -/
theorem row_sum_306 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_306.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_306.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness) :
    scope_306.w_81_0 ctx = ∑ i : Fin 25, scope_306.w_77_0 ctx i := by
  have F := (scope_306.facts ctx hbody).c0
  exact sumK (by norm_num) F.h78_0 F.h79_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast])
    (show 23 + 2 = 25 from rfl) F.h81_0

/-- The column sum of `scope_350`: its 25 columns' rows added up. -/
theorem row_sum_350 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_350.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_350.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness) :
    scope_350.w_81_0 ctx = ∑ i : Fin 25, scope_350.w_77_0 ctx i := by
  have F := (scope_350.facts ctx hbody).c0
  exact sumK (by norm_num) F.h78_0 F.h79_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast])
    (show 23 + 2 = 25 from rfl) F.h81_0

/-- The column sum of `scope_351`: its 25 columns' rows added up. -/
theorem row_sum_351 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_351.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_351.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness) :
    scope_351.w_85_0 ctx = ∑ i : Fin 25, scope_351.w_81_0 ctx i := by
  have F := (scope_351.facts ctx hbody).c0
  exact sumK (by norm_num) F.h82_0 F.h83_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast])
    (show 23 + 2 = 25 from rfl) F.h85_0

/-- The column sum of `scope_352`: its 25 columns' rows added up. -/
theorem row_sum_352 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_352.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_352.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness) :
    scope_352.w_75_0 ctx = ∑ i : Fin 25, scope_352.w_71_0 ctx i := by
  have F := (scope_352.facts ctx hbody).c0
  exact sumK (by norm_num) F.h72_0 F.h73_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast])
    (show 23 + 2 = 25 from rfl) F.h75_0

/-- The anchor's column sum in the step body: its 54 columns' rows added up. -/
theorem row_sum_anchor {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 : Nat}
    (ctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0)
    {outputs : sequential_generatedRoot_79.OutputType}
    (hbody : sequential_generatedRoot_79.body backend hashModel params i_0 ctx.inputs outputs ctx.witness) :
    sequential_generatedRoot_79.w_785_0 ctx = ∑ i : Fin 54, sequential_generatedRoot_79.w_781_0 ctx i := by
  have F := (sequential_generatedRoot_79.facts ctx hbody).c40
  exact sumK (by norm_num) F.h782_0 F.h783_0 (fun i cur next hb ↦ by
    obtain ⟨w5, -, -, hget, hout⟩ := hb
    simp only [hout, MxxRuntime.matrixAdd, familyGetDynamic_at hget, Int.ofNat_eq_natCast])
    (show 52 + 2 = 54 from rfl) F.h785_0

/-- **Placing a column's value**: the tensor of the unit row `e_c` with a `1 × 1` value `x` is the
row holding `x` at column `c` and `0` elsewhere. -/
theorem tensor_unitRow {q n C : Nat} {c : Nat} {x : ExactMatrix q n 1 1}
    {out : ExactMatrix q n (1 * 1) (C * 1)} (h : tensorRuns (unitRow (c : Int)) x out)
    (j : Fin (C * 1)) : out 0 j = if j.val = c then x 0 0 else 0 := by
  have hj : j.val < C := by have := j.isLt; omega
  have e := h 0 0 ⟨j.val, hj⟩ 0
  simp only [Fin.val_zero, zero_mul, add_zero, mul_one] at e
  rw [show (⟨0, by omega⟩ : Fin (1 * 1)) = 0 from rfl, show (⟨j.val, by omega⟩ : Fin (C * 1)) = j from
    Fin.ext rfl] at e
  rw [e, unitRow]
  split_ifs with h1 h2 h2 <;> simp_all <;> omega

/-- Column `j` of `scope_125`'s row is column `j`'s CRT sum (`scope_105.w_85`). -/
theorem comp_column_125 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_125.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_125.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness) (j : Fin 25) :
    ∃ (c : scope_105.Ctx backend hashModel params i_0 i_1 i_2 j) (o : ExactMatrix modulus_0 8 1 25),
      c.inputs = ((scope_125.w_0_0 ctx), ((scope_125.w_1_0 ctx), ((scope_125.w_14_0 ctx), ((scope_125.w_15_0 ctx), ((scope_125.w_16_0 ctx), ((scope_125.w_9_0 ctx), ((scope_125.w_17_0 ctx), ((scope_125.w_18_0 ctx), ((scope_125.w_19_0 ctx), ((scope_125.w_20_0 ctx), ((scope_125.w_21_0 ctx), ((scope_125.w_22_0 ctx), ((scope_125.w_23_0 ctx), ((scope_125.w_24_0 ctx), ((scope_125.w_25_0 ctx), ((scope_125.w_26_0 ctx), ((scope_125.w_27_0 ctx), ((scope_125.w_28_0 ctx), ((scope_125.w_29_0 ctx), ((scope_125.w_30_0 ctx), ((scope_125.w_31_0 ctx), ((scope_125.w_32_0 ctx), ((scope_125.w_33_0 ctx), ((scope_125.w_34_0 ctx), ((scope_125.w_35_0 ctx), ((scope_125.w_36_0 ctx), ((scope_125.w_37_0 ctx), ((scope_125.w_38_0 ctx), ((scope_125.w_39_0 ctx), ((scope_125.w_40_0 ctx), ((scope_125.w_41_0 ctx), ((scope_125.w_42_0 ctx), ((scope_125.w_43_0 ctx), ((scope_125.w_44_0 ctx), ((scope_125.w_45_0 ctx), ((scope_125.w_46_0 ctx), ((scope_125.w_47_0 ctx), ((scope_125.w_48_0 ctx), ((scope_125.w_49_0 ctx), ((scope_125.w_50_0 ctx), ((scope_125.w_51_0 ctx), ((scope_125.w_52_0 ctx), ((scope_125.w_53_0 ctx), ((scope_125.w_54_0 ctx), ((scope_125.w_55_0 ctx), ((scope_125.w_56_0 ctx), ((scope_125.w_57_0 ctx), ((scope_125.w_58_0 ctx), ((scope_125.w_59_0 ctx), ((scope_125.w_60_0 ctx), ((scope_125.w_61_0 ctx), ((scope_125.w_62_0 ctx), ((scope_125.w_63_0 ctx), ((scope_125.w_64_0 ctx), ((scope_125.w_65_0 ctx), ((scope_125.w_66_0 ctx), ((scope_125.w_67_0 ctx), ((scope_125.w_68_0 ctx), ((scope_125.w_69_0 ctx), ((scope_125.w_70_0 ctx), ((scope_125.w_71_0 ctx), ((scope_125.w_72_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) ∧
      scope_105.body backend hashModel params i_0 i_1 i_2 j c.inputs o c.witness ∧
      scope_125.w_77_0 ctx 0 j = scope_105.w_85_0 c 0 0 := by
  have F := (scope_125.facts ctx hbody).c0
  have hcols : ∀ i : Fin 25, ∃ (c : scope_105.Ctx backend hashModel params i_0 i_1 i_2 i),
      c.inputs = ((scope_125.w_0_0 ctx), ((scope_125.w_1_0 ctx), ((scope_125.w_14_0 ctx), ((scope_125.w_15_0 ctx), ((scope_125.w_16_0 ctx), ((scope_125.w_9_0 ctx), ((scope_125.w_17_0 ctx), ((scope_125.w_18_0 ctx), ((scope_125.w_19_0 ctx), ((scope_125.w_20_0 ctx), ((scope_125.w_21_0 ctx), ((scope_125.w_22_0 ctx), ((scope_125.w_23_0 ctx), ((scope_125.w_24_0 ctx), ((scope_125.w_25_0 ctx), ((scope_125.w_26_0 ctx), ((scope_125.w_27_0 ctx), ((scope_125.w_28_0 ctx), ((scope_125.w_29_0 ctx), ((scope_125.w_30_0 ctx), ((scope_125.w_31_0 ctx), ((scope_125.w_32_0 ctx), ((scope_125.w_33_0 ctx), ((scope_125.w_34_0 ctx), ((scope_125.w_35_0 ctx), ((scope_125.w_36_0 ctx), ((scope_125.w_37_0 ctx), ((scope_125.w_38_0 ctx), ((scope_125.w_39_0 ctx), ((scope_125.w_40_0 ctx), ((scope_125.w_41_0 ctx), ((scope_125.w_42_0 ctx), ((scope_125.w_43_0 ctx), ((scope_125.w_44_0 ctx), ((scope_125.w_45_0 ctx), ((scope_125.w_46_0 ctx), ((scope_125.w_47_0 ctx), ((scope_125.w_48_0 ctx), ((scope_125.w_49_0 ctx), ((scope_125.w_50_0 ctx), ((scope_125.w_51_0 ctx), ((scope_125.w_52_0 ctx), ((scope_125.w_53_0 ctx), ((scope_125.w_54_0 ctx), ((scope_125.w_55_0 ctx), ((scope_125.w_56_0 ctx), ((scope_125.w_57_0 ctx), ((scope_125.w_58_0 ctx), ((scope_125.w_59_0 ctx), ((scope_125.w_60_0 ctx), ((scope_125.w_61_0 ctx), ((scope_125.w_62_0 ctx), ((scope_125.w_63_0 ctx), ((scope_125.w_64_0 ctx), ((scope_125.w_65_0 ctx), ((scope_125.w_66_0 ctx), ((scope_125.w_67_0 ctx), ((scope_125.w_68_0 ctx), ((scope_125.w_69_0 ctx), ((scope_125.w_70_0 ctx), ((scope_125.w_71_0 ctx), ((scope_125.w_72_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) ∧
      scope_105.body backend hashModel params i_0 i_1 i_2 i c.inputs (scope_125.w_73_0 ctx i) c.witness := fun i ↦ by
    obtain ⟨w, hw⟩ := F.h73_0 i
    exact ⟨⟨_, w⟩, rfl, hw⟩
  choose c hc hb using hcols
  have hcell : ∀ i k : Fin 25, scope_125.w_73_0 ctx i 0 k = if k.val = i.val then scope_105.w_85_0 (c i) 0 0 else 0 :=
    fun i k ↦ by
      have G := scope_105.facts (c i) (hb i)
      rw [G.c0.hout]
      exact tensor_unitRow (C := 25) (by simpa [scope_105.w_0_0, Int.ofNat_eq_natCast] using G.c0.h86_0) k
  refine ⟨c j, _, hc j, hb j, ?_⟩
  rw [row_sum_125 ctx hbody, Finset.sum_apply, Finset.sum_apply,
    Finset.sum_eq_single j (fun i _ hi ↦ by rw [hcell]; exact if_neg (fun h ↦ hi (Fin.ext h).symm))
      (by simp), hcell, if_pos rfl]

/-- Column `j` of `scope_126`'s row is column `j`'s CRT sum (`scope_106.w_85`). -/
theorem comp_column_126 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_126.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_126.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness) (j : Fin 25) :
    ∃ (c : scope_106.Ctx backend hashModel params i_0 i_1 i_2 j) (o : ExactMatrix modulus_0 8 1 25),
      c.inputs = ((scope_126.w_0_0 ctx), ((scope_126.w_1_0 ctx), ((scope_126.w_14_0 ctx), ((scope_126.w_15_0 ctx), ((scope_126.w_16_0 ctx), ((scope_126.w_9_0 ctx), ((scope_126.w_17_0 ctx), ((scope_126.w_18_0 ctx), ((scope_126.w_19_0 ctx), ((scope_126.w_20_0 ctx), ((scope_126.w_21_0 ctx), ((scope_126.w_22_0 ctx), ((scope_126.w_23_0 ctx), ((scope_126.w_24_0 ctx), ((scope_126.w_25_0 ctx), ((scope_126.w_26_0 ctx), ((scope_126.w_27_0 ctx), ((scope_126.w_28_0 ctx), ((scope_126.w_29_0 ctx), ((scope_126.w_30_0 ctx), ((scope_126.w_31_0 ctx), ((scope_126.w_32_0 ctx), ((scope_126.w_33_0 ctx), ((scope_126.w_34_0 ctx), ((scope_126.w_35_0 ctx), ((scope_126.w_36_0 ctx), ((scope_126.w_37_0 ctx), ((scope_126.w_38_0 ctx), ((scope_126.w_39_0 ctx), ((scope_126.w_40_0 ctx), ((scope_126.w_41_0 ctx), ((scope_126.w_42_0 ctx), ((scope_126.w_43_0 ctx), ((scope_126.w_44_0 ctx), ((scope_126.w_45_0 ctx), ((scope_126.w_46_0 ctx), ((scope_126.w_47_0 ctx), ((scope_126.w_48_0 ctx), ((scope_126.w_49_0 ctx), ((scope_126.w_50_0 ctx), ((scope_126.w_51_0 ctx), ((scope_126.w_52_0 ctx), ((scope_126.w_53_0 ctx), ((scope_126.w_54_0 ctx), ((scope_126.w_55_0 ctx), ((scope_126.w_56_0 ctx), ((scope_126.w_57_0 ctx), ((scope_126.w_58_0 ctx), ((scope_126.w_59_0 ctx), ((scope_126.w_60_0 ctx), ((scope_126.w_61_0 ctx), ((scope_126.w_62_0 ctx), ((scope_126.w_63_0 ctx), ((scope_126.w_64_0 ctx), ((scope_126.w_65_0 ctx), ((scope_126.w_66_0 ctx), ((scope_126.w_67_0 ctx), ((scope_126.w_68_0 ctx), ((scope_126.w_69_0 ctx), ((scope_126.w_70_0 ctx), ((scope_126.w_71_0 ctx), ((scope_126.w_72_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) ∧
      scope_106.body backend hashModel params i_0 i_1 i_2 j c.inputs o c.witness ∧
      scope_126.w_77_0 ctx 0 j = scope_106.w_85_0 c 0 0 := by
  have F := (scope_126.facts ctx hbody).c0
  have hcols : ∀ i : Fin 25, ∃ (c : scope_106.Ctx backend hashModel params i_0 i_1 i_2 i),
      c.inputs = ((scope_126.w_0_0 ctx), ((scope_126.w_1_0 ctx), ((scope_126.w_14_0 ctx), ((scope_126.w_15_0 ctx), ((scope_126.w_16_0 ctx), ((scope_126.w_9_0 ctx), ((scope_126.w_17_0 ctx), ((scope_126.w_18_0 ctx), ((scope_126.w_19_0 ctx), ((scope_126.w_20_0 ctx), ((scope_126.w_21_0 ctx), ((scope_126.w_22_0 ctx), ((scope_126.w_23_0 ctx), ((scope_126.w_24_0 ctx), ((scope_126.w_25_0 ctx), ((scope_126.w_26_0 ctx), ((scope_126.w_27_0 ctx), ((scope_126.w_28_0 ctx), ((scope_126.w_29_0 ctx), ((scope_126.w_30_0 ctx), ((scope_126.w_31_0 ctx), ((scope_126.w_32_0 ctx), ((scope_126.w_33_0 ctx), ((scope_126.w_34_0 ctx), ((scope_126.w_35_0 ctx), ((scope_126.w_36_0 ctx), ((scope_126.w_37_0 ctx), ((scope_126.w_38_0 ctx), ((scope_126.w_39_0 ctx), ((scope_126.w_40_0 ctx), ((scope_126.w_41_0 ctx), ((scope_126.w_42_0 ctx), ((scope_126.w_43_0 ctx), ((scope_126.w_44_0 ctx), ((scope_126.w_45_0 ctx), ((scope_126.w_46_0 ctx), ((scope_126.w_47_0 ctx), ((scope_126.w_48_0 ctx), ((scope_126.w_49_0 ctx), ((scope_126.w_50_0 ctx), ((scope_126.w_51_0 ctx), ((scope_126.w_52_0 ctx), ((scope_126.w_53_0 ctx), ((scope_126.w_54_0 ctx), ((scope_126.w_55_0 ctx), ((scope_126.w_56_0 ctx), ((scope_126.w_57_0 ctx), ((scope_126.w_58_0 ctx), ((scope_126.w_59_0 ctx), ((scope_126.w_60_0 ctx), ((scope_126.w_61_0 ctx), ((scope_126.w_62_0 ctx), ((scope_126.w_63_0 ctx), ((scope_126.w_64_0 ctx), ((scope_126.w_65_0 ctx), ((scope_126.w_66_0 ctx), ((scope_126.w_67_0 ctx), ((scope_126.w_68_0 ctx), ((scope_126.w_69_0 ctx), ((scope_126.w_70_0 ctx), ((scope_126.w_71_0 ctx), ((scope_126.w_72_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) ∧
      scope_106.body backend hashModel params i_0 i_1 i_2 i c.inputs (scope_126.w_73_0 ctx i) c.witness := fun i ↦ by
    obtain ⟨w, hw⟩ := F.h73_0 i
    exact ⟨⟨_, w⟩, rfl, hw⟩
  choose c hc hb using hcols
  have hcell : ∀ i k : Fin 25, scope_126.w_73_0 ctx i 0 k = if k.val = i.val then scope_106.w_85_0 (c i) 0 0 else 0 :=
    fun i k ↦ by
      have G := scope_106.facts (c i) (hb i)
      rw [G.c0.hout]
      exact tensor_unitRow (C := 25) (by simpa [scope_106.w_0_0, Int.ofNat_eq_natCast] using G.c0.h86_0) k
  refine ⟨c j, _, hc j, hb j, ?_⟩
  rw [row_sum_126 ctx hbody, Finset.sum_apply, Finset.sum_apply,
    Finset.sum_eq_single j (fun i _ hi ↦ by rw [hcell]; exact if_neg (fun h ↦ hi (Fin.ext h).symm))
      (by simp), hcell, if_pos rfl]

/-- Column `j` of `scope_306`'s row is column `j`'s CRT sum (`scope_107.w_115`). -/
theorem comp_column_306 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_306.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_306.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness) (j : Fin 25) :
    ∃ (c : scope_107.Ctx backend hashModel params i_0 i_1 i_2 j) (o : ExactMatrix modulus_0 8 1 25),
      c.inputs = ((scope_306.w_0_0 ctx), ((scope_306.w_1_0 ctx), ((scope_306.w_14_0 ctx), ((scope_306.w_15_0 ctx), ((scope_306.w_16_0 ctx), ((scope_306.w_9_0 ctx), ((scope_306.w_17_0 ctx), ((scope_306.w_18_0 ctx), ((scope_306.w_19_0 ctx), ((scope_306.w_20_0 ctx), ((scope_306.w_21_0 ctx), ((scope_306.w_22_0 ctx), ((scope_306.w_23_0 ctx), ((scope_306.w_24_0 ctx), ((scope_306.w_25_0 ctx), ((scope_306.w_26_0 ctx), ((scope_306.w_27_0 ctx), ((scope_306.w_28_0 ctx), ((scope_306.w_29_0 ctx), ((scope_306.w_30_0 ctx), ((scope_306.w_31_0 ctx), ((scope_306.w_32_0 ctx), ((scope_306.w_33_0 ctx), ((scope_306.w_34_0 ctx), ((scope_306.w_35_0 ctx), ((scope_306.w_36_0 ctx), ((scope_306.w_37_0 ctx), ((scope_306.w_38_0 ctx), ((scope_306.w_39_0 ctx), ((scope_306.w_40_0 ctx), ((scope_306.w_41_0 ctx), ((scope_306.w_42_0 ctx), ((scope_306.w_43_0 ctx), ((scope_306.w_44_0 ctx), ((scope_306.w_45_0 ctx), ((scope_306.w_46_0 ctx), ((scope_306.w_47_0 ctx), ((scope_306.w_48_0 ctx), ((scope_306.w_49_0 ctx), ((scope_306.w_50_0 ctx), ((scope_306.w_51_0 ctx), ((scope_306.w_52_0 ctx), ((scope_306.w_53_0 ctx), ((scope_306.w_54_0 ctx), ((scope_306.w_55_0 ctx), ((scope_306.w_56_0 ctx), ((scope_306.w_57_0 ctx), ((scope_306.w_58_0 ctx), ((scope_306.w_59_0 ctx), ((scope_306.w_60_0 ctx), ((scope_306.w_61_0 ctx), ((scope_306.w_62_0 ctx), ((scope_306.w_63_0 ctx), ((scope_306.w_64_0 ctx), ((scope_306.w_65_0 ctx), ((scope_306.w_66_0 ctx), ((scope_306.w_67_0 ctx), ((scope_306.w_68_0 ctx), ((scope_306.w_69_0 ctx), ((scope_306.w_70_0 ctx), ((scope_306.w_71_0 ctx), ((scope_306.w_72_0 ctx), ((scope_306.w_73_0 ctx), ((scope_306.w_74_0 ctx), ((scope_306.w_75_0 ctx), ((scope_306.w_76_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) ∧
      scope_107.body backend hashModel params i_0 i_1 i_2 j c.inputs o c.witness ∧
      scope_306.w_81_0 ctx 0 j = scope_107.w_115_0 c 0 0 := by
  have F := (scope_306.facts ctx hbody).c0
  have hcols : ∀ i : Fin 25, ∃ (c : scope_107.Ctx backend hashModel params i_0 i_1 i_2 i),
      c.inputs = ((scope_306.w_0_0 ctx), ((scope_306.w_1_0 ctx), ((scope_306.w_14_0 ctx), ((scope_306.w_15_0 ctx), ((scope_306.w_16_0 ctx), ((scope_306.w_9_0 ctx), ((scope_306.w_17_0 ctx), ((scope_306.w_18_0 ctx), ((scope_306.w_19_0 ctx), ((scope_306.w_20_0 ctx), ((scope_306.w_21_0 ctx), ((scope_306.w_22_0 ctx), ((scope_306.w_23_0 ctx), ((scope_306.w_24_0 ctx), ((scope_306.w_25_0 ctx), ((scope_306.w_26_0 ctx), ((scope_306.w_27_0 ctx), ((scope_306.w_28_0 ctx), ((scope_306.w_29_0 ctx), ((scope_306.w_30_0 ctx), ((scope_306.w_31_0 ctx), ((scope_306.w_32_0 ctx), ((scope_306.w_33_0 ctx), ((scope_306.w_34_0 ctx), ((scope_306.w_35_0 ctx), ((scope_306.w_36_0 ctx), ((scope_306.w_37_0 ctx), ((scope_306.w_38_0 ctx), ((scope_306.w_39_0 ctx), ((scope_306.w_40_0 ctx), ((scope_306.w_41_0 ctx), ((scope_306.w_42_0 ctx), ((scope_306.w_43_0 ctx), ((scope_306.w_44_0 ctx), ((scope_306.w_45_0 ctx), ((scope_306.w_46_0 ctx), ((scope_306.w_47_0 ctx), ((scope_306.w_48_0 ctx), ((scope_306.w_49_0 ctx), ((scope_306.w_50_0 ctx), ((scope_306.w_51_0 ctx), ((scope_306.w_52_0 ctx), ((scope_306.w_53_0 ctx), ((scope_306.w_54_0 ctx), ((scope_306.w_55_0 ctx), ((scope_306.w_56_0 ctx), ((scope_306.w_57_0 ctx), ((scope_306.w_58_0 ctx), ((scope_306.w_59_0 ctx), ((scope_306.w_60_0 ctx), ((scope_306.w_61_0 ctx), ((scope_306.w_62_0 ctx), ((scope_306.w_63_0 ctx), ((scope_306.w_64_0 ctx), ((scope_306.w_65_0 ctx), ((scope_306.w_66_0 ctx), ((scope_306.w_67_0 ctx), ((scope_306.w_68_0 ctx), ((scope_306.w_69_0 ctx), ((scope_306.w_70_0 ctx), ((scope_306.w_71_0 ctx), ((scope_306.w_72_0 ctx), ((scope_306.w_73_0 ctx), ((scope_306.w_74_0 ctx), ((scope_306.w_75_0 ctx), ((scope_306.w_76_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) ∧
      scope_107.body backend hashModel params i_0 i_1 i_2 i c.inputs (scope_306.w_77_0 ctx i) c.witness := fun i ↦ by
    obtain ⟨w, hw⟩ := F.h77_0 i
    exact ⟨⟨_, w⟩, rfl, hw⟩
  choose c hc hb using hcols
  have hcell : ∀ i k : Fin 25, scope_306.w_77_0 ctx i 0 k = if k.val = i.val then scope_107.w_115_0 (c i) 0 0 else 0 :=
    fun i k ↦ by
      have G := scope_107.facts (c i) (hb i)
      rw [G.c1.hout]
      exact tensor_unitRow (C := 25) (by simpa [scope_107.w_0_0, Int.ofNat_eq_natCast] using G.c1.h116_0) k
  refine ⟨c j, _, hc j, hb j, ?_⟩
  rw [row_sum_306 ctx hbody, Finset.sum_apply, Finset.sum_apply,
    Finset.sum_eq_single j (fun i _ hi ↦ by rw [hcell]; exact if_neg (fun h ↦ hi (Fin.ext h).symm))
      (by simp), hcell, if_pos rfl]

/-- Column `j` of `scope_350`'s row is column `j`'s CRT sum (`scope_108.w_115`). -/
theorem comp_column_350 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_350.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_350.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness) (j : Fin 25) :
    ∃ (c : scope_108.Ctx backend hashModel params i_0 i_1 i_2 j) (o : ExactMatrix modulus_0 8 1 25),
      c.inputs = ((scope_350.w_0_0 ctx), ((scope_350.w_1_0 ctx), ((scope_350.w_14_0 ctx), ((scope_350.w_15_0 ctx), ((scope_350.w_16_0 ctx), ((scope_350.w_9_0 ctx), ((scope_350.w_17_0 ctx), ((scope_350.w_18_0 ctx), ((scope_350.w_19_0 ctx), ((scope_350.w_20_0 ctx), ((scope_350.w_21_0 ctx), ((scope_350.w_22_0 ctx), ((scope_350.w_23_0 ctx), ((scope_350.w_24_0 ctx), ((scope_350.w_25_0 ctx), ((scope_350.w_26_0 ctx), ((scope_350.w_27_0 ctx), ((scope_350.w_28_0 ctx), ((scope_350.w_29_0 ctx), ((scope_350.w_30_0 ctx), ((scope_350.w_31_0 ctx), ((scope_350.w_32_0 ctx), ((scope_350.w_33_0 ctx), ((scope_350.w_34_0 ctx), ((scope_350.w_35_0 ctx), ((scope_350.w_36_0 ctx), ((scope_350.w_37_0 ctx), ((scope_350.w_38_0 ctx), ((scope_350.w_39_0 ctx), ((scope_350.w_40_0 ctx), ((scope_350.w_41_0 ctx), ((scope_350.w_42_0 ctx), ((scope_350.w_43_0 ctx), ((scope_350.w_44_0 ctx), ((scope_350.w_45_0 ctx), ((scope_350.w_46_0 ctx), ((scope_350.w_47_0 ctx), ((scope_350.w_48_0 ctx), ((scope_350.w_49_0 ctx), ((scope_350.w_50_0 ctx), ((scope_350.w_51_0 ctx), ((scope_350.w_52_0 ctx), ((scope_350.w_53_0 ctx), ((scope_350.w_54_0 ctx), ((scope_350.w_55_0 ctx), ((scope_350.w_56_0 ctx), ((scope_350.w_57_0 ctx), ((scope_350.w_58_0 ctx), ((scope_350.w_59_0 ctx), ((scope_350.w_60_0 ctx), ((scope_350.w_61_0 ctx), ((scope_350.w_62_0 ctx), ((scope_350.w_63_0 ctx), ((scope_350.w_64_0 ctx), ((scope_350.w_65_0 ctx), ((scope_350.w_66_0 ctx), ((scope_350.w_67_0 ctx), ((scope_350.w_68_0 ctx), ((scope_350.w_69_0 ctx), ((scope_350.w_70_0 ctx), ((scope_350.w_71_0 ctx), ((scope_350.w_72_0 ctx), ((scope_350.w_73_0 ctx), ((scope_350.w_74_0 ctx), ((scope_350.w_75_0 ctx), ((scope_350.w_76_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) ∧
      scope_108.body backend hashModel params i_0 i_1 i_2 j c.inputs o c.witness ∧
      scope_350.w_81_0 ctx 0 j = scope_108.w_115_0 c 0 0 := by
  have F := (scope_350.facts ctx hbody).c0
  have hcols : ∀ i : Fin 25, ∃ (c : scope_108.Ctx backend hashModel params i_0 i_1 i_2 i),
      c.inputs = ((scope_350.w_0_0 ctx), ((scope_350.w_1_0 ctx), ((scope_350.w_14_0 ctx), ((scope_350.w_15_0 ctx), ((scope_350.w_16_0 ctx), ((scope_350.w_9_0 ctx), ((scope_350.w_17_0 ctx), ((scope_350.w_18_0 ctx), ((scope_350.w_19_0 ctx), ((scope_350.w_20_0 ctx), ((scope_350.w_21_0 ctx), ((scope_350.w_22_0 ctx), ((scope_350.w_23_0 ctx), ((scope_350.w_24_0 ctx), ((scope_350.w_25_0 ctx), ((scope_350.w_26_0 ctx), ((scope_350.w_27_0 ctx), ((scope_350.w_28_0 ctx), ((scope_350.w_29_0 ctx), ((scope_350.w_30_0 ctx), ((scope_350.w_31_0 ctx), ((scope_350.w_32_0 ctx), ((scope_350.w_33_0 ctx), ((scope_350.w_34_0 ctx), ((scope_350.w_35_0 ctx), ((scope_350.w_36_0 ctx), ((scope_350.w_37_0 ctx), ((scope_350.w_38_0 ctx), ((scope_350.w_39_0 ctx), ((scope_350.w_40_0 ctx), ((scope_350.w_41_0 ctx), ((scope_350.w_42_0 ctx), ((scope_350.w_43_0 ctx), ((scope_350.w_44_0 ctx), ((scope_350.w_45_0 ctx), ((scope_350.w_46_0 ctx), ((scope_350.w_47_0 ctx), ((scope_350.w_48_0 ctx), ((scope_350.w_49_0 ctx), ((scope_350.w_50_0 ctx), ((scope_350.w_51_0 ctx), ((scope_350.w_52_0 ctx), ((scope_350.w_53_0 ctx), ((scope_350.w_54_0 ctx), ((scope_350.w_55_0 ctx), ((scope_350.w_56_0 ctx), ((scope_350.w_57_0 ctx), ((scope_350.w_58_0 ctx), ((scope_350.w_59_0 ctx), ((scope_350.w_60_0 ctx), ((scope_350.w_61_0 ctx), ((scope_350.w_62_0 ctx), ((scope_350.w_63_0 ctx), ((scope_350.w_64_0 ctx), ((scope_350.w_65_0 ctx), ((scope_350.w_66_0 ctx), ((scope_350.w_67_0 ctx), ((scope_350.w_68_0 ctx), ((scope_350.w_69_0 ctx), ((scope_350.w_70_0 ctx), ((scope_350.w_71_0 ctx), ((scope_350.w_72_0 ctx), ((scope_350.w_73_0 ctx), ((scope_350.w_74_0 ctx), ((scope_350.w_75_0 ctx), ((scope_350.w_76_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) ∧
      scope_108.body backend hashModel params i_0 i_1 i_2 i c.inputs (scope_350.w_77_0 ctx i) c.witness := fun i ↦ by
    obtain ⟨w, hw⟩ := F.h77_0 i
    exact ⟨⟨_, w⟩, rfl, hw⟩
  choose c hc hb using hcols
  have hcell : ∀ i k : Fin 25, scope_350.w_77_0 ctx i 0 k = if k.val = i.val then scope_108.w_115_0 (c i) 0 0 else 0 :=
    fun i k ↦ by
      have G := scope_108.facts (c i) (hb i)
      rw [G.c1.hout]
      exact tensor_unitRow (C := 25) (by simpa [scope_108.w_0_0, Int.ofNat_eq_natCast] using G.c1.h116_0) k
  refine ⟨c j, _, hc j, hb j, ?_⟩
  rw [row_sum_350 ctx hbody, Finset.sum_apply, Finset.sum_apply,
    Finset.sum_eq_single j (fun i _ hi ↦ by rw [hcell]; exact if_neg (fun h ↦ hi (Fin.ext h).symm))
      (by simp), hcell, if_pos rfl]

/-- Column `j` of `scope_351`'s row is column `j`'s CRT sum (`scope_109.w_149`). -/
theorem comp_column_351 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_351.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_351.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness) (j : Fin 25) :
    ∃ (c : scope_109.Ctx backend hashModel params i_0 i_1 i_2 j) (o : ExactMatrix modulus_0 8 1 25),
      c.inputs = ((scope_351.w_0_0 ctx), ((scope_351.w_1_0 ctx), ((scope_351.w_14_0 ctx), ((scope_351.w_15_0 ctx), ((scope_351.w_16_0 ctx), ((scope_351.w_9_0 ctx), ((scope_351.w_17_0 ctx), ((scope_351.w_18_0 ctx), ((scope_351.w_19_0 ctx), ((scope_351.w_20_0 ctx), ((scope_351.w_21_0 ctx), ((scope_351.w_22_0 ctx), ((scope_351.w_23_0 ctx), ((scope_351.w_24_0 ctx), ((scope_351.w_25_0 ctx), ((scope_351.w_26_0 ctx), ((scope_351.w_27_0 ctx), ((scope_351.w_28_0 ctx), ((scope_351.w_29_0 ctx), ((scope_351.w_30_0 ctx), ((scope_351.w_31_0 ctx), ((scope_351.w_32_0 ctx), ((scope_351.w_33_0 ctx), ((scope_351.w_34_0 ctx), ((scope_351.w_35_0 ctx), ((scope_351.w_36_0 ctx), ((scope_351.w_37_0 ctx), ((scope_351.w_38_0 ctx), ((scope_351.w_39_0 ctx), ((scope_351.w_40_0 ctx), ((scope_351.w_41_0 ctx), ((scope_351.w_42_0 ctx), ((scope_351.w_43_0 ctx), ((scope_351.w_44_0 ctx), ((scope_351.w_45_0 ctx), ((scope_351.w_46_0 ctx), ((scope_351.w_47_0 ctx), ((scope_351.w_48_0 ctx), ((scope_351.w_49_0 ctx), ((scope_351.w_50_0 ctx), ((scope_351.w_51_0 ctx), ((scope_351.w_52_0 ctx), ((scope_351.w_53_0 ctx), ((scope_351.w_54_0 ctx), ((scope_351.w_55_0 ctx), ((scope_351.w_56_0 ctx), ((scope_351.w_57_0 ctx), ((scope_351.w_58_0 ctx), ((scope_351.w_59_0 ctx), ((scope_351.w_60_0 ctx), ((scope_351.w_61_0 ctx), ((scope_351.w_62_0 ctx), ((scope_351.w_63_0 ctx), ((scope_351.w_64_0 ctx), ((scope_351.w_65_0 ctx), ((scope_351.w_66_0 ctx), ((scope_351.w_67_0 ctx), ((scope_351.w_68_0 ctx), ((scope_351.w_69_0 ctx), ((scope_351.w_70_0 ctx), ((scope_351.w_71_0 ctx), ((scope_351.w_72_0 ctx), ((scope_351.w_73_0 ctx), ((scope_351.w_74_0 ctx), ((scope_351.w_75_0 ctx), ((scope_351.w_76_0 ctx), ((scope_351.w_77_0 ctx), ((scope_351.w_78_0 ctx), ((scope_351.w_79_0 ctx), ((scope_351.w_80_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) ∧
      scope_109.body backend hashModel params i_0 i_1 i_2 j c.inputs o c.witness ∧
      scope_351.w_85_0 ctx 0 j = scope_109.w_149_0 c 0 0 := by
  have F := (scope_351.facts ctx hbody).c0
  have hcols : ∀ i : Fin 25, ∃ (c : scope_109.Ctx backend hashModel params i_0 i_1 i_2 i),
      c.inputs = ((scope_351.w_0_0 ctx), ((scope_351.w_1_0 ctx), ((scope_351.w_14_0 ctx), ((scope_351.w_15_0 ctx), ((scope_351.w_16_0 ctx), ((scope_351.w_9_0 ctx), ((scope_351.w_17_0 ctx), ((scope_351.w_18_0 ctx), ((scope_351.w_19_0 ctx), ((scope_351.w_20_0 ctx), ((scope_351.w_21_0 ctx), ((scope_351.w_22_0 ctx), ((scope_351.w_23_0 ctx), ((scope_351.w_24_0 ctx), ((scope_351.w_25_0 ctx), ((scope_351.w_26_0 ctx), ((scope_351.w_27_0 ctx), ((scope_351.w_28_0 ctx), ((scope_351.w_29_0 ctx), ((scope_351.w_30_0 ctx), ((scope_351.w_31_0 ctx), ((scope_351.w_32_0 ctx), ((scope_351.w_33_0 ctx), ((scope_351.w_34_0 ctx), ((scope_351.w_35_0 ctx), ((scope_351.w_36_0 ctx), ((scope_351.w_37_0 ctx), ((scope_351.w_38_0 ctx), ((scope_351.w_39_0 ctx), ((scope_351.w_40_0 ctx), ((scope_351.w_41_0 ctx), ((scope_351.w_42_0 ctx), ((scope_351.w_43_0 ctx), ((scope_351.w_44_0 ctx), ((scope_351.w_45_0 ctx), ((scope_351.w_46_0 ctx), ((scope_351.w_47_0 ctx), ((scope_351.w_48_0 ctx), ((scope_351.w_49_0 ctx), ((scope_351.w_50_0 ctx), ((scope_351.w_51_0 ctx), ((scope_351.w_52_0 ctx), ((scope_351.w_53_0 ctx), ((scope_351.w_54_0 ctx), ((scope_351.w_55_0 ctx), ((scope_351.w_56_0 ctx), ((scope_351.w_57_0 ctx), ((scope_351.w_58_0 ctx), ((scope_351.w_59_0 ctx), ((scope_351.w_60_0 ctx), ((scope_351.w_61_0 ctx), ((scope_351.w_62_0 ctx), ((scope_351.w_63_0 ctx), ((scope_351.w_64_0 ctx), ((scope_351.w_65_0 ctx), ((scope_351.w_66_0 ctx), ((scope_351.w_67_0 ctx), ((scope_351.w_68_0 ctx), ((scope_351.w_69_0 ctx), ((scope_351.w_70_0 ctx), ((scope_351.w_71_0 ctx), ((scope_351.w_72_0 ctx), ((scope_351.w_73_0 ctx), ((scope_351.w_74_0 ctx), ((scope_351.w_75_0 ctx), ((scope_351.w_76_0 ctx), ((scope_351.w_77_0 ctx), ((scope_351.w_78_0 ctx), ((scope_351.w_79_0 ctx), ((scope_351.w_80_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) ∧
      scope_109.body backend hashModel params i_0 i_1 i_2 i c.inputs (scope_351.w_81_0 ctx i) c.witness := fun i ↦ by
    obtain ⟨w, hw⟩ := F.h81_0 i
    exact ⟨⟨_, w⟩, rfl, hw⟩
  choose c hc hb using hcols
  have hcell : ∀ i k : Fin 25, scope_351.w_81_0 ctx i 0 k = if k.val = i.val then scope_109.w_149_0 (c i) 0 0 else 0 :=
    fun i k ↦ by
      have G := scope_109.facts (c i) (hb i)
      rw [G.c5.hout]
      exact tensor_unitRow (C := 25) (by simpa [scope_109.w_0_0, Int.ofNat_eq_natCast] using G.c5.h150_0) k
  refine ⟨c j, _, hc j, hb j, ?_⟩
  rw [row_sum_351 ctx hbody, Finset.sum_apply, Finset.sum_apply,
    Finset.sum_eq_single j (fun i _ hi ↦ by rw [hcell]; exact if_neg (fun h ↦ hi (Fin.ext h).symm))
      (by simp), hcell, if_pos rfl]

/-- Column `j` of `scope_352`'s row is column `j`'s CRT sum (`scope_110.w_83`). -/
theorem comp_column_352 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_352.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_352.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness) (j : Fin 25) :
    ∃ (c : scope_110.Ctx backend hashModel params i_0 i_1 i_2 j) (o : ExactMatrix modulus_0 8 1 25),
      c.inputs = ((scope_352.w_0_0 ctx), ((scope_352.w_1_0 ctx), ((scope_352.w_14_0 ctx), ((scope_352.w_15_0 ctx), ((scope_352.w_16_0 ctx), ((scope_352.w_9_0 ctx), ((scope_352.w_17_0 ctx), ((scope_352.w_18_0 ctx), ((scope_352.w_19_0 ctx), ((scope_352.w_20_0 ctx), ((scope_352.w_21_0 ctx), ((scope_352.w_22_0 ctx), ((scope_352.w_23_0 ctx), ((scope_352.w_24_0 ctx), ((scope_352.w_25_0 ctx), ((scope_352.w_26_0 ctx), ((scope_352.w_27_0 ctx), ((scope_352.w_28_0 ctx), ((scope_352.w_29_0 ctx), ((scope_352.w_30_0 ctx), ((scope_352.w_31_0 ctx), ((scope_352.w_32_0 ctx), ((scope_352.w_33_0 ctx), ((scope_352.w_34_0 ctx), ((scope_352.w_35_0 ctx), ((scope_352.w_36_0 ctx), ((scope_352.w_37_0 ctx), ((scope_352.w_38_0 ctx), ((scope_352.w_39_0 ctx), ((scope_352.w_40_0 ctx), ((scope_352.w_41_0 ctx), ((scope_352.w_42_0 ctx), ((scope_352.w_43_0 ctx), ((scope_352.w_44_0 ctx), ((scope_352.w_45_0 ctx), ((scope_352.w_46_0 ctx), ((scope_352.w_47_0 ctx), ((scope_352.w_48_0 ctx), ((scope_352.w_49_0 ctx), ((scope_352.w_50_0 ctx), ((scope_352.w_51_0 ctx), ((scope_352.w_52_0 ctx), ((scope_352.w_53_0 ctx), ((scope_352.w_54_0 ctx), ((scope_352.w_55_0 ctx), ((scope_352.w_56_0 ctx), ((scope_352.w_57_0 ctx), ((scope_352.w_58_0 ctx), ((scope_352.w_59_0 ctx), ((scope_352.w_60_0 ctx), ((scope_352.w_61_0 ctx), ((scope_352.w_62_0 ctx), ((scope_352.w_63_0 ctx), ((scope_352.w_64_0 ctx), ((scope_352.w_65_0 ctx), ((scope_352.w_66_0 ctx), ((scope_352.w_67_0 ctx), ((scope_352.w_68_0 ctx), ((scope_352.w_69_0 ctx), ((scope_352.w_70_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) ∧
      scope_110.body backend hashModel params i_0 i_1 i_2 j c.inputs o c.witness ∧
      scope_352.w_75_0 ctx 0 j = scope_110.w_83_0 c 0 0 := by
  have F := (scope_352.facts ctx hbody).c0
  have hcols : ∀ i : Fin 25, ∃ (c : scope_110.Ctx backend hashModel params i_0 i_1 i_2 i),
      c.inputs = ((scope_352.w_0_0 ctx), ((scope_352.w_1_0 ctx), ((scope_352.w_14_0 ctx), ((scope_352.w_15_0 ctx), ((scope_352.w_16_0 ctx), ((scope_352.w_9_0 ctx), ((scope_352.w_17_0 ctx), ((scope_352.w_18_0 ctx), ((scope_352.w_19_0 ctx), ((scope_352.w_20_0 ctx), ((scope_352.w_21_0 ctx), ((scope_352.w_22_0 ctx), ((scope_352.w_23_0 ctx), ((scope_352.w_24_0 ctx), ((scope_352.w_25_0 ctx), ((scope_352.w_26_0 ctx), ((scope_352.w_27_0 ctx), ((scope_352.w_28_0 ctx), ((scope_352.w_29_0 ctx), ((scope_352.w_30_0 ctx), ((scope_352.w_31_0 ctx), ((scope_352.w_32_0 ctx), ((scope_352.w_33_0 ctx), ((scope_352.w_34_0 ctx), ((scope_352.w_35_0 ctx), ((scope_352.w_36_0 ctx), ((scope_352.w_37_0 ctx), ((scope_352.w_38_0 ctx), ((scope_352.w_39_0 ctx), ((scope_352.w_40_0 ctx), ((scope_352.w_41_0 ctx), ((scope_352.w_42_0 ctx), ((scope_352.w_43_0 ctx), ((scope_352.w_44_0 ctx), ((scope_352.w_45_0 ctx), ((scope_352.w_46_0 ctx), ((scope_352.w_47_0 ctx), ((scope_352.w_48_0 ctx), ((scope_352.w_49_0 ctx), ((scope_352.w_50_0 ctx), ((scope_352.w_51_0 ctx), ((scope_352.w_52_0 ctx), ((scope_352.w_53_0 ctx), ((scope_352.w_54_0 ctx), ((scope_352.w_55_0 ctx), ((scope_352.w_56_0 ctx), ((scope_352.w_57_0 ctx), ((scope_352.w_58_0 ctx), ((scope_352.w_59_0 ctx), ((scope_352.w_60_0 ctx), ((scope_352.w_61_0 ctx), ((scope_352.w_62_0 ctx), ((scope_352.w_63_0 ctx), ((scope_352.w_64_0 ctx), ((scope_352.w_65_0 ctx), ((scope_352.w_66_0 ctx), ((scope_352.w_67_0 ctx), ((scope_352.w_68_0 ctx), ((scope_352.w_69_0 ctx), ((scope_352.w_70_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) ∧
      scope_110.body backend hashModel params i_0 i_1 i_2 i c.inputs (scope_352.w_71_0 ctx i) c.witness := fun i ↦ by
    obtain ⟨w, hw⟩ := F.h71_0 i
    exact ⟨⟨_, w⟩, rfl, hw⟩
  choose c hc hb using hcols
  have hcell : ∀ i k : Fin 25, scope_352.w_71_0 ctx i 0 k = if k.val = i.val then scope_110.w_83_0 (c i) 0 0 else 0 :=
    fun i k ↦ by
      have G := scope_110.facts (c i) (hb i)
      rw [G.c0.hout]
      exact tensor_unitRow (C := 25) (by simpa [scope_110.w_0_0, Int.ofNat_eq_natCast] using G.c0.h84_0) k
  refine ⟨c j, _, hc j, hb j, ?_⟩
  rw [row_sum_352 ctx hbody, Finset.sum_apply, Finset.sum_apply,
    Finset.sum_eq_single j (fun i _ hi ↦ by rw [hcell]; exact if_neg (fun h ↦ hi (Fin.ext h).symm))
      (by simp), hcell, if_pos rfl]

/-- The refresh's CRT basis: `K_i ≡ δ_ij` modulo prime `j`. -/
theorem step_basis : ∀ i j : Fin 5, stepK i ≡ (if i = j then 1 else 0) [ZMOD ((stepPrime j : Nat) : Int)] := by
  decide

/-- The refresh's primes are pairwise coprime with product `Q_0`. -/
theorem step_primes : (∀ i j : Fin 5, i ≠ j → Nat.Coprime (stepPrime i) (stepPrime j)) ∧
    modulus_0 = ∏ i : Fin 5, stepPrime i := by
  refine ⟨by decide, by decide⟩

/-- **A column's CRT recombination**: the five CRT terms of `v` sum to `v`. -/
theorem crt_column {v : ExactMatrix modulus_0 8 1 1} {T : Fin 5 → ExactMatrix modulus_0 8 1 1}
    (hT : ∀ i : Fin 5, TermOf (stepPrime i) (stepK i) (T i) v) : ∑ i, T i = v :=
  crt_terms_sum (by norm_num) (by norm_num [modulus_0]) (fun i : Fin 5 ↦ stepPrime i)
    (fun i ↦ by fin_cases i <;> decide) (fun i ↦ stepK i) step_basis step_primes.1 step_primes.2 hT

/-- **The CRT sum of `scope_105`** is `v` when every prime's decoder output is a CRT term of `v`. -/
theorem col_value_97 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 : Nat}
    (ctx : scope_105.Ctx backend hashModel params i_0 i_1 i_2 i_3) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_105.body backend hashModel params i_0 i_1 i_2 i_3 ctx.inputs outputs ctx.witness)
    {v : ExactMatrix modulus_0 8 1 1}
    (hT : ∀ (i : Fin 5) (c : scope_97.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) (o : ExactMatrix modulus_0 8 1 1),
      c.inputs = ((scope_105.w_1_0 ctx), ((scope_105.w_2_0 ctx), ((scope_105.w_7_0 ctx), ((scope_105.w_8_0 ctx), ((scope_105.w_9_0 ctx), ((scope_105.w_24_0 ctx), ((scope_105.w_27_0 ctx), ((scope_105.w_28_0 ctx), ((scope_105.w_29_0 ctx), ((scope_105.w_30_0 ctx), ((scope_105.w_31_0 ctx), ((scope_105.w_32_0 ctx), ((scope_105.w_33_0 ctx), ((scope_105.w_34_0 ctx), ((scope_105.w_35_0 ctx), ((scope_105.w_36_0 ctx), ((scope_105.w_37_0 ctx), ((scope_105.w_38_0 ctx), ((scope_105.w_39_0 ctx), ((scope_105.w_40_0 ctx), ((scope_105.w_41_0 ctx), ((scope_105.w_42_0 ctx), ((scope_105.w_43_0 ctx), ((scope_105.w_44_0 ctx), ((scope_105.w_45_0 ctx), ((scope_105.w_46_0 ctx), ((scope_105.w_47_0 ctx), ((scope_105.w_48_0 ctx), ((scope_105.w_49_0 ctx), ((scope_105.w_50_0 ctx), ((scope_105.w_51_0 ctx), ((scope_105.w_52_0 ctx), ((scope_105.w_53_0 ctx), ((scope_105.w_54_0 ctx), ((scope_105.w_55_0 ctx), ((scope_105.w_56_0 ctx), ((scope_105.w_57_0 ctx), ((scope_105.w_58_0 ctx), ((scope_105.w_59_0 ctx), ((scope_105.w_60_0 ctx), ((scope_105.w_61_0 ctx), ((scope_105.w_62_0 ctx), ((scope_105.w_63_0 ctx), ((scope_105.w_64_0 ctx), ((scope_105.w_65_0 ctx), ((scope_105.w_66_0 ctx), ((scope_105.w_67_0 ctx), ((scope_105.w_68_0 ctx), ((scope_105.w_69_0 ctx), ((scope_105.w_70_0 ctx), ((scope_105.w_71_0 ctx), ((scope_105.w_72_0 ctx), ((scope_105.w_73_0 ctx), ((scope_105.w_74_0 ctx), ((scope_105.w_75_0 ctx), ((scope_105.w_76_0 ctx), ((scope_105.w_77_0 ctx), ((scope_105.w_78_0 ctx), ((scope_105.w_79_0 ctx), ((scope_105.w_80_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) →
      scope_97.body backend hashModel params i_0 i_1 i_2 i_3 i c.inputs o c.witness →
      TermOf (stepPrime i) (stepK i) (scope_97.w_556_0 c) v) :
    scope_105.w_85_0 ctx = v := by
  have F := (scope_105.facts ctx hbody).c0
  rw [part_sum_105 ctx hbody]
  refine crt_column (fun i ↦ ?_)
  obtain ⟨w, hw⟩ := F.h81_0 i
  have hT' := hT i ⟨_, w⟩ _ rfl hw
  rwa [show scope_105.w_81_0 ctx i = scope_97.w_556_0 (⟨_, w⟩ : scope_97.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) from
    (scope_97.facts (⟨_, w⟩ : scope_97.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) hw).c36.hout]

/-- **The CRT sum of `scope_106`** is `v` when every prime's decoder output is a CRT term of `v`. -/
theorem col_value_98 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 : Nat}
    (ctx : scope_106.Ctx backend hashModel params i_0 i_1 i_2 i_3) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_106.body backend hashModel params i_0 i_1 i_2 i_3 ctx.inputs outputs ctx.witness)
    {v : ExactMatrix modulus_0 8 1 1}
    (hT : ∀ (i : Fin 5) (c : scope_98.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) (o : ExactMatrix modulus_0 8 1 1),
      c.inputs = ((scope_106.w_1_0 ctx), ((scope_106.w_2_0 ctx), ((scope_106.w_7_0 ctx), ((scope_106.w_8_0 ctx), ((scope_106.w_9_0 ctx), ((scope_106.w_24_0 ctx), ((scope_106.w_27_0 ctx), ((scope_106.w_28_0 ctx), ((scope_106.w_29_0 ctx), ((scope_106.w_30_0 ctx), ((scope_106.w_31_0 ctx), ((scope_106.w_32_0 ctx), ((scope_106.w_33_0 ctx), ((scope_106.w_34_0 ctx), ((scope_106.w_35_0 ctx), ((scope_106.w_36_0 ctx), ((scope_106.w_37_0 ctx), ((scope_106.w_38_0 ctx), ((scope_106.w_39_0 ctx), ((scope_106.w_40_0 ctx), ((scope_106.w_41_0 ctx), ((scope_106.w_42_0 ctx), ((scope_106.w_43_0 ctx), ((scope_106.w_44_0 ctx), ((scope_106.w_45_0 ctx), ((scope_106.w_46_0 ctx), ((scope_106.w_47_0 ctx), ((scope_106.w_48_0 ctx), ((scope_106.w_49_0 ctx), ((scope_106.w_50_0 ctx), ((scope_106.w_51_0 ctx), ((scope_106.w_52_0 ctx), ((scope_106.w_53_0 ctx), ((scope_106.w_54_0 ctx), ((scope_106.w_55_0 ctx), ((scope_106.w_56_0 ctx), ((scope_106.w_57_0 ctx), ((scope_106.w_58_0 ctx), ((scope_106.w_59_0 ctx), ((scope_106.w_60_0 ctx), ((scope_106.w_61_0 ctx), ((scope_106.w_62_0 ctx), ((scope_106.w_63_0 ctx), ((scope_106.w_64_0 ctx), ((scope_106.w_65_0 ctx), ((scope_106.w_66_0 ctx), ((scope_106.w_67_0 ctx), ((scope_106.w_68_0 ctx), ((scope_106.w_69_0 ctx), ((scope_106.w_70_0 ctx), ((scope_106.w_71_0 ctx), ((scope_106.w_72_0 ctx), ((scope_106.w_73_0 ctx), ((scope_106.w_74_0 ctx), ((scope_106.w_75_0 ctx), ((scope_106.w_76_0 ctx), ((scope_106.w_77_0 ctx), ((scope_106.w_78_0 ctx), ((scope_106.w_79_0 ctx), ((scope_106.w_80_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) →
      scope_98.body backend hashModel params i_0 i_1 i_2 i_3 i c.inputs o c.witness →
      TermOf (stepPrime i) (stepK i) (scope_98.w_556_0 c) v) :
    scope_106.w_85_0 ctx = v := by
  have F := (scope_106.facts ctx hbody).c0
  rw [part_sum_98 ctx hbody]
  refine crt_column (fun i ↦ ?_)
  obtain ⟨w, hw⟩ := F.h81_0 i
  have hT' := hT i ⟨_, w⟩ _ rfl hw
  rwa [show scope_106.w_81_0 ctx i = scope_98.w_556_0 (⟨_, w⟩ : scope_98.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) from
    (scope_98.facts (⟨_, w⟩ : scope_98.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) hw).c37.hout]

/-- **The CRT sum of `scope_107`** is `v` when every prime's decoder output is a CRT term of `v`. -/
theorem col_value_99 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 : Nat}
    (ctx : scope_107.Ctx backend hashModel params i_0 i_1 i_2 i_3) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_107.body backend hashModel params i_0 i_1 i_2 i_3 ctx.inputs outputs ctx.witness)
    {v : ExactMatrix modulus_0 8 1 1}
    (hT : ∀ (i : Fin 5) (c : scope_99.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) (o : ExactMatrix modulus_0 8 1 1),
      c.inputs = ((scope_107.w_1_0 ctx), ((scope_107.w_2_0 ctx), ((scope_107.w_7_0 ctx), ((scope_107.w_8_0 ctx), ((scope_107.w_9_0 ctx), ((scope_107.w_24_0 ctx), ((scope_107.w_57_0 ctx), ((scope_107.w_58_0 ctx), ((scope_107.w_59_0 ctx), ((scope_107.w_60_0 ctx), ((scope_107.w_61_0 ctx), ((scope_107.w_62_0 ctx), ((scope_107.w_63_0 ctx), ((scope_107.w_64_0 ctx), ((scope_107.w_65_0 ctx), ((scope_107.w_66_0 ctx), ((scope_107.w_67_0 ctx), ((scope_107.w_68_0 ctx), ((scope_107.w_69_0 ctx), ((scope_107.w_70_0 ctx), ((scope_107.w_71_0 ctx), ((scope_107.w_72_0 ctx), ((scope_107.w_73_0 ctx), ((scope_107.w_74_0 ctx), ((scope_107.w_75_0 ctx), ((scope_107.w_76_0 ctx), ((scope_107.w_77_0 ctx), ((scope_107.w_78_0 ctx), ((scope_107.w_79_0 ctx), ((scope_107.w_80_0 ctx), ((scope_107.w_81_0 ctx), ((scope_107.w_82_0 ctx), ((scope_107.w_83_0 ctx), ((scope_107.w_84_0 ctx), ((scope_107.w_85_0 ctx), ((scope_107.w_86_0 ctx), ((scope_107.w_87_0 ctx), ((scope_107.w_88_0 ctx), ((scope_107.w_89_0 ctx), ((scope_107.w_90_0 ctx), ((scope_107.w_91_0 ctx), ((scope_107.w_92_0 ctx), ((scope_107.w_93_0 ctx), ((scope_107.w_94_0 ctx), ((scope_107.w_95_0 ctx), ((scope_107.w_96_0 ctx), ((scope_107.w_97_0 ctx), ((scope_107.w_98_0 ctx), ((scope_107.w_99_0 ctx), ((scope_107.w_100_0 ctx), ((scope_107.w_101_0 ctx), ((scope_107.w_102_0 ctx), ((scope_107.w_103_0 ctx), ((scope_107.w_104_0 ctx), ((scope_107.w_105_0 ctx), ((scope_107.w_106_0 ctx), ((scope_107.w_107_0 ctx), ((scope_107.w_108_0 ctx), ((scope_107.w_109_0 ctx), ((scope_107.w_110_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) →
      scope_99.body backend hashModel params i_0 i_1 i_2 i_3 i c.inputs o c.witness →
      TermOf (stepPrime i) (stepK i) (scope_99.w_556_0 c) v) :
    scope_107.w_115_0 ctx = v := by
  have F := (scope_107.facts ctx hbody).c1
  rw [part_sum_99 ctx hbody]
  refine crt_column (fun i ↦ ?_)
  obtain ⟨w, hw⟩ := F.h111_0 i
  have hT' := hT i ⟨_, w⟩ _ rfl hw
  rwa [show scope_107.w_111_0 ctx i = scope_99.w_556_0 (⟨_, w⟩ : scope_99.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) from
    (scope_99.facts (⟨_, w⟩ : scope_99.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) hw).c37.hout]

/-- **The CRT sum of `scope_108`** is `v` when every prime's decoder output is a CRT term of `v`. -/
theorem col_value_100 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 : Nat}
    (ctx : scope_108.Ctx backend hashModel params i_0 i_1 i_2 i_3) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_108.body backend hashModel params i_0 i_1 i_2 i_3 ctx.inputs outputs ctx.witness)
    {v : ExactMatrix modulus_0 8 1 1}
    (hT : ∀ (i : Fin 5) (c : scope_100.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) (o : ExactMatrix modulus_0 8 1 1),
      c.inputs = ((scope_108.w_1_0 ctx), ((scope_108.w_2_0 ctx), ((scope_108.w_7_0 ctx), ((scope_108.w_8_0 ctx), ((scope_108.w_9_0 ctx), ((scope_108.w_24_0 ctx), ((scope_108.w_57_0 ctx), ((scope_108.w_58_0 ctx), ((scope_108.w_59_0 ctx), ((scope_108.w_60_0 ctx), ((scope_108.w_61_0 ctx), ((scope_108.w_62_0 ctx), ((scope_108.w_63_0 ctx), ((scope_108.w_64_0 ctx), ((scope_108.w_65_0 ctx), ((scope_108.w_66_0 ctx), ((scope_108.w_67_0 ctx), ((scope_108.w_68_0 ctx), ((scope_108.w_69_0 ctx), ((scope_108.w_70_0 ctx), ((scope_108.w_71_0 ctx), ((scope_108.w_72_0 ctx), ((scope_108.w_73_0 ctx), ((scope_108.w_74_0 ctx), ((scope_108.w_75_0 ctx), ((scope_108.w_76_0 ctx), ((scope_108.w_77_0 ctx), ((scope_108.w_78_0 ctx), ((scope_108.w_79_0 ctx), ((scope_108.w_80_0 ctx), ((scope_108.w_81_0 ctx), ((scope_108.w_82_0 ctx), ((scope_108.w_83_0 ctx), ((scope_108.w_84_0 ctx), ((scope_108.w_85_0 ctx), ((scope_108.w_86_0 ctx), ((scope_108.w_87_0 ctx), ((scope_108.w_88_0 ctx), ((scope_108.w_89_0 ctx), ((scope_108.w_90_0 ctx), ((scope_108.w_91_0 ctx), ((scope_108.w_92_0 ctx), ((scope_108.w_93_0 ctx), ((scope_108.w_94_0 ctx), ((scope_108.w_95_0 ctx), ((scope_108.w_96_0 ctx), ((scope_108.w_97_0 ctx), ((scope_108.w_98_0 ctx), ((scope_108.w_99_0 ctx), ((scope_108.w_100_0 ctx), ((scope_108.w_101_0 ctx), ((scope_108.w_102_0 ctx), ((scope_108.w_103_0 ctx), ((scope_108.w_104_0 ctx), ((scope_108.w_105_0 ctx), ((scope_108.w_106_0 ctx), ((scope_108.w_107_0 ctx), ((scope_108.w_108_0 ctx), ((scope_108.w_109_0 ctx), ((scope_108.w_110_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) →
      scope_100.body backend hashModel params i_0 i_1 i_2 i_3 i c.inputs o c.witness →
      TermOf (stepPrime i) (stepK i) (scope_100.w_556_0 c) v) :
    scope_108.w_115_0 ctx = v := by
  have F := (scope_108.facts ctx hbody).c1
  rw [part_sum_100 ctx hbody]
  refine crt_column (fun i ↦ ?_)
  obtain ⟨w, hw⟩ := F.h111_0 i
  have hT' := hT i ⟨_, w⟩ _ rfl hw
  rwa [show scope_108.w_111_0 ctx i = scope_100.w_556_0 (⟨_, w⟩ : scope_100.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) from
    (scope_100.facts (⟨_, w⟩ : scope_100.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) hw).c37.hout]

/-- **The CRT sum of `scope_109`** is `v` when every prime's decoder output is a CRT term of `v`. -/
theorem col_value_103 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 : Nat}
    (ctx : scope_109.Ctx backend hashModel params i_0 i_1 i_2 i_3) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_109.body backend hashModel params i_0 i_1 i_2 i_3 ctx.inputs outputs ctx.witness)
    {v : ExactMatrix modulus_0 8 1 1}
    (hT : ∀ (i : Fin 5) (c : scope_103.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) (o : ExactMatrix modulus_0 8 1 1),
      c.inputs = ((scope_109.w_1_0 ctx), ((scope_109.w_2_0 ctx), ((scope_109.w_7_0 ctx), ((scope_109.w_8_0 ctx), ((scope_109.w_9_0 ctx), ((scope_109.w_25_0 ctx), ((scope_109.w_94_0 ctx), ((scope_109.w_95_0 ctx), ((scope_109.w_96_0 ctx), ((scope_109.w_97_0 ctx), ((scope_109.w_98_0 ctx), ((scope_109.w_99_0 ctx), ((scope_109.w_43_0 ctx), ((scope_109.w_100_0 ctx), ((scope_109.w_101_0 ctx), ((scope_109.w_102_0 ctx), ((scope_109.w_103_0 ctx), ((scope_109.w_104_0 ctx), ((scope_109.w_105_0 ctx), ((scope_109.w_106_0 ctx), ((scope_109.w_107_0 ctx), ((scope_109.w_108_0 ctx), ((scope_109.w_109_0 ctx), ((scope_109.w_110_0 ctx), ((scope_109.w_111_0 ctx), ((scope_109.w_112_0 ctx), ((scope_109.w_113_0 ctx), ((scope_109.w_114_0 ctx), ((scope_109.w_115_0 ctx), ((scope_109.w_116_0 ctx), ((scope_109.w_117_0 ctx), ((scope_109.w_118_0 ctx), ((scope_109.w_119_0 ctx), ((scope_109.w_120_0 ctx), ((scope_109.w_121_0 ctx), ((scope_109.w_122_0 ctx), ((scope_109.w_123_0 ctx), ((scope_109.w_124_0 ctx), ((scope_109.w_125_0 ctx), ((scope_109.w_49_0 ctx), ((scope_109.w_50_0 ctx), ((scope_109.w_126_0 ctx), ((scope_109.w_127_0 ctx), ((scope_109.w_128_0 ctx), ((scope_109.w_129_0 ctx), ((scope_109.w_130_0 ctx), ((scope_109.w_131_0 ctx), ((scope_109.w_132_0 ctx), ((scope_109.w_133_0 ctx), ((scope_109.w_134_0 ctx), ((scope_109.w_135_0 ctx), ((scope_109.w_136_0 ctx), ((scope_109.w_137_0 ctx), ((scope_109.w_138_0 ctx), ((scope_109.w_139_0 ctx), ((scope_109.w_140_0 ctx), ((scope_109.w_141_0 ctx), ((scope_109.w_142_0 ctx), ((scope_109.w_143_0 ctx), ((scope_109.w_144_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) →
      scope_103.body backend hashModel params i_0 i_1 i_2 i_3 i c.inputs o c.witness →
      TermOf (stepPrime i) (stepK i) (scope_103.w_556_0 c) v) :
    scope_109.w_149_0 ctx = v := by
  have F := (scope_109.facts ctx hbody).c5
  rw [part_sum_103 ctx hbody]
  refine crt_column (fun i ↦ ?_)
  obtain ⟨w, hw⟩ := F.h145_0 i
  have hT' := hT i ⟨_, w⟩ _ rfl hw
  rwa [show scope_109.w_145_0 ctx i = scope_103.w_556_0 (⟨_, w⟩ : scope_103.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) from
    (scope_103.facts (⟨_, w⟩ : scope_103.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) hw).c37.hout]

/-- **The CRT sum of `scope_110`** is `v` when every prime's decoder output is a CRT term of `v`. -/
theorem col_value_104 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 : Nat}
    (ctx : scope_110.Ctx backend hashModel params i_0 i_1 i_2 i_3) {outputs : ExactMatrix modulus_0 8 1 25}
    (hbody : scope_110.body backend hashModel params i_0 i_1 i_2 i_3 ctx.inputs outputs ctx.witness)
    {v : ExactMatrix modulus_0 8 1 1}
    (hT : ∀ (i : Fin 5) (c : scope_104.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) (o : ExactMatrix modulus_0 8 1 1),
      c.inputs = ((scope_110.w_1_0 ctx), ((scope_110.w_2_0 ctx), ((scope_110.w_7_0 ctx), ((scope_110.w_8_0 ctx), ((scope_110.w_9_0 ctx), ((scope_110.w_24_0 ctx), ((scope_110.w_25_0 ctx), ((scope_110.w_26_0 ctx), ((scope_110.w_27_0 ctx), ((scope_110.w_28_0 ctx), ((scope_110.w_29_0 ctx), ((scope_110.w_30_0 ctx), ((scope_110.w_31_0 ctx), ((scope_110.w_32_0 ctx), ((scope_110.w_33_0 ctx), ((scope_110.w_34_0 ctx), ((scope_110.w_35_0 ctx), ((scope_110.w_36_0 ctx), ((scope_110.w_37_0 ctx), ((scope_110.w_38_0 ctx), ((scope_110.w_39_0 ctx), ((scope_110.w_40_0 ctx), ((scope_110.w_41_0 ctx), ((scope_110.w_42_0 ctx), ((scope_110.w_43_0 ctx), ((scope_110.w_44_0 ctx), ((scope_110.w_45_0 ctx), ((scope_110.w_46_0 ctx), ((scope_110.w_47_0 ctx), ((scope_110.w_48_0 ctx), ((scope_110.w_49_0 ctx), ((scope_110.w_50_0 ctx), ((scope_110.w_51_0 ctx), ((scope_110.w_52_0 ctx), ((scope_110.w_53_0 ctx), ((scope_110.w_54_0 ctx), ((scope_110.w_55_0 ctx), ((scope_110.w_56_0 ctx), ((scope_110.w_57_0 ctx), ((scope_110.w_58_0 ctx), ((scope_110.w_59_0 ctx), ((scope_110.w_60_0 ctx), ((scope_110.w_61_0 ctx), ((scope_110.w_62_0 ctx), ((scope_110.w_63_0 ctx), ((scope_110.w_64_0 ctx), ((scope_110.w_65_0 ctx), ((scope_110.w_66_0 ctx), ((scope_110.w_67_0 ctx), ((scope_110.w_68_0 ctx), ((scope_110.w_69_0 ctx), ((scope_110.w_70_0 ctx), ((scope_110.w_71_0 ctx), ((scope_110.w_72_0 ctx), ((scope_110.w_73_0 ctx), ((scope_110.w_74_0 ctx), ((scope_110.w_75_0 ctx), ((scope_110.w_76_0 ctx), ((scope_110.w_77_0 ctx), ((scope_110.w_78_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) →
      scope_104.body backend hashModel params i_0 i_1 i_2 i_3 i c.inputs o c.witness →
      TermOf (stepPrime i) (stepK i) (scope_104.w_556_0 c) v) :
    scope_110.w_83_0 ctx = v := by
  have F := (scope_110.facts ctx hbody).c0
  rw [part_sum_104 ctx hbody]
  refine crt_column (fun i ↦ ?_)
  obtain ⟨w, hw⟩ := F.h79_0 i
  have hT' := hT i ⟨_, w⟩ _ rfl hw
  rwa [show scope_110.w_79_0 ctx i = scope_104.w_556_0 (⟨_, w⟩ : scope_104.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) from
    (scope_104.facts (⟨_, w⟩ : scope_104.Ctx backend hashModel params i_0 i_1 i_2 i_3 i) hw).c37.hout]

/-- **The CRT sum of `parallel_sequential_generatedRoot_79_781`** is `v` when every prime's decoder output is a CRT term of `v`. -/
theorem col_value_353 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat}
    (ctx : parallel_sequential_generatedRoot_79_781.Ctx backend hashModel params i_0 i_1) {outputs : ExactMatrix modulus_0 8 1 54}
    (hbody : parallel_sequential_generatedRoot_79_781.body backend hashModel params i_0 i_1 ctx.inputs outputs ctx.witness)
    {v : ExactMatrix modulus_0 8 1 1}
    (hT : ∀ (i : Fin 5) (c : scope_353.Ctx backend hashModel params i_0 i_1 i) (o : ExactMatrix modulus_0 8 1 1),
      c.inputs = ((parallel_sequential_generatedRoot_79_781.w_1_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_2_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_17_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_18_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_19_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_23_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_29_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_30_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_31_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_32_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_33_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_34_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_35_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_36_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_37_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_38_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_39_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_40_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_41_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_42_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_43_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_44_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_45_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_46_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_47_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_48_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_49_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_50_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_51_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_52_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_53_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_54_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_55_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_56_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_57_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_58_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_59_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_60_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_61_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_62_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_63_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_64_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_65_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_66_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_67_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_68_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_69_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_70_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_71_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_72_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_73_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_74_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_75_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_76_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_77_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_78_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_79_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_80_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_81_0 ctx), ((parallel_sequential_generatedRoot_79_781.w_82_0 ctx), ())))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) →
      scope_353.body backend hashModel params i_0 i_1 i c.inputs o c.witness →
      TermOf (stepPrime i) (stepK i) (scope_353.w_556_0 c) v) :
    parallel_sequential_generatedRoot_79_781.w_87_0 ctx = v := by
  have F := (parallel_sequential_generatedRoot_79_781.facts ctx hbody).c0
  rw [part_sum_353 ctx hbody]
  refine crt_column (fun i ↦ ?_)
  obtain ⟨w, hw⟩ := F.h83_0 i
  have hT' := hT i ⟨_, w⟩ _ rfl hw
  rwa [show parallel_sequential_generatedRoot_79_781.w_83_0 ctx i = scope_353.w_556_0 (⟨_, w⟩ : scope_353.Ctx backend hashModel params i_0 i_1 i) from
    (scope_353.facts (⟨_, w⟩ : scope_353.Ctx backend hashModel params i_0 i_1 i) hw).c38.hout]

end Stage_evaluate
