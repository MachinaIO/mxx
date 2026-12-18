import LHHashChi
import LHHashStateSigns
import LHScaledPublic
import LHRefreshOutput

/-! Generated clear label-hash run proof. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
local notation "hashHalf" => 904625697163682872125158399399175198226681342373069820760217620276403972497

/-- The actual root clear-bit family contains signs for arbitrary integer inputs. -/
theorem hash_initial_signs {backend : BackendContext} {model : HashModel} {params : Params}
    (ctx : generatedRoot.Ctx backend model params) {out : Int}
    (hb : generatedRoot.body backend model params ctx.inputs out ctx.witness) (i : Fin 8) :
    generatedRoot.w_19_0 ctx i 0 0 = 1 ∨ generatedRoot.w_19_0 ctx i 0 0 = -1 := by
  have h := (generatedRoot.facts ctx hb).c0.h19_0 i
  change generatedRoot.w_19_0 ctx i = multiplyMonomial 1 (generatedRoot.w_18_0 ctx i * 8) at h
  rw [h]
  simpa only [multiplyMonomial, Matrix.one_apply_eq, one_mul, mul_comm] using
    (hash_sign_monomial (q := modulus_0) (generatedRoot.w_18_0 ctx i))

/-- Halving a signed two gives a normalized sign in the concrete coefficient ring. -/
theorem hash_half_sign {a : ExactPoly modulus_0 8} (ha : a = 2 ∨ a = -2) :
    (hashHalf : ExactPoly modulus_0 8) * a = 1 ∨
      (hashHalf : ExactPoly modulus_0 8) * a = -1 := by
  have hi : (hashHalf : ExactPoly modulus_0 8) * 2 = 1 := by
    have hn : hashHalf * 2 = 1 + 1 * modulus_0 := by norm_num [modulus_0]
    change ((hashHalf : Nat) : ExactPoly modulus_0 8) * ((2 : Nat) : ExactPoly modulus_0 8) = 1
    rw [← Nat.cast_mul, hn, Nat.cast_add, Nat.cast_mul]
    have hq : (modulus_0 : ExactPoly modulus_0 8) = 0 := by
      rw [← map_natCast (algebraMap (ZMod modulus_0) (ExactPoly modulus_0 8)),
        ZMod.natCast_self, map_zero]
    rw [hq]
    simp
  rcases ha with rfl | rfl
  · exact Or.inl hi
  · right; simpa using congrArg Neg.neg hi
/-- All 1600 actual preceding state members are signed twos. -/
theorem hash_preceding_signs  {backend : BackendContext} {model : HashModel} {params : Params}
    (ctx : generatedRoot.Ctx backend model params) {out : Int}
    (hb : generatedRoot.body backend model params ctx.inputs out ctx.witness)
    (cS : sequential_generatedRoot_79.Ctx backend model params 0)
    (hctx : cS.inputs = refreshStepInputs ctx) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params 0 cS.inputs outS cS.witness) (i : Fin 1600) :
    sequential_generatedRoot_79.w_526_6 cS i 0 0 = 2 ∨ sequential_generatedRoot_79.w_526_6 cS i 0 0 = -2 := by
  obtain ⟨w, hw⟩ := (sequential_generatedRoot_79.facts cS hbS).c26.h526_6 i
  let c : parallel_sequential_generatedRoot_79_526.Ctx backend model params 0 i := ⟨((sequential_generatedRoot_79.w_520_0 cS), ((sequential_generatedRoot_79.w_7_0 cS), ((sequential_generatedRoot_79.w_521_0 cS), ((sequential_generatedRoot_79.w_522_0 cS), ((sequential_generatedRoot_79.w_523_0 cS), ((sequential_generatedRoot_79.w_524_0 cS), ((sequential_generatedRoot_79.w_525_0 cS), ()))))))), w⟩
  have hbc : parallel_sequential_generatedRoot_79_526.body backend model params 0 i c.inputs _ c.witness := hw
  have hs : ∀ r : Fin 8, parallel_sequential_generatedRoot_79_526.w_338_0 c r 0 0 = 1 ∨ parallel_sequential_generatedRoot_79_526.w_338_0 c r 0 0 = -1 := by
    intro r
    change sequential_generatedRoot_79.w_525_0 cS r 0 0 = 1 ∨ sequential_generatedRoot_79.w_525_0 cS r 0 0 = -1
    simpa only [sequential_generatedRoot_79.w_525_0, hctx, refreshStepInputs] using hash_initial_signs ctx hb r
  obtain ⟨bit, hs⟩ := hash_state_sign c hbc hs
  have ho := congrArg (fun v ↦ v.2.2.2.2.2.2.1) (parallel_sequential_generatedRoot_79_526.facts c hbc).c20.hout
  change sequential_generatedRoot_79.w_526_6 cS i = parallel_sequential_generatedRoot_79_526.w_478_0 c at ho
  rw [ho, hs]
  cases bit <;> simp

/-- The actual raw label output is a scaled monomial with a four-bit exponent. -/
theorem hash_clear_raw  {backend : BackendContext} {model : HashModel} {params : Params}
    (ctx : generatedRoot.Ctx backend model params) {out : Int}
    (hb : generatedRoot.body backend model params ctx.inputs out ctx.witness)
    (cS : sequential_generatedRoot_79.Ctx backend model params 0)
    (hctx : cS.inputs = refreshStepInputs ctx) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params 0 cS.inputs outS cS.witness) :
    ∃ e : Nat, e < 16 ∧ sequential_generatedRoot_79.w_706_6 cS 0 =
      fun _ _ ↦ 256 * (X modulus_0 : ExactPoly modulus_0 8) ^ e := by
  obtain ⟨c, hin, hbc⟩ := hash_context706 cS hbS
  have hs : ∀ i : Fin 1600,
      (matrixScale hashHalf (parallel_sequential_generatedRoot_79_706.w_4991_0 c i)) 0 0 = 1 ∨
      (matrixScale hashHalf (parallel_sequential_generatedRoot_79_706.w_4991_0 c i)) 0 0 = -1 := by
    intro i
    apply hash_half_sign
    simpa only [parallel_sequential_generatedRoot_79_706.w_4991_0, hin, hashInputs706] using
      hash_preceding_signs ctx hb cS hctx hbS i
  obtain ⟨b0, h0⟩ := hash_chi_0 cS hbS c hin hbc hs
  obtain ⟨b1, h1⟩ := hash_chi_1 cS hbS c hin hbc hs
  obtain ⟨b2, h2⟩ := hash_chi_2 cS hbS c hin hbc hs
  obtain ⟨b3, h3⟩ := hash_chi_3 cS hbS c hin hbc hs
  rw [hash_chi_initial cS hbS c hin hbc, Matrix.one_apply_eq, mul_one] at h0
  have hp := hash_pack_output c hbc b0 b1 b2 b3 h0 h1 h2 h3
  refine ⟨b0.toNat + 2*b1.toNat + 4*b2.toNat + 8*b3.toNat, ?_, ?_⟩
  · cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> decide
  · have ho := congrArg (fun v ↦ v.2.2.2.2.2.2.1) (parallel_sequential_generatedRoot_79_706.facts c hbc).c414.hout
    change sequential_generatedRoot_79.w_706_6 cS 0 = parallel_sequential_generatedRoot_79_706.w_6812_0 c at ho
    rw [ho]
    funext i j
    have hi : i = 0 := Subsingleton.elim _ _
    have hj : j = 0 := Subsingleton.elim _ _
    subst i; subst j
    exact hp

/-- The actual published label payload is a monomial of exponent below sixteen. -/
theorem hash_clear_publish  {backend : BackendContext} {model : HashModel} {params : Params}
    (ctx : generatedRoot.Ctx backend model params) {out : Int}
    (hb : generatedRoot.body backend model params ctx.inputs out ctx.witness)
    (cS : sequential_generatedRoot_79.Ctx backend model params 0)
    (hctx : cS.inputs = refreshStepInputs ctx) {outS : _}
    (hbS : sequential_generatedRoot_79.body backend model params 0 cS.inputs outS cS.witness) :
    ∃ e : Nat, e < 16 ∧ sequential_generatedRoot_79.w_787_0 cS 0 =
      fun _ _ ↦ reducePoly modulus_0 8 (Xe e) := by
  obtain ⟨e, he, hraw⟩ := hash_clear_raw ctx hb cS hctx hbS
  have hpub := (sequential_generatedRoot_79.facts cS hbS).c40.h787_0 (0 : Fin 1)
  exact ⟨e, he, hash_pack_publish hpub e hraw⟩

end Stage_evaluate
