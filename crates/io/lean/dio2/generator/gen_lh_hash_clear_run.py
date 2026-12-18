#!/usr/bin/env python3
"""Assemble the clear label monomial from the actual root and refreshing-step bodies.

Use the root's generated input sign family, the uniformly proved preceding chi
state, all four label chi equations, the actual packing output and publication
normalization. No hash-state sign or parity hypothesis remains at the run boundary.

Usage: gen_lh_hash_clear_run.py
"""
import re
from lh_nest import P, ef, call
from gen_lh_hash_context import child, parent, header

def args_of(text):
    whole = '(' + text
    level = 0
    for k,ch in enumerate(whole):
        level += (ch=='(')-(ch==')')
        if level==0:
            return whole[:k+1]
    raise ValueError(text[:100])
sc='parallel_sequential_generatedRoot_79_526'
f,g,width,_,txt=call(ef,parent,sc)
inputs=args_of(txt).replace('ctx','cS')
outgroup = int(re.search(r'^structure '+sc+r'\.Facts_(\d+).*?\n(?:(?:  .*\n))*?  hout : outputs =',ef,re.M)[1])
chigroup = int(re.search(r'^structure '+child+r'\.Facts_(\d+).*?\n(?:(?:  .*\n))*?  hout : outputs =',ef,re.M)[1])
text='''import LHHashChi
import LHHashStateSigns
import LHScaledPublic
import LHRefreshOutput

/-! Generated clear label-hash run proof. -/
'''+header
text+='''local notation "hashHalf" => 904625697163682872125158399399175198226681342373069820760217620276403972497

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
'''
params=f''' {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    (ctx : generatedRoot.Ctx backend model params) {{out : Int}}
    (hb : generatedRoot.body backend model params ctx.inputs out ctx.witness)
    (cS : {parent}.Ctx backend model params 0)
    (hctx : cS.inputs = refreshStepInputs ctx) {{outS : _}}
    (hbS : {parent}.body backend model params 0 cS.inputs outS cS.witness)'''
text+=f'''/-- All 1600 actual preceding state members are signed twos. -/
theorem hash_preceding_signs {params} (i : Fin 1600) :
    {parent}.w_526_6 cS i 0 0 = 2 ∨ {parent}.w_526_6 cS i 0 0 = -2 := by
  obtain ⟨w, hw⟩ := ({parent}.facts cS hbS).c{g}.{f} i
  let c : {sc}.Ctx backend model params 0 i := ⟨{inputs}, w⟩
  have hbc : {sc}.body backend model params 0 i c.inputs _ c.witness := hw
  have hs : ∀ r : Fin 8, {sc}.w_338_0 c r 0 0 = 1 ∨ {sc}.w_338_0 c r 0 0 = -1 := by
    intro r
    change {parent}.w_525_0 cS r 0 0 = 1 ∨ {parent}.w_525_0 cS r 0 0 = -1
    simpa only [{parent}.w_525_0, hctx, refreshStepInputs] using hash_initial_signs ctx hb r
  obtain ⟨bit, hs⟩ := hash_state_sign c hbc hs
  have ho := congrArg (fun v ↦ v.2.2.2.2.2.2.1) ({sc}.facts c hbc).c{outgroup}.hout
  change {parent}.w_526_6 cS i = {sc}.w_478_0 c at ho
  rw [ho, hs]
  cases bit <;> simp

/-- The actual raw label output is a scaled monomial with a four-bit exponent. -/
theorem hash_clear_raw {params} :
    ∃ e : Nat, e < 16 ∧ {parent}.w_706_6 cS 0 =
      fun _ _ ↦ 256 * (X modulus_0 : ExactPoly modulus_0 8) ^ e := by
  obtain ⟨c, hin, hbc⟩ := hash_context706 cS hbS
  have hs : ∀ i : Fin 1600,
      (matrixScale hashHalf ({child}.w_4991_0 c i)) 0 0 = 1 ∨
      (matrixScale hashHalf ({child}.w_4991_0 c i)) 0 0 = -1 := by
    intro i
    apply hash_half_sign
    simpa only [{child}.w_4991_0, hin, hashInputs706] using
      hash_preceding_signs ctx hb cS hctx hbS i
  obtain ⟨b0, h0⟩ := hash_chi_0 cS hbS c hin hbc hs
  obtain ⟨b1, h1⟩ := hash_chi_1 cS hbS c hin hbc hs
  obtain ⟨b2, h2⟩ := hash_chi_2 cS hbS c hin hbc hs
  obtain ⟨b3, h3⟩ := hash_chi_3 cS hbS c hin hbc hs
  rw [hash_chi_initial cS hbS c hin hbc, Matrix.one_apply_eq, mul_one] at h0
  have hp := hash_pack_output c hbc b0 b1 b2 b3 h0 h1 h2 h3
  refine ⟨b0.toNat + 2*b1.toNat + 4*b2.toNat + 8*b3.toNat, ?_, ?_⟩
  · cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> decide
  · have ho := congrArg (fun v ↦ v.2.2.2.2.2.2.1) ({child}.facts c hbc).c{chigroup}.hout
    change {parent}.w_706_6 cS 0 = {child}.w_6812_0 c at ho
    rw [ho]
    funext i j
    have hi : i = 0 := Subsingleton.elim _ _
    have hj : j = 0 := Subsingleton.elim _ _
    subst i; subst j
    exact hp

/-- The actual published label payload is a monomial of exponent below sixteen. -/
theorem hash_clear_publish {params} :
    ∃ e : Nat, e < 16 ∧ {parent}.w_787_0 cS 0 =
      fun _ _ ↦ reducePoly modulus_0 8 (Xe e) := by
  obtain ⟨e, he, hraw⟩ := hash_clear_raw ctx hb cS hctx hbS
  have hpub := ({parent}.facts cS hbS).c40.h787_0 (0 : Fin 1)
  exact ⟨e, he, hash_pack_publish hpub e hraw⟩

end Stage_evaluate
'''
(P/'proof/LHHashClearRun.lean').write_text(text)
