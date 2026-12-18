import Stage_evaluate

/-!
# The evaluation's exported output decoder

The decoder scans the 8 coefficients of the final switched `1 x 1` matrix: a coefficient `1` at
`i` adds `i` to the position, `-1` adds `i + 8`; it counts the `±1` coefficients and those that
are neither `0` nor `±1`. A single `+1` at an even position `2 z` decodes to `z`.
-/

namespace LHProof

open Stage_evaluate

/-- The decoder's loop state after `index` coefficients of a monomial `X^(2 value)`. -/
def decodeState (value index : Nat) : Int × Int × Int × Unit :=
  if 2 * value < index then ((2 * value : Nat), 1, 0, ()) else (0, 0, 0, ())

/-- The decoder loop over the coefficients of the monomial `X^(2 value)`. -/
theorem decode_loop {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel}
    {params : Params} {plaintext : Mxx.Primitives.ExactMatrix modulus_1 8 1 1}
    {value : Nat} {final : Int × Int × Int × Unit}
    (hcoeff : ∀ index : Fin 8, (((plaintext 0 0).coeff index).val : Int) =
      if index.val = 2 * value then 1 else 0)
    (hrun : MxxIR.IterRuns (fun (i : Nat) (current next : Int × Int × Int × Unit) =>
      sequential_generatedRoot_{S+1} backend model params i
        (current.1, (current.2.1, (current.2.2.1, (plaintext, ())))) next) 8 (0, (0, (0, ()))) final) :
    final = decodeState value 8 := by
  have hinv := MxxIR.IterRuns.invariant
    (Invariant := fun index (state : Int × Int × Int × Unit) ↦ index ≤ 8 →
      state = decodeState value index)
    (by intro _; simp [decodeState])
    (by
      intro index current next hcurrent hstep hle
      have hindex : index < 8 := by omega
      rw [hcurrent (by omega)] at hstep
      obtain ⟨coefficient, hconstraints⟩ := hstep
      simp only [sequential_generatedRoot_{S+1}.constraints_0] at hconstraints
      obtain ⟨⟨position, hposition, hvalue⟩, hnext⟩ := hconstraints
      have hposition' : position = ⟨index, hindex⟩ :=
        Fin.ext (by simp only [Int.ofNat_eq_natCast] at hposition; exact_mod_cast hposition)
      subst hposition'
      have hc : coefficient = if index = 2 * value then 1 else 0 := by
        rw [hvalue]
        exact hcoeff ⟨index, hindex⟩
      rw [hnext, hc]
      unfold decodeState
      by_cases hequal : index = 2 * value
      · subst hequal
        simp
      · by_cases hbefore : 2 * value < index
        · simp [hequal, hbefore, show 2 * value < index + 1 by omega]
        · simp [hequal, hbefore, show ¬ 2 * value < index + 1 by omega])
    hrun
  exact hinv le_rfl

/-- The exported decoder returns `value` on the monomial `X^(2 value)`. `valid` is the decoder's
validity bit (one when exactly one coefficient is `±1`, none is invalid and the position is even)
and `quotient` the position divided by the stride two. -/
theorem decode_output {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel}
    {params : Params} {plaintext : Mxx.Primitives.ExactMatrix modulus_1 8 1 1}
    {value : Nat} (hvalue : 2 * value < 8)
    (hcoeff : ∀ index : Fin 8, (((plaintext 0 0).coeff index).val : Int) =
      if index.val = 2 * value then 1 else 0)
    {zero0 zero1 zero2 position count invalid valid fallback quotient selected output : Int}
    (hzero : zero0 = 0 ∧ zero1 = 0 ∧ zero2 = 0)
    (hvalid : count = 1 → invalid = 0 → position % 2 = 0 → valid = 1)
    (hquotient : quotient = position / 2)
    (hiter : MxxIR.IterRuns (fun (i : Nat) (current next : Int × Int × Int × Unit) =>
      sequential_generatedRoot_{S+1} backend model params i
        (current.1, (current.2.1, (current.2.2.1, (plaintext, ())))) next) (Int.toNat (8))
        (zero0, (zero1, (zero2, ()))) (position, (count, (invalid, ()))))
    (hselect : MxxRuntime.select valid [fallback, quotient] selected)
    (hout : output = selected) :
    output = value := by
  obtain ⟨rfl, rfl, rfl⟩ := hzero
  have hcount : Int.toNat 8 = 8 := rfl
  rw [hcount] at hiter
  have hfinal := decode_loop hcoeff hiter
  simp only [decodeState, show 2 * value < 8 from hvalue, if_true, Prod.mk.injEq] at hfinal
  obtain ⟨rfl, rfl, rfl, -⟩ := hfinal
  have hone := hvalid rfl rfl (by omega)
  subst hone
  obtain ⟨choice, hchoice, hpicked⟩ := hselect
  have hchoice' : choice = ⟨1, by simp⟩ := Fin.ext (by simp at hchoice; omega)
  subst hchoice'
  rw [hout, hpicked, hquotient]
  simp

end LHProof
