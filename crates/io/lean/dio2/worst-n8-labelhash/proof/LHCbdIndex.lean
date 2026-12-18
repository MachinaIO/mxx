import LHReadout

/-!
# The CBD member index of a PRF readout

A CBD chain reads the PRF sum `z` of a member's two bucket stages through the monomial LUT
`t1` and then the value LUT `T`: the member's value is `lutVal T (cbdIndex t1 z)`. Stating chains
with this explicit index (instead of an existential one) makes the fresh error a function of
the published PRF data, the same in every CRT prime's decoder.
-/

set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- The value LUT's input after the monomial LUT `t1` on the PRF sum `z`. -/
def cbdIndex (t1 : Fin 8 → Nat) (z : Nat) : Nat :=
  t1 ⟨z % 2 ^ 3, Nat.mod_lt _ (by positivity)⟩ + 8 * ((z / 2 ^ 3) % 2)

/-- The monomial LUT's output is `X^(cbdIndex t1 z)`. -/
theorem lutVal_cbdIndex (t1 : Fin 8 → Nat) (z : Nat) :
    lutVal (fun k ↦ Xe (t1 k)) z = Xe (n := 8) (cbdIndex t1 z) :=
  lutVal_monomial t1 z

end Stage_evaluate
