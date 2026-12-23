import SigabaNeoDSL

/-!
# The random oracle

`Hash` and the simulator's private `Program` share one table. The first read or successful
write fixes the reply at a point. Both operations charge κ plus the length of the input word.
-/

namespace SigabaNeo.Foundations

open SigabaNeo.DSL

/-- A random oracle with `ℓ κ`-bit outputs, programmable at fresh inputs. -/
sigaba oracle RandomOracle where
  slots
    ℓ : ℕ → ℕ

  state
    T : Bits ⇀ BitVec (ℓ κ) := ∅

  public algorithm Hash (x : Bits) : BitVec (ℓ κ) :=
    match T x with
    | some y => y
    | none =>
      y ← $ BitVec (ℓ κ)
      T x := y
      y

  private algorithm Program (x : Bits, y : BitVec (ℓ κ)) : Bool :=
    if (T x).isSome then false
    else T x := y; true

  cost
    Hash := κ + |x|
    Program := κ + |x|

end SigabaNeo.Foundations
