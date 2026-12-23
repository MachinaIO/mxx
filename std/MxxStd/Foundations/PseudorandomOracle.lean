import SigabaNeoDSL

/-!
# Pseudorandom oracle with a hidden key

The public interface follows Jain, Lin, Luo and Wichs, Definitions 4–5, and Diamond iO²,
§3.5, Definition 4. We allow any keyed function H. Pseudorandomness at the selected
target is a separate condition on this particular model.

The permutation is internal and sampled once. In particular HEval(HGen(k), x) always
returns H κ k x. The challenger gives out one handle for a fresh uniform key. It accepts
every key query, including the corresponding key. Any reduction has to reproduce the
adversary's whole view from this interface, including any auxiliary input it supplies.

The two private operations share exactly the table read by ideal evaluation at the
challenge handle. Neither operation is available to the distinguisher. Programming a
value in a simulation requires justifying the resulting joint distribution separately.
-/

namespace SigabaNeo.Foundations

open SigabaNeo.DSL

/-- A keyed function behind a uniform permutation of the keys. -/
sigaba oracle PseudorandomOracle where
  slots
    ℓ_in : ℕ → ℕ
    ℓ_out : ℕ → ℕ
    H : (κ : ℕ) → BitVec κ → BitVec (ℓ_in κ) → BitVec (ℓ_out κ)
    t : Growth

  state
    π ← $ Equiv.Perm (BitVec κ)
    T : BitVec (ℓ_in κ) ⇀ BitVec (ℓ_out κ) := ∅

  public algorithm HGen (k : BitVec κ) : BitVec κ := π k
  public algorithm HEval (hd : BitVec κ, x : BitVec (ℓ_in κ)) : BitVec (ℓ_out κ) :=
    H κ (π.symm hd) x

  private algorithm IdealEval (x : BitVec (ℓ_in κ)) : BitVec (ℓ_out κ) :=
    match T x with
    | some y => y
    | none =>
      y ← $ BitVec (ℓ_out κ)
      T x := y
      y

  private algorithm Program (x : BitVec (ℓ_in κ), y : BitVec (ℓ_out κ)) : Bool :=
    if (T x).isSome then false
    else T x := y; true

  cost
    HGen := 0
    HEval := κ + ℓ_in κ
    IdealEval := κ + ℓ_in κ
    Program := κ + ℓ_in κ

  game RealOrRandomWithHiddenKey (real : Bool) :=
    send (unary (ℓ_in κ))
    send (unary (ℓ_out κ))
    k ← $ BitVec κ
    hd ← HGen k
    send hd
    oracle Gen (k' : BitVec κ) := HGen k'
    oracle Eval (h : BitVec κ, x : BitVec (ℓ_in κ)) :=
      if real || h != hd then HEval h x else IdealEval x

  property PseudorandomWhenKeyHidden := DecisionHard RealOrRandomWithHiddenKey at t

end SigabaNeo.Foundations
