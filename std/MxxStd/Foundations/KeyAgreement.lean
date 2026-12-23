import MxxStd.Foundations.RandomOracle

/-!
# Key agreement

`KeyAgreement` is two-message key agreement: Alice sends `m₁`, Bob answers `m₂` and outputs a key,
Alice outputs a key from her state and `m₂`. It is correct when the keys differ with probability at
most `δ`, and secure at `t` when an eavesdropper that sees the transcript recovers Bob's key only at
cost `≳ t · Pr`.

`QuadraticKeyAgreement` asks for correctness `1/2` and security `κ²` in the random-oracle model:
Merkle's puzzles reach this gap (`SigabaNeoStd.Foundations.MerklePuzzle` analyses the ideal game),
and it is optimal for protocols that only query a random oracle (Barak–Mahmoody).
-/

namespace SigabaNeo.Foundations

open SigabaNeo.DSL

/-- Two-message key agreement. -/
sigaba primitive KeyAgreement where
  types
    M₁ M₂ St Key
  given (unary κ)

  algorithms
    Alice₁ ()                 → (m₁ : M₁, st : St)  randomized
    Bob    (m₁ : M₁)          → (m₂ : M₂, k : Key)  randomized
    Alice₂ (st : St, m₂ : M₂) → (k : Key)

  game KeyMismatch :=
    (m₁, st) ← Alice₁
    (m₂, kB) ← Bob m₁
    kA ← Alice₂ st m₂
    return kA ≠ kB

  game KeyRecovery :=
    (m₁, st) ← Alice₁
    (m₂, k) ← Bob m₁
    send (m₁, m₂)
    k' ← receive
    return k' = k

  requirement Correct (δ : ℝ) := Pr[KeyMismatch] ≤ δ
  requirement Secure (t : Growth) := SearchHard KeyRecovery at t

/-- The output length of the random oracle of `QuadraticKeyAgreement`: `4 log₂(κ + 1) + 8` bits,
enough for the tags of Merkle's puzzles. -/
def quadraticTagLen (κ : ℕ) : ℕ := 4 * Nat.log2 (κ + 1) + 8

/-- Key agreement with a quadratic gap in the random-oracle model. -/
sigaba problem QuadraticKeyAgreement : KeyAgreement where
  M₁ M₂ St Key := ?
  implementation := ?
  Correct.δ := 1 / 2
  Secure.t  := growth(κ ^ 2)
  cost Alice₁ Bob Alice₂ := ?
  oracles
    RO := RandomOracle
      ℓ := quadraticTagLen

end SigabaNeo.Foundations
