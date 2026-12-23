import SigabaNeoDSL

/-!
# Fully Homomorphic Encryption (`FHE`) primitive

Implementation-agnostic SigabaNeo primitive for public-key leveled/fully homomorphic
encryption over an arbitrary 2-input circuit class `Circ ⊆ (Msg × Msg) → Msg`.
-/

namespace FHE

open SigabaNeo SigabaNeo.DSL

/-- Public-key leveled/fully homomorphic encryption for a class of 2-input circuits. -/
sigaba primitive PublicKeyFHE where
  types
    PK SK Evk Msg CT
    Circ ⊆ (Msg × Msg) → Msg
  given (unary κ)

  algorithms
    KeyGen ()                                        → (pk : PK, sk : SK, evk : Evk) randomized
    Enc    (pk : PK, μ : Msg)                        → (ct : CT)                     randomized
    Eval   (evk : Evk, C : Circ, ct₁ : CT, ct₂ : CT) → (ct : CT)
    Dec    (sk : SK, ct : CT)                        → (μ : Msg)

  game EvalError :=
    ((C : Circ), (μ₁ : Msg), (μ₂ : Msg)) ← receive
    (pk, sk, evk) ← KeyGen
    ct₁ ← Enc pk μ₁
    ct₂ ← Enc pk μ₂
    ct  ← Eval evk C ct₁ ct₂
    μ'  ← Dec sk ct
    return μ' ≠ C (μ₁, μ₂)

  game IndCPA (b : Bool) :=
    (pk, _, evk) ← KeyGen
    send (pk, evk)
    oracle Challenge (μ₀ : Msg, μ₁ : Msg) once := Enc pk (if b then μ₁ else μ₀)

  requirement Correct (δ : ℝ) := Pr[EvalError] ≤ δ
  requirement IndCPASecure (t : Growth) := DecisionHard IndCPA at t

end FHE
